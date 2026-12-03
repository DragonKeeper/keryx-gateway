mod chat;
mod native;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    env,
    future::Future,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, sync::Semaphore};
use zeroize::Zeroizing;

use self::{chat::ChatRequest, native::NativeBackend};
use crate::{Config, RequestInput};

const BODY_LIMIT: usize = 256 * 1024;
const DEFAULT_ADDRESS: &str = "127.0.0.1:8788";

trait Backend: Send + Sync + 'static {
    fn models(&self) -> impl Future<Output = Result<Vec<ChatModel>, ApiError>> + Send;
    fn complete(
        &self,
        input: RequestInput,
        idempotency_key: &str,
    ) -> impl Future<Output = Result<Completion, ApiError>> + Send;
}

#[derive(Deserialize)]
struct ChatModel {
    tier: u8,
    model_id: String,
    name: String,
    kind: String,
    cost_sompi: u64,
    eligible_miners: u32,
}

#[derive(Serialize)]
struct Receipt {
    network: String,
    model_id: String,
    request_transaction_id: String,
    response_transaction_id: String,
    accepting_block: String,
    cost_sompi: u64,
}

struct Completion {
    text: String,
    receipt: Receipt,
}

struct Gateway<B> {
    backend: B,
    api_key: Zeroizing<String>,
    max_cost: u64,
    in_flight: Semaphore,
}

impl<B: Backend> Gateway<B> {
    fn router(backend: B, api_key: Zeroizing<String>, max_cost: u64) -> Router {
        let state = Arc::new(Self {
            backend,
            api_key,
            max_cost,
            in_flight: Semaphore::new(4),
        });
        Router::new()
            .route(
                "/healthz",
                get(|| async { Json(json!({ "status": "ok" })) }),
            )
            .route("/v1/models", get(list_models::<B>))
            .route("/v1/chat/completions", post(chat_completion::<B>))
            .fallback(|| async {
                ApiError::new(
                    StatusCode::NOT_FOUND,
                    "route_not_found",
                    "Use /v1/models or /v1/chat/completions.",
                )
            })
            .layer(DefaultBodyLimit::max(BODY_LIMIT))
            .with_state(state)
    }

    fn authenticate(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        let valid = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split_once(' '))
            .is_some_and(|(scheme, token)| {
                scheme.eq_ignore_ascii_case("bearer")
                    && bool::from(self.api_key.as_bytes().ct_eq(token.as_bytes()))
            });
        if valid {
            Ok(())
        } else {
            Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "invalid_api_key",
                "A valid gateway bearer token is required.",
            ))
        }
    }
}

async fn list_models<B: Backend>(
    State(gateway): State<Arc<Gateway<B>>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    gateway.authenticate(&headers)?;
    let models = gateway.backend.models().await?;
    let data: Vec<_> = models
        .into_iter()
        .map(|model| {
            json!({
                "id": format!("keryx-t{}", model.tier),
                "object": "model",
                "created": 0,
                "owned_by": "keryx",
                "keryx": {
                    "tier": model.tier, "name": model.name, "model_id": model.model_id,
                    "cost_sompi": model.cost_sompi, "eligible_miners": model.eligible_miners,
                },
            })
        })
        .collect();
    Ok(Json(json!({ "object": "list", "data": data })))
}

async fn chat_completion<B: Backend>(
    State(gateway): State<Arc<Gateway<B>>>,
    headers: HeaderMap,
    request: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    gateway.authenticate(&headers)?;
    let Json(request) = request.map_err(|rejection| {
        ApiError::new(
            rejection.status(),
            "invalid_request",
            "Expected a JSON chat request with text messages.",
        )
    })?;
    let (model, input, stream) = request.into_input(gateway.max_cost)?;
    let key = request_key(&headers)?;
    let _permit = gateway.in_flight.try_acquire().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "gateway_busy",
            "The gateway is processing other requests.",
        )
    })?;
    let completion = gateway
        .backend
        .complete(input, &key)
        .await
        .map_err(|mut error| {
            if error.transaction_id.is_some() {
                error.idempotency_key = Some(key.clone());
            }
            error
        })?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let id = format!("chatcmpl-{}", completion.receipt.request_transaction_id);
    let mut response = if stream {
        // Keryx answers in one piece: the stream carries the whole answer in a single chunk.
        let chunk = |delta: serde_json::Value, finish: serde_json::Value| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
                "keryx": completion.receipt,
            })
        };
        let body = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            chunk(
                json!({ "role": "assistant", "content": completion.text }),
                serde_json::Value::Null
            ),
            chunk(json!({}), json!("stop")),
        );
        ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
    } else {
        Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": completion.text },
                "finish_reason": "stop",
            }],
            "keryx": completion.receipt,
        }))
        .into_response()
    };
    add_request_headers(
        response.headers_mut(),
        Some(&key),
        Some(&completion.receipt.request_transaction_id),
    );
    Ok(response)
}

fn request_key(headers: &HeaderMap) -> Result<String, ApiError> {
    if let Some(value) = headers.get("idempotency-key") {
        return value
            .to_str()
            .ok()
            .filter(|key| {
                !key.is_empty()
                    && key.len() <= 128
                    && key.bytes().all(|byte| byte.is_ascii_graphic())
            })
            .map(str::to_owned)
            .ok_or_else(|| {
                ApiError::invalid("Idempotency-Key must be 1 to 128 visible ASCII characters.")
            });
    }
    let mut random = [0u8; 32];
    OsRng.fill_bytes(&mut random);
    Ok(hex::encode(random))
}

fn add_request_headers(headers: &mut HeaderMap, key: Option<&str>, transaction_id: Option<&str>) {
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    for (name, value) in [
        ("idempotency-key", key),
        ("x-keryx-request-transaction-id", transaction_id),
    ] {
        if let Some(value) = value.and_then(|value| HeaderValue::from_str(value).ok()) {
            headers.insert(name, value);
        }
    }
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: &'static str,
    param: Option<String>,
    transaction_id: Option<String>,
    idempotency_key: Option<String>,
}

impl ApiError {
    fn new(status: StatusCode, code: &'static str, message: &'static str) -> Self {
        Self {
            status,
            code,
            message,
            param: None,
            transaction_id: None,
            idempotency_key: None,
        }
    }

    fn invalid(message: &'static str) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    fn unsupported(param: String) -> Self {
        let mut error = Self::new(
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
            "This gateway serves text chat completions.",
        );
        error.param = Some(param);
        error
    }

    fn internal() -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "The gateway could not process the request.",
        )
    }

    fn model_not_found() -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            "model_not_found",
            "Select an active chat model from /v1/models.",
        )
    }

    fn for_transaction(mut self, transaction_id: &str) -> Self {
        self.transaction_id = Some(transaction_id.to_owned());
        self
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = match self.status {
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            status if status.is_server_error() => "server_error",
            _ => "invalid_request_error",
        };
        let mut response = (self.status, Json(json!({
            "error": { "message": self.message, "type": kind, "param": self.param, "code": self.code },
        }))).into_response();
        if self.transaction_id.is_some() {
            response
                .headers_mut()
                .insert("x-should-retry", HeaderValue::from_static("false"));
        }
        add_request_headers(
            response.headers_mut(),
            self.idempotency_key.as_deref(),
            self.transaction_id.as_deref(),
        );
        response
    }
}

pub async fn run_gateway() -> anyhow::Result<()> {
    match env::args().nth(1).as_deref() {
        Some("-h" | "--help") => {
            println!(
                "keryx-gateway serves text chat on /v1/chat/completions.\nSet KERYX_GATEWAY_API_KEY, KERYX_GATEWAY_MAX_COST_SOMPI and KERYX_AGENT_DATA_DIR. KERYX_GATEWAY_DAILY_LIMIT_SOMPI caps the daily spending. Set KERYX_API_URL to submit through a Keryx relay instead of the node. See the ElizaOS example for configuration."
            );
            return Ok(());
        }
        Some("--version") => {
            println!("Keryx Gateway 0.1.0");
            return Ok(());
        }
        Some(_) => anyhow::bail!("usage: keryx-gateway [--help|--version]"),
        None => {}
    }
    let api_key =
        Zeroizing::new(env::var("KERYX_GATEWAY_API_KEY").context("set KERYX_GATEWAY_API_KEY")?);
    ensure!(
        !api_key.is_empty() && api_key.bytes().all(|byte| byte.is_ascii_graphic()),
        "KERYX_GATEWAY_API_KEY must contain visible ASCII characters"
    );
    let max_cost = env::var("KERYX_GATEWAY_MAX_COST_SOMPI")
        .context("set KERYX_GATEWAY_MAX_COST_SOMPI")?
        .parse::<u64>()
        .context("invalid KERYX_GATEWAY_MAX_COST_SOMPI")?;
    ensure!(
        max_cost > 0,
        "KERYX_GATEWAY_MAX_COST_SOMPI must be positive"
    );
    let wait = env::var("KERYX_GATEWAY_WAIT_SECONDS")
        .unwrap_or_else(|_| "120".to_owned())
        .parse::<u64>()
        .context("invalid KERYX_GATEWAY_WAIT_SECONDS")?;
    ensure!(
        (3..=600).contains(&wait),
        "KERYX_GATEWAY_WAIT_SECONDS must be between 3 and 600"
    );
    let addr: SocketAddr = env::var("KERYX_GATEWAY_ADDR")
        .unwrap_or_else(|_| DEFAULT_ADDRESS.to_owned())
        .parse()
        .context("invalid KERYX_GATEWAY_ADDR")?;
    ensure!(
        env::var_os("KERYX_AGENT_DATA_DIR").is_some_and(|path| !path.is_empty()),
        "set KERYX_AGENT_DATA_DIR to the initialized gateway wallet directory"
    );
    let listener = TcpListener::bind(addr)
        .await
        .context("bind the gateway HTTP listener")?;
    let relay = match env::var_os("KERYX_API_URL") {
        Some(_) => Some(crate::relay_base()?),
        None => None,
    };
    let daily_limit = env::var("KERYX_GATEWAY_DAILY_LIMIT_SOMPI")
        .ok()
        .map(|value| value.parse::<u64>())
        .transpose()
        .context("invalid KERYX_GATEWAY_DAILY_LIMIT_SOMPI")?;
    let backend = NativeBackend::connect(
        Config::load()?,
        relay,
        Duration::from_secs(wait),
        daily_limit,
    )
    .await?;
    eprintln!(
        "Keryx Gateway listening on http://{}",
        listener.local_addr()?
    );
    axum::serve(listener, Gateway::router(backend, api_key, max_cost)).await?;
    Ok(())
}
