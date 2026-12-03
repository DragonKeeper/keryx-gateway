use crate::{
    AnswerContent, Config, LocalRequest, RelayStatus, RequestInput, decrypt,
    node::{Node, request_model},
    relay_body, relay_client, response_status,
    store::Store,
};
use axum::http::StatusCode;
use keryx_consensus_core::config::params::Params;
use keryx_inference::MIN_AI_REQUEST_PRIORITY_FEE;
use reqwest::{Client, Response};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::{
    sync::Mutex,
    time::{sleep, timeout},
};

use super::{ApiError, Backend, ChatModel, Completion, Receipt};

#[cfg(test)]
mod replay;

const SCAN_INTERVAL: Duration = Duration::from_secs(3);

pub(super) struct NativeBackend {
    network: String,
    params: Params,
    node: Node,
    store: Store,
    relay: String,
    client: Client,
    prepare_lock: Mutex<()>,
    wait: Duration,
}

#[derive(Deserialize)]
struct Catalog {
    network: String,
    synced: bool,
    inference_active: bool,
    virtual_daa_score: u64,
    models: Vec<ChatModel>,
}

impl NativeBackend {
    pub(super) async fn connect(
        config: Config,
        relay: String,
        wait: Duration,
    ) -> anyhow::Result<Self> {
        let client = relay_client()?;
        let store = Store::open(&config.data_dir)?;
        let wallet = store.wallet(config.network, false)?;
        let node = Node::connect(&config, wallet).await?;
        Ok(Self {
            network: config.network.to_string(),
            params: Params::from(config.network),
            node,
            store,
            relay,
            client,
            prepare_lock: Mutex::new(()),
            wait,
        })
    }

    async fn signed_request(
        &self,
        input: RequestInput,
        idempotency_key: &str,
    ) -> Result<LocalRequest, ApiError> {
        let mut key = Sha256::new();
        key.update(b"keryx-gateway:v1\0");
        key.update(idempotency_key.as_bytes());
        let key = hex::encode(key.finalize());
        let mut digest = Sha256::new();
        digest.update([input.tier]);
        digest.update(input.max_tokens.to_le_bytes());
        digest.update(input.prompt.as_bytes());
        let fingerprint = hex::encode(digest.finalize());

        // The store locks this wallet across processes. This guard serializes input selection and
        // durable writes within the gateway, while other requests can keep polling the relay.
        let _guard = self.prepare_lock.lock().await;
        if let Some(saved) = self
            .store
            .prepared(&key)
            .map_err(|_| ApiError::internal())?
        {
            if saved.prepare_fingerprint.as_deref() != Some(&fingerprint) {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "idempotency_conflict",
                    "This Idempotency-Key belongs to a different request.",
                ));
            }
            if saved.network != self.network {
                return Err(ApiError::internal());
            }
            return Ok(saved);
        }

        let model = self
            .models()
            .await?
            .into_iter()
            .find(|model| model.tier == input.tier)
            .ok_or_else(ApiError::model_not_found)?;
        if model.cost_sompi > input.max_cost {
            return Err(ApiError::new(
                StatusCode::PAYMENT_REQUIRED,
                "spending_limit",
                "This model exceeds the configured request spending limit.",
            ));
        }
        if model.eligible_miners == 0 {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "no_provider",
                "The model has no eligible Keryx provider.",
            ));
        }
        let mut model_id = [0; 32];
        hex::decode_to_slice(&model.model_id, &mut model_id).map_err(|_| invalid_relay_reply())?;
        let reserved = self
            .store
            .reserved(&self.network)
            .map_err(|_| ApiError::internal())?;
        let mut request = self.node.prepare(&input, Some(model_id), &reserved).await.map_err(|_| {
            ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "preparation_failed", "The wallet could not prepare the request. Check the trusted node, provider availability, and wallet funding.")
        })?;
        request.prepare_key = Some(key);
        request.prepare_fingerprint = Some(fingerprint);
        self.store
            .save(&request)
            .map_err(|_| ApiError::internal())?;
        Ok(request)
    }

    async fn wait_for_answer(&self, request: &LocalRequest) -> Result<Completion, ApiError> {
        let id = request.transaction_id.to_string();
        let submission = format!("{}/v1/requests", self.relay);
        let poll_url = format!("{submission}/{id}");
        let receipt = self
            .client
            .post(submission)
            .json(&request.public())
            .send()
            .await;
        let mut status = relay_status(receipt, request, true).await?;
        loop {
            if let Some(status) = status
                && let Some(answer) =
                    decrypt(request, &status).map_err(|_| invalid_relay_reply())?
            {
                let AnswerContent::Chat { text } = answer.content else {
                    return Err(invalid_relay_reply());
                };
                return Ok(Completion {
                    text,
                    receipt: Receipt {
                        network: request.network.clone(),
                        model_id: hex::encode(
                            request.model_id().map_err(|_| ApiError::internal())?,
                        ),
                        cost_sompi: request.cost_sompi,
                        request_transaction_id: id,
                        response_transaction_id: answer.transaction_id,
                        accepting_block: answer.accepting_block,
                    },
                });
            }
            sleep(SCAN_INTERVAL).await;
            status = relay_status(self.client.get(&poll_url).send().await, request, false).await?;
        }
    }
}

impl Backend for NativeBackend {
    async fn models(&self) -> Result<Vec<ChatModel>, ApiError> {
        let response = self
            .client
            .get(format!("{}/v1/models", self.relay))
            .send()
            .await
            .map_err(|_| relay_unavailable())?;
        if !response.status().is_success() {
            return Err(relay_unavailable());
        }
        let body = relay_body(response)
            .await
            .map_err(|_| invalid_relay_reply())?;
        let catalog: Catalog = serde_json::from_slice(&body).map_err(|_| invalid_relay_reply())?;
        if catalog.network != self.network {
            return Err(invalid_relay_reply());
        }
        if !catalog.synced || !catalog.inference_active {
            return Err(relay_unavailable());
        }
        if !self
            .params
            .h18_activation
            .is_active(catalog.virtual_daa_score)
        {
            return Ok(Vec::new());
        }
        let mut models = Vec::new();
        for model in catalog.models {
            if model.kind != "chat" || !(2..=7).contains(&model.tier) {
                continue;
            }
            let (_, id, reward) =
                request_model(&self.params, catalog.virtual_daa_score, model.tier)
                    .map_err(|_| invalid_relay_reply())?;
            if model.model_id != hex::encode(id)
                || model.cost_sompi != reward + MIN_AI_REQUEST_PRIORITY_FEE
            {
                return Err(invalid_relay_reply());
            }
            models.push(model);
        }
        models.sort_unstable_by_key(|model| model.tier);
        models.dedup_by_key(|model| model.tier);
        Ok(models)
    }

    async fn complete(
        &self,
        input: RequestInput,
        idempotency_key: &str,
    ) -> Result<Completion, ApiError> {
        let request = self.signed_request(input, idempotency_key).await?;
        let id = request.transaction_id.to_string();
        let result = timeout(self.wait, self.wait_for_answer(&request)).await.unwrap_or_else(|_| {
            Err(ApiError::new(StatusCode::GATEWAY_TIMEOUT, "keryx_request_pending", "Keryx has not returned a confirmed answer. Retry with the same Idempotency-Key."))
        });
        result.map_err(|error| error.for_transaction(&id))
    }
}

async fn relay_status(
    response: reqwest::Result<Response>,
    request: &LocalRequest,
    submission: bool,
) -> Result<Option<RelayStatus>, ApiError> {
    let Ok(response) = response else {
        return Ok(None);
    };
    let status = response.status();
    if status.is_success() {
        return response_status(response, request)
            .await
            .map(Some)
            .map_err(|_| invalid_relay_reply());
    }
    if status.is_server_error()
        || status == StatusCode::TOO_MANY_REQUESTS
        || (!submission && status == StatusCode::NOT_FOUND)
    {
        return Ok(None);
    }
    if submission
        && matches!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY | StatusCode::CONFLICT | StatusCode::BAD_REQUEST
        )
    {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "keryx_submission_rejected",
            "The relay rejected the signed Keryx transaction.",
        ));
    }
    Err(invalid_relay_reply())
}

fn relay_unavailable() -> ApiError {
    ApiError::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "keryx_unavailable",
        "The Keryx relay or synced node is unavailable.",
    )
}

fn invalid_relay_reply() -> ApiError {
    ApiError::new(
        StatusCode::BAD_GATEWAY,
        "invalid_keryx_reply",
        "The Keryx relay returned an unexpected response.",
    )
}
