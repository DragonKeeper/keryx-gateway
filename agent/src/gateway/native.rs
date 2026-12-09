use crate::{
    AnswerContent, Config, LocalRequest, RelayStatus, RequestInput, answer_content, decrypt,
    node::{Node, request_model},
    relay_body, relay_client, response_status,
    store::Store,
};
use axum::http::StatusCode;
use keryx_consensus_core::{
    config::params::{
        DEEPSEEK_V4_1_FLASH_MODEL_ID, GEMMA_4_26B_A4B_MODEL_ID, GLIDE_9B_MODEL_ID,
        GLM_5_3_FLASH_MODEL_ID, INKLING_2_MINI_MODEL_ID, KEV_4B_MODEL_ID, LING_3_2_AIR_MODEL_ID,
        Params, QWEN3_8_27B_TURBO_MODEL_ID, is_decision_model,
    },
    subnets::SUBNETWORK_ID_AI_RESPONSE,
};
use keryx_inference::{
    AiResponsePayload, MIN_AI_REQUEST_PRIORITY_FEE, PrivateRequestSecret, open_response,
};
use keryx_rpc_core::RpcHash;
use reqwest::{Client, Response};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    path::PathBuf,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    sync::Mutex,
    time::{sleep, timeout},
};

use super::{ApiError, Backend, ChatModel, Completion, Receipt};

#[cfg(test)]
mod direct;
#[cfg(test)]
mod replay;

const SCAN_INTERVAL: Duration = Duration::from_secs(3);
const BLOCK_POLL: Duration = Duration::from_secs(1);

const MODEL_NAMES: &[([u8; 32], &str)] = &[
    (KEV_4B_MODEL_ID, "Kev-4B"),
    (GLIDE_9B_MODEL_ID, "GLiDE-9B"),
    (GEMMA_4_26B_A4B_MODEL_ID, "Gemma-4-26B-A4B"),
    (INKLING_2_MINI_MODEL_ID, "Inkling-2-Mini"),
    (QWEN3_8_27B_TURBO_MODEL_ID, "Qwen3.8-27B-TURBO"),
    (LING_3_2_AIR_MODEL_ID, "Ling-3.2-air"),
    (GLM_5_3_FLASH_MODEL_ID, "GLM-5.3-Flash"),
    (DEEPSEEK_V4_1_FLASH_MODEL_ID, "DeepSeek-V4.1-Flash"),
];

pub(super) struct NativeBackend {
    network: String,
    params: Params,
    node: Node,
    store: Store,
    /// `None` talks to the node or the explorer API; `Some` submits and tracks through a Keryx relay.
    relay: Option<String>,
    client: Client,
    prepare_lock: Mutex<()>,
    wait: Duration,
    data_dir: PathBuf,
    daily_limit: Option<u64>,
    web_endpoint: String,
}

#[derive(Deserialize)]
struct Catalog {
    network: String,
    synced: bool,
    inference_active: bool,
    virtual_daa_score: u64,
    models: Vec<ChatModel>,
}

#[derive(Default, Serialize, Deserialize)]
struct Spending {
    day: u64,
    sompi: u64,
}

fn today() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() / 86_400)
}

impl NativeBackend {
    pub(super) async fn connect(
        config: Config,
        relay: Option<String>,
        explorer: Option<String>,
        wait: Duration,
        daily_limit: Option<u64>,
        web_endpoint: String,
    ) -> anyhow::Result<Self> {
        let client = relay_client()?;
        let store = Store::open(&config.data_dir)?;
        let wallet = store.wallet(config.network, false)?;
        let node = match explorer {
            Some(base) => Node::explorer(config.network, wallet, base)?,
            None => Node::connect(&config, wallet).await?,
        };
        Ok(Self {
            network: config.network.to_string(),
            params: Params::from(config.network),
            node,
            store,
            relay,
            client,
            prepare_lock: Mutex::new(()),
            wait,
            data_dir: config.data_dir,
            daily_limit,
            web_endpoint,
        })
    }

    fn spending_path(&self) -> PathBuf {
        self.data_dir.join("gateway-spending.json")
    }

    fn cursor_path(&self, request: &LocalRequest) -> PathBuf {
        self.data_dir
            .join("gateway-cursors")
            .join(request.transaction_id.to_string())
    }

    /// Where the first answer to `request` is kept, so that a retry returns it unchanged.
    fn answer_path(&self, request: &LocalRequest) -> PathBuf {
        self.data_dir
            .join("gateway-answers")
            .join(format!("{}.json", request.transaction_id))
    }

    fn spent_today(&self) -> u64 {
        fs::read(self.spending_path())
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Spending>(&bytes).ok())
            .filter(|spending| spending.day == today())
            .map_or(0, |spending| spending.sompi)
    }

    fn record_spending(&self, cost: u64) -> anyhow::Result<()> {
        let spending = Spending {
            day: today(),
            sompi: self.spent_today().saturating_add(cost),
        };
        fs::write(self.spending_path(), serde_json::to_vec(&spending)?)?;
        Ok(())
    }

    /// The saved request for this key, or a newly signed one. The flag is true for a new request.
    async fn signed_request(
        &self,
        mut input: RequestInput,
        idempotency_key: &str,
    ) -> Result<(LocalRequest, bool), ApiError> {
        let mut key = Sha256::new();
        key.update(b"keryx-gateway:v1\0");
        key.update(idempotency_key.as_bytes());
        let key = hex::encode(key.finalize());
        let mut digest = Sha256::new();
        digest.update([input.tier]);
        digest.update(input.max_tokens.to_le_bytes());
        digest.update(input.prompt.as_bytes());
        if let Some(decision) = &input.decision {
            digest.update(b"\0decision\0");
            digest.update(serde_json::to_vec(decision).map_err(|_| ApiError::internal())?);
        }
        if let Some(query) = input.augment.as_ref().and_then(|a| a.web_query.as_ref()) {
            digest.update(b"\0web\0");
            digest.update(query.as_bytes());
        }
        let fingerprint = hex::encode(digest.finalize());

        // The store locks this wallet across processes. This guard serializes input selection and
        // durable writes within the gateway, while other requests can keep waiting for answers.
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
            return Ok((saved, false));
        }

        let model = self
            .models()
            .await?
            .into_iter()
            .find(|model| {
                model.tier == input.tier && (model.kind == "decision") == input.decision.is_some()
            })
            .ok_or_else(if input.decision.is_some() {
                ApiError::decision_model_not_found
            } else {
                ApiError::model_not_found
            })?;
        if model.cost_sompi > input.max_cost {
            return Err(ApiError::new(
                StatusCode::PAYMENT_REQUIRED,
                "spending_limit",
                "This model exceeds the configured request spending limit.",
            ));
        }
        if self
            .daily_limit
            .is_some_and(|limit| self.spent_today().saturating_add(model.cost_sompi) > limit)
        {
            return Err(ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "daily_limit_reached",
                "The configured daily spending limit is reached.",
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
        hex::decode_to_slice(&model.model_id, &mut model_id).map_err(|_| invalid_reply())?;
        let reserved = self
            .store
            .reserved(&self.network)
            .map_err(|_| ApiError::internal())?;
        let web_sources =
            super::prompt::finish(&mut input, &self.client, &self.web_endpoint).await?;
        let mut request = self.node.prepare(&input, Some(model_id), &reserved).await.map_err(|e| {
            eprintln!("prepare FAILED: {:#}", e);
            ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "preparation_failed", "The wallet could not prepare the request. Check the trusted node, provider availability, and wallet funding.")
        })?;
        request.prepare_key = Some(key);
        request.prepare_fingerprint = Some(fingerprint);
        request.web_sources = web_sources;
        if self.relay.is_none() && !self.node.is_explorer() {
            // Answers are searched from the sink seen before the first broadcast.
            let sink = self.node.sink().await.map_err(|_| node_unavailable())?;
            let path = self.cursor_path(&request);
            fs::create_dir_all(path.parent().expect("cursor directory"))
                .and_then(|()| fs::write(&path, sink.to_string()))
                .map_err(|_| ApiError::internal())?;
        }
        self.store
            .save(&request)
            .map_err(|_| ApiError::internal())?;
        self.record_spending(request.cost_sompi)
            .map_err(|_| ApiError::internal())?;
        Ok((request, true))
    }

    async fn wait_for_answer(
        &self,
        relay: &str,
        request: &LocalRequest,
    ) -> Result<Completion, ApiError> {
        let id = request.transaction_id.to_string();
        let submission = format!("{relay}/v1/requests");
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
                && let Some(answer) = decrypt(request, &status).map_err(|_| invalid_reply())?
            {
                return completion(
                    request,
                    answer.content,
                    Some(answer.transaction_id),
                    answer.accepting_block,
                );
            }
            sleep(SCAN_INTERVAL).await;
            status = relay_status(self.client.get(&poll_url).send().await, request, false).await?;
        }
    }

    /// Broadcasts the request to the node and reads blocks until a sealed answer opens.
    async fn wait_on_node(
        &self,
        request: &LocalRequest,
        fresh: bool,
    ) -> Result<Completion, ApiError> {
        if self.node.submit(&request.transaction).await.is_err() && fresh {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "keryx_submission_rejected",
                "The Keryx node rejected the signed transaction.",
            ));
        }
        let secret =
            PrivateRequestSecret::from_hex(&request.secret).map_err(|_| ApiError::internal())?;
        let request_id = request.transaction_id.as_bytes();
        let decision = is_decision_model(&request.model_id().map_err(|_| ApiError::internal())?);
        let mut low = match fs::read_to_string(self.cursor_path(request))
            .ok()
            .and_then(|text| text.trim().parse::<RpcHash>().ok())
        {
            Some(cursor) => cursor,
            None => self.node.sink().await.map_err(|_| node_unavailable())?,
        };
        let mut seen = HashSet::new();
        loop {
            let page = self
                .node
                .blocks_from(low)
                .await
                .map_err(|_| node_unavailable())?;
            for (hash, block) in page.block_hashes.iter().zip(&page.blocks) {
                if !seen.insert(*hash) {
                    continue;
                }
                for tx in &block.transactions {
                    if tx.subnetwork_id != SUBNETWORK_ID_AI_RESPONSE {
                        continue;
                    }
                    let Some(payload) = AiResponsePayload::deserialize(&tx.payload) else {
                        continue;
                    };
                    let (Some(responder), Some(body)) = (payload.responder, &payload.private_body)
                    else {
                        continue;
                    };
                    if payload.request_hash != request_id {
                        continue;
                    }
                    let Ok(plain) =
                        open_response(&secret, &request_id, &responder.escrow_pubkey, body)
                    else {
                        continue;
                    };
                    let Some(content) = answer_content(decision, &plain) else {
                        continue;
                    };
                    return completion(
                        request,
                        content,
                        tx.verbose_data
                            .as_ref()
                            .map(|data| data.transaction_id.to_string()),
                        hash.to_string(),
                    );
                }
            }
            match page.block_hashes.last() {
                Some(last) if *last != low => low = *last,
                _ => sleep(BLOCK_POLL).await,
            }
        }
    }

    /// Broadcasts the request through the explorer API and polls it until a sealed answer opens.
    async fn wait_on_explorer(
        &self,
        request: &LocalRequest,
        fresh: bool,
    ) -> Result<Completion, ApiError> {
        if self.node.submit(&request.transaction).await.is_err() && fresh {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "keryx_submission_rejected",
                "The Keryx explorer API rejected the signed transaction.",
            ));
        }
        let secret =
            PrivateRequestSecret::from_hex(&request.secret).map_err(|_| ApiError::internal())?;
        let request_id = request.transaction_id.as_bytes();
        let decision = is_decision_model(&request.model_id().map_err(|_| ApiError::internal())?);
        loop {
            for sealed in self
                .node
                .sealed_answers(&request.transaction_id)
                .await
                .unwrap_or_default()
            {
                let Ok(plain) =
                    open_response(&secret, &request_id, &sealed.escrow_pubkey, &sealed.body)
                else {
                    continue;
                };
                if let Some(content) = answer_content(decision, &plain) {
                    return completion(request, content, None, sealed.block_hash);
                }
            }
            sleep(SCAN_INTERVAL).await;
        }
    }

    async fn relay_models(&self, relay: &str) -> Result<Vec<ChatModel>, ApiError> {
        let response = self
            .client
            .get(format!("{relay}/v1/models"))
            .send()
            .await
            .map_err(|_| relay_unavailable())?;
        if !response.status().is_success() {
            return Err(relay_unavailable());
        }
        let body = relay_body(response).await.map_err(|_| invalid_reply())?;
        let catalog: Catalog = serde_json::from_slice(&body).map_err(|_| invalid_reply())?;
        if catalog.network != self.network {
            return Err(invalid_reply());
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
            let tiers = match model.kind.as_str() {
                "chat" => 2..=7,
                "decision" => 0..=1,
                _ => continue,
            };
            if !tiers.contains(&model.tier) {
                continue;
            }
            let (_, id, reward) =
                request_model(&self.params, catalog.virtual_daa_score, model.tier)
                    .map_err(|_| invalid_reply())?;
            if model.model_id != hex::encode(id)
                || model.cost_sompi != reward + MIN_AI_REQUEST_PRIORITY_FEE
            {
                return Err(invalid_reply());
            }
            models.push(model);
        }
        models.sort_unstable_by_key(|model| model.tier);
        models.dedup_by_key(|model| model.tier);
        Ok(models)
    }

    async fn node_models(&self) -> Result<Vec<ChatModel>, ApiError> {
        let (daa, tiers) = self.node.catalog().await.map_err(|_| node_unavailable())?;
        if !self.params.h18_activation.is_active(daa) {
            return Ok(Vec::new());
        }
        Ok(tiers
            .into_iter()
            .filter(|(tier, model, _, _)| {
                if is_decision_model(model) {
                    *tier <= 1
                } else {
                    (2..=7).contains(tier)
                }
            })
            .map(|(tier, model, reward, miners)| ChatModel {
                tier,
                model_id: hex::encode(model),
                name: MODEL_NAMES
                    .iter()
                    .find(|(id, _)| *id == model)
                    .map_or("unknown", |(_, name)| name)
                    .to_owned(),
                kind: if is_decision_model(&model) {
                    "decision"
                } else {
                    "chat"
                }
                .to_owned(),
                cost_sompi: reward + MIN_AI_REQUEST_PRIORITY_FEE,
                eligible_miners: miners,
            })
            .collect())
    }
}

impl Backend for NativeBackend {
    async fn models(&self) -> Result<Vec<ChatModel>, ApiError> {
        match &self.relay {
            Some(relay) => self.relay_models(relay).await,
            None => self.node_models().await,
        }
    }

    async fn complete(
        &self,
        input: RequestInput,
        idempotency_key: &str,
    ) -> Result<Completion, ApiError> {
        let (request, fresh) = self.signed_request(input, idempotency_key).await?;
        let id = request.transaction_id.to_string();
        let saved = self.answer_path(&request);
        if let Some(done) = fs::read(&saved)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Completion>(&bytes).ok())
        {
            return Ok(done);
        }
        let answer = async {
            match &self.relay {
                Some(relay) => self.wait_for_answer(relay, &request).await,
                None if self.node.is_explorer() => self.wait_on_explorer(&request, fresh).await,
                None => self.wait_on_node(&request, fresh).await,
            }
        };
        let result = timeout(self.wait, answer).await.unwrap_or_else(|_| {
            Err(ApiError::new(
                StatusCode::GATEWAY_TIMEOUT,
                "keryx_request_pending",
                "Keryx has not returned a confirmed answer. Retry with the same Idempotency-Key.",
            ))
        });
        if let Ok(done) = &result
            && let Ok(bytes) = serde_json::to_vec(done)
        {
            let mut dir = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut dir, 0o700);
            let _ = dir
                .recursive(true)
                .create(saved.parent().expect("answer directory"))
                .map_err(anyhow::Error::from)
                .and_then(|()| crate::store::persist(&saved, &bytes));
        }
        result.map_err(|error| error.for_transaction(&id))
    }
}

fn completion(
    request: &LocalRequest,
    content: AnswerContent,
    response_transaction_id: Option<String>,
    accepting_block: String,
) -> Result<Completion, ApiError> {
    let (text, decision) = match content {
        AnswerContent::Chat { text } => (text, None),
        AnswerContent::Decision { decision } => (String::new(), Some(decision)),
    };
    Ok(Completion {
        sources: request.web_sources.clone(),
        text,
        decision,
        receipt: Receipt {
            network: request.network.clone(),
            model_id: hex::encode(request.model_id().map_err(|_| ApiError::internal())?),
            cost_sompi: request.cost_sompi,
            request_transaction_id: request.transaction_id.to_string(),
            response_transaction_id,
            accepting_block,
        },
    })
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
            .map_err(|_| invalid_reply());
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
    Err(invalid_reply())
}

fn relay_unavailable() -> ApiError {
    ApiError::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "keryx_unavailable",
        "The Keryx relay or synced node is unavailable.",
    )
}

fn node_unavailable() -> ApiError {
    ApiError::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "keryx_unavailable",
        "The trusted Keryx node is unavailable or not synced.",
    )
}

fn invalid_reply() -> ApiError {
    ApiError::invalid_reply()
}
