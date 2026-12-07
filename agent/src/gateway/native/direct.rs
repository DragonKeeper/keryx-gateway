use super::*;
use futures_util::{SinkExt, StreamExt};
use keryx_consensus_core::{
    config::params::Lineup,
    constants::TX_VERSION,
    header::Header,
    sign::verify,
    subnets::SUBNETWORK_ID_AI_RESPONSE,
    tx::{PopulatedTransaction, Transaction},
};
use keryx_inference::{
    AiRequestPayload, AiResponder, escrow_pubkey_of, open_request, seal_response,
};
use keryx_rpc_core::{
    GetBlocksResponse, RpcBlock, RpcHeader, RpcTransaction, RpcTransactionOutpoint,
    RpcTransactionVerboseData, RpcUtxoEntry, RpcUtxosByAddressesEntry,
};
use keryx_txscript::pay_to_address_script;
use keryx_verifiable_inference::decision::{DecisionAnswer, DecisionRequest};
use keryx_wrpc_client::prelude::{NetworkId, NetworkType, WrpcEncoding};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio_tungstenite::{accept_async, tungstenite::Message};
use zeroize::Zeroizing;

use crate::decision::{DecisionInput, DecisionKind, OptionInput};

const NETWORK: &str = "testnet-10";
const H18_DAA: u64 = 3_200;
const MINER_KEY: [u8; 32] = [9; 32];
const PROMPT: &str = "A synthetic direct-mode prompt.";
const ANSWER: &str = "A synthetic direct-mode answer.";

struct Chain {
    utxos: Vec<RpcUtxosByAddressesEntry>,
    blocks: Mutex<Vec<(RpcHash, RpcBlock)>>,
    submitted: Mutex<Vec<String>>,
}

fn block(hash: RpcHash, transactions: Vec<RpcTransaction>) -> RpcBlock {
    RpcBlock {
        header: RpcHeader::from(Header::from_precomputed_hash(hash, vec![])),
        transactions,
        verbose_data: None,
    }
}

/// Opens a submitted request as its miner would and answers it in a new block.
fn answer(chain: &Chain, transaction: RpcTransaction) -> String {
    let utxos: Vec<_> = chain
        .utxos
        .iter()
        .filter(|entry| {
            transaction
                .inputs
                .iter()
                .any(|input| input.previous_outpoint == entry.outpoint)
        })
        .map(|entry| entry.utxo_entry.clone().into())
        .collect();
    let tx: Transaction = transaction.try_into().unwrap();
    verify(&PopulatedTransaction {
        tx: &tx,
        entries: utxos,
    })
    .unwrap();
    let id = tx.id();
    chain.submitted.lock().unwrap().push(id.to_string());
    let mut blocks = chain.blocks.lock().unwrap();
    let answered = blocks.iter().any(|(_, block)| {
        block.transactions.iter().any(|tx| {
            AiResponsePayload::deserialize(&tx.payload)
                .is_some_and(|payload| payload.request_hash == id.as_bytes())
        })
    });
    if answered {
        return id.to_string();
    }
    let payload = AiRequestPayload::deserialize(&tx.payload).unwrap();
    let opened = open_request(&payload, &MINER_KEY).unwrap();
    let body = if is_decision_model(&payload.model_id) {
        assert_eq!(payload.max_tokens, 0);
        let request = DecisionRequest::decode(&opened.prompt).unwrap();
        let n = request.options.len();
        DecisionAnswer {
            positions: (1..=n as u32).collect(),
            scores: (0..n).map(|i| i as f32).collect(),
        }
        .encode()
    } else {
        assert_eq!(opened.prompt, PROMPT.as_bytes());
        ANSWER.as_bytes().to_vec()
    };
    let body = keryx_verifiable_inference::answer::encode(&body, &[11, 12, 13]);
    let sealed = seal_response(&opened.response_key, &id.as_bytes(), &body);
    let responder = AiResponder {
        escrow_pubkey: escrow_pubkey_of(&MINER_KEY).unwrap(),
        signature: [0; 64],
    };
    let response = AiResponsePayload::new_v2(id.as_bytes(), 0, [0; 34], 1, responder)
        .with_private_body(sealed);
    let response = Transaction::new(
        TX_VERSION,
        vec![],
        vec![],
        0,
        SUBNETWORK_ID_AI_RESPONSE,
        0,
        response.serialize(),
    );
    let hash = RpcHash::from_bytes([blocks.len() as u8 + 1; 32]);
    let mut rpc_tx = RpcTransaction::from(&response);
    rpc_tx.verbose_data = Some(RpcTransactionVerboseData {
        transaction_id: response.id(),
        hash: response.id(),
        compute_mass: 0,
        block_hash: hash,
        block_time: 0,
    });
    blocks.push((hash, block(hash, vec![rpc_tx])));
    id.to_string()
}

async fn mock_node(listener: TcpListener, chain: Arc<Chain>) {
    let entries: Vec<_> = [1, 2]
        .map(|tier| {
            json!({
                "tier": tier, "modelId": hex::encode(Lineup::H18.tiers()[tier].model_id),
                "identity": "4".repeat(64), "escrowPubkey": hex::encode(escrow_pubkey_of(&MINER_KEY).unwrap()),
            })
        })
        .into();
    let providers = json!({ "virtualDaaScore": H18_DAA, "providers": entries });
    while let Ok((socket, _)) = listener.accept().await {
        let chain = chain.clone();
        let providers = providers.clone();
        tokio::spawn(async move {
            let mut socket = accept_async(socket).await.unwrap();
            while let Some(Ok(message)) = socket.next().await {
                let Ok(text) = message.to_text() else {
                    continue;
                };
                let request: Value = serde_json::from_str(text).unwrap();
                let params = &request["params"];
                let result = match request["method"].as_str().unwrap() {
                    "getServerInfo" => json!({
                        "serverVersion": "1.6.9", "rpcApiVersion": 1, "rpcApiRevision": 0,
                        "networkId": NETWORK, "isSynced": true, "hasUtxoIndex": true,
                        "virtualDaaScore": H18_DAA,
                    }),
                    "getServiceProviders" => providers.clone(),
                    "getUtxosByAddresses" => json!({ "entries": chain.utxos }),
                    "getSink" => json!({ "sink": chain.blocks.lock().unwrap()[0].0 }),
                    "submitTransaction" => {
                        let tx = serde_json::from_value(params["transaction"].clone()).unwrap();
                        json!({ "transactionId": answer(&chain, tx) })
                    }
                    "getBlocks" => {
                        let low: RpcHash =
                            serde_json::from_value(params["lowHash"].clone()).unwrap();
                        let blocks = chain.blocks.lock().unwrap();
                        let start = blocks.iter().position(|(hash, _)| *hash == low).unwrap();
                        let (hashes, blocks) = blocks[start..].iter().cloned().unzip();
                        serde_json::to_value(GetBlocksResponse::new(hashes, blocks)).unwrap()
                    }
                    method => panic!("unexpected synthetic RPC {method}"),
                };
                let res = json!({"id":request["id"], "method":request["method"], "params":result});
                if socket.send(Message::Text(res.to_string())).await.is_err() {
                    break;
                }
            }
        });
    }
}

fn chat(max_cost: u64, text: &str) -> RequestInput {
    RequestInput {
        tier: 2,
        max_tokens: 96,
        max_cost,
        prompt: Zeroizing::new(text.to_owned()),
        decision: None,
        augment: None,
    }
}

fn decision(max_cost: u64) -> RequestInput {
    RequestInput {
        tier: 1,
        max_tokens: 0,
        max_cost,
        prompt: Zeroizing::default(),
        decision: Some(DecisionInput {
            kind: DecisionKind::Choice,
            state: Zeroizing::new("Synthetic state".into()),
            instructions: Zeroizing::default(),
            options: ["hold", "sell"]
                .map(|key| OptionInput {
                    key: Zeroizing::new(key.into()),
                    description: Zeroizing::default(),
                })
                .into(),
        }),
        augment: None,
    }
}

#[tokio::test]
async fn direct_mode_reads_sealed_answers_from_blocks_and_resumes_after_restart() {
    let directory = tempfile::tempdir().unwrap();
    let network = NetworkId::with_suffix(NetworkType::Testnet, 10);
    let wallet = {
        let store = Store::open(directory.path()).unwrap();
        store.wallet(network, true).unwrap()
    };
    let utxos = (1..=2)
        .map(|n| RpcUtxosByAddressesEntry {
            address: Some(wallet.address.clone()),
            outpoint: RpcTransactionOutpoint {
                transaction_id: RpcHash::from_bytes([0x10 + n; 32]),
                index: 0,
            },
            utxo_entry: RpcUtxoEntry::new(
                1_000_000_000,
                pay_to_address_script(&wallet.address),
                1,
                false,
            ),
        })
        .collect();
    let sink = RpcHash::from_bytes([0xee; 32]);
    let chain = Arc::new(Chain {
        utxos,
        blocks: Mutex::new(vec![(sink, block(sink, vec![]))]),
        submitted: Mutex::default(),
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_url = format!("ws://{}", listener.local_addr().unwrap());
    let node = tokio::spawn(mock_node(listener, chain.clone()));
    let config = || Config {
        network,
        data_dir: directory.path().to_owned(),
        rpc_url: rpc_url.clone(),
        encoding: WrpcEncoding::SerdeJson,
    };
    let connect = || async {
        NativeBackend::connect(config(), None, Duration::from_secs(8), None, String::new())
            .await
            .unwrap()
    };

    let first = connect().await;
    let models = first.models().await.unwrap();
    let kinds: Vec<_> = models
        .iter()
        .map(|model| (model.tier, model.kind.as_str()))
        .collect();
    assert_eq!(
        &kinds[..3],
        &[(0, "decision"), (1, "decision"), (2, "chat")]
    );
    let cost = models[2].cost_sompi;
    let paid = first
        .complete(chat(cost, PROMPT), "chat-key")
        .await
        .unwrap();
    assert_eq!(paid.text, ANSWER);
    assert_eq!(paid.receipt.cost_sompi, cost);
    assert_eq!(paid.receipt.accepting_block, "02".repeat(32));

    let decided = first
        .complete(decision(models[1].cost_sompi), "decision-key")
        .await
        .unwrap();
    let result = decided.decision.unwrap();
    assert_eq!(result.selected_index, 1);
    assert_eq!(result.scores, vec![0.0, 1.0]);
    assert!(decided.text.is_empty());
    drop(first);

    let second = connect().await;
    let resumed = second
        .complete(chat(cost, PROMPT), "chat-key")
        .await
        .unwrap();
    assert_eq!(
        resumed.receipt.request_transaction_id,
        paid.receipt.request_transaction_id
    );
    assert_eq!(
        resumed.receipt.response_transaction_id,
        paid.receipt.response_transaction_id
    );
    assert_eq!(resumed.receipt.accepting_block, paid.receipt.accepting_block);
    assert_eq!(resumed.text, ANSWER);
    assert_eq!(chain.submitted.lock().unwrap().len(), 2);

    std::fs::remove_dir_all(directory.path().join("gateway-answers")).unwrap();
    let rescanned = second
        .complete(chat(cost, PROMPT), "chat-key")
        .await
        .unwrap();
    assert_eq!(rescanned.text, ANSWER);
    let conflict = second
        .complete(chat(cost, "Changed prompt"), "chat-key")
        .await
        .err()
        .unwrap();
    assert_eq!(conflict.code, "idempotency_conflict");
    let submitted = chain.submitted.lock().unwrap().clone();
    assert_eq!(submitted.len(), 3);
    assert_eq!(submitted[0], submitted[2]);
    assert_ne!(submitted[0], submitted[1]);
    assert_eq!(chain.blocks.lock().unwrap().len(), 3);
    node.abort();
}
