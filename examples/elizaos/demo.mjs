import { randomUUID } from "node:crypto";
import { AgentRuntime, ModelType } from "@elizaos/core";
import { openaiPlugin } from "@elizaos/plugin-openai";

const baseURL = new URL(process.env.OPENAI_BASE_URL ?? "http://127.0.0.1:8788/v1");
const apiKey = process.env.OPENAI_API_KEY;
const model = process.env.OPENAI_SMALL_MODEL ?? "keryx-t2";
const requestKey = process.env.KERYX_DEMO_REQUEST_KEY ?? randomUUID();
const prompt = process.argv.slice(2).join(" ") || "In two sentences, explain how to track a Keryx inference request.";
const path = baseURL.pathname.replace(/\/$/, "");
const loopback = ["127.0.0.1", "localhost", "[::1]"].includes(baseURL.hostname);
const secureTransport = baseURL.protocol === "https:" || (loopback && baseURL.protocol === "http:");
if (!apiKey || !secureTransport || baseURL.username
    || baseURL.password || baseURL.search || baseURL.hash || !path.endsWith("/v1")) {
  throw new Error("Set OPENAI_API_KEY and an HTTPS or local HTTP OPENAI_BASE_URL ending in /v1.");
}

const endpoint = new URL(path + "/chat/completions", baseURL);
const originalFetch = globalThis.fetch;
let transactionId;
// Keep retries made by the published provider bound to the same signed transaction.
globalThis.fetch = async (input, init) => {
  const url = new URL(input instanceof Request ? input.url : input);
  if (url.href !== endpoint.href) {
    throw new Error("This demo sends text requests only to the configured Keryx Gateway.");
  }
  const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
  headers.set("Idempotency-Key", requestKey);
  const response = await originalFetch(input, { ...init, headers, redirect: "error" });
  transactionId ??= response.headers.get("x-keryx-request-transaction-id");
  return response;
};

const runtime = new AgentRuntime({
  character: {
    name: "Keryx Guide",
    bio: ["Explains verifiable inference and references on-chain Keryx requests."],
    system: "Answer in plain language. Keep the answer short.",
  },
  settings: {
    ELIZA_PROVIDER: "openai",
    OPENAI_BASE_URL: baseURL.origin + path,
    OPENAI_API_KEY: apiKey,
    OPENAI_SMALL_MODEL: model,
    OPENAI_LARGE_MODEL: model,
  },
  // The one-shot demo has no persistence. ElizaOS sends model diagnostics here.
  adapter: { async createLogs() {}, async close() {} },
  enableAutonomy: false,
  actionPlanning: false,
  logLevel: "error",
});

try {
  await runtime.registerPlugin(openaiPlugin);
  const text = await runtime.useModel(ModelType.TEXT_SMALL, {
    prompt,
    maxTokens: 96,
    stream: false,
    signal: AbortSignal.timeout(240_000),
  });
  if (typeof text !== "string" || text.trim() === "") throw new Error("ElizaOS returned no text.");
  console.log(text);
  if (transactionId) console.log("Keryx request transaction", transactionId);
} catch (error) {
  if (transactionId) console.error("Keryx request transaction", transactionId);
  console.error("Idempotency-Key", requestKey);
  throw error;
} finally {
  globalThis.fetch = originalFetch;
  await runtime.stop();
}
