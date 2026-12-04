import { IAgentRuntime, ModelType, Plugin } from "@elizaos/core";
import { KeryxClient } from "./client.js";
import { deriveKey } from "./vendor/wallet.js";

export { KeryxClient } from "./client.js";
export type { DecisionInput, DecisionOutcome, KeryxClientConfig, KeryxReceipt } from "./client.js";

const clients = new WeakMap<IAgentRuntime, KeryxClient>();

function setting(runtime: IAgentRuntime, key: string): string | undefined {
  const value = runtime.getSetting(key) ?? process.env[key];
  return value === undefined || value === null || value === "" ? undefined : String(value);
}

function number(runtime: IAgentRuntime, key: string, fallback?: number): number | undefined {
  const raw = setting(runtime, key);
  if (raw === undefined) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0) throw new Error(`${key} must be a non-negative number`);
  return value;
}

/** The runtime's Keryx client, built from its settings on first use. */
export function keryxClient(runtime: IAgentRuntime): KeryxClient {
  let client = clients.get(runtime);
  if (client) return client;
  const mnemonic = setting(runtime, "KERYX_MNEMONIC");
  const privateKeyHex = setting(runtime, "KERYX_PRIVATE_KEY") ?? (mnemonic ? deriveKey(mnemonic).privateKeyHex : undefined);
  if (!privateKeyHex) throw new Error("set KERYX_PRIVATE_KEY or KERYX_MNEMONIC");
  const testnet = (process.env.KERYX_NETWORK ?? "").includes("testnet");
  client = new KeryxClient({
    apiUrl: (setting(runtime, "KERYX_API_URL") ?? (testnet ? "https://testnet.keryx-labs.com" : "https://keryx-labs.com")).replace(/\/$/, ""),
    privateKeyHex,
    maxCostSompi: number(runtime, "KERYX_MAX_COST_SOMPI", 400_000_000)!,
    dailyLimitSompi: number(runtime, "KERYX_DAILY_LIMIT_SOMPI"),
    timeoutMs: (number(runtime, "KERYX_TIMEOUT_SECONDS", 180)! * 1000),
  });
  clients.set(runtime, client);
  return client;
}

function textModel(tierSetting: string, fallbackTier: number) {
  return async (runtime: IAgentRuntime, params: { prompt?: string; maxTokens?: number; signal?: AbortSignal }): Promise<string> => {
    if (!params.prompt) throw new Error("Keryx needs a text prompt");
    const tier = number(runtime, tierSetting, fallbackTier)!;
    const { text } = await keryxClient(runtime).ask(tier, params.prompt, params.maxTokens, params.signal);
    return text;
  };
}

export const keryxPlugin: Plugin = {
  name: "keryx",
  description: "Open models served by Keryx miners, paid in KRX from the agent's own wallet, with verifiable decisions.",
  config: {
    KERYX_PRIVATE_KEY: process.env.KERYX_PRIVATE_KEY ?? null,
    KERYX_MNEMONIC: process.env.KERYX_MNEMONIC ?? null,
    KERYX_API_URL: process.env.KERYX_API_URL ?? null,
    KERYX_SMALL_TIER: process.env.KERYX_SMALL_TIER ?? null,
    KERYX_LARGE_TIER: process.env.KERYX_LARGE_TIER ?? null,
    KERYX_MAX_COST_SOMPI: process.env.KERYX_MAX_COST_SOMPI ?? null,
    KERYX_DAILY_LIMIT_SOMPI: process.env.KERYX_DAILY_LIMIT_SOMPI ?? null,
    KERYX_TIMEOUT_SECONDS: process.env.KERYX_TIMEOUT_SECONDS ?? null,
  },
  models: {
    [ModelType.TEXT_NANO]: textModel("KERYX_SMALL_TIER", 2),
    [ModelType.TEXT_SMALL]: textModel("KERYX_SMALL_TIER", 2),
    [ModelType.TEXT_MEDIUM]: textModel("KERYX_SMALL_TIER", 2),
    [ModelType.RESPONSE_HANDLER]: textModel("KERYX_SMALL_TIER", 2),
    [ModelType.ACTION_PLANNER]: textModel("KERYX_SMALL_TIER", 2),
    [ModelType.TEXT_LARGE]: textModel("KERYX_LARGE_TIER", 6),
    [ModelType.TEXT_MEGA]: textModel("KERYX_LARGE_TIER", 6),
  },
};

export default keryxPlugin;
