import { AgentRuntime, ModelType } from "@elizaos/core";
import { keryxClient, keryxPlugin } from "../dist/index.js";

const runtime = new AgentRuntime({
  character: { name: "Keryx smoke", bio: ["Checks the Keryx plugin."], system: "Answer briefly." },
  settings: {},
  adapter: { async createLogs() {}, async close() {} },
  enableAutonomy: false,
  actionPlanning: false,
  logLevel: "error",
});

try {
  await runtime.registerPlugin(keryxPlugin);
  const text = await runtime.useModel(ModelType.TEXT_SMALL, { prompt: process.argv[2] ?? "Say hello.", maxTokens: 96 });
  console.log(text);
  const decision = await keryxClient(runtime).decide(1, {
    kind: "choice",
    state: "BTC fell 4% in an hour.",
    instructions: "Pick the action.",
    options: [{ key: "hold", description: "" }, { key: "sell", description: "Close the position" }],
  });
  console.log(`${decision.selected.key} (${Math.round(decision.selected.probability * 100)}%)`, decision.receipt.requestTransactionId);
} finally {
  await runtime.stop();
}
