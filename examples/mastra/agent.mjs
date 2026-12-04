import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { Agent } from "@mastra/core/agent";

const keryx = createOpenAICompatible({
  name: "keryx",
  baseURL: process.env.KERYX_GATEWAY_URL ?? "http://127.0.0.1:8788/v1",
  apiKey: process.env.KERYX_GATEWAY_API_KEY,
});

const agent = new Agent({
  name: "Keryx agent",
  instructions: "Answer briefly.",
  model: keryx.chatModel(process.env.KERYX_MODEL ?? "keryx-t2"),
});

const prompt = process.argv.slice(2).join(" ") || "Name three uses of a verifiable decision.";
const result = await agent.generate(prompt, { maxRetries: 0 });
console.log(result.text);
