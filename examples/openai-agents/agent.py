import os
import sys

from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)
client = AsyncOpenAI(
    base_url=os.environ.get("KERYX_GATEWAY_URL", "http://127.0.0.1:8788/v1"),
    api_key=os.environ["KERYX_GATEWAY_API_KEY"],
    max_retries=0,
)
agent = Agent(
    name="Keryx agent",
    instructions="Answer briefly.",
    model=OpenAIChatCompletionsModel(
        model=os.environ.get("KERYX_MODEL", "keryx-t2"), openai_client=client
    ),
)
prompt = " ".join(sys.argv[1:]) or "Name three uses of a verifiable decision."
print(Runner.run_sync(agent, prompt).final_output)
