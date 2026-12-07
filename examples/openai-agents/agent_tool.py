import os
import sys

from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

set_tracing_disabled(True)
client = AsyncOpenAI(
    base_url=os.environ.get("KERYX_GATEWAY_URL", "http://127.0.0.1:8788/v1"),
    api_key=os.environ["KERYX_GATEWAY_API_KEY"],
    max_retries=0,
)


@function_tool
def get_krx_price() -> str:
    """Return the current KRX price in USD."""
    print("[tool] get_krx_price called", file=sys.stderr)
    return "0.0137"


agent = Agent(
    name="Keryx agent",
    instructions="Answer briefly. Use the tools for live data.",
    model=OpenAIChatCompletionsModel(
        model=os.environ.get("KERYX_MODEL", "keryx-t2"), openai_client=client
    ),
    tools=[get_krx_price],
)
prompt = " ".join(sys.argv[1:]) or "What is the KRX price, and is it above 0.01 USD?"
result = Runner.run_sync(agent, prompt, max_turns=4)
print(result.final_output)
