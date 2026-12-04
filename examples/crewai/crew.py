import os
import sys

from crewai import LLM, Agent, Crew, Task

llm = LLM(
    model=os.environ.get("KERYX_MODEL", "keryx-t2"),
    provider="openai",
    base_url=os.environ.get("KERYX_GATEWAY_URL", "http://127.0.0.1:8788/v1"),
    api_key=os.environ["KERYX_GATEWAY_API_KEY"],
    max_retries=0,
)
analyst = Agent(
    role="Analyst",
    goal="Answer questions briefly",
    backstory="You answer with open models served by Keryx miners.",
    llm=llm,
)
task = Task(
    description=" ".join(sys.argv[1:]) or "Name three uses of a verifiable decision.",
    expected_output="A short answer",
    agent=analyst,
)
print(Crew(agents=[analyst], tasks=[task]).kickoff())
