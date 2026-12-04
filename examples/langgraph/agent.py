import os
import sys

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph

llm = ChatOpenAI(
    model=os.environ.get("KERYX_MODEL", "keryx-t2"),
    base_url=os.environ.get("KERYX_GATEWAY_URL", "http://127.0.0.1:8788/v1"),
    api_key=os.environ["KERYX_GATEWAY_API_KEY"],
    max_retries=0,
)


def call_model(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_edge(START, "model")
graph.add_edge("model", END)
prompt = " ".join(sys.argv[1:]) or "Name three uses of a verifiable decision."
result = graph.compile().invoke({"messages": [("user", prompt)]})
print(result["messages"][-1].content)
