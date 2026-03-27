from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableLambda
from typing_extensions import TypedDict

from src.nodes.generate import generate_code_node
from src.nodes.explain import explain_code_node


def chat_node(state):
    return {"input": state["input"]}


def router_node(state):
    user_input = state["input"].lower()
    if "explain" in user_input or "explanation" in user_input:
        return {"__path__": "explain_code"}
    else:
        return {"__path__": "generate_code"}
    

class AppState(TypedDict):
    input: str
    messages: list
    embeddings: object
    vectorstore: object
    
    
def build_graph():
    builder = StateGraph(AppState)

    builder.add_node("chat", RunnableLambda(chat_node))
    builder.add_node("router", RunnableLambda(router_node))
    builder.add_node("generate_code", RunnableLambda(generate_code_node))
    builder.add_node("explain_code", RunnableLambda(explain_code_node))

    builder.set_entry_point("chat")
    builder.add_edge("chat", "router")

    builder.add_conditional_edges(
        "router",
        lambda state: state["__path__"],
        {
            "generate_code": "generate_code",
            "explain_code": "explain_code"
        }
    )

    builder.add_edge("generate_code", END)
    builder.add_edge("explain_code", END)

    return builder.compile()        