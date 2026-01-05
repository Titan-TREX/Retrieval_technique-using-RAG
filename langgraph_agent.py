
from langgraph.graph import StateGraph, END
from nodes import rag_node, answer_node
from shared import AgentState


g = StateGraph(AgentState)
g.add_node("rag_lookup", rag_node)
g.add_node("answer", answer_node)
g.set_entry_point("rag_lookup")
g.add_edge("rag_lookup", "answer")
g.add_edge("answer", END)
agent = g.compile()