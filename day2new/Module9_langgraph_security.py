"""Module 9 (security edition), framework 1 of 2: a two-step task in LangGraph.

Task: an employee asks a security question.
  Step 1  research -> look up the answer in the security documents (with citations)
  Step 2  write    -> turn it into a short email to the employee
LangGraph style: YOU draw the flow - a shared state, nodes (steps) and edges (order).
Files needed in the same folder: common.py, security_rag_tool.py, .env

Run:  python module9_security_langgraph.py
Sample questions:
  I clicked a link in a phishing email, what should I do?
  Can I open SSH to the internet for a vendor?
  How fast must a critical CVE be patched on an internet-facing server?
"""
import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from common import get_llm
from security_rag_tool import rag_answer

llm = get_llm()


# 1. The state: data that flows from step to step
class State(TypedDict):
    question: str
    research: str
    email: str


# 2. The two steps (nodes). Each reads the state and returns the fields it changes.
def research(state: State) -> dict:
    result = rag_answer(state["question"])
    return {"research": f"{result['answer']}\nSources: {', '.join(result['sources']) or 'none'}"}


def write_email(state: State) -> dict:
    prompt = ("Write a short, friendly email (max 80 words, plain text) to an employee who asked: "
              f"{state['question']}\nUse ONLY these research notes and keep the citation numbers:\n"
              f"{state['research']}")
    return {"email": llm.invoke(prompt).content}


# 3. The graph: research -> write_email -> END
graph = StateGraph(State)
graph.add_node("research", research)
graph.add_node("write_email", write_email)
graph.set_entry_point("research")
graph.add_edge("research", "write_email")
graph.add_edge("write_email", END)
app = graph.compile()

question = input("Security question (Enter = sample): ").strip() or \
    "I clicked a link in a phishing email, what should I do?"

start = time.perf_counter()
final = app.invoke({"question": question, "research": "", "email": ""})
print(f"\n--- Step 1: research ---\n{final['research']}")
print(f"\n--- Step 2: email ---\n{final['email']}")
print(f"\nLangGraph finished in {time.perf_counter() - start:.1f} s")