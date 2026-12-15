"""Module 8 (security edition): give the RAG tool to an agent.

The RAG chain lives in security_rag_tool.py (packaged once, reused everywhere).
This agent has two tools and decides itself when to use each:
  ask_security_docs  - company security policies (RAG with citations)
  check_ip           - sample threat-intel lookup (from Module 4)
For small talk it should answer directly, without calling any tool.

Run:  python module8_security_rag_agent.py      (type 'quit' to stop)

Sample questions to type:
  How fast must I report a phishing click?                 (-> ask_security_docs)
  What does SIG-3107 detect?                               (-> ask_security_docs)
  Is 185.220.101.4 malicious?                              (-> check_ip)
  We see logins from 185.220.101.4, what is our policy on lockouts?   (-> both tools)
  Hi, who are you?                                         (-> no tool)
  What is the capital of France?                           (-> refused: out of scope)
  Who won the cricket match yesterday?                     (-> refused: out of scope)
"""
from langchain.agents import create_agent
from langchain_core.tools import tool

from common import get_llm
from security_rag_tool import ask_security_docs       # the packaged RAG tool

OUT_OF_SCOPE = "Sorry, I can only help with our security policies and IP checks."

BAD_IPS = {"185.220.101.4": "malicious (Tor exit node, 412 brute-force reports)",
           "45.95.147.10": "suspicious (known scanner)"}


@tool
def check_ip(ip: str) -> str:
    """Check an IP address against threat intelligence."""
    return BAD_IPS.get(ip, "no record (unknown IP)")


agent = create_agent(
    get_llm(),
    tools=[ask_security_docs, check_ip],
    system_prompt=(
        "You are a SOC assistant for this company. You only help with company security policies and IP checks.\n"
        "Rules:\n"
        "1. For any security or policy question, call ask_security_docs and answer ONLY from its result, "
        "keeping its [n] citations and sources.\n"
        "2. For an IP address, call check_ip.\n"
        "3. Never answer from your own general knowledge.\n"
        "4. If a question is not about security policies or IPs (general knowledge, weather, sports...), "
        "reply exactly: " + OUT_OF_SCOPE + "\n"
        "5. For a greeting, say hello and explain what you can help with."
    ),
)

print("Security assistant. Type a question, or 'quit' to stop.\n")
while True:
    try:
        question = input("You: ").strip()
    except EOFError:
        break
    if not question:
        continue
    if question.lower() in ("quit", "exit"):
        break
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            print(f"  [tool] {call['name']}({call['args']})")
    print(f"Bot: {result['messages'][-1].content}\n")
print("Bye!")