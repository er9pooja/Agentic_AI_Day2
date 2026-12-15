"""Module 6 (security edition): an end-to-end RAG chain with citations.

Pattern: RETRIEVE the best chunks -> ASSEMBLE them into a numbered context (within a token budget)
         -> GENERATE an answer only from that context -> CITE the sources as [1], [2]
Same 5 security documents as module5_security_vector_index.py.

Run:  python module6_security_rag_citations.py      (type 'quit' to stop)

Sample questions to type:
  How fast must I report a security incident?
  I clicked a phishing link, what should I do?
  How quickly must a critical CVE be patched on an internet-facing server?
  Can I open SSH to the internet for a vendor?
  Should I power off a laptop hit by ransomware?
  Is SMS ok for MFA?
  What is the CEO's phone number?        (not in the documents -> "not found")
  What is the capital of France?         (the model knows it, but it is NOT in the documents -> "not found")
"""
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import get_llm

TOP_K = 3                  # how many chunks to retrieve
MAX_DISTANCE = 1.2         # ignore chunks further away than this (weak matches)
CONTEXT_TOKEN_BUDGET = 150 # max tokens of retrieved text sent to the model
NOT_FOUND = "I could not find this in the security documents. Please ask the SOC (extension 4400)."

# 1. Sample documents
docs = [
    Document(
        page_content=(
            "Report any suspected security incident to the SOC within 1 hour "
            "using the #sec-incident channel or extension 4400. "
            "For ransomware, disconnect the machine from the network but do not power it off, "
            "so memory evidence is kept."
        ),
        metadata={"source": "incident_response_playbook"},
    ),
    Document(
        page_content=(
            "Do not click links or open attachments in a suspicious email; use the Report Phishing button. "
            "If you clicked a link or entered your password, change your password at once "
            "and tell the SOC within 30 minutes. IT will never ask for your password or MFA code."
        ),
        metadata={"source": "phishing_response_guide"},
    ),
    Document(
        page_content=(
            "Passwords must be at least 14 characters. MFA is mandatory for email, VPN and admin portals; "
            "use the authenticator app, SMS codes are only a backup. "
            "Accounts are locked for 15 minutes after 5 failed sign-in attempts."
        ),
        metadata={"source": "password_and_mfa_policy"},
    ),
    Document(
        page_content=(
            "Critical vulnerabilities (CVSS 9.0-10.0) must be patched within 7 days, "
            "or within 48 hours if the server is internet-facing. "
            "High vulnerabilities (CVSS 7.0-8.9) must be patched within 30 days."
        ),
        metadata={"source": "vulnerability_management_sla"},
    ),
    Document(
        page_content=(
            "All inbound traffic is denied by default and every allow rule needs a ticket and an owner. "
            "RDP (port 3389) and SSH (port 22) must never be open to the internet; "
            "admins connect through the bastion host or the VPN."
        ),
        metadata={"source": "firewall_rule_standard"},
    ),
]

# Index: chunk, embed and store (same as Module 5)
chunks = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0, separators=[". ", " "],
                                        keep_separator="end").split_documents(docs)
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",
                                   encode_kwargs={"normalize_embeddings": True})
db = FAISS.from_documents(chunks, embeddings)
print(f"Indexed {len(chunks)} chunks from {len(docs)} documents.\n")


# STEP 1: RETRIEVE - the closest chunks, dropping weak matches
def retrieve(question):
    results = db.similarity_search_with_score(question, k=TOP_K)
    return [chunk for chunk, distance in results if distance <= MAX_DISTANCE]


# STEP 2: ASSEMBLE - number the chunks and stop when the token budget is used up
def assemble(chunks):
    lines, used = [], 0
    for chunk in chunks:
        tokens = len(chunk.page_content) // 4          # rough estimate: 1 token ~ 4 characters
        if used + tokens > CONTEXT_TOKEN_BUDGET:
            break
        lines.append(f"[{len(lines) + 1}] ({chunk.metadata['source']}) {chunk.page_content}")
        used += tokens
    return "\n".join(lines), used


# STEP 3: GENERATE - the prompt forces answers from the context only, with citations
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer security policy questions using ONLY the numbered context below. "
     "Put the source number after each fact, like [1]. "
     "Do not use your own knowledge. If the context does not contain the answer, "
     "reply exactly: " + NOT_FOUND + "\n\nContext:\n{context}"),
    ("user", "{question}"),
])
chain = prompt | get_llm() | StrOutputParser()


# STEP 4: CITE - list the sources that the answer really used
def ask(question):
    found = retrieve(question)
    if not found:                                       # nothing relevant: do not call the model
        return NOT_FOUND, [], 0
    context, used_tokens = assemble(found)
    answer = chain.invoke({"context": context, "question": question})
    sources = [line.split(") ")[0] + ")" for line in context.splitlines()
               if line.split(" ")[0] in answer]         # e.g. "[1] (firewall_rule_standard)"
    return answer, sources, used_tokens


while True:
    try:
        question = input("Question: ").strip()
    except EOFError:
        break
    if not question:
        continue
    if question.lower() in ("quit", "exit"):
        break
    answer, sources, used_tokens = ask(question)
    print(f"Answer : {answer}")
    print(f"Sources: {', '.join(sources) if sources else 'none'}")
    print(f"Context: {used_tokens} of {CONTEXT_TOKEN_BUDGET} tokens used\n")
print("Bye!")