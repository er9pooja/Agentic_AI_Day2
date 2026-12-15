"""Reusable security RAG tool (Modules 6 + 7 packaged for reuse).

Use it from any program or agent in the same folder:
    from security_rag_tool import ask_security_docs    # LangChain @tool, for agents
    from security_rag_tool import rag_answer           # plain function: {"answer": ..., "sources": [...]}

Inside: 7 security documents -> chunks -> hybrid search (BM25 + FAISS, Module 7)
        -> numbered context -> answer with [1] citations, or NOT_FOUND (Module 6).
The index is built once per run and cached (lru_cache), so the agent can call the tool many times cheaply.

Self-test:  python security_rag_tool.py
"""
import re
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from common import get_llm

TOP_K = 3
NOT_FOUND = "I could not find this in the security documents."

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
    # NEW for Module 7: documents full of exact identifiers (where vector search struggles)
    Document(
        page_content=(
            "Rule SIG-2041 detects password spraying: more than 20 failed logins from one IP in 10 minutes. "
            "Rule SIG-2042 detects impossible travel: sign-ins from two countries within 1 hour. "
            "Rule SIG-3107 detects PowerShell downloading files from the internet."
        ),
        metadata={"source": "detection_rules"},
    ),
    Document(
        page_content=(
            "CVE-2024-3400 affects PAN-OS GlobalProtect; upgrade to PAN-OS 11.1.2-h3. "
            "CVE-2023-4966 (Citrix Bleed) affects NetScaler; upgrade and kill all active sessions. "
            "CVE-2021-44228 (Log4Shell) affects Apache Log4j; upgrade to Log4j 2.17.1."
        ),
        metadata={"source": "cve_advisories"},
    ),
]



def _tokenize(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


@lru_cache(maxsize=1)                       # build the index once, reuse it on every call
def _index():
    chunks = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0, separators=[". ", " "],
                                            keep_separator="end").split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",
                                       encode_kwargs={"normalize_embeddings": True})
    db = FAISS.from_documents(chunks, embeddings)
    bm25 = BM25Okapi([_tokenize(c.page_content) for c in chunks])
    return chunks, db, bm25


def retrieve(question, k=TOP_K, rrf_k=60):
    """Hybrid search: BM25 + vector, merged with Reciprocal Rank Fusion. Returns Document chunks."""
    chunks, db, bm25 = _index()
    scores = bm25.get_scores(_tokenize(question))
    keyword = [chunks[i] for i in sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:6]
               if scores[i] > 0]
    vector = db.similarity_search(question, k=6)
    fused, by_text = {}, {}
    for results in (keyword, vector):
        for rank, chunk in enumerate(results, start=1):
            fused[chunk.page_content] = fused.get(chunk.page_content, 0) + 1 / (rrf_k + rank)
            by_text[chunk.page_content] = chunk
    return [by_text[t] for t in sorted(fused, key=fused.get, reverse=True)[:k]]


_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using ONLY the numbered context. Cite each fact like [1]. "
               "If the context does not contain the answer, reply exactly: " + NOT_FOUND +
               "\n\nContext:\n{context}"),
    ("user", "{question}"),
])


def rag_answer(question):
    """Retrieve, assemble, generate, cite. Returns {"answer": str, "sources": [str]}."""
    found = retrieve(question)
    context = "\n".join(f"[{i}] ({c.metadata['source']}) {c.page_content}" for i, c in enumerate(found, 1))
    answer = (_prompt | get_llm() | StrOutputParser()).invoke({"context": context, "question": question})
    sources = sorted({c.metadata["source"] for i, c in enumerate(found, 1) if f"[{i}]" in answer})
    return {"answer": answer, "sources": sources}


@tool
def ask_security_docs(question: str) -> str:
    """Answer questions about the company's security policies: incident reporting, phishing,
    passwords and MFA, patch deadlines, firewall rules, detection rules (SIG-xxxx) and CVE advisories.
    Returns an answer with [n] citations and its sources."""
    result = rag_answer(question)
    return f"{result['answer']}\nSources: {', '.join(result['sources']) or 'none'}"


if __name__ == "__main__":                  # quick self-test
    for q in ["What does SIG-2042 detect?", "What is the capital of France?"]:
        print(q, "->", ask_security_docs.invoke({"question": q}), "\n")