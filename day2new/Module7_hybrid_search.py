"""Module 7 (security edition): vector search vs hybrid search, scored on a golden dataset.

Vector search understands meaning but mixes up look-alike IDs (SIG-2041 vs SIG-2042).
Keyword search (BM25) matches IDs exactly. Hybrid = both, merged into one ranking.

For each question we print WHERE the right chunk came: 1 = first, 2 = second, 3 = third, - = not found.
Then three simple counts:
  Recall    = right chunk found in the top 3?      (count of 1, 2 or 3)
  Grounded  = right chunk ranked FIRST?            (count of 1)
  Precision = useful results out of all results   (here max 1 per question, because only 1 chunk is right)

Run:  python module7_security_hybrid_eval.py
"""
import re

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

K = 3   # results per search

# 1. Sample documents (the 5 from Module 5/6 plus 2 full of identifiers)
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

chunks = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0, separators=[". ", " "],
                                        keep_separator="end").split_documents(docs)
texts = [c.page_content for c in chunks]

# 2. Config A: vector search (FAISS + bge-small, as in Module 5)
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",
                                   encode_kwargs={"normalize_embeddings": True})
db = FAISS.from_documents(chunks, embeddings)


def vector_search(query, k=K):
    return [doc.page_content for doc in db.similarity_search(query, k=k)]


# 3. Keyword search with BM25: identifiers like "sig-2042" stay one word
def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


bm25 = BM25Okapi([tokenize(t) for t in texts])


def keyword_search(query, k=K):
    scores = bm25.get_scores(tokenize(query))
    best = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)[:k]
    return [texts[i] for i in best if scores[i] > 0]


# 4. Config B: hybrid = both lists merged and re-ranked with Reciprocal Rank Fusion
def hybrid_search(query, k=K, rrf_k=60):
    fused = {}
    for results in (keyword_search(query, k=6), vector_search(query, k=6)):
        for rank, text in enumerate(results, start=1):
            fused[text] = fused.get(text, 0) + 1 / (rrf_k + rank)     # higher in both lists = higher score
    return sorted(fused, key=fused.get, reverse=True)[:k]


# 5. Golden dataset: each question + a short fact that the right chunk must contain
GOLDEN = [
    ("How fast must I report a security incident?", "within 1 hour"),
    ("Should I switch off a computer infected with ransomware?", "do not power it off"),
    ("I typed my password into a fake login page, what now?", "within 30 minutes"),
    ("Is SMS allowed as a second factor?", "SMS codes are only a backup"),
    ("Can SSH be reachable from the internet?", "must never be open to the internet"),
    ("What does SIG-2042 detect?", "impossible travel"),                 # exact identifier
    ("What does SIG-3107 detect?", "PowerShell downloading"),            # exact identifier
    ("Which product does CVE-2023-4966 affect?", "Citrix Bleed"),        # exact identifier
    ("What is the fix for CVE-2021-44228?", "Log4j 2.17.1"),             # exact identifier
    ("Patch deadline for a critical CVE on an internet-facing server?", "within 48 hours"),
]


def rank_of_answer(search, question, fact):
    """Position (1, 2, 3) of the chunk that contains the fact, or None if not in the results."""
    for position, text in enumerate(search(question), start=1):
        if fact.lower() in text.lower():
            return position
    return None


# 6. Run both searches on every golden question
print(f"{'Question':58} {'Vector':>7} {'Hybrid':>7}")
vector_ranks, hybrid_ranks = [], []
for question, fact in GOLDEN:
    v = rank_of_answer(vector_search, question, fact)
    h = rank_of_answer(hybrid_search, question, fact)
    vector_ranks.append(v)
    hybrid_ranks.append(h)
    print(f"{question[:57]:58} {v or '-':>7} {h or '-':>7}")


# 7. Turn the positions into the three scores
def scores(ranks):
    n = len(ranks)
    found = sum(1 for r in ranks if r is not None)     # in the top 3
    first = sum(1 for r in ranks if r == 1)            # ranked first
    return found, first, n


print()
for name, ranks in (("Vector", vector_ranks), ("Hybrid", hybrid_ranks)):
    found, first, n = scores(ranks)
    print(f"{name}: recall {found}/{n} found in top {K} | grounded {first}/{n} answer ranked first | "
          f"precision {found}/{n * K} useful results")