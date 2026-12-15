"""Module 5 (security edition): chunk, embed and index security documents in FAISS.

Steps: 1 sample documents (written in the code)  2 split them into chunks
       3 embed each chunk  4 store the vectors in FAISS  5 search by meaning
No LLM call here - this is only the retrieval part. The first run downloads the
embedding model (about 130 MB) once.

Run:  python module5_security_vector_index.py      (type 'quit' to stop)

Sample questions to type:
  How fast must I report a security incident?
  What should I do if I clicked a phishing link?
  How long is the deadline to patch a critical CVE on an internet-facing server?
  Can SSH be open to the internet?
  What happens after 5 wrong passwords?
  Should I power off a machine hit by ransomware?
  Is SMS allowed for MFA?
  What is the cafeteria menu?          (nothing relevant -> large distance)
"""
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
print(f"1. {len(docs)} documents")

# 2. Split into small chunks, breaking at sentence ends (". ") where possible
splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0,
                                          separators=[". ", " "], keep_separator="end")
chunks = splitter.split_documents(docs)
print(f"2. Split into {len(chunks)} chunks. Example: {chunks[0].page_content!r}")

# 3. The embedding model turns text into a list of numbers (a vector)
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",
                                   encode_kwargs={"normalize_embeddings": True})
print(f"3. Each chunk becomes a vector of {len(embeddings.embed_query('test'))} numbers")

# 4. Store all vectors in FAISS (an open-source vector database)
db = FAISS.from_documents(chunks, embeddings)
print(f"4. Indexed {db.index.ntotal} vectors in FAISS\n")

# 5. Search by meaning: lower distance = more similar
while True:
    try:
        question = input("Question: ").strip()
    except EOFError:
        break
    if not question:
        continue
    if question.lower() in ("quit", "exit"):
        break
    for rank, (chunk, distance) in enumerate(db.similarity_search_with_score(question, k=3), start=1):
        print(f"  {rank}. [{chunk.metadata['source']}] distance={distance:.2f}")
        print("     " + " ".join(chunk.page_content.split()))     # on one line
    print()
print("Bye!")