"""Module 4 (security edition), exercise solution: the triage agent with a THIRD tool (file hash).

You type a security alert; the agent checks it with 3 tools and returns a structured report.
All data below is sample data - nothing goes to the internet.
Run:  python module4_security_third_tool_solution.py      (type 'quit' to stop)

Sample alerts to type:
  50 failed SSH logins from 185.220.101.4 in 5 minutes
  Scanner traffic from 45.95.147.10 hitting a server with CVE-2021-44228
  Vulnerability scan flagged our VPN gateway for CVE-2024-3400
  Login from 8.8.8.8 at 3 AM                          (IP not in the list -> unknown)
  Our web server is affected by CVE-2099-0001          (CVE not in the list)
  Is 185.220.101.4 safe to allow through the firewall?
  The printer is out of paper                          (no IP or CVE -> agent should say so)
  EDR flagged file 44d88612fea8a8f36de82e1278abb02f on a laptop
  Email attachment with hash e99a18c428cb38d5f260853678922e03 sent from 185.220.101.4
  Downloaded file abc123abc123abc123abc123abc123ab   (hash not known)
"""
from langchain.agents import create_agent
from langchain_core.tools import tool
from pydantic import BaseModel

from common import get_llm

# 1. Sample data (in real life: a threat-intel feed and the CVE database)
BAD_IPS = {"185.220.101.4": "malicious (Tor exit node, 412 brute-force reports)",
           "45.95.147.10": "suspicious (known scanner)"}
CVES = {"CVE-2021-44228": "Log4Shell in Apache Log4j, CVSS 10.0, actively exploited, fix: Log4j 2.17.1",
        "CVE-2024-3400": "PAN-OS GlobalProtect, CVSS 10.0, actively exploited, fix: PAN-OS 11.1.2-h3"}


# 2. Tools - the docstring tells the model when to use each one (3 tools now)
@tool
def check_ip(ip: str) -> str:
    """Check an IP address against threat intelligence."""
    return BAD_IPS.get(ip, "no record (unknown IP)")


@tool
def check_cve(cve_id: str) -> str:
    """Look up a CVE ID, e.g. CVE-2021-44228."""
    return CVES.get(cve_id.upper(), "CVE not in the local list")


# NEW: sample malware hash list (in real life: VirusTotal or your EDR)
BAD_HASHES = {"44d88612fea8a8f36de82e1278abb02f": "EICAR test file (harmless test malware)",
              "e99a18c428cb38d5f260853678922e03": "Emotet loader, known malware"}


@tool
def check_file_hash(file_hash: str) -> str:
    """Check a file's MD5 hash against known malware."""
    return BAD_HASHES.get(file_hash.lower(), "not known as malware")


# 3. The structured answer we want back
class Report(BaseModel):
    verdict: str        # benign, suspicious or malicious
    severity: str       # low, medium, high or critical
    reason: str         # one sentence based on the tool results
    action: str         # the next step for the analyst


# 4. The agent = model + prompt + tools + answer format
agent = create_agent(
    get_llm(),
    tools=[check_ip, check_cve, check_file_hash],
    system_prompt="You are a SOC analyst. Check every IP, CVE and file hash in the alert with your tools. "
                  "Use only the tool results.",
    response_format=Report,
)

print("Alert triage agent. Type an alert, or 'quit' to stop.")
print("Try: 50 failed SSH logins from 185.220.101.4 in 5 minutes\n")

while True:
    try:
        alert = input("Alert: ").strip()
    except EOFError:
        break
    if not alert:
        continue
    if alert.lower() in ("quit", "exit"):
        break

    result = agent.invoke({"messages": [{"role": "user", "content": alert}]})

    # 5. A first look at tracing: every step the agent took
    print("Trace:")
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            if call["name"] != "Report":
                print(f"  model asked for -> {call['name']}({call['args']})")
        if msg.type == "tool" and msg.name != "Report":
            print(f"  tool returned   -> {msg.content}")

    # 6. The structured answer
    report = result["structured_response"]
    print(f"Verdict : {report.verdict}")
    print(f"Severity: {report.severity}")
    print(f"Reason  : {report.reason}")
    print(f"Action  : {report.action}\n")

# LangChain ran the loop for us. It does NOT add limits, permissions, approvals
# or audit logs - that is the custom harness we build later in the program.