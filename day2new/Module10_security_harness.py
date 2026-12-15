"""Module 10 (security edition): a minimal harness around a tool-using agent.

The HARNESS is our own loop around the model. It decides:
  - how many steps the agent may take   (MAX_STEPS = hard step limit)
  - when to stop it from outside         (kill switch: a file named STOP in this folder)
  - what gets logged                     (every step is printed)
LangChain only gives us the model with tools (bind_tools); the loop and the limits are ours.

Run:  python module10_security_harness.py
Sample tasks:
  Check IP 185.220.101.4 and CVE-2021-44228                         (finishes in 2-3 steps)
  Check these IPs one by one: 185.220.101.4, 45.95.147.10, 8.8.8.8, 1.1.1.1, 9.9.9.9
                                                                     (hits the step limit)
Kill switch demo: while a long task runs, open a second terminal in this folder and run
  New-Item STOP          (Windows PowerShell)        or        touch STOP   (Linux)
The harness stops before its next step. Delete the STOP file to run again.
"""
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common import get_llm

MAX_STEPS = 4                                   # hard limit on model calls
KILL_SWITCH = Path(__file__).parent / "STOP"    # if this file exists, the agent stops

BAD_IPS = {"185.220.101.4": "malicious (Tor exit node)", "45.95.147.10": "suspicious (scanner)"}
CVES = {"CVE-2021-44228": "Log4Shell, CVSS 10.0, fix: Log4j 2.17.1"}


@tool
def check_ip(ip: str) -> str:
    """Check ONE IP address against threat intelligence."""
    return BAD_IPS.get(ip, "no record")


@tool
def check_cve(cve_id: str) -> str:
    """Look up ONE CVE ID."""
    return CVES.get(cve_id.upper(), "not in the local list")


TOOLS = {t.name: t for t in [check_ip, check_cve]}
model = get_llm().bind_tools(list(TOOLS.values()),     # the framework part: a model that can call tools
                               parallel_tool_calls=False)  # one tool call per step, so steps are easy to count


def run_agent(task):
    messages = [SystemMessage("You are a SOC analyst. Use the tools, one item per call, then give a short summary."),
                HumanMessage(task)]
    for step in range(1, MAX_STEPS + 1):
        # Kill switch: checked before every step
        if KILL_SWITCH.exists():
            return f"STOPPED by kill switch before step {step}"

        reply = model.invoke(messages)                  # 1. the model decides
        messages.append(reply)

        if not reply.tool_calls:                        # 2. no tool call = final answer
            return f"DONE in {step} step(s): {reply.content}"

        for call in reply.tool_calls:                   # 3. the harness runs each tool
            tool_fn = TOOLS.get(call["name"])
            result = tool_fn.invoke(call["args"]) if tool_fn else f"unknown tool {call['name']}"
            print(f"  step {step}: {call['name']}({call['args']}) -> {result}")
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    return f"STOPPED: step limit of {MAX_STEPS} reached before the agent finished"


if KILL_SWITCH.exists():
    print("Note: the STOP file exists, so the agent will stop at once. Delete it to run normally.")
task = input("Task (Enter = sample): ").strip() or "Check IP 185.220.101.4 and CVE-2021-44228"
print(f"\nTask: {task}  (max {MAX_STEPS} steps)\n")
print("Result:", run_agent(task))