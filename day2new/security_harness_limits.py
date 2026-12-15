"""Module 10 (security edition): a minimal harness around a tool-using agent.

An agent is a LOOP: the model asks for a tool, we run it, we give the result back, and repeat.
Without limits that loop could run forever, cost a lot, or keep doing something harmful.
The HARNESS is our own loop, with 5 limits checked before every step:

  1. Step limit     MAX_STEPS = 4         at most 4 model calls
  2. Time limit     MAX_SECONDS = 60      stop if the run takes longer than 60 seconds
  3. Token budget   MAX_TOKENS = 5000     stop if the model has used more than 5000 tokens
  4. No repeats     same tool + same input twice = the agent is stuck in a loop, so stop
  5. Kill switch    a file named STOP in this folder = a human pressed the red button, so stop

The model cannot ignore these: they are Python `if` checks in OUR code, not words in a prompt.

Run:  python module10_security_harness.py
Sample tasks:
  Check IP 185.220.101.4 and CVE-2021-44228                         (finishes normally)
  Check these IPs one by one: 185.220.101.4, 45.95.147.10, 8.8.8.8, 1.1.1.1, 9.9.9.9
                                                                     (hits the step limit)
Kill switch demo: start the 5-IP task, then in a second terminal in this folder run
  New-Item STOP        -> the agent stops before its next step.   Remove-Item STOP to reset.
"""
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common import get_llm

# ---------- the limits ----------
MAX_STEPS = 4
MAX_SECONDS = 60
MAX_TOKENS = 5000
KILL_SWITCH = Path(__file__).parent / "STOP"

# ---------- the tools ----------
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
model = get_llm().bind_tools(list(TOOLS.values()),     # LangChain part: a model that can call tools
                             parallel_tool_calls=False)  # one tool per step, so steps are easy to count


# ---------- the harness ----------
def run_agent(task):
    messages = [SystemMessage("You are a SOC analyst. Use the tools, one item per call, then give a short summary."),
                HumanMessage(task)]
    start = time.perf_counter()
    tokens_used = 0
    calls_seen = set()

    for step in range(1, MAX_STEPS + 1):                    # LIMIT 1: the loop runs at most MAX_STEPS times
        seconds = time.perf_counter() - start
        print(f"[step {step}] time {seconds:.1f}s, tokens {tokens_used}")

        if KILL_SWITCH.exists():                            # LIMIT 5: kill switch
            return f"STOPPED by kill switch (STOP file found) before step {step}"
        if seconds > MAX_SECONDS:                           # LIMIT 2: time
            return f"STOPPED: time limit of {MAX_SECONDS}s reached"
        if tokens_used > MAX_TOKENS:                        # LIMIT 3: token budget
            return f"STOPPED: token budget of {MAX_TOKENS} used up ({tokens_used})"

        reply = model.invoke(messages)                      # the model decides the next action
        tokens_used += reply.usage_metadata["total_tokens"] if reply.usage_metadata else 0
        messages.append(reply)

        if not reply.tool_calls:                            # no tool requested = final answer
            return f"DONE in {step} step(s), {tokens_used} tokens: {reply.content}"

        for call in reply.tool_calls:
            key = (call["name"], str(call["args"]))
            if key in calls_seen:                           # LIMIT 4: same call twice = stuck
                return f"STOPPED: repeated call {call['name']}({call['args']}) - the agent is looping"
            calls_seen.add(key)

            tool_fn = TOOLS.get(call["name"])
            result = tool_fn.invoke(call["args"]) if tool_fn else f"unknown tool {call['name']}"
            print(f"         {call['name']}({call['args']}) -> {result}")
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    return f"STOPPED: step limit of {MAX_STEPS} reached before the agent finished"


if KILL_SWITCH.exists():
    print("Note: the STOP file exists, so the agent will stop at once. Delete it to run normally.")
print(f"Limits: {MAX_STEPS} steps, {MAX_SECONDS}s, {MAX_TOKENS} tokens, no repeated calls, kill switch = STOP file")
task = input("Task (Enter = sample): ").strip() or "Check IP 185.220.101.4 and CVE-2021-44228"
print(f"\nTask: {task}\n")
print("\nResult:", run_agent(task))