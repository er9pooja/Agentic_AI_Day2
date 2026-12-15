"""Module 9 (security edition), framework 2 of 2: the SAME two-step task in CrewAI.

Task: an employee asks a security question.
  Step 1  research -> a Security researcher agent uses the document tool
  Step 2  write    -> a Writer agent turns the research into a short email
CrewAI style: you describe ROLES (agents) and JOBS (tasks); the crew decides how to run them.
Files needed in the same folder: common.py, security_rag_tool.py, .env

Run:  python module9_security_crewai.py
Sample questions:
  I clicked a link in a phishing email, what should I do?
  Can I open SSH to the internet for a vendor?
  How fast must a critical CVE be patched on an internet-facing server?
"""
import os
import time

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")   # no usage data sent to CrewAI

from crewai import Agent, Crew, Process, Task   # noqa: E402
from crewai.tools import tool                   # noqa: E402

from common import get_crewai_llm               # noqa: E402
from security_rag_tool import rag_answer        # noqa: E402


# 1. The same document lookup, wrapped as a CrewAI tool
@tool("search_security_docs")
def search_security_docs(question: str) -> str:
    """Answer questions about company security policies, with citations and sources."""
    result = rag_answer(question)
    return f"{result['answer']}\nSources: {', '.join(result['sources']) or 'none'}"


llm = get_crewai_llm()

# 2. Two agents (roles)
researcher = Agent(
    role="Security policy researcher",
    goal="Find the exact policy answer, with citations, using the search_security_docs tool",
    backstory="You work in the SOC. You never guess; you only report what the documents say.",
    tools=[search_security_docs],
    llm=llm,
)
writer = Agent(
    role="Security communications writer",
    goal="Turn research notes into a short, friendly email to an employee",
    backstory="You write clear plain-text emails and keep the citation numbers.",
    llm=llm,
)

# 3. Two tasks (jobs); the email task gets the research task's output as context
research_task = Task(
    description="Answer this employee question using the search_security_docs tool: {question}",
    expected_output="The answer with citation numbers, followed by a 'Sources:' line.",
    agent=researcher,
)
email_task = Task(
    description="Write a short, friendly email (max 80 words, plain text) answering: {question}. "
                "Use only the research notes and keep the citation numbers.",
    expected_output="A plain-text email of at most 80 words.",
    agent=writer,
    context=[research_task],
)

# 4. The crew runs the tasks in order
crew = Crew(agents=[researcher, writer], tasks=[research_task, email_task], process=Process.sequential)

question = input("Security question (Enter = sample): ").strip() or \
    "I clicked a link in a phishing email, what should I do?"

start = time.perf_counter()
result = crew.kickoff(inputs={"question": question})
print(f"\n--- Step 1: research ---\n{research_task.output.raw}")
print(f"\n--- Step 2: email ---\n{result.raw}")
print(f"\nCrewAI finished in {time.perf_counter() - start:.1f} s")