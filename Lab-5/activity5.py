import os
import sys
import time
from typing import List

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# PYDANTIC MODELS
# ============================================================

class ChatSummary(BaseModel):
    """Step 1: Normalized chat log summary."""
    issue: str = Field(description="Core issue the customer is experiencing")
    customer_tone: str = Field(description="Customer's emotional tone (e.g., frustrated, angry, confused, polite)")
    resolution_attempted: str = Field(description="What the agent tried to resolve the issue")

class GapAnalysis(BaseModel):
    """Step 2: Gap check for escalation readiness."""
    missing_fields: List[str] = Field(description="List of critical fields missing for escalation")
    is_ready_to_escalate: bool = Field(description="Whether the issue has enough info to escalate")

# ============================================================
# PROMPT TEMPLATES
# ============================================================

# Step 1: PromptTemplate + PydanticOutputParser
step1_parser = PydanticOutputParser(pydantic_object=ChatSummary)

step1_prompt = PromptTemplate(
    template="""Normalize the customer support chat log into structured summary.

{format_instructions}

Chat Log:
{chat_log}""",
    input_variables=["chat_log"],
    partial_variables={"format_instructions": step1_parser.get_format_instructions()},
)

# Step 2: ChatPromptTemplate + PydanticOutputParser
gap_parser = PydanticOutputParser(pydantic_object=GapAnalysis)

step2_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an escalation-readiness reviewer for a support team.
Evaluate the structured chat summary for completeness BEFORE escalation.
Critical fields needed for escalation:
- Customer account ID / email
- Specific error code or message
- Steps to reproduce (if technical)
- Troubleshooting already attempted
- Impact level (users affected, revenue impact)
- Urgency / SLA tier

Output structured gap analysis."""),
    ("human", "Structured chat summary:\n{structured_summary}\n\n{format_instructions}"),
]).partial(format_instructions=gap_parser.get_format_instructions())

# Step 3: ChatPromptTemplate + StrOutputParser
step3_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a support operations lead.
Generate a prioritized escalation report for the support lead.
Use ONLY the structured summary and gap analysis.
Be decisive, specific, and action-oriented."""),
    ("human", "Structured Summary:\n{summary}\n\nGap Analysis:\n{gap_analysis}"),
])

step3_parser = StrOutputParser()

# ============================================================
# PIPELINE
# ============================================================

def build_pipeline():
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=API_KEY,
    )

    step1_chain = step1_prompt | llm | step1_parser
    step2_chain = step2_prompt | llm | gap_parser
    step3_chain = step3_prompt | llm | step3_parser

    return step1_chain, step2_chain, step3_chain

def read_input(prompt_text):
    """Read single-line or multi-line pasted input without requiring END."""
    lines = [input(prompt_text)]
    if sys.stdin.isatty():
        try:
            import msvcrt
            while True:
                time.sleep(0.05)
                if not msvcrt.kbhit():
                    break
                lines.append(input())
        except ImportError:
            pass
    return "\n".join(lines).strip()

def main():
    print("Initializing Chat Log → Escalation Report Pipeline (LangChain)...")

    step1_chain, step2_chain, step3_chain = build_pipeline()
    print(" Pipeline ready.\n")

    print(" Customer Support Chat Log → Escalation Report Pipeline")

    try:
        chat_log = read_input("\nEnter chat log: ")
    except (EOFError, KeyboardInterrupt):
        return

    if not chat_log:
        return

    print("\n Running pipeline...")

    try:
        # Step 1
        print("\n Step 1: Normalize Chat Log (PromptTemplate + PydanticOutputParser)")
        summary = step1_chain.invoke({"chat_log": chat_log})
        print(f"   Issue: {summary.issue}")
        print(f"   Customer Tone: {summary.customer_tone}")
        print(f"   Resolution Attempted: {summary.resolution_attempted}")

        # Step 2
        print("\n Step 2: Gap Analysis (ChatPromptTemplate + PydanticOutputParser)")
        gap_result = step2_chain.invoke({"structured_summary": summary.model_dump_json()})
        print(f"   Missing Fields: {gap_result.missing_fields}")
        print(f"   Ready to Escalate: {gap_result.is_ready_to_escalate}")

        # Step 3
        print("\n Step 3: Escalation Report (ChatPromptTemplate + StrOutputParser)")
        report = step3_chain.invoke({
            "summary": summary.model_dump_json(),
            "gap_analysis": gap_result.model_dump_json()
        })

        print()
        print(" ESCALATION REPORT")
        print(report)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()