import os
import sys
import time
from typing import Literal

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableLambda

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# PYDANTIC MODELS (structured schemas)
# ============================================================

class ReviewExtraction(BaseModel):
    """Step 1: Structured extraction from raw review."""
    complaint: str = Field(description="Core complaint or issue described by the customer")
    product_or_feature: str = Field(description="Specific product, feature, or service mentioned")
    sentiment: Literal["positive", "negative", "neutral", "mixed"] = Field(description="Overall sentiment of the review")

# ============================================================
# PROMPT TEMPLATES
# ============================================================

# Step 1: PromptTemplate + PydanticOutputParser for structured extraction
step1_parser = PydanticOutputParser(pydantic_object=ReviewExtraction)

step1_prompt = PromptTemplate(
    template="""Extract structured complaint data from the customer review.

{format_instructions}

Review:
{review_text}""",
    input_variables=["review_text"],
    partial_variables={"format_instructions": step1_parser.get_format_instructions()},
)

# Step 2: ChatPromptTemplate + StrOutputParser for free-form generation
step2_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a support ticket writer for a customer success team.
Write a clear, concise internal support ticket summary based ONLY on the structured complaint data provided.
Do not reference the original review. Use the structured fields to create an actionable ticket.

Format:
---
TICKET SUMMARY
Product/Feature: {{product_or_feature}}
Complaint: {{complaint}}
Customer Sentiment: {{sentiment}}
Priority: [Determine from sentiment: negative=High, mixed=Medium, positive/neutral=Low]
Suggested Action: [One specific next step for the support team]
---"""),
    ("human", "Structured complaint data:\n{structured_data}"),
])

step2_parser = StrOutputParser()


# PIPELINE

def build_pipeline():
    """Build the 2-step LangChain pipeline."""
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=API_KEY,
    )

    # Step 1 chain: PromptTemplate -> LLM -> PydanticOutputParser
    step1_chain = step1_prompt | llm | step1_parser

    # Step 2 chain: ChatPromptTemplate -> LLM -> StrOutputParser
    # Takes structured output from step 1 and formats it
    step2_chain = step2_prompt | llm | step2_parser

    # Full pipeline: step1 -> step2
    full_pipeline = (
        step1_chain
        | RunnableLambda(lambda r: {"structured_data": r.model_dump_json()})
        | step2_chain
    )

    return step1_chain, step2_chain, full_pipeline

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
    print("Initializing Review → Support Ticket Pipeline (LangChain)...")

    step1_chain, step2_chain, full_pipeline = build_pipeline()
    print(" Pipeline ready.\n")

    print(" Customer Review → Support Ticket Pipeline")

    try:
        review_text = read_input("\nEnter customer review: ")
    except (EOFError, KeyboardInterrupt):
        return

    if not review_text:
        return

    print("\n Running pipeline...")

    try:
        # Run Step 1 separately to show structured output
        print("\n Step 1: Structured Extraction (PromptTemplate + PydanticOutputParser)")
        structured_result = step1_chain.invoke({"review_text": review_text})

        print(f"   Complaint: {structured_result.complaint}")
        print(f"   Product/Feature: {structured_result.product_or_feature}")
        print(f"   Sentiment: {structured_result.sentiment}")

        # Run Step 2
        print("\n Step 2: Support Ticket Generation (ChatPromptTemplate + StrOutputParser)")
        ticket = step2_chain.invoke({"structured_data": structured_result.model_dump_json()})

        print()
        print(" SUPPORT TICKET")
        print(ticket)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()