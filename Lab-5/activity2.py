import os
import sys
import time

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableLambda

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# PYDANTIC MODELS
# ============================================================

class PaperExtraction(BaseModel):
    """Step 1: Structured extraction from paper abstract."""
    research_question: str = Field(description="The main research question or hypothesis being investigated")
    method: str = Field(description="The methodology, approach, or experimental design used")
    key_finding: str = Field(description="The primary result or conclusion of the study")

# ============================================================
# PROMPT TEMPLATES
# ============================================================

# Step 1: PromptTemplate + PydanticOutputParser
step1_parser = PydanticOutputParser(pydantic_object=PaperExtraction)

step1_prompt = PromptTemplate(
    template="""Extract the key components from the research paper abstract.

{format_instructions}

Abstract:
{abstract_text}""",
    input_variables=["abstract_text"],
    partial_variables={"format_instructions": step1_parser.get_format_instructions()},
)

# Step 2: ChatPromptTemplate + StrOutputParser
step2_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a science communicator explaining research to a general audience.
Write a plain-language summary using ONLY the structured extraction provided.
Do not reference the original abstract. Make it accessible to someone with no background in the field.

Guidelines:
- Use everyday language, avoid jargon
- Explain WHY the finding matters in real life
- Keep it conversational but accurate
- 3-4 short paragraphs max
- No citations, no "the authors found" — just the finding"""),
    ("human", "Structured research data:\n{structured_data}"),
])

step2_parser = StrOutputParser()

# ============================================================
# PIPELINE
# ============================================================

def build_pipeline():
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        api_key=API_KEY,
    )

    step1_chain = step1_prompt | llm | step1_parser

    step2_chain = step2_prompt | llm | step2_parser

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
    print("Initializing Paper Abstract → Layperson Summary Pipeline (LangChain)...")

    step1_chain, step2_chain, full_pipeline = build_pipeline()
    print(" Pipeline ready.\n")

    print(" Research Paper Abstract → Layperson Summary Pipeline")

    try:
        abstract_text = read_input("\nEnter paper abstract: ")
    except (EOFError, KeyboardInterrupt):
        return

    if not abstract_text:
        return

    print("\n Running pipeline...")

    try:
        # Step 1
        print("\n Step 1: Structured Extraction (PromptTemplate + PydanticOutputParser)")
        structured_result = step1_chain.invoke({"abstract_text": abstract_text})

        print(f"   Research Question: {structured_result.research_question}")
        print(f"   Method: {structured_result.method}")
        print(f"   Key Finding: {structured_result.key_finding}")

        # Step 2
        print("\n Step 2: Layperson Summary (ChatPromptTemplate + StrOutputParser)")
        summary = step2_chain.invoke({"structured_data": structured_result.model_dump_json()})

        print()
        print(" LAYPERSON SUMMARY")
        print(summary)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()