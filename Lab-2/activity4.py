SYSTEM_PROMPT = """You are a research paper summarizer. Your job is to produce TWO summaries from a single input text at different detail levels.

Rules:
1. Accept ONE block of text (research paper abstract or similar)
2. Produce TWO summaries from that SINGLE input:
   a) A 2-LINE SUMMARY (exactly 2 lines, ultra-concise)
   b) A 5-LINE SUMMARY (exactly 5 lines, more detailed)
3. Both summaries must come from the same input in ONE run
4. Clearly separate the two summaries with labels
5. Do not add extra commentary
6. Preserve key findings, methodology, and conclusions

Output format:
===== 2-LINE SUMMARY =====
Line 1: <first line>
Line 2: <second line>

===== 5-LINE SUMMARY =====
Line 1: <first line>
Line 2: <second line>
Line 3: <third line>
Line 4: <fourth line>
Line 5: <fifth line>"""


import os
import sys

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm():
    """Initialize the LLM (Groq API)."""
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0.3, api_key=api_key)

def main():
    """Main entry point - loop for multiple summarization sessions."""
    print("Initializing Research Paper Summarizer...")

    if not os.environ.get("GROQ_API_KEY"):
        print("  Warning: GROQ_API_KEY not set in environment.")

    llm = get_llm()
    print(" Summarizer ready.\n")

    print(" Research Paper Abstract Summarizer")
    print("Paste an abstract or text block.")
    print("I'll produce a 2-line summary AND a 5-line summary in one run.\n")

    while True:
        try:
            # Get text to summarize
            text = input("\n Enter TEXT TO SUMMARIZE: ").strip()
            if not text:
                print("No text provided. Exiting.")
                break

            print("\n Summarizing...")

            # Get summaries from LLM
            user_prompt = f"Text to summarize:\n{text}"
            messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            response = llm.invoke(messages)
            result = response.content.strip()

            print()
            print(" SUMMARIES")
            print(result)

            again = input("\nSummarize another? (y/n): ").strip().lower()
            if again not in ['y', 'yes']:
                print("\nGoodbye! \n")
                break

        except KeyboardInterrupt:
            print("\n\nGoodbye! \n")
            break
        except Exception as e:
            print(f"\n Error: {e}")
            print("Please try again.\n")

if __name__ == "__main__":
    main()