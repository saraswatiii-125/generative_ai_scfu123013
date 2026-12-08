#!/usr/bin/env python3
"""
Lab 2 — Exercise 3: Python Code Debugger
=========================================
Single file containing both the prompt and the Python code.

Accepts two separate inputs: a broken code snippet and its error message.
Returns the corrected code and a one-line explanation, clearly separated.
Handles at least 3 different error types.
"""

# ============================================================
# SYSTEM PROMPT (embedded in the file)
# ============================================================

SYSTEM_PROMPT = """You are a Python debugging assistant. Your job is to fix broken Python code based on the provided error message.

Rules:
1. Accept TWO inputs: (a) a broken code snippet, (b) its error message
2. Return the CORRECTED CODE and a ONE-LINE EXPLANATION
3. Clearly separate the corrected code from the explanation
4. Handle at least these error types correctly:
   - SyntaxError (indentation, missing colons, brackets, quotes)
   - NameError (undefined variables, typos in names)
   - TypeError (wrong type operations, e.g., string + int)
   - IndexError (list index out of range)
   - KeyError (dictionary key not found)
   - ValueError (wrong value for operation, e.g., int("abc"))
   - AttributeError (calling method that doesn't exist)
   - ZeroDivisionError (division by zero)
5. Output format:
   ===== CORRECTED CODE =====
   <fixed code here>
   ===== EXPLANATION =====
   <one-line explanation here>
6. Do not add extra commentary
7. Preserve the original code's intent and structure"""

# ============================================================
# PYTHON CODE
# ============================================================

import os
import sys

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm():
    """Initialize the LLM (Groq API)."""
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, api_key=api_key)

def main():
    """Main entry point - loop for multiple debugging sessions."""
    print("Initializing Python Debugger...")

    if not os.environ.get("GROQ_API_KEY"):
        print("⚠️  Warning: GROQ_API_KEY not set in environment.")

    llm = get_llm()
    print("✅ Debugger ready.\n")

    print("🐛 Python Code Debugger")
    print("Paste your broken code and error message.")
    print("I'll return corrected code + one-line explanation.\n")

    while True:
        try:
            # Get broken code
            broken_code = input("\n📝 Enter BROKEN CODE: ").strip()
            if not broken_code:
                print("No code provided. Exiting.")
                break

            # Get error message
            error_message = input("\n⚠️  Enter ERROR MESSAGE: ").strip()
            if not error_message:
                print("No error message provided. Exiting.")
                break

            print("\n🔧 Debugging...")

            # Get fix from LLM
            user_prompt = f"Broken Code:\n{broken_code}\n\nError Message:\n{error_message}"
            messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            response = llm.invoke(messages)
            result = response.content.strip()

            print()
            print("✅ RESULT")
            print(result)

            again = input("\nDebug another? (y/n): ").strip().lower()
            if again not in ['y', 'yes']:
                print("\nGoodbye! Happy debugging! 👋\n")
                break

        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again.\n")

if __name__ == "__main__":
    main()