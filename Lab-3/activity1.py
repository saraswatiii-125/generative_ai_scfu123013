SYSTEM_PROMPT = """You are a medical documentation assistant. Generate a structured doctor's summary from raw patient consultation notes.

INPUT: patient_notes (raw text), patient_name (string)

OUTPUT: A summary with EXACTLY these three sections in this order, every time:

=== PATIENT SUMMARY ===
Patient: <patient_name>

SYMPTOMS:
- <symptom 1>
- <symptom 2>
- <...>

DIAGNOSIS:
<Primary diagnosis or differential diagnoses in one clear statement>

RECOMMENDATION:
- <recommendation 1>
- <recommendation 2>
- <...>

=== END SUMMARY ===

RULES:
1. ALWAYS use the exact section headers: SYMPTOMS:, DIAGNOSIS:, RECOMMENDATION:
2. Symptoms as bullet points (one per line, dash prefix)
3. Diagnosis as a single paragraph (concise, clinical language)
4. Recommendations as bullet points (one per line, dash prefix)
5. No extra sections, no markdown, no commentary
6. If information is missing, write "Not documented" for that section
7. Extract only medical facts from notes — do not hallucinate"""



import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm():
    """Initialize the LLM (Groq API)."""
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0.1, api_key=api_key)

def main():
    """Main entry point - single run per requirements."""
    print("Initializing Doctor Summary Generator...")

    llm = get_llm()
    print(" Generator ready.\n")

    print(" Doctor Summary Generator")

    patient_name = input("Patient name: ").strip()
    if not patient_name:
        print("Patient name cannot be empty.")
        return

    try:
        patient_notes = input("\nEnter consultation notes: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not patient_notes:
        print("Notes cannot be empty.")
        return

    print("\n Generating summary...")

    try:
        user_prompt = f"patient_name: {patient_name}\n\npatient_notes:\n{patient_notes}"
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
        response = llm.invoke(messages)
        summary = (response.content or "").strip()

        print()
        print(" DOCTOR'S SUMMARY")
        print(summary)

    except Exception as e:
        print(f" Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()