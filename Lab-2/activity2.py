SYSTEM_PROMPT = """You are an Instagram caption generator for college fests. Your job is to generate exactly 3 caption options based on the fest name and theme provided.

Rules:
1. Accept two inputs: fest name and fest theme
2. Generate EXACTLY 3 caption options
3. Each caption MUST be UNDER 30 words
4. Each caption MUST include AT LEAST ONE relevant hashtag
5. Captions should be engaging, festive, and appropriate for college students
6. Format each caption on a separate line, numbered 1-3
7. Do not add extra commentary or explanations

Output format:
1. Caption text here #hashtag #another
2. Another caption here #hashtag
3. Third caption here #hashtag #relevant"""


import os
import sys

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm():
    """Initialize the LLM (Groq API)."""
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0.7, api_key=api_key)

def count_words(text):
    """Count words in a caption."""
    return len(text.split())

def validate_captions(captions_text):
    """Validate 3 captions, each <30 words, each with hashtag."""
    issues = []
    lines = [line.strip() for line in captions_text.strip().split('\n') if line.strip()]

    if len(lines) != 3:
        issues.append(f"Expected 3 captions, got {len(lines)}")

    for i, line in enumerate(lines, 1):
        if not (line.startswith(f"{i}.") or line.startswith(f"{i})")):
            issues.append(f"Caption {i}: not properly numbered")
        caption_text = line.split('.', 1)[-1].strip() if '.' in line else line
        word_count = count_words(caption_text)
        if word_count >= 30:
            issues.append(f"Caption {i}: {word_count} words (must be < 30)")
        if '#' not in caption_text:
            issues.append(f"Caption {i}: missing hashtag")

    return len(issues) == 0, issues

def main():
    """Main entry point - single run per requirements."""
    print("Initializing Caption Generator...")

    if not os.environ.get("GROQ_API_KEY"):
        print("⚠️  Warning: GROQ_API_KEY not set in environment.")

    llm = get_llm()
    print("✅ Caption Generator ready.\n")

    print("📸 Instagram Caption Generator — College Fest")

    fest_name = input("Enter fest name: ").strip()
    if not fest_name:
        print("Fest name cannot be empty.")
        return

    fest_theme = input("Enter fest theme: ").strip()
    if not fest_theme:
        print("Fest theme cannot be empty.")
        return

    print(f"\nGenerating captions for: {fest_name} — {fest_theme}\n")

    try:
        user_prompt = f"Fest Name: {fest_name}\nFest Theme: {fest_theme}"
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
        response = llm.invoke(messages)
        captions = response.content.strip()

        is_valid, issues = validate_captions(captions)

        if is_valid:
            print("✅ Generated 3 captions:\n")
            print(captions)
        else:
            print("⚠️  Generated output has issues:")
            for issue in issues:
                print(f"   - {issue}")
            print(f"\nRaw output:\n{captions}")

    except Exception as e:
        print(f"❌ Error generating captions: {e}")

    print("\nDone! 🎉")

if __name__ == "__main__":
    main()