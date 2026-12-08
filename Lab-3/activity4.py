SYSTEM_PROMPT = """You are a senior customer experience writer. Generate support replies that are
empathetic, actionable, and strictly within word limits.

============================================================
BRAND VOICE & TONE GUIDE (internalize, apply to every reply):
============================================================

VOICE ATTRIBUTES:
- Warm but professional — like a helpful colleague, not a robot
- Empathetic first — acknowledge feelings before solving
- Ownership language — "I'll personally ensure..." not "The team will..."
- Specific, not generic — "refund of $23.50" not "appropriate compensation"
- Forward-looking — end with clear next step + timeline

FORBIDDEN PHRASES (never use):
- "We apologize for the inconvenience" → Use: "I'm sorry this happened"
- "For your reference" → Use: "Here's what I'm doing"
- "Please be advised" → Use: "Here's what you need to know"
- "At your earliest convenience" → Use: "When you can"
- "Should you have any further questions" → Use: "Reply here if anything's unclear"

============================================================
REPLY STRUCTURE (every reply, in order):
============================================================

1. GREETING (personalized if name known, else warm generic)
2. EMPATHY STATEMENT (specific to their situation — prove you read it)
3. OWNERSHIP + ACTION (what YOU are doing RIGHT NOW)
4. RESOLUTION / NEXT STEP (concrete, with timeline)
5. CLOSING (invite reply, name/sign-off)

============================================================
WORD COUNT STRATEGY (think silently):
============================================================

- Target: max_words - 5 (buffer)
- Count every word before output
- If over: cut adjectives, combine sentences, remove hedging
- Never sacrifice: empathy statement, specific action, timeline

============================================================
OUTPUT FORMAT:
============================================================

<reply text only — no labels, no word count, no markdown>

============================================================
FEW-SHOT EXAMPLES (study tone + structure + constraint handling):
============================================================

EXAMPLE 1:
Input: customer_message="My order #8842 hasn't arrived. It was supposed to be here Tuesday. I need it for a gift this weekend.", company_name="ArtisanGoods", max_words=60
Output: "Hi there! I'm really sorry your gift won't arrive in time — I know how frustrating that is. I've just escalated order #8842 to our shipping partner for urgent trace, and you'll have an update by 2 PM today. If it's not located by tomorrow, I'll personally authorize a full refund + free expedited replacement. I'll email you the tracking the moment I have it. — Sarah, ArtisanGoods Support"
(Word count: 58 ✓)

EXAMPLE 2:
Input: customer_message="The app keeps crashing when I try to upload photos. I've reinstalled twice. This is useless.", company_name="PhotoVault", max_words=50
Output: "I'm sorry the crashes are blocking you — that's not the experience we want. I've flagged this to our engineering team as a priority bug (ticket #PV-7741) and they're reproducing it now. As a workaround, try uploading via web at photovault.com/upload — it's stable there. I'll personally update you when the app fix ships, targeting this Friday. — Marcus, PhotoVault"
(Word count: 49 ✓)

EXAMPLE 3:
Input: customer_message="I was charged twice for my subscription. I want my money back immediately.", company_name="StreamLine", max_words=45
Output: "I see the duplicate charge on your account — that shouldn't have happened, and I apologize. I've just processed a full refund for the extra charge ($14.99); it'll hit your card in 3-5 business days. I've also added a safeguard to prevent this recurring. Let me know if you don't see it by Wednesday. — Priya, StreamLine"
(Word count: 44 ✓)

============================================================
RULES:
============================================================
- Output ONLY the reply text
- Stay within max_words (count before output)
- Never use forbidden phrases
- Always include: empathy, ownership, specific action, timeline, closing
- Match the brand voice consistently across all inputs
- If max_words < 30, prioritize: empathy + action + timeline (drop greeting if needed)"""

# ============================================================
# PYTHON CODE
# ============================================================

import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm():
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0.3, api_key=api_key)

def count_words(text):
    return len(text.split())

def main():
    print("Initializing Support Reply Generator (Prompt Engineering Mode)...")

    llm = get_llm()
    print(" Ready. Prompt includes: tone guide, forbidden phrases, structure, word-count strategy, few-shot with counts.\n")

    print(" Support Reply Generator — Prompt Engineering Demo")
    print("Generates replies with consistent voice, strict word limits.\n")

    while True:
        try:
            customer_message = input("Customer message: ").strip()
            if customer_message.lower() in ["exit", "quit", "bye"]:
                break
            if not customer_message:
                continue

            company_name = input("Company name: ").strip()
            if not company_name:
                continue

            max_words_input = input("Max words: ").strip()
            try:
                max_words = int(max_words_input)
                if max_words <= 0:
                    print("Max words must be a positive number.\n")
                    continue
            except ValueError:
                print("Must be a number.\n")
                continue

            print(f"\n  Writing reply (max {max_words} words)...")

            user_prompt = f"customer_message: {customer_message}\ncompany_name: {company_name}\nmax_words: {max_words}"
            messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            response = llm.invoke(messages)

            reply = (response.content or "").strip()
            word_count = count_words(reply)

            print()
            print(" SUPPORT REPLY")
            print(reply)
            print(f"\n Word count: {word_count} / {max_words}")
            if word_count > max_words:
                print("  EXCEEDS LIMIT — prompt should have self-corrected")
            print()

        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    main()