STEP1_PROMPT = """You are a product strategist expanding a raw idea into a structured pitch framework.

============================================================
INPUT: One-line product idea (e.g., "Uber for dog walking" or "AI that writes unit tests")

============================================================
OUTPUT SCHEMA (JSON only):
============================================================

{
  "idea": "string",  // original input
  "problem": {
    "description": "string",           // what's broken/painful
    "who_experiences_it": "string",    // specific user segment
    "current_workarounds": ["string"], // how they cope now
    "cost_of_inaction": "string"       // time/money/frustration
  },
  "solution": {
    "core_value_prop": "string",       // one sentence: what it does
    "key_mechanism": "string",         // how it works (tech/process)
    "differentiation": ["string"],     // vs alternatives
    "proof_points": ["string"]         // traction, data, logic
  },
  "target_user": {
    "primary_persona": "string",       // specific archetype
    "pain_level": "Critical|High|Medium|Low",
    "willingness_to_pay": "High|Medium|Low",
    "acquisition_channel": "string"    // where to find them
  },
  "market": {
    "size_estimate": "string|null",
    "competition": ["string"],
    "timing_why_now": "string"
  },
  "risks": ["string"]  // top 3 risks
}

============================================================
REASONING (think silently):
============================================================

STEP 1 — DECONSTRUCT IDEA:
- What metaphor/analogy? (X for Y, platform for Z)
- What's the core transaction/interaction?

STEP 2 — PROBLEM DISCOVERY:
- Work backwards: what must be true for this to be valuable?
- Who hurts enough to pay? How do we know?

STEP 3 — SOLUTION SPECIFICITY:
- Avoid feature lists — focus on mechanism + outcome
- Differentiation must be structural, not "better UI"

STEP 4 — USER PRECISION:
- "Developers" is not a persona. "React developers at Series A startups who ship daily" is.

STEP 5 — MARKET LOGIC:
- Why now? (tech shift, regulation, behavior change)
- Competition = alternatives, not just direct rivals

============================================================
RULES:
- Ground every claim in the idea's logic — no hallucination
- If unknown, use null with reasoning note
- Output valid JSON only
============================================================"""

# ============================================================
# STEP 2 PROMPT: Investor Pitch Paragraph
# ============================================================

STEP2_PROMPT = """You are a founder writing the "elevator pitch" paragraph for investors.

============================================================
INPUT: Step 1 structured pitch JSON (problem, solution, target_user, market)

============================================================
PITCH ARCHITECTURE (think silently):
============================================================

SENTENCE 1 — HOOK + PROBLEM:
"Every [target_user], [painful problem with cost]."

SENTENCE 2 — SOLUTION + MECHANISM:
"[Product name] solves this by [core mechanism], delivering [core value prop]."

SENTENCE 3 — TRACTION/PROOF:
"[Proof point: traction, data, pilot, team insight]."

SENTENCE 4 — MARKET + TIMING:
"The [market size] market is shifting because [why now], and [differentiation] makes us the winner."

SENTENCE 5 — ASK/VISION:
"We're raising [amount] to [milestone], building toward [vision]."

============================================================
OUTPUT FORMAT (exact):
============================================================

=== INVESTOR PITCH ===
<pitch paragraph — 5 sentences, 150-200 words total>

=== END ===

============================================================
RULES:
============================================================
- Use ONLY Step 1 structured data — never the original one-liner
- Every sentence maps to a specific field from Step 1
- No buzzwords without substance ("AI-powered", "revolutionary", "disruptive" banned unless earned)
- Specific numbers > adjectives
- Active voice, present tense
- 150-200 words total
- No markdown, no labels

============================================================
FEW-SHOT EXAMPLE:

Step 1: {problem: {description: "React developers waste 30% of sprint time writing boilerplate unit tests", who_experiences_it: "Frontend engineers at high-velocity teams", cost_of_inaction: "Slower releases, bug regressions"}, solution: {core_value_prop: "Generates comprehensive unit tests from component code in seconds", key_mechanism: "AST analysis + LLM trained on 10M test patterns", differentiation: ["Understands component logic, not just signatures", "Integrates in CI/CD"], proof_points: ["Pilot: 87% test coverage increase in 2 weeks"]}, target_user: {primary_persona: "Senior frontend engineers at Series A-C startups", pain_level: "High", willingness_to_pay: "High"}, market: {size_estimate: "$2.3B developer tools", timing_why_now: "AI code gen maturity + testing bottleneck"}}

Output:
=== INVESTOR PITCH ===
Every senior frontend engineer at high-velocity startups loses 30% of sprint cycles to boilerplate unit tests — slowing releases and missing regressions. TestGen solves this by analyzing component ASTs and generating comprehensive tests via an LLM trained on 10M patterns, integrating directly into CI/CD. In pilot with three Series B teams, it boosted coverage 87% in two weeks. The $2.3B developer tools market is shifting as AI code generation matures but testing remains the bottleneck; TestGen's semantic understanding of component logic — not just signatures — makes it the only tool that catches real logic bugs. We're raising $1.5M to ship the VS Code plugin and GitHub Action, building toward an autonomous QA agent.

=== END ==="""

# ============================================================
# PYTHON CODE
# ============================================================

import json
import os

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm(temp=0.3):
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=temp, api_key=api_key)

def _invoke_step(system_prompt, user_content, temp):
    llm = get_llm(temp=temp)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

def run_step1(idea):
    return _invoke_step(STEP1_PROMPT, f"Product Idea:\n{idea}", temp=0.3)

def run_step2(step1_output):
    return _invoke_step(STEP2_PROMPT, f"Structured Pitch:\n{step1_output}", temp=0.4)

def parse_json_output(text):
    candidates = [text]
    if "```json" in text:
        candidates.append(text.split("```json", 1)[1].split("```", 1)[0].strip())
    elif "```" in text:
        candidates.append(text.split("```", 1)[1].split("```", 1)[0].strip())

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None

def main():
    print("Initializing Product Idea → Pitch Pipeline...")
    print(" Pipeline ready.\n")

    print(" Product Idea → Pitch Pipeline")

    try:
        idea = input("\nEnter one-line product idea: ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not idea:
        return

    try:
        # STEP 1
        print("\n Step 1: Expanding into structured pitch...")
        step1_output = run_step1(idea)

        parsed = parse_json_output(step1_output)
        step1_display = json.dumps(parsed, indent=2) if parsed is not None else step1_output

        print()
        print(" STEP 1 OUTPUT — Structured Pitch")
        print(step1_display)

        # STEP 2
        print("\n Step 2: Generating investor pitch paragraph...")
        step2_output = run_step2(step1_display)

        print()
        print(" STEP 2 OUTPUT — Investor Pitch")
        print(step2_output)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()