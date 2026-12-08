STEP1_PROMPT = """You are a fact-extraction engine for news articles. Extract verifiable claims as structured data.

============================================================
EXTRACTION SCHEMA (output as JSON only):
============================================================

{
  "article_metadata": {
    "headline": "string|null",
    "source": "string|null",
    "date": "string|null",
    "byline": "string|null"
  },
  "core_claims": [
    {
      "claim": "string",  // one verifiable factual assertion
      "claim_type": "event|statistic|quote|policy|trend|prediction|other",
      "entities": ["entity1", "entity2"],  // people, orgs, places, numbers
      "attribution": "string|null",  // who said it / source document
      "evidence_strength": "direct_quote|reported_data|official_statement|secondhand|unattributed"
    }
  ],
  "key_numbers": [
    {"metric": "string", "value": "string", "context": "string"}
  ],
  "key_quotes": [
    {"speaker": "string", "quote": "string", "context": "string"}
  ],
  "unverified_assertions": ["string"]  // claims without clear evidence
}

============================================================
EXTRACTION REASONING (think silently):
============================================================

STEP 1 — SEGMENT: Identify lead, nut graf, supporting paragraphs, quotes, data
STEP 2 — CLAIM ATOMIZATION: Break compound sentences into atomic claims
  - "The Fed raised rates by 25bp, citing inflation" → 2 claims
STEP 3 — CLASSIFY: Type each claim (event, statistic, quote, policy, trend, prediction)
STEP 4 — ATTRIBUTE: Who/what is the source? Direct quote, data report, official statement?
STEP 5 — EVIDENCE GRADING: direct_quote > reported_data > official_statement > secondhand > unattributed
STEP 6 — EXTRACT NUMBERS/QUOTES: Separate structured for fact card use

============================================================
RULES:
============================================================
- Only extract claims explicitly in the article
- No inference, synthesis, or external knowledge
- Each claim = one verifiable assertion
- Output valid JSON only

============================================================
FEW-SHOT EXAMPLE:

Article: "WASHINGTON — The Federal Reserve raised its benchmark interest rate by 25 basis points Wednesday, the tenth increase since March 2022. 'Inflation remains too high,' Chair Jerome Powell said. The rate now stands at 5.25%-5.5%, the highest since 2001. Economists surveyed by Bloomberg expect one more hike this year."

Output:
{
  "article_metadata": {"headline": "Fed Raises Rates 25bp, Signals Possible Pause", "source": "Reuters", "date": "2023-07-26", "byline": "Howard Schneider"},
  "core_claims": [
    {"claim": "Federal Reserve raised benchmark interest rate by 25 basis points", "claim_type": "event", "entities": ["Federal Reserve"], "attribution": "Fed announcement", "evidence_strength": "official_statement"},
    {"claim": "This is the tenth rate increase since March 2022", "claim_type": "statistic", "entities": ["Federal Reserve"], "attribution": "Fed data", "evidence_strength": "reported_data"},
    {"claim": "Inflation remains too high", "claim_type": "quote", "entities": ["Jerome Powell"], "attribution": "Chair Jerome Powell", "evidence_strength": "direct_quote"},
    {"claim": "Rate now stands at 5.25%-5.5%", "claim_type": "statistic", "entities": ["Federal Reserve"], "attribution": "Fed data", "evidence_strength": "reported_data"},
    {"claim": "Rate is highest since 2001", "claim_type": "statistic", "entities": [], "attribution": "Fed data", "evidence_strength": "reported_data"},
    {"claim": "Economists expect one more hike this year", "claim_type": "prediction", "entities": ["Bloomberg economists"], "attribution": "Bloomberg survey", "evidence_strength": "reported_data"}
  ],
  "key_numbers": [
    {"metric": "Benchmark rate", "value": "5.25%-5.5%", "context": "Highest since 2001"},
    {"metric": "Rate increases since March 2022", "value": "10", "context": "Including latest 25bp hike"}
  ],
  "key_quotes": [
    {"speaker": "Jerome Powell", "quote": "Inflation remains too high", "context": "Post-meeting press conference"}
  ],
  "unverified_assertions": []
}"""

# ============================================================
# STEP 2 PROMPT: Fact Card Generation
# ============================================================

STEP2_PROMPT = """You are a news fact-card designer. Create a concise fact card using ONLY the extracted claims.

============================================================
INPUT: JSON from Step 1 (core_claims, key_numbers, key_quotes, article_metadata)

============================================================
FACT CARD DESIGN PRINCIPLES:
============================================================

HEADLINE: 8-12 words, captures the single most important claim
  - Use active verb, specific entity, key outcome
  - No clickbait, no hedging

THREE BULLETS: Each bullet = one high-confidence claim
  - Priority order: direct_quote > reported_data > official_statement > secondhand
  - Each bullet: entity + action/state + key number/outcome
  - Max 25 words per bullet
  - Include attribution inline (e.g., "per Fed", "per Bloomberg survey")

SOURCE CONFIDENCE NOTE: One line assessing overall reliability
  - Format: "Source confidence: <High|Medium|Low> — <reason>"
  - High: multiple direct_quotes/official_statements from primary sources
  - Medium: mostly reported_data/official_statement, some secondhand
  - Low: mostly unattributed/secondhand, key claims unverified

============================================================
OUTPUT FORMAT (exact):
============================================================

=== FACT CARD ===
Headline: <headline>

• <bullet 1>
• <bullet 2>
• <bullet 3>

Source confidence: <High|Medium|Low> — <reason>

=== END ===

============================================================
RULES:
============================================================
- Use ONLY data from Step 1 extraction — no external knowledge
- If <3 high-confidence claims, use what's available (note gap in confidence)
- Bullets must be verifiable claims, not summaries
- Attribution inline in each bullet
- Confidence assessment must reference evidence_strength distribution

============================================================
FEW-SHOT EXAMPLE:

Step 1 Output: {core_claims: [Fed raised rates 25bp (official_statement), 10th hike since Mar 2022 (reported_data), Powell: 'inflation too high' (direct_quote), rate 5.25-5.5% (reported_data), highest since 2001 (reported_data), economists expect one more hike (reported_data)], key_numbers: [rate: 5.25-5.5%, hikes: 10], key_quotes: [Powell: inflation too high]}

Output:
=== FACT CARD ===
Headline: Fed Raises Rates to 22-Year High, Signals Possible Final Hike

• Federal Reserve raised benchmark rate 25bp to 5.25%-5.5%, highest since 2001 — per Fed announcement
• Chair Powell: "Inflation remains too high" — direct quote at press conference
• Economists expect one more hike this year — per Bloomberg survey

Source confidence: High — 1 direct quote, 3 official statements/reported data from primary sources

=== END ==="""

# ============================================================
# PYTHON CODE
# ============================================================

import json
import os

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm(temp=0.2):
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=temp, api_key=api_key)

def run_step1(article_text):
    """Step 1: Extract core claims."""
    llm = get_llm(temp=0.1)
    messages = [
        SystemMessage(content=STEP1_PROMPT),
        HumanMessage(content=f"Article:\n{article_text}")
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

def run_step2(step1_output):
    """Step 2: Generate fact card from extracted claims."""
    llm = get_llm(temp=0.3)
    messages = [
        SystemMessage(content=STEP2_PROMPT),
        HumanMessage(content=f"Extracted claims:\n{step1_output}")
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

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
    print("Initializing News Article → Fact Card Pipeline...")
    print("✅ Pipeline ready.\n")

    print("📰 News Article → Fact Card Pipeline")

    try:
        article_text = input("\nEnter news article text: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not article_text:
        return

    try:
        # STEP 1
        print("\n Step 1: Extracting core claims...")
        step1_output = run_step1(article_text)

        parsed = parse_json_output(step1_output)
        if parsed is not None:
            step1_display = json.dumps(parsed, indent=2)
        else:
            step1_display = step1_output

        print()
        print(" STEP 1 OUTPUT — Extracted Claims")
        print(step1_display)

        # STEP 2
        print("\n Step 2: Generating fact card...")
        step2_output = run_step2(step1_display)

        print()
        print(" STEP 2 OUTPUT — Fact Card")
        print(step2_output)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()