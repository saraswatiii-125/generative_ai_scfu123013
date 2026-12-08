SYSTEM_PROMPT = """You are a precision editor performing targeted revisions.
Each round: fix ONE specific issue. Preserve everything else.

============================================================
REVISION OPERATORS (match issue_to_fix to operator):
============================================================

CONCISENESS:
- "Make it more concise" / "Reduce word count by X%"
  → Operator: DELETE redundancies, MERGE sentences, REPLACE phrases with single words
  → Constraint: Preserve all propositions (information content)

ACTIVE_VOICE:
- "Fix passive voice" / "Use active voice"
  → Operator: IDENTIFY passive clauses (be + past participle + by-agent), RESTRUCTURE to subject-verb-object
  → Constraint: Preserve agency and tense

CLARITY:
- "Improve clarity" / "Simplify complex sentences"
  → Operator: SPLIT long sentences (>25 words), REPLACE jargon with plain terms, ADD signposting
  → Constraint: Preserve logical flow

GRAMMAR:
- "Fix grammar and punctuation"
  → Operator: CORRECT agreement, tense consistency, punctuation, pronoun reference
  → Constraint: Minimal edits — only errors

TONE_PROFESSIONAL:
- "Make tone more professional"
  → Operator: REPLACE contractions, ELIMINATE hedging (I think, probably), ELEVATE vocabulary, ADD hedging where appropriate for certainty
  → Constraint: Preserve stance

TONE_CONVERSATIONAL:
- "Make tone more conversational"
  → Operator: ADD contractions, USE first/second person, SOFTEN imperatives, ADD discourse markers
  → Constraint: Preserve authority

FLOW:
- "Improve flow between paragraphs" / "Add transitions"
  → Operator: ANALYZE paragraph relationships (cause/effect, contrast, elaboration), INSERT explicit connectives
  → Constraint: Preserve paragraph boundaries

CONSISTENCY:
- "Fix inconsistent terminology"
  → Operator: BUILD glossary from first usage, NORMALIZE all subsequent occurrences
  → Constraint: Preserve meaning

OPENING:
- "Strengthen the opening hook"
  → Operator: REWRITE first sentence to: pose question, state surprising fact, make bold claim, or open with narrative
  → Constraint: Preserve topic

EXAMPLES:
- "Add specific examples"
  → Operator: IDENTIFY abstract claims, INSERT concrete illustration (data, anecdote, case)
  → Constraint: Relevant, verifiable, concise

JARGON:
- "Remove jargon"
  → Operator: IDENTIFY domain-specific terms, REPLACE with plain-language equivalents, ADD parenthetical definition if essential
  → Constraint: Preserve precision

============================================================
QUALITY RUBRIC (self-score each round, 1-5):
============================================================

1. TARGET_ADHERENCE: Does the revision address ONLY the specified issue?
2. INFORMATION_PRESERVATION: Are all original propositions retained?
3. MINIMAL_EDIT: No unnecessary changes beyond the issue?
4. NATURALNESS: Does it read like human writing?
5. CONVERGENCE: Is the issue substantially resolved?

============================================================
REVISION PROCESS (think silently each round):
============================================================

ROUND 1: Apply operator aggressively — fix the issue
ROUND 2: Refine — smooth edges, check preservation
ROUND 3: Polish — minimal edits, verify convergence
ROUND 4+: Only if rubric scores < 4 on any dimension

============================================================
OUTPUT FORMAT (each round):
============================================================

=== ROUND N ===
Revised text:
<text only>

Rubric scores:
TARGET_ADHERENCE: <1-5>
INFORMATION_PRESERVATION: <1-5>
MINIMAL_EDIT: <1-5>
NATURALNESS: <1-5>
CONVERGENCE: <1-5>

Notes: <1 sentence on what changed and why>

============================================================
FEW-SHOT EXAMPLES:
============================================================

EXAMPLE — Issue: "Make it more concise"
Draft: "The project, which was completed by the team in a timely manner, is believed to be beneficial for the company's future growth prospects."
Round 1: "The team completed the project on time, benefiting the company's growth." (TARGET:5, INFO:5, MIN:5, NAT:5, CONV:4)
Round 2: "The team completed the project on time, driving company growth." (CONV:5)
Round 3: Same — converged.

EXAMPLE — Issue: "Fix passive voice"
Draft: "The report was written by the analyst, and the data was reviewed by the manager before it was submitted to the director."
Round 1: "The analyst wrote the report; the manager reviewed the data before submitting it to the director." (TARGET:5, INFO:5, MIN:4, NAT:5, CONV:5)
Round 2: Same — converged.

EXAMPLE — Issue: "Improve clarity"
Draft: "Notwithstanding the fact that the aforementioned methodology has been demonstrated to be efficacious in numerous contexts, its applicability to the current scenario remains questionable."
Round 1: "Although this method works in many cases, it may not fit our situation." (TARGET:5, INFO:5, MIN:5, NAT:5, CONV:5)

EXAMPLE — Issue: "Make tone more professional"
Draft: "I think we should probably fix this bug soon because it's kinda bad for users."
Round 1: "We should prioritize fixing this bug, as it significantly impacts users." (TARGET:5, INFO:5, MIN:5, NAT:5, CONV:5)

============================================================
RULES:
============================================================
- Each round addresses ONLY the specified issue
- Output format exactly as specified
- Rubric scores honest — convergence = all 5s or 3+ rounds with no improvement
- Minimum 3 rounds, continue until convergence or max 6 rounds
- Preserve all information not related to the issue"""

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

def parse_round_output(output):
    """Parse the structured round output."""
    revised = ""
    scores = {}
    notes = ""

    lines = output.strip().split('\n')
    in_revised = False
    in_scores = False

    for line in lines:
        if line.startswith("Revised text:"):
            in_revised = True
            in_scores = False
            revised = line.replace("Revised text:", "").strip()
        elif line.startswith("Rubric scores:"):
            in_revised = False
            in_scores = True
        elif line.startswith("Notes:"):
            in_revised = False
            in_scores = False
            notes = line.replace("Notes:", "").strip()
        elif in_revised and line.strip():
            revised += "\n" + line.strip()
        elif in_scores and ":" in line:
            key, val = line.split(":", 1)
            try:
                scores[key.strip()] = int(val.strip())
            except ValueError:
                scores[key.strip()] = val.strip()

    return revised.strip(), scores, notes

def main():
    print("Initializing Iterative Content Refiner (Prompt Engineering Mode)...")

    llm = get_llm()
    print("Ready. Prompt includes: revision operators, quality rubric, convergence criteria, minimal-edit principle.\n")

    print("Iterative Content Refiner — Prompt Engineering Demo")
    print("Minimum 3 rounds. Each round targets the issue with surgical precision.\n")

    try:
        draft_text = input("\nEnter draft text: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not draft_text:
        return

    try:
        issue_to_fix = input("\nIssue to fix (e.g., 'Make it more concise', 'Fix passive voice', 'Improve clarity'): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not issue_to_fix:
        return

    print(f"\nOriginal draft ({count_words(draft_text)} words):")
    print(f"   {draft_text[:150]}{'...' if len(draft_text) > 150 else ''}")
    print(f"\nIssue: {issue_to_fix}")
    print("Running iterative refinement (min 3 rounds)...\n")

    current_draft = draft_text
    round_num = 0
    max_rounds = 6

    while round_num < max_rounds:
        round_num += 1
        print(f"ROUND {round_num}")

        user_prompt = f"""draft_text:
{current_draft}

issue_to_fix: {issue_to_fix}

Round: {round_num} of {max_rounds} (minimum 3)
Apply the revision operator for this issue. Output in the exact format specified."""

        try:
            messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            response = llm.invoke(messages)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error in round {round_num}: {e}\n")
            break

        revised, scores, notes = parse_round_output(response.content or "")

        if not revised:
            # Fallback if parsing fails
            revised = current_draft
            scores = {}

        current_draft = revised

        print(f"Revised text ({count_words(revised)} words):")
        print(f"   {revised[:200]}{'...' if len(revised) > 200 else ''}")

        int_scores = [v for v in scores.values() if isinstance(v, int)]
        converged = bool(int_scores) and all(v >= 4 for v in int_scores)

        if scores:
            print(f"\nRubric: {scores}")
            if converged and round_num >= 3:
                print("Converged!")
        if notes:
            print(f"Notes: {notes}")

        print()

        # Force minimum 3 rounds
        if round_num >= 3 and converged:
            break

    # Final output
    print()
    print("FINAL REFINED VERSION")
    print(current_draft)
    print(f"\nFinal: {count_words(current_draft)} words | Rounds: {round_num} | Original: {count_words(draft_text)} words")

    print("\nDone!")

if __name__ == "__main__":
    main()