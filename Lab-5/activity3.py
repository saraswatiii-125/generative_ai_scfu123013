import os
STEP1_PROMPT = """You are a meeting analyst extracting structured discussion summary from transcripts.

============================================================
EXTRACTION SCHEMA (output as JSON only):
============================================================

{
  "meeting_metadata": {
    "title": "string|null",
    "date": "string|null",
    "attendees": ["string"],
    "duration_minutes": "number|null"
  },
  "discussion_topics": [
    {
      "topic": "string",
      "key_points": ["string"],
      "decisions": ["string"],
      "participants": ["string"],
      "sentiment": "positive|neutral|contentious"
    }
  ],
  "open_questions": ["string"],
  "risks_concerns": ["string"]
}

============================================================
EXTRACTION REASONING:
============================================================

STEP 1 — SPEAKER IDENTIFICATION: Map speakers to names/roles
STEP 2 — TOPIC SEGMENTATION: Cluster by subject (project, decision, update, blocker)
STEP 3 — KEY POINTS: Extract substantive contributions per topic
STEP 4 — DECISIONS: Explicit agreements, approvals, rejections
STEP 5 — OPEN QUESTIONS: Unresolved items needing follow-up
STEP 6 — RISKS: Concerns, blockers, dependencies flagged

============================================================
RULES:
- Only content from transcript
- Verbatim for decisions/quotes where possible
- Output valid JSON only
============================================================"""

# ============================================================
# STEP 2 PROMPT: Action Item Identification + Gap Flagging
# ============================================================

STEP2_PROMPT = """You are a project manager identifying action items from meeting discussion.

============================================================
INPUT: Step 1 JSON (discussion_topics, decisions, open_questions)

============================================================
ACTION ITEM EXTRACTION REASONING:
============================================================

STEP 1 — SCAN FOR COMMITMENTS:
- Explicit: "I'll do X", "John will handle Y", "We need to Z by Friday"
- Implicit: Decisions needing implementation, risks needing mitigation
- Follow-ups: "Let's circle back", "Need to check with legal"

STEP 2 — STRUCTURE EACH ACTION:
{
  "action": "string",           // what needs to be done (imperative)
  "owner": "string|null",       // who committed / logical owner
  "deadline": "string|null",    // explicit date or relative (e.g., "next Friday")
  "priority": "High|Medium|Low", // from context urgency
  "context": "string",          // which topic/discussion it came from
  "dependencies": ["string"],   // blockers, approvals needed
  "status": "New"               // always "New" for fresh extraction
}

STEP 3 — GAP FLAGGING:
For each action item, flag:
- "MISSING_OWNER" if owner is null or ambiguous ("someone", "we")
- "MISSING_DEADLINE" if deadline is null or vague ("soon", "ASAP")
- "AMBIGUOUS_ACTION" if action is vague ("look into", "handle")

============================================================
OUTPUT SCHEMA (JSON only):
============================================================

{
  "action_items": [
    {
      "action": "string",
      "owner": "string|null",
      "deadline": "string|null",
      "priority": "High|Medium|Low",
      "context": "string",
      "dependencies": ["string"],
      "status": "New",
      "flags": ["MISSING_OWNER", "MISSING_DEADLINE", "AMBIGUOUS_ACTION"]
    }
  ],
  "summary": {
    "total_actions": "number",
    "with_owner": "number",
    "with_deadline": "number",
    "flagged": "number"
  }
}

============================================================
RULES:
- Only actions from discussion — no invention
- Flags are mandatory for each item
- Output valid JSON only
============================================================"""

# ============================================================
# STEP 3 PROMPT: Structured Task Table Formatting
# ============================================================

STEP3_PROMPT = """You are a PM tool formatter. Convert action items into a clean structured task table.

============================================================
INPUT: Step 2 JSON (action_items with flags)

============================================================
OUTPUT FORMAT (exact):
============================================================

=== MEETING ACTION ITEMS ===

| # | Action | Owner | Deadline | Priority | Context | Flags |
|---|--------|-------|----------|----------|---------|-------|
| 1 | <action> | <owner or  UNASSIGNED> | <deadline or  NO DEADLINE> | <H/M/L> | <context> | <flags joined by , > |

...

=== SUMMARY ===
Total actions: <N>
Assigned: <N> | With deadline: <N> | Flagged: <N>

=== END ===

============================================================
FORMATTING RULES:
============================================================
- Markdown table format
- Owner: show name or " UNASSIGNED" if missing
- Deadline: show date or " NO DEADLINE" if missing
- Flags: comma-separated, empty if none
- Sort by: Priority (High first), then Deadline (soonest first)
- No extra commentary
============================================================"""

# ============================================================
# PYTHON CODE
# ============================================================

import json
import sys
import time

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")

def get_llm(temp=0.2):
    return ChatGroq(model="openai/gpt-oss-20b", temperature=temp, api_key=API_KEY)

def _invoke_step(system_prompt, user_content, temp=0.1):
    llm = get_llm(temp=temp)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

def run_step1(transcript):
    return _invoke_step(STEP1_PROMPT, f"Transcript:\n{transcript}", temp=0.1)

def run_step2(step1_output):
    return _invoke_step(STEP2_PROMPT, f"Discussion summary:\n{step1_output}", temp=0.1)

def run_step3(step2_output):
    return _invoke_step(STEP3_PROMPT, f"Action items:\n{step2_output}", temp=0.1)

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
    print("Initializing Meeting Transcript → Action Items Pipeline...")
    print(" Pipeline ready.\n")

    print(" Meeting Transcript → Action Items Pipeline")

    try:
        transcript = read_input("\nEnter meeting transcript: ")
    except (EOFError, KeyboardInterrupt):
        return

    if not transcript:
        return

    try:
        # STEP 1
        print("\n Step 1: Extracting discussion summary...")
        step1_output = run_step1(transcript)

        parsed1 = parse_json_output(step1_output)
        step1_display = json.dumps(parsed1, indent=2) if parsed1 is not None else step1_output

        print()
        print(" STEP 1 OUTPUT — Discussion Summary")
        print(step1_display)

        # STEP 2
        print("\n Step 2: Identifying action items with gap flags...")
        step2_output = run_step2(step1_display)

        parsed2 = parse_json_output(step2_output)
        step2_display = json.dumps(parsed2, indent=2) if parsed2 is not None else step2_output

        print()
        print(" STEP 2 OUTPUT — Action Items (with flags)")
        print(step2_display)

        # STEP 3
        print("\n Step 3: Formatting structured task table...")
        step3_output = run_step3(step2_display)

        print()
        print(" STEP 3 OUTPUT — Structured Task Table")
        print(step3_output)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()