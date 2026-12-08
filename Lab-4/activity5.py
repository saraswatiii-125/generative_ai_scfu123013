STEP1_PROMPT = """You are a QA engineer normalizing bug reports into structured tickets.

============================================================
INPUT: Raw bug report (free text, may be messy, incomplete, emotional)

============================================================
OUTPUT SCHEMA (JSON only):
============================================================

{
  "bug_id": "string|null",              // if mentioned (e.g., "BUG-1234")
  "title": "string",                    // concise: [Area] Brief description
  "severity": "Critical|High|Medium|Low", // from impact description
  "priority": "P0|P1|P2|P3",            // from urgency language
  "steps_to_reproduce": ["string"],     // numbered, atomic steps
  "expected_behavior": "string",
  "actual_behavior": "string",
  "environment": {
    "os": "string|null",
    "browser": "string|null",
    "device": "string|null",
    "version": "string|null",
    "network": "string|null"
  },
  "reproducibility": "Always|Intermittent|Once|Unknown",
  "affected_users": "string|null",      // "all", "10%", "enterprise tier"
  "logs_errors": ["string"],            // error messages, stack traces
  "screenshots_videos": "boolean",
  "workarounds": ["string"],
  "related_tickets": ["string"]
}

============================================================
NORMALIZATION REASONING:
============================================================

STEP 1 — TITLE: Area + symptom (e.g., "[Checkout] Payment fails with 500 on Visa")
STEP 2 — SEVERITY FROM IMPACT:
  Critical: data loss, security, complete outage, payment failure
  High: major feature broken, no workaround
  Medium: feature degraded, workaround exists
  Low: cosmetic, minor annoyance
STEP 3 — PRIORITY FROM URGENCY:
  P0: "blocking release", "production down", "customer escalation"
  P1: "need fix this sprint", "affects launch"
  P2: "next sprint", "planned"
  P3: "backlog", "nice to fix"
STEP 4 — STEPS: Atomic, numbered, include preconditions
STEP 5 — ENVIRONMENT: Extract any mentioned (OS, browser, version, etc.)
STEP 6 — REPRODUCIBILITY: "every time", "sometimes", "once", not stated

============================================================
RULES:
- Infer missing fields from context (mark as inferred)
- "Not mentioned" → null, not empty string
- Output valid JSON only
============================================================"""

# ============================================================
# STEP 2 PROMPT: Gap Analysis
# ============================================================

STEP2_PROMPT = """You are a QA lead reviewing a normalized bug report for completeness.

============================================================
INPUT: Step 1 JSON (structured bug report)

============================================================
GAP CHECKLIST (evaluate each):
============================================================

REQUIRED FOR TRIAGE:
- steps_to_reproduce: ≥2 atomic steps?
- expected_behavior: specific, testable?
- actual_behavior: specific, different from expected?
- severity: justified by impact description?
- environment: at least OS/browser/version?

REQUIRED FOR FIX:
- logs_errors: any error messages/stack traces?
- reproducibility: stated?
- affected_users: quantified?
- related_tickets: checked?

NICE TO HAVE:
- screenshots_videos: true?
- workarounds: documented?
- workaround_steps: if workaround exists?

============================================================
OUTPUT SCHEMA (JSON only):
============================================================

{
  "gaps": [
    {
      "field": "string",           // field name
      "severity": "Required|Recommended|Optional",
      "description": "string",     // what's missing
      "impact": "string"           // why it matters for triage/fix
    }
  ],
  "readiness": "Ready|Needs Info|Incomplete",
  "summary": "string"              // 1-sentence overall assessment
}

============================================================
RULES:
- Only flag gaps that actually affect triage/fix ability
- Be specific: "steps_to_reproduce missing step 3 (login)" not "steps incomplete"
- Output valid JSON only
============================================================"""

# ============================================================
# STEP 3 PROMPT: Fix Plan Generation
# ============================================================

STEP3_PROMPT = """You are an engineering lead creating a prioritized fix plan.

============================================================
INPUT: Step 1 JSON (bug report) + Step 2 JSON (gap analysis)

============================================================
FIX PLAN REASONING:
============================================================

STEP 1 — ROOT CAUSE HYPOTHESIS:
- From steps + logs + actual behavior, hypothesize 1-3 likely causes
- Rank by probability

STEP 2 — FIX STRATEGY:
- For each hypothesis: fix approach, files/components touched, risk level
- Identify if fix is: config change, code change, migration, rollback

STEP 3 — PRIORITIZATION:
- P0/P1 bugs: fix plan within 24h, hotfix path
- P2: sprint planning, proper fix
- P3: backlog, tech debt

STEP 4 — TESTING STRATEGY:
- Unit test cases to add
- Integration test scenarios
- Regression checks
- Canary/rollout plan

STEP 4 — OWNERSHIP & TIMELINE:
- Suggest owner (team/component)
- Timeline based on severity/priority

============================================================
OUTPUT FORMAT (exact):
============================================================

=== BUG FIX PLAN ===

Bug: <title> (<severity>/<priority>)

ROOT CAUSE HYPOTHESES:
1. <hypothesis> — Probability: <High/Med/Low>
2. <hypothesis> — Probability: <High/Med/Low>

RECOMMENDED FIX:
- Approach: <config change | code fix | migration | rollback>
- Components: <list of files/services>
- Risk: <Low|Medium|High> — <reason>

TESTING STRATEGY:
- Unit: <test cases>
- Integration: <scenarios>
- Regression: <checks>
- Rollout: <canary % | feature flag | direct>

OWNER & TIMELINE:
- Team: <team/component>
- Est. effort: <hours/days>
- Target: <date or sprint>

GAPS TO RESOLVE FIRST:
- <from Step 2 — only Required gaps>

=== END ===

============================================================
RULES:
- Use ONLY data from Step 1 + Step 2
- Be specific to the bug's symptoms
- No generic templates
- Output valid text only
============================================================"""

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

def _invoke_step(system_prompt, user_content, temp):
    llm = get_llm(temp=temp)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

def run_step1(bug_report):
    return _invoke_step(STEP1_PROMPT, f"Bug Report:\n{bug_report}", temp=0.1)

def run_step2(step1_output):
    return _invoke_step(STEP2_PROMPT, f"Normalized Bug Report:\n{step1_output}", temp=0.1)

def run_step3(step1_output, step2_output):
    return _invoke_step(
        STEP3_PROMPT,
        f"Normalized Bug Report:\n{step1_output}\n\nGap Analysis:\n{step2_output}",
        temp=0.3,
    )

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
    print("Initializing Bug Report → Fix Plan Pipeline...")
    print(" Pipeline ready.\n")

    print(" Bug Report → Fix Plan Pipeline")

    try:
        bug_report = input("\nEnter bug report: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not bug_report:
        return

    try:
        # STEP 1
        print("\n🔍 Step 1: Normalizing bug report...")
        step1_output = run_step1(bug_report)

        parsed1 = parse_json_output(step1_output)
        step1_display = json.dumps(parsed1, indent=2) if parsed1 is not None else step1_output

        print()
        print(" STEP 1 OUTPUT — Normalized Bug Report")
        print(step1_display)

        # STEP 2
        print("\n Step 2: Checking for gaps...")
        step2_output = run_step2(step1_display)

        parsed2 = parse_json_output(step2_output)
        step2_display = json.dumps(parsed2, indent=2) if parsed2 is not None else step2_output

        print()
        print(" STEP 2 OUTPUT — Gap Analysis")
        print(step2_display)

        # STEP 3
        print("\n Step 3: Generating fix plan...")
        step3_output = run_step3(step1_display, step2_display)

        print()
        print(" STEP 3 OUTPUT — Fix Plan")
        print(step3_output)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()