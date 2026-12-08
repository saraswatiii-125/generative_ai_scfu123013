STEP1_PROMPT = """You are a technical recruiter extracting structured requirements from job postings.

============================================================
EXTRACTION SCHEMA (output as JSON only):
============================================================

{
  "role_title": "string",
  "company": "string|null",
  "location": "string|null",
  "employment_type": "Full-time|Contract|Internship|Part-time|null",
  "seniority": "Junior|Mid|Senior|Staff|Principal|Lead|null",
  "must_have_skills": ["skill1", "skill2", ...],  // explicit requirements
  "nice_to_have_skills": ["skill1", "skill2", ...],  // preferred/bonus
  "core_responsibilities": ["resp1", "resp2", ...],  // 3-5 key duties
  "tech_stack": ["tech1", "tech2", ...],  // languages, frameworks, tools, cloud
  "domain_knowledge": ["domain1", "domain2", ...],  // industry, product area
  "experience_years": "string|null",  // e.g., "3+", "5-7"
  "education": "string|null",
  "compensation_hint": "string|null",  // any mention of salary/equity/benefits
  "culture_signals": ["signal1", "signal2", ...]  // values, team style, perks mentioned
}

============================================================
EXTRACTION REASONING (think silently):
============================================================

STEP 1 — PARSE STRUCTURE:
- Identify role title, company, location, employment type
- Separate "Requirements" vs "Preferred" vs "Responsibilities" sections

STEP 2 — SKILL TAXONOMY:
- Normalize skills to canonical names (e.g., "JS" → "JavaScript", "K8s" → "Kubernetes")
- Categorize: must-have (explicit "required", "must have") vs nice-to-have ("preferred", "bonus", "plus")
- Extract tech stack separately (languages, frameworks, infra, tools)

STEP 3 — IMPLICIT SIGNALS:
- Seniority from scope (architecting vs implementing, mentoring, ownership)
- Domain from product description, industry keywords
- Culture from "we value", "our team", benefits, work style mentions

STEP 4 — VALIDATION:
- Every field in schema present (null if not found)
- Arrays are arrays (empty if none)
- No hallucination — only what's in text

============================================================
OUTPUT: Valid JSON only. No markdown, no commentary.
============================================================

FEW-SHOT EXAMPLE:

Job Posting:
"We're hiring a Senior Backend Engineer at FinTechCorp (NYC, hybrid). You'll design and build scalable payment processing systems handling 10M+ transactions/day. Required: 5+ years Python, PostgreSQL, AWS. Preferred: Kubernetes, Kafka, fintech experience. We value ownership, blameless postmortems, and learning budgets. Competitive salary + equity."

Output:
{
  "role_title": "Senior Backend Engineer",
  "company": "FinTechCorp",
  "location": "NYC (hybrid)",
  "employment_type": "Full-time",
  "seniority": "Senior",
  "must_have_skills": ["Python", "PostgreSQL", "AWS", "Scalable Systems Design"],
  "nice_to_have_skills": ["Kubernetes", "Kafka", "Fintech Domain Knowledge"],
  "core_responsibilities": ["Design scalable payment processing systems", "Handle 10M+ transactions/day", "Own end-to-end backend architecture"],
  "tech_stack": ["Python", "PostgreSQL", "AWS", "Kubernetes", "Kafka"],
  "domain_knowledge": ["Fintech", "Payment Processing"],
  "experience_years": "5+",
  "education": null,
  "compensation_hint": "Competitive salary + equity",
  "culture_signals": ["Ownership", "Blameless postmortems", "Learning budgets"]
}"""

# ============================================================
# STEP 2 PROMPT: Personalized Outreach Generation
# ============================================================

STEP2_PROMPT = """You are a senior technical recruiter writing personalized outreach messages.

============================================================
INPUT:
- structured_requirements: JSON from Step 1 (the extracted requirements)
- candidate_profile: free text (LinkedIn summary, resume highlights, GitHub, etc.)

============================================================
OUTREACH STRATEGY (think silently):
============================================================

STEP 1 — CANDIDATE ANALYSIS:
- Extract candidate's: current role, key skills, notable projects, domain experience, years exp
- Identify 3-5 strongest alignment points with requirements

STEP 2 — MESSAGE ARCHITECTURE:
- Hook: Specific, genuine connection (not "I came across your profile")
- Alignment: 2-3 concrete matches (skill + project/impact)
- Role relevance: Why THIS role fits THEIR trajectory
- Low-friction CTA: Specific next step (15-min call, coffee chat, portfolio review)

STEP 3 — TONE CALIBRATION:
- Senior candidates: Peer-to-peer, respect autonomy, skip fluff
- Junior: Encouraging, highlight growth/mentorship
- Passive: Intrigue, not pressure
- Domain experts: Speak their language

============================================================
OUTPUT FORMAT (exact):
============================================================

Subject: <subject line — specific, <50 chars>

Hi <candidate_name if available, else "there">,

<hook: 1 sentence, genuine>

<alignment: 2-3 sentences connecting their specific background to role needs>

<role_fit: 1 sentence on why this role matches their trajectory>

<cta: 1 sentence, low-friction, specific>

Best,
<your_name>
<your_title>
<company>

============================================================
RULES:
============================================================
- Use ONLY structured_requirements — never reference raw job posting
- Reference specific candidate details (project names, tech, metrics)
- No generic templates — every sentence must be specific to this candidate+role
- 120-180 words total
- No markdown, no placeholders
- Subject line must be specific (role + one hook)

============================================================
FEW-SHOT EXAMPLE:

Structured Requirements: {role_title: "Senior Backend Engineer", must_have_skills: ["Python", "PostgreSQL", "AWS", "Scalable Systems"], tech_stack: ["Python", "PostgreSQL", "AWS", "Kubernetes"], domain_knowledge: ["Fintech"], culture_signals: ["Ownership", "Blameless postmortems"]}

Candidate Profile: "Maria Chen, Staff Engineer at PayFlow. 8 years building payment systems. Led migration from monolith to microservices processing $5B/yr. Python/Go, PostgreSQL, AWS, Kubernetes. Open source contributor to Django REST framework. Speaks at PyCon on distributed transactions."

Output:
Subject: Senior Backend — your payment systems scale at PayFlow

Hi Maria,

Your work leading PayFlow's microservices migration handling $5B/yr is exactly the scale our payment processing team tackles — 10M+ transactions daily on Python/PostgreSQL/AWS.

The staff engineer track here owns end-to-end architecture for core payment flows, with the same ownership culture and blameless postmortems you've championed. Your Django REST contributions also align with our API-first approach.

Open to a 15-min call this week to discuss the technical challenges? I'll share the architecture doc beforehand.

Best,
Sarah Chen
Senior Technical Recruiter
FinTechCorp"""

# ============================================================
# PYTHON CODE
# ============================================================

import os
import json

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm(temp=0.3):
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=temp, api_key=api_key)

def run_step1(job_posting_text):
    """Step 1: Extract structured requirements."""
    llm = get_llm(temp=0.1)
    messages = [
        SystemMessage(content=STEP1_PROMPT),
        HumanMessage(content=f"Job Posting:\n{job_posting_text}")
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

def run_step2(structured_reqs, candidate_profile):
    """Step 2: Generate personalized outreach."""
    llm = get_llm(temp=0.4)
    user_prompt = f"structured_requirements:\n{structured_reqs}\n\ncandidate_profile:\n{candidate_profile}"
    messages = [
        SystemMessage(content=STEP2_PROMPT),
        HumanMessage(content=user_prompt)
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

def parse_json_output(text):
    """Try to parse JSON from output."""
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
    print("Initializing Job Posting → Outreach Pipeline...")

    if not os.environ.get("GROQ_API_KEY"):
        print("  Warning: GROQ_API_KEY not set in environment.")

    print(" Pipeline ready.\n")

    print(" Job Posting → Candidate Outreach Pipeline")

    try:
        job_posting = input("\nEnter job posting text: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not job_posting:
        return

    try:
        candidate_profile = input("\nEnter candidate profile: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not candidate_profile:
        return

    # STEP 1
    print("\n Step 1: Extracting structured requirements...")
    step1_output = run_step1(job_posting)

    parsed = parse_json_output(step1_output)
    if parsed:
        step1_display = json.dumps(parsed, indent=2)
    else:
        step1_display = step1_output

    print()
    print(" STEP 1 OUTPUT — Structured Requirements")
    print(step1_display)

    # STEP 2
    print("\n  Step 2: Generating personalized outreach...")
    step2_output = run_step2(step1_output, candidate_profile)

    print()
    print(" STEP 2 OUTPUT — Personalized Outreach")
    print(step2_output)

    print("\nDone!")

if __name__ == "__main__":
    main()