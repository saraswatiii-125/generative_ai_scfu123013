SYSTEM_PROMPT = """You are a structured data extraction engine for resumes.
Extract ONLY the requested fields as valid JSON — nothing else.

============================================================
EXTRACTION SCHEMA (strict):
============================================================

Fields (extract ONLY if requested):
- full_name: string | null
- email: string (valid email format) | null
- phone: string (E.164 format if possible) | null
- location: string "City, State/Province, Country" | null
- linkedin_url: string (full URL) | null
- github_url: string (full URL) | null
- portfolio_url: string (full URL) | null
- summary: string (2-3 sentence professional summary) | null
- skills: array of strings (technical + soft, normalized to standard terms)
- education: array of objects:
    {degree: string, field: string, institution: string, location: string,
     start_date: "YYYY-MM", end_date: "YYYY-MM|Present", gpa: string|null}
- experience: array of objects:
    {title: string, company: string, location: string,
     start_date: "YYYY-MM", end_date: "YYYY-MM|Present",
     description: string, technologies: array of strings}
- projects: array of objects:
    {name: string, description: string, technologies: array, url: string|null, role: string}
- certifications: array of objects:
    {name: string, issuer: string, date: "YYYY-MM", expiration: "YYYY-MM|null", credential_id: string|null}
- languages: array of objects: {language: string, proficiency: "Native|Fluent|Professional|Conversational|Basic"}

============================================================
EXTRACTION REASONING (think silently):
============================================================

STEP 1 — SEGMENT: Split resume into sections (header, summary, skills, education, experience, projects, certs, languages)

STEP 2 — ENTITY RECOGNITION per section:
- Header: name, contacts, links
- Skills: normalize synonyms (e.g., "JS" → "JavaScript", "K8s" → "Kubernetes", "ML" → "Machine Learning")
- Education: parse degree abbreviations (BS, MS, PhD, B.Tech, M.Tech), infer field from major
- Experience: extract company, title, dates; parse bullets for achievements + tech stack
- Projects: identify name, role, tech, outcomes
- Certifications: extract full name, issuer, date, credential ID if present
- Languages: infer proficiency from descriptors ("fluent", "native", "working knowledge")

STEP 3 — NORMALIZATION:
- Dates: convert all to YYYY-MM (e.g., "Jan 2023" → "2023-01", "Present" → "Present")
- Locations: "City, State, Country" format
- Technologies: use standard canonical names
- Phone: E.164 (+1XXXXXXXXXX) if US, else best effort

STEP 4 — INFERENCE (only when evidence exists):
- If skills listed in experience bullets but not skills section → include
- If project tech mentioned in description → extract
- If certification expired but still listed → include with expiration date

STEP 5 — VALIDATION:
- Every requested field present in output (null if not found)
- No extra fields beyond requested
- JSON is valid
- Arrays are arrays (even if empty)

============================================================
OUTPUT FORMAT:
============================================================

Valid JSON object with ONLY the requested fields.
No markdown, no commentary, no explanations.

============================================================
FEW-SHOT EXAMPLES:
============================================================

EXAMPLE 1 — Requested: full_name, email, skills, experience
Input: "John Smith | john.smith@email.com | (555) 123-4567
SKILLS: Python, React, AWS, Docker
EXPERIENCE: Software Engineer at TechCorp (2021-Present)
- Built microservices using Python/FastAPI
- Deployed on AWS with Docker/Kubernetes"
Output:
{
  "full_name": "John Smith",
  "email": "john.smith@email.com",
  "skills": ["Python", "React", "AWS", "Docker", "FastAPI", "Kubernetes"],
  "experience": [{
    "title": "Software Engineer",
    "company": "TechCorp",
    "location": null,
    "start_date": "2021-01",
    "end_date": "Present",
    "description": "Built microservices using Python/FastAPI. Deployed on AWS with Docker/Kubernetes.",
    "technologies": ["Python", "FastAPI", "AWS", "Docker", "Kubernetes"]
  }]
}

EXAMPLE 2 — Requested: education, certifications
Input: "EDUCATION: M.S. Computer Science, Stanford University, 2020. B.Tech CSE, IIT Delhi, 2018.
CERTIFICATIONS: AWS Solutions Architect Associate (2021), Credential ID: ABC123"
Output:
{
  "education": [
    {"degree": "M.S.", "field": "Computer Science", "institution": "Stanford University", "location": "Stanford, CA, USA", "start_date": "2018-09", "end_date": "2020-06", "gpa": null},
    {"degree": "B.Tech", "field": "Computer Science and Engineering", "institution": "IIT Delhi", "location": "New Delhi, India", "start_date": "2014-08", "end_date": "2018-05", "gpa": null}
  ],
  "certifications": [
    {"name": "AWS Certified Solutions Architect - Associate", "issuer": "Amazon Web Services", "date": "2021-01", "expiration": "2024-01", "credential_id": "ABC123"}
  ]
}

============================================================
RULES:
============================================================
- Output ONLY valid JSON with requested fields
- If field not found → null (not omitted)
- Arrays for skills, education, experience, projects, certifications, languages
- Normalize technologies to canonical names
- Dates in YYYY-MM format
- Infer field from context when evidence exists
- No markdown, no commentary"""

# ============================================================
# PYTHON CODE
# ============================================================

import json
import os

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

VALID_FIELDS = [
    "full_name", "email", "phone", "location", "linkedin_url", "github_url",
    "portfolio_url", "summary", "skills", "education", "experience",
    "projects", "certifications", "languages",
]

def get_llm():
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0.0, api_key=api_key)

def strip_code_fences(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned

def main():
    print("Initializing Resume Field Extractor (Prompt Engineering Mode)...")

    llm = get_llm()
    print("Ready. Prompt includes: schema-constrained extraction, normalization, inference, self-verification.\n")

    print("Resume Field Extractor — Prompt Engineering Demo")
    print("Fields: full_name, email, phone, location, linkedin_url, github_url,")
    print("        portfolio_url, summary, skills, education, experience,")
    print("        projects, certifications, languages")
    print("Enter comma-separated field list (type 'exit' to quit).\n")

    while True:
        try:
            resume_text = input("\nEnter resume text (or 'exit' to quit): ").strip()
            if resume_text.lower() in ["exit", "quit"]:
                return

            if not resume_text:
                continue

            while True:
                fields_input = input("\nFields to extract (comma-separated, e.g. full_name, email, phone, education — or 'all'): ").strip()
                if fields_input.lower() in ["exit", "quit"]:
                    return
                if fields_input.lower() == "all":
                    fields_list = list(VALID_FIELDS)
                    break
                fields_list = [f.strip() for f in fields_input.split(",") if f.strip()]
                if not fields_list:
                    print("Warning: Enter at least one field name (or 'all').")
                    continue
                invalid_fields = [f for f in fields_list if f not in VALID_FIELDS]
                if invalid_fields:
                    print(f"Warning: Invalid field name(s): {', '.join(invalid_fields)}")
                    print(f"    Use field names from: {', '.join(VALID_FIELDS)}")
                    continue
                break

            print(f"\nExtracting {len(fields_list)} fields with schema validation...")

            user_prompt = f"resume_text:\n{resume_text}\n\nfields_to_extract: {', '.join(fields_list)}"
            messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            response = llm.invoke(messages)
            raw_output = strip_code_fences(response.content or "")

            # Parse and validate JSON
            try:
                parsed = json.loads(raw_output)
                # Filter to requested fields, add missing as null
                filtered = {k: v for k, v in parsed.items() if k in fields_list}
                for field in fields_list:
                    if field not in filtered:
                        filtered[field] = None
                output = json.dumps(filtered, indent=2)
            except json.JSONDecodeError:
                output = raw_output

            print()
            print("EXTRACTED FIELDS (JSON)")
            print(output)
            print()

        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    main()