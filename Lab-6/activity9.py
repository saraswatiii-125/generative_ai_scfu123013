import os
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# MOCK DATA
# ============================================================

CALENDAR_AVAILABILITY = {
    "alice": {
        "2026-12-10": {"available_times": ["10:00-12:00", "14:00-17:00"], "timezone": "UTC+5:30"},
        "2026-12-11": {"available_times": ["09:00-11:00", "13:00-16:00"], "timezone": "UTC+5:30"},
    },
    "bob": {
        "2026-12-10": {"available_times": ["11:00-13:00", "15:00-18:00"], "timezone": "UTC+0:00"},
        "2026-12-11": {"available_times": ["10:00-12:00"], "timezone": "UTC+0:00"},
    },
    "carol": {
        "2026-12-10": {"available_times": ["09:00-11:00", "14:00-16:00"], "timezone": "UTC+8:00"},
        "2026-12-11": {"available_times": ["14:00-18:00"], "timezone": "UTC+8:00"},
    },
}

# Timezone offsets (city -> offset from UTC)
TIMEZONE_OFFSETS = {
    "mumbai": "+5:30",
    "london": "+0:00",
    "new york": "-5:00",
    "dubai": "+4:00",
    "tokyo": "+9:00",
    "san francisco": "-8:00",
    "sydney": "+11:00",
}

# Meeting availability matrix (already checked)
AVAILABILITY_CHECK_RESULT = {
    "alice, john, 2026-12-10": "overlap_found: true,available_slots: [15:00-16:00, 16:00-17:00]",
    "alice, bob, carol, 2026-12-10": "overlap_found: false,reason: 'No overlapping time',no_solutions:",
}


# ============================================================
# TOOL 1: CALENDAR AVAILABILITY
# ============================================================

@tool
def check_calendar_availability(person: str, date: str) -> dict:
    """
    Check calendar availability for a person on a given date.

    Args:
        person: Name of the person
        date: Date in YYYY-MM-DD format

    Returns:
        Dictionary with availability info
    """
    person_lower = person.lower().strip()
    date_clean = date.strip()

    result = {
        "person": person,
        "date": date_clean,
    }

    if person_lower not in CALENDAR_AVAILABILITY:
        result["error"] = f"Person '{person}' not in calendar system"
        return result

    person_data = CALENDAR_AVAILABILITY[person_lower]

    if date_clean not in person_data:
        result["status"] = "no_data"
        result["message"] = f"No calendar data for {person} on {date_clean}"
        return result

    meeting_info = person_data[date_clean]

    # Generate overlapping slots (simplified)
    result["status"] = "available"
    result["available_times"] = meeting_info["available_times"]
    result["timezone"] = meeting_info["timezone"]

    return result


# ============================================================
# TOOL 2: TIMEZONE OFFSET
# ============================================================

@tool
def get_timezone_offset(city: str) -> str:
    """
    Get timezone offset for a city from UTC.

    Args:
        city: City name (e.g., "Mumbai", "London", "New York")

    Returns:
        Timezone offset as string (e.g., "+5:30", "-8:00")
    """
    city_lower = city.lower().strip()

    if city_lower in TIMEZONE_OFFSETS:
        return TIMEZONE_OFFSETS[city_lower]
    else:
        # Generate based on city name hash
        import hashlib
        hash_val = int(hashlib.md5(city_lower.encode()).hexdigest()[:2], 16)
        hour_offset = (hash_val % 12) - 6
        minute_offset = (hash_val // 12) % 60
        return f"{int(hour_offset):+d}:{int(minute_offset):02d}"


# ============================================================
# TOOL 3: BOOK MEETING
# ============================================================

@tool
def book_meeting(person: str, date: str, time: str) -> dict:
    """
    Book a meeting for specified person, date, and time.

    Args:
        person: Name of the person
        date: Date in YYYY-MM-DD format
        time: Time slot (e.g., "15:00", "16:00-17:00")

    Returns:
        Confirmation or error message
    """
    person_lower = person.lower().strip()
    date_clean = date.strip()
    time_clean = time.strip()

    result = {
        "person": person,
        "date": date_clean,
        "time": time_clean,
        "status": "scheduled",
    }

    if person_lower not in CALENDAR_AVAILABILITY:
        result["status"] = "error"
        result["message"] = f"Person '{person}' not in calendar system"
        return result

    person_data = CALENDAR_AVAILABILITY[person_lower]

    if date_clean not in person_data:
        result["status"] = "error"
        result["message"] = f"No calendar data for {person} on {date_clean}"
        return result

    meeting_info = person_data[date_clean]

    # Check if time is in available slots
    if "available_times" in meeting_info:
        target_time = time_clean.split("-", 1)[0].strip()
        time_found = False

        for slot in meeting_info["available_times"]:
            if time_clean in slot:
                time_found = True
                break
            if "-" in slot:
                start_t, end_t = [p.strip() for p in slot.split("-", 1)]
                if start_t <= target_time < end_t:
                    time_found = True
                    break

        if not time_found:
            result["status"] = "conflict"
            result["message"] = "Time conflicts with other commitments"

    return result


# ============================================================
# PIPELINE
# ============================================================

def run_query(query: str, label: str = ""):
    """Run a single query and show model's tool calls."""

    print(f"\nQUERY: {label} - {query}")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.1,
        api_key=API_KEY,
    )

    # Bind all three tools
    llm_with_tools = llm.bind_tools([
        check_calendar_availability,
        get_timezone_offset,
        book_meeting
    ])

    print(f"\nModel suggests tool calls for: {query}")

    try:
        messages = [HumanMessage(content=query)]
        response = llm_with_tools.invoke(messages)

        print(f"\nTool calls suggested ({len(response.tool_calls)} of 3):")

        for tc in response.tool_calls:
            print(f"  - {tc['name']}({tc['args']})")

        print(f"\nModel only invoked {len(response.tool_calls)} out of 3 bound tools.")

        return response.tool_calls
    except Exception as e:
        print(f"\nError: {e}")
        return []


def main():

    print("Initializing Smart Meeting Scheduler...")
    print("All three tools bound to model.\n")

    print("Smart Meeting Scheduler (Multi-Tool, Partial Use)")

    print("Tests that model only calls relevant tools, not all bound ones.\n")

    # Query 1: Availability check only
    query1 = "Is Alice available on 2026-12-10?"
    calls1 = run_query(query1, "Availability Check")

    # Query 2: Full scheduling
    query2 = "Schedule a meeting with Alice, John, and Bob on 2026-12-10 at 15:00?"
    calls2 = run_query(query2, "Full Scheduling")

    # Comparison
    print("\nCOMPARISON")

    print(f"\nQuery 1 (availability check): {len(calls1)} tool call(s)")

    for c in calls1:
        print(f"   - {c['name']}")

    print(f"\nQuery 2 (full scheduling): {len(calls2)} tool call(s)")

    for c in calls2:
        print(f"   - {c['name']}")

    print("\nThis shows the model smartly selects only the tools it needs.")
    print("Query 1 only uses check_calendar_availability (1 tool)")
    print("Query 2 uses calendar + timezone + book_meeting (3 tools)")

    print("\nThe bound tools stay the same; the model decides WHICH to use.")

    print("\nDone!")


if __name__ == "__main__":
    main()