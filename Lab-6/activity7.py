import os
import json
import hashlib

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# MOCK DATA SOURCES
# ============================================================

FLIGHT_BASE_COSTS = {
    ("delhi", "goa"): 4500,
    ("delhi", "mumbai"): 3500,
    ("delhi", "bangalore"): 4000,
    ("delhi", "chennai"): 4200,
    ("delhi", "hyderabad"): 3800,
    ("mumbai", "goa"): 2500,
    ("mumbai", "bangalore"): 3000,
    ("bangalore", "goa"): 2800,
    ("mumbai", "chennai"): 3200,
}

HOTEL_BASE_COSTS = {
    "goa": 3500,
    "mumbai": 4500,
    "bangalore": 3000,
    "chennai": 2800,
    "hyderabad": 2500,
    "delhi": 3500,
    "pune": 2200,
    "jaipur": 2800,
}

FOOD_DAILY_BUDGET = {
    "goa": 1500,
    "mumbai": 2000,
    "bangalore": 1200,
    "chennai": 1000,
    "hyderabad": 1200,
    "delhi": 1500,
    "pune": 1000,
    "jaipur": 1200,
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_deterministic_hash(*args) -> int:
    """Generate deterministic hash for consistent mock data."""
    combined = "|".join(str(a).lower().strip() for a in args)
    return int(hashlib.md5(combined.encode()).hexdigest()[:8], 16)


# ============================================================
# TOOL 1: FLIGHT COST
# ============================================================

@tool
def get_flight_cost(origin: str, destination: str) -> dict:
    """
    Get estimated flight cost between two cities (round trip, per person).
    """
    origin = origin.lower().strip()
    destination = destination.lower().strip()

    route = (origin, destination)
    reverse_route = (destination, origin)

    if route in FLIGHT_BASE_COSTS:
        base_cost = FLIGHT_BASE_COSTS[route]
    elif reverse_route in FLIGHT_BASE_COSTS:
        base_cost = FLIGHT_BASE_COSTS[reverse_route]
    else:
        base_cost = 3000 + (get_deterministic_hash(origin, destination) % 5000)

    variance = get_deterministic_hash(origin, destination, "flight") % 1000 - 500
    final_cost = max(2000, base_cost + variance)

    return {
        "origin": origin.title(),
        "destination": destination.title(),
        "estimated_cost_per_person": final_cost,
        "currency": "₹",
        "type": "round_trip",
        "note": "Economy class, round trip, per person estimate",
    }


# ============================================================
# TOOL 2: HOTEL COST
# ============================================================

@tool
def get_hotel_cost(city: str, nights: int) -> dict:
    """
    Get estimated hotel cost for a city for given number of nights.
    """
    city = city.lower().strip()

    if city in HOTEL_BASE_COSTS:
        base_per_night = HOTEL_BASE_COSTS[city]
    else:
        base_per_night = 2000 + (get_deterministic_hash(city, "hotel") % 3000)

    variance = get_deterministic_hash(city, "hotel", "variance") % 1000 - 500
    per_night = max(1500, base_per_night + variance)

    total = per_night * nights

    return {
        "city": city.title(),
        "nights": nights,
        "cost_per_night": per_night,
        "total_cost": total,
        "currency": "₹",
        "room_type": "Standard double occupancy",
        "note": "Mid-range hotel, per room per night",
    }


# ============================================================
# TOOL 3: FOOD BUDGET
# ============================================================

@tool
def get_food_budget(city: str, days: int) -> dict:
    """
    Get estimated food budget for a city for given number of days.
    """
    city = city.lower().strip()

    if city in FOOD_DAILY_BUDGET:
        daily = FOOD_DAILY_BUDGET[city]
    else:
        daily = 800 + (get_deterministic_hash(city, "food") % 1000)

    total = daily * days

    return {
        "city": city.title(),
        "days": days,
        "daily_budget_per_person": daily,
        "total_budget_per_person": total,
        "currency": "₹",
        "note": "Per person, includes meals and snacks",
    }


# ============================================================
# PIPELINE
# ============================================================

TOOLS_BY_NAME = {
    "get_flight_cost": get_flight_cost,
    "get_hotel_cost": get_hotel_cost,
    "get_food_budget": get_food_budget,
}

def run_trip_estimation(user_query: str):
    """Run the full trip cost estimation flow."""

    print(f"\nUser Query: {user_query}")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.1,
        api_key=API_KEY,
    )

    # Bind all three tools
    llm_with_tools = llm.bind_tools(list(TOOLS_BY_NAME.values()))

    try:
        print("\nStep 1: Model suggests tool calls...")

        messages = [HumanMessage(content=user_query)]
        response = llm_with_tools.invoke(messages)

        print(f"Tool calls suggested: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"- {tc['name']}({tc['args']})")

        observations = []
        for _ in range(5):
            if not response.tool_calls:
                break

            print("\nStep 2: Executing all suggested tools...")
            messages.append(response)

            for tc in response.tool_calls:
                tool_fn = TOOLS_BY_NAME.get(tc["name"])
                if tool_fn is None:
                    result = {"error": f"Unknown tool: {tc['name']}"}
                else:
                    result = tool_fn.invoke(tc["args"])
                print(f"{tc['name']}: {json.dumps(result)}")
                observations.append(f"{tc['name']}: {json.dumps(result)}")
                messages.append(
                    ToolMessage(
                        content=json.dumps(result),
                        tool_call_id=tc["id"]
                    )
                )

            print("\nStep 3: Model generates final combined answer...")
            response = llm_with_tools.invoke(messages)

        final_text = (response.content or "").strip()
        if not final_text and observations:
            summary_prompt = (
                f"User query: {user_query}\n"
                "Tool results:\n" + "\n".join(observations) + "\n\n"
                "Provide a concise combined trip cost estimate from these results."
            )
            final_text = (llm.invoke([HumanMessage(content=summary_prompt)]).content or "").strip()

        print("\nFINAL TRIP COST ESTIMATE")
        print(final_text)
        return response
    except Exception as e:
        print(f"\nError: {e}")
        return None


# ============================================================
# MAIN
# ============================================================

def main():

    print("Initializing Trip Cost Estimator (Multiple Tools)...")
    print("All three tools bound to model.\n")

    print("Trip Cost Estimator (Flight + Hotel + Food)")

    try:
        user_query = input(
            "\nEnter query (or press Enter for default 'I'm planning a 3-night trip from Delhi to Goa. What will flights, hotel, and food roughly cost?'): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not user_query:
        user_query = "I'm planning a 3-night trip from Delhi to Goa. What will flights, hotel, and food roughly cost?"

    run_trip_estimation(user_query)

    print("\nDone!")


if __name__ == "__main__":
    main()