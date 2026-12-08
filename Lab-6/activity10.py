import os
from datetime import datetime, timedelta
import json

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# MOCK RESTAURANT DATABASE
# ============================================================

RESTAURANT_DB = {
    "pune": {
        "italian": [
            {"name": "Alfredo's", "rating": 4.5, "open_days": ["mon","tue","wed","thu","fri","sat","sun"], "cost_for_two": 1800},
            {"name": "Pasta Piazza", "rating": 4.2, "open_days": ["mon","tue","wed","thu","fri","sat"], "cost_for_two": 1400},
            {"name": "Little Italy", "rating": 4.0, "open_days": ["tue","wed","thu","fri","sat","sun"], "cost_for_two": 2200},
        ],
        "mexican": [
            {"name": "Taco Bell", "rating": 3.8, "open_days": ["mon","tue","wed","thu","fri","sat","sun"], "cost_for_two": 800},
            {"name": "El Camino", "rating": 4.3, "open_days": ["wed","thu","fri","sat","sun"], "cost_for_two": 1600},
        ],
        "indian": [
            {"name": "Shabree", "rating": 4.6, "open_days": ["mon","tue","wed","thu","fri","sat","sun"], "cost_for_two": 1200},
            {"name": "Darshan", "rating": 4.4, "open_days": ["mon","tue","wed","thu","fri","sat","sun"], "cost_for_two": 1000},
        ],
    },
    "mumbai": {
        "italian": [
            {"name": "The Pasta Bowl Co.", "rating": 4.4, "open_days": ["mon","tue","wed","thu","fri","sat","sun"], "cost_for_two": 2500},
            {"name": "Prithvi", "rating": 4.2, "open_days": ["tue","wed","thu","fri","sat","sun"], "cost_for_two": 2000},
        ],
        "chinese": [
            {"name": "Yauatcha", "rating": 4.5, "open_days": ["mon","tue","wed","thu","fri","sat","sun"], "cost_for_two": 3000},
        ],
    },
    "delhi": {
        "italian": [
            {"name": "Tonino", "rating": 4.3, "open_days": ["mon","tue","wed","thu","fri","sat","sun"], "cost_for_two": 2800},
        ],
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_day(day: str) -> str:
    """Normalize day to 3-letter lowercase."""
    day = day.lower().strip()
    if day == "today":
        return datetime.now().strftime("%a").lower()
    if day == "tomorrow":
        return (datetime.now() + timedelta(days=1)).strftime("%a").lower()
    day_map = {
        "monday": "mon", "tuesday": "tue", "wednesday": "wed",
        "thursday": "thu", "friday": "fri", "saturday": "sat", "sunday": "sun",
    }
    return day_map.get(day, day[:3])


# ============================================================
# TOOL 1: FIND RESTAURANTS
# ============================================================

@tool
def find_restaurants(cuisine: str, city: str) -> dict:
    """
    Find restaurants matching cuisine and city.
    """
    city = city.lower().strip()
    cuisine = cuisine.lower().strip()

    result = {
        "city": city.title(),
        "cuisine": cuisine.title(),
        "restaurants": [],
    }

    if city not in RESTAURANT_DB:
        result["error"] = f"No restaurant data for {city}"
        return result

    city_data = RESTAURANT_DB[city]

    if cuisine not in city_data:
        result["error"] = f"No {cuisine} restaurants found in {city}"
        return result

    restaurants = city_data[cuisine]
    result["restaurants"] = [r["name"] for r in restaurants]

    return result


# ============================================================
# TOOL 2: GET RESTAURANT RATING
# ============================================================

@tool
def get_restaurant_rating(restaurant_name: str) -> dict:
    """
    Get rating (out of 5) for a specific restaurant.
    """
    name_lower = restaurant_name.lower().strip()

    for city, cuisines in RESTAURANT_DB.items():
        for cuisine, restaurants in cuisines.items():
            for r in restaurants:
                if r["name"].lower() == name_lower:
                    return {
                        "restaurant_name": r["name"],
                        "rating": r["rating"],
                        "out_of": 5,
                        "city": city.title(),
                        "cuisine": cuisine.title(),
                    }

    return {
        "restaurant_name": restaurant_name,
        "error": f"Restaurant '{restaurant_name}' not found in database",
    }


# ============================================================
# TOOL 3: CHECK RESTAURANT OPEN
# ============================================================

@tool
def check_restaurant_open(restaurant_name: str, day: str) -> dict:
    """
    Check if a restaurant is open on a given day.
    """
    name_lower = restaurant_name.lower().strip()
    day_norm = normalize_day(day)

    for city, cuisines in RESTAURANT_DB.items():
        for cuisine, restaurants in cuisines.items():
            for r in restaurants:
                if r["name"].lower() == name_lower:
                    is_open = day_norm in r["open_days"]

                    return {
                        "restaurant_name": r["name"],
                        "day": day,
                        "day_normalized": day_norm,
                        "is_open": is_open,
                        "open_days": r["open_days"],
                    }

    return {
        "restaurant_name": restaurant_name,
        "day": day,
        "error": f"Restaurant '{restaurant_name}' not found in database",
    }


# ============================================================
# TOOL 4: ESTIMATE COST FOR TWO
# ============================================================

@tool
def estimate_cost_for_two(restaurant_name: str) -> dict:
    """
    Get approximate cost for two people at a restaurant.
    """
    name_lower = restaurant_name.lower().strip()

    for city, cuisines in RESTAURANT_DB.items():
        for cuisine, restaurants in cuisines.items():
            for r in restaurants:
                if r["name"].lower() == name_lower:
                    return {
                        "restaurant_name": r["name"],
                        "cost_for_two": r["cost_for_two"],
                        "currency": "₹",
                        "city": city.title(),
                        "cuisine": cuisine.title(),
                    }

    return {
        "restaurant_name": restaurant_name,
        "error": f"Restaurant '{restaurant_name}' not found in database",
    }


# ============================================================
# PIPELINE
# ============================================================

TOOLS_BY_NAME = {
    "find_restaurants": find_restaurants,
    "get_restaurant_rating": get_restaurant_rating,
    "check_restaurant_open": check_restaurant_open,
    "estimate_cost_for_two": estimate_cost_for_two,
}

def run_recommendation(user_query: str):
    """Run the restaurant recommendation flow."""

    print(f"\nUser Query: {user_query}")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.2,
        api_key=API_KEY,
    )

    llm_with_tools = llm.bind_tools(list(TOOLS_BY_NAME.values()))

    try:
        print("\nStep 1: Model suggests tool calls...")

        today_name = datetime.now().strftime("%A")
        messages = [
            SystemMessage(
                content=(
                    f"You are a restaurant assistant. Today is {today_name}. "
                    "Use tools to look up restaurants, ratings, open status, and cost for two. "
                    "Once you know a restaurant name, call all needed detail tools together, then give a concise recommendation."
                )
            ),
            HumanMessage(content=user_query),
        ]
        response = llm_with_tools.invoke(messages)

        print(f"Tool calls suggested: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"- {tc['name']}({tc['args']})")

        tool_observations = []
        for _ in range(6):
            if not response.tool_calls:
                break

            print("\nStep 2: Executing suggested tools...")
            messages.append(response)

            for tc in response.tool_calls:
                tool_fn = TOOLS_BY_NAME.get(tc["name"])
                if tool_fn is None:
                    result = {"error": f"Unknown tool: {tc['name']}"}
                    print(f"Unknown tool: {tc['name']}")
                else:
                    result = tool_fn.invoke(tc["args"])
                    print(f"{tc['name']}: {json.dumps(result)}")
                tool_observations.append(f"{tc['name']}: {json.dumps(result)}")
                messages.append(
                    ToolMessage(content=json.dumps(result), tool_call_id=tc["id"])
                )

            print("\nStep 3: Model generates final recommendation...")
            response = llm_with_tools.invoke(messages)

        final_text = (response.content or "").strip()
        if not final_text and tool_observations:
            summary_prompt = (
                f"User query: {user_query}\n"
                f"Today is {today_name}.\n"
                "Tool results:\n" + "\n".join(tool_observations) + "\n\n"
                "Provide a concise final recommendation using only these results."
            )
            final_text = (llm.invoke([HumanMessage(content=summary_prompt)]).content or "").strip()

        print("\nFINAL RECOMMENDATION")
        print(final_text)
        return response
    except Exception as e:
        print(f"\nError: {e}")
        return None


# ============================================================
# MAIN
# ============================================================

def main():

    print("Initializing Restaurant Recommendation Assistant (4 Tools)...")
    print("All four tools configured.\n")

    print("Restaurant Recommendation Assistant (4 Tools)")

    try:
        user_query = input(
            "\nEnter query (or press Enter for default 'Suggest a good Italian restaurant in Pune that is open today, with its rating and rough cost for two'): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not user_query:
        user_query = "Suggest a good Italian restaurant in Pune that's open today, with its rating and rough cost for two"

    run_recommendation(user_query)

    print("\nDone!")


if __name__ == "__main__":
    main()