import os
import json
import hashlib
from datetime import datetime

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")


# MOCK WEATHER DATA

def mock_get_weather(city: str) -> dict:
    """
    Mock weather API. In production, replace with real API call.
    Returns deterministic results based on city name.
    """
    seed = hashlib.md5(city.lower().encode()).hexdigest()
    temp = 15 + (int(seed[:2], 16) % 25)
    conditions_list = ["sunny", "partly cloudy", "cloudy", "light rain", "heavy rain", "thunderstorms"]
    cond = conditions_list[int(seed[2], 16) % len(conditions_list)]
    humidity = 30 + (int(seed[3], 16) % 50)

    return {
        "city": city,
        "temperature_celsius": temp,
        "conditions": cond,
        "humidity": humidity,
        "timestamp": datetime.now().isoformat(),
    }


# TOOL 1: GET WEATHER

@tool
def get_weather(city: str) -> dict:
    """
    Get current weather for a city.

    Args:
        city: Name of the city (e.g., "Mumbai", "Delhi", "Bangalore")

    Returns:
        Dictionary with temperature, conditions, humidity
    """
    return mock_get_weather(city)


# TOOL 2: RECOMMEND OUTFIT

@tool
def recommend_outfit(temperature: float, conditions: str) -> dict:
    """
    Recommend outfit based on temperature and weather conditions.

    Args:
        temperature: Temperature in Celsius
        conditions: Weather conditions (e.g., "sunny", "rain", "cloudy")

    Returns:
        Dictionary with outfit recommendation details
    """
    temp = float(temperature)
    conditions = conditions.lower().strip()

    if temp >= 30:
        base = "Light cotton t-shirt, shorts, breathable fabrics"
        layers = "None needed"
    elif temp >= 20:
        base = "Light shirt/t-shirt, light pants or jeans"
        layers = "Light jacket or cardigan optional"
    elif temp >= 10:
        base = "Long-sleeve shirt, jeans or trousers"
        layers = "Sweater or light jacket recommended"
    else:
        base = "Warm sweater, thermal layers, heavy pants"
        layers = "Heavy coat, scarf, gloves essential"

    extras = []

    if "rain" in conditions or "storm" in conditions:
        extras.append("Waterproof jacket/umbrella")
        extras.append("Waterproof shoes")
    elif "cloudy" in conditions:
        extras.append("Light layer for wind")
    elif "sunny" in conditions:
        extras.append("Sunglasses, hat, sunscreen")

    if temp < 10:
        footwear = "Closed shoes/boots with warm socks"
    elif "rain" in conditions:
        footwear = "Waterproof shoes or sandals with grip"
    else:
        footwear = "Comfortable walking shoes/sneakers"

    return {
        "temperature_celsius": temp,
        "conditions": conditions,
        "base_outfit": base,
        "layering": layers,
        "extras": extras,
        "footwear": footwear,
        "summary": f"{base}. {layers}. {' '.join(extras) if extras else ''} Footwear: {footwear}.",
    }


# PIPELINE

def run_chained_flow(user_query: str, llm, llm_with_tools, get_weather_tool, recommend_outfit_tool):
    """
    Run the full chained flow:
    1. Model calls get_weather
    2. Execute get_weather, feed back
    3. Model calls recommend_outfit with fetched data
    4. Execute recommend_outfit, feed back
    5. Model gives final answer
    """
    print(f"\nUser Query: {user_query}")

    try:
        print("\nRound 1: Model suggests get_weather...")

        messages = [HumanMessage(content=user_query)]
        response = llm_with_tools.invoke(messages)

        print(f"Tool calls: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"- {tc['name']}({tc['args']})")

        weather_results = []
        messages.append(response)
        for tc in response.tool_calls:
            if tc["name"] == "get_weather":
                result = get_weather_tool.invoke(tc["args"])
                weather_results.append(result)
                print(f"\nExecuted get_weather: {json.dumps(result, indent=2)}")
                messages.append(
                    ToolMessage(
                        content=json.dumps(result),
                        tool_call_id=tc["id"]
                    )
                )

        if not weather_results:
            print("No get_weather call found!")
            return None

        weather_data = weather_results[0]

        print("\nRound 2: Model suggests recommend_outfit...")

        response2 = llm_with_tools.invoke(messages)

        print(f"Tool calls: {len(response2.tool_calls)}")
        for tc in response2.tool_calls:
            print(f"- {tc['name']}({tc['args']})")

        outfit_results = []
        messages.append(response2)
        for tc in response2.tool_calls:
            if tc["name"] == "recommend_outfit":
                provided_temp = tc["args"].get("temperature")
                provided_cond = tc["args"].get("conditions")

                fetched_temp = weather_data.get("temperature_celsius")
                fetched_cond = weather_data.get("conditions")

                print("\nARGUMENT CHECK:")
                print(f"Model provided temperature: {provided_temp} (fetched: {fetched_temp})")
                print(f"Model provided conditions: {provided_cond} (fetched: {fetched_cond})")

                temp_match = provided_temp is not None and float(provided_temp) == float(fetched_temp)
                cond_match = str(provided_cond or "").lower().strip() == str(fetched_cond or "").lower().strip()
                if temp_match and cond_match:
                    print("Model CORRECTLY reused fetched weather data!")
                else:
                    print("Model did NOT reuse fetched data.")

                result = recommend_outfit_tool.invoke(tc["args"])
                outfit_results.append(result)
                print(f"\nExecuted recommend_outfit: {json.dumps(result, indent=2)}")
                messages.append(
                    ToolMessage(
                        content=json.dumps(result),
                        tool_call_id=tc["id"]
                    )
                )

        if not outfit_results:
            print("No recommend_outfit call found!")
            return None

        print("\nRound 3: Model generates final recommendation...")

        final_response = llm_with_tools.invoke(messages)
        final_text = (final_response.content or "").strip()
        if not final_text:
            summary_prompt = (
                f"User query: {user_query}\n"
                f"Weather: {json.dumps(weather_data)}\n"
                f"Outfit: {json.dumps(outfit_results[0])}\n\n"
                "Provide a concise final outfit recommendation."
            )
            final_text = (llm.invoke([HumanMessage(content=summary_prompt)]).content or "").strip()

        print("\nFINAL RECOMMENDATION")
        print(final_text)

        return final_response
    except Exception as e:
        print(f"\nError: {e}")
        return None


def main():
    print("Initializing Weather-Based Outfit Recommendation (Chained Tools)...")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.2,
        api_key=API_KEY,
    )

    llm_with_tools = llm.bind_tools([get_weather, recommend_outfit])

    print("Both tools bound to model.")

    print("Weather-Based Outfit Recommendation (Chained Tools)")

    test_queries = [
        "What should I wear today in Mumbai?",
        "I'm going to Delhi tomorrow, what's the outfit recommendation?",
        "Suggest an outfit for Bangalore weather",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\nTEST {i}: {query}")

        run_chained_flow(
            query,
            llm,
            llm_with_tools,
            get_weather,
            recommend_outfit
        )

    print("\nAll tests completed!")

    print("\nDone!")


if __name__ == "__main__":
    main()