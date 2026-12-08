import os
import json
import sys
import time
from typing import Literal

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# PYDANTIC MODELS
# ============================================================

class EventDetails(BaseModel):
    """Step 1: Structured event details from description."""
    event_type: str = Field(description="Type of event (e.g., wedding, concert, picnic, sports tournament)")
    event_date: str = Field(default="Not specified", description="Date of event in YYYY-MM-DD format, or 'Not specified' if missing")
    location: str = Field(default="Not specified", description="City, state/country or venue name, or 'Not specified' if missing")
    indoor_outdoor_preference: Literal["indoor", "outdoor", "flexible"] = Field(description="Planned setting preference")

class WeatherData(BaseModel):
    """Step 2: Normalized weather API response."""
    temperature: float = Field(description="Temperature in Celsius")
    precipitation_chance: float = Field(description="Precipitation probability 0-100")
    conditions: str = Field(description="Weather conditions description (e.g., sunny, rain, thunderstorms)")

# ============================================================
# PROMPT TEMPLATES
# ============================================================

# Step 1: PromptTemplate + PydanticOutputParser
step1_parser = PydanticOutputParser(pydantic_object=EventDetails)

step1_prompt = PromptTemplate(
    template="""Extract event details from the free-form event description.
If date or location is omitted, use "Not specified" instead of null.

{format_instructions}

Event Description:
{event_description}""",
    input_variables=["event_description"],
    partial_variables={"format_instructions": step1_parser.get_format_instructions()},
)

# Step 2: Weather API query formatting + normalization
# The PromptTemplate formats the API query, then we call the API,
# then another PromptTemplate + PydanticOutputParser normalizes the response
weather_query_prompt = PromptTemplate(
    template="""Generate a weather API query for the given event.

Location: {location}
Date: {event_date}

Output only a JSON object with the query parameters:
{{
  "location": "string",
  "date": "string (YYYY-MM-DD)"
}}""",
    input_variables=["location", "event_date"],
)

# Weather response normalization
weather_parser = PydanticOutputParser(pydantic_object=WeatherData)

weather_normalize_prompt = PromptTemplate(
    template="""Normalize the weather API response into structured data.

{format_instructions}

API Response:
{api_response}""",
    input_variables=["api_response"],
    partial_variables={"format_instructions": weather_parser.get_format_instructions()},
)

# Step 3: ChatPromptTemplate + StrOutputParser
step3_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an event planning assistant.
Generate a clear recommendation for the event organizer based on the event details and weather data.
Be practical, specific, and decisive.

Format:
---
RECOMMENDATION
Decision: [Proceed as planned / Reschedule / Move indoors]
Reason: [One clear sentence combining event details + weather]
Action Items: [2-3 specific steps the organizer should take]
---"""),
    ("human", "Event Details:\n{event_details}\n\nWeather Data:\n{weather_data}"),
])

step3_parser = StrOutputParser()

# ============================================================
# MOCK WEATHER API (replace with real API in production)
# ============================================================

def mock_weather_api(location: str, date: str) -> dict:
    """
    Mock weather API. Replace with actual API call (e.g., OpenWeatherMap, WeatherAPI).
    """
    # In production, use something like:
    # import requests
    # response = requests.get(f"https://api.openweathermap.org/data/2.5/forecast?q={location}&dt={date}&appid={API_KEY}")
    # return response.json()

    # Mock response based on location/date hash for consistency
    import hashlib
    seed = hashlib.md5(f"{location}{date}".encode()).hexdigest()
    temp = 15 + (int(seed[:2], 16) % 20)  # 15-35°C
    precip = int(seed[2:4], 16) % 100
    conditions_list = ["sunny", "partly cloudy", "cloudy", "light rain", "heavy rain", "thunderstorms"]
    cond = conditions_list[int(seed[4], 16) % len(conditions_list)]

    return {
        "temperature": temp,
        "precipitation_chance": precip,
        "conditions": cond
    }

# ============================================================
# PIPELINE
# ============================================================

def build_pipeline():
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=API_KEY,
    )

    # Step 1: PromptTemplate -> LLM -> PydanticOutputParser
    step1_chain = step1_prompt | llm | step1_parser

    # Step 2a: Format API query
    query_chain = weather_query_prompt | llm | StrOutputParser()

    # Step 2b: Normalize API response
    normalize_chain = weather_normalize_prompt | llm | weather_parser

    # Step 3: ChatPromptTemplate -> LLM -> StrOutputParser
    step3_chain = step3_prompt | llm | step3_parser

    return step1_chain, query_chain, normalize_chain, step3_chain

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
    print("Initializing Event Plan → Weather-Adjusted Recommendation Pipeline (LangChain)...")

    step1_chain, query_chain, normalize_chain, step3_chain = build_pipeline()
    print(" Pipeline ready.\n")

    print("  Outdoor Event Plan → Weather-Adjusted Recommendation Pipeline")

    try:
        event_description = read_input("\nEnter event description: ")
    except (EOFError, KeyboardInterrupt):
        return

    if not event_description:
        return

    print("\n Running pipeline...")

    try:
        # Step 1: Extract event details
        print("\n Step 1: Extract Event Details (PromptTemplate + PydanticOutputParser)")
        event_details = step1_chain.invoke({"event_description": event_description})
        print(f"   Event Type: {event_details.event_type}")
        print(f"   Date: {event_details.event_date}")
        print(f"   Location: {event_details.location}")
        print(f"   Preference: {event_details.indoor_outdoor_preference}")

        # Step 2: Weather API
        print("\n Step 2: Weather Data (PromptTemplate for query + PydanticOutputParser for normalization)")

        # Format query
        query_str = query_chain.invoke({
            "location": event_details.location,
            "event_date": event_details.event_date
        })
        print(f"   Query: {query_str}")

        # Call mock API (replace with real API)
        api_response = mock_weather_api(event_details.location, event_details.event_date)
        print(f"   API Response: {api_response}")

        # Normalize response
        weather_data = normalize_chain.invoke({"api_response": json.dumps(api_response)})
        print(f"   Temperature: {weather_data.temperature}°C")
        print(f"   Precipitation Chance: {weather_data.precipitation_chance}%")
        print(f"   Conditions: {weather_data.conditions}")

        # Step 3: Generate recommendation
        print("\n Step 3: Generate Recommendation (ChatPromptTemplate + StrOutputParser)")
        recommendation = step3_chain.invoke({
            "event_details": event_details.model_dump_json(),
            "weather_data": weather_data.model_dump_json()
        })

        print()
        print(" RECOMMENDATION")
        print(recommendation)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()