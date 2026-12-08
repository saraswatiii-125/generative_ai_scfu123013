import os
import json

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# TOOL 1: TEMPERATURE CONVERSION
# ============================================================

@tool
def convert_temperature(value: float, from_unit: str, to_unit: str) -> dict:
    """
    Convert temperature between Celsius and Fahrenheit.
    """
    from_unit = from_unit.lower().strip()
    to_unit = to_unit.lower().strip()

    unit_map = {
        "c": "celsius", "celsius": "celsius",
        "f": "fahrenheit", "fahrenheit": "fahrenheit",
    }

    from_unit = unit_map.get(from_unit, from_unit)
    to_unit = unit_map.get(to_unit, to_unit)

    valid_units = ["celsius", "fahrenheit"]
    if from_unit not in valid_units or to_unit not in valid_units:
        return {"error": f"Invalid units. Use 'celsius' or 'fahrenheit'. Got: {from_unit} -> {to_unit}"}

    if from_unit == to_unit:
        return {
            "original_value": value,
            "original_unit": from_unit,
            "converted_value": value,
            "converted_unit": to_unit,
        }

    if from_unit == "celsius" and to_unit == "fahrenheit":
        converted = (value * 9/5) + 32
    elif from_unit == "fahrenheit" and to_unit == "celsius":
        converted = (value - 32) * 5/9
    else:
        return {"error": f"Unsupported conversion: {from_unit} -> {to_unit}"}

    return {
        "original_value": value,
        "original_unit": from_unit,
        "converted_value": round(converted, 2),
        "converted_unit": to_unit,
    }


# ============================================================
# TOOL 2: DISTANCE CONVERSION
# ============================================================

@tool
def convert_distance(value: float, from_unit: str, to_unit: str) -> dict:
    """
    Convert distance between kilometers and miles.
    """
    from_unit = from_unit.lower().strip()
    to_unit = to_unit.lower().strip()

    unit_map = {
        "km": "km", "kilometers": "km", "kilometer": "km",
        "mi": "miles", "mile": "miles", "miles": "miles",
    }

    from_unit = unit_map.get(from_unit, from_unit)
    to_unit = unit_map.get(to_unit, to_unit)

    valid_units = ["km", "miles"]
    if from_unit not in valid_units or to_unit not in valid_units:
        return {"error": f"Invalid units. Use 'km' or 'miles'. Got: {from_unit} -> {to_unit}"}

    if from_unit == to_unit:
        return {
            "original_value": value,
            "original_unit": from_unit,
            "converted_value": value,
            "converted_unit": to_unit,
        }

    KM_PER_MILE = 1.60934

    if from_unit == "km" and to_unit == "miles":
        converted = value / KM_PER_MILE
    elif from_unit == "miles" and to_unit == "km":
        converted = value * KM_PER_MILE
    else:
        return {"error": f"Unsupported conversion: {from_unit} -> {to_unit}"}

    return {
        "original_value": value,
        "original_unit": from_unit,
        "converted_value": round(converted, 4),
        "converted_unit": to_unit,
    }


# ============================================================
# PIPELINE
# ============================================================

TOOLS_BY_NAME = {
    "convert_temperature": convert_temperature,
    "convert_distance": convert_distance,
}

def main():
    print("Initializing Unit Converter Toolkit (Multiple Tools)...")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        api_key=API_KEY,
    )

    llm_with_tools = llm.bind_tools(list(TOOLS_BY_NAME.values()))

    print("Both tools bound to model.\n")

    print("Unit Converter Toolkit (Temperature + Distance)")

    test_queries = [
        "Convert 100 km to miles",
        "Convert 25 celsius to fahrenheit",
        "What is 68 fahrenheit in celsius?",
        "Convert 5 miles to kilometers",
    ]

    for i, user_query in enumerate(test_queries, 1):
        print(f"\nTEST {i}: {user_query}")

        print(f"\nUser Query: {user_query}")

        try:
            print("\nStep 1: Model suggests tool call...")
            messages = [HumanMessage(content=user_query)]
            response = llm_with_tools.invoke(messages)

            print(f"Tool calls suggested: {len(response.tool_calls)}")
            for tc in response.tool_calls:
                print(f"- {tc['name']}({tc['args']})")

            for step_num in range(5):
                if not response.tool_calls:
                    break
                print("\nStep 2: Manually executing tool...")
                messages.append(response)
                for tc in response.tool_calls:
                    tool_fn = TOOLS_BY_NAME.get(tc["name"])
                    if tool_fn is None:
                        result = {"error": f"Unknown tool: {tc['name']}"}
                        print(f"Unknown tool: {tc['name']}")
                    else:
                        result = tool_fn.invoke(tc["args"])
                        print(f"Tool result: {json.dumps(result, indent=2)}")
                    messages.append(
                        ToolMessage(content=json.dumps(result), tool_call_id=tc["id"])
                    )

                print("\nStep 3: Model generates final answer...")
                response = (llm_with_tools if step_num < 4 else llm).invoke(messages)

            print("\nFINAL ANSWER:")
            print((response.content or "").strip())
        except Exception as e:
            print(f"\nError: {e}")

    print("\nAll tests completed!")

    print("\nDone!")


if __name__ == "__main__":
    main()
