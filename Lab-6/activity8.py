import json
import os

from pydantic import BaseModel, Field, field_validator
from langchain_groq import ChatGroq
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage, ToolMessage

API_KEY = os.environ.get("GOGROQ_API_KEY", "")

# ============================================================
# PYDANTIC INPUT SCHEMAS
# ============================================================

class BMIInput(BaseModel):
    """Input schema for BMI calculation."""
    weight_kg: float = Field(gt=0, description="Weight in kilograms (must be positive)")
    height_cm: float = Field(gt=0, description="Height in centimeters (must be positive)")


class CalorieInput(BaseModel):
    """Input schema for daily calorie calculation."""
    weight_kg: float = Field(gt=0, description="Weight in kilograms (must be positive)")
    height_cm: float = Field(gt=0, description="Height in centimeters (must be positive)")
    age: int = Field(ge=10, le=100, description="Age in years (10-100)")
    activity_level: str = Field(
        description="Activity level: sedentary, light, moderate, active, very_active"
    )

    @field_validator("activity_level")
    @classmethod
    def validate_activity(cls, v):
        aliases = {
            "moderately active": "moderate",
            "lightly active": "light",
            "very active": "very_active",
            "extra active": "very_active",
        }
        normalized = aliases.get(v.lower().strip(), v.lower().strip())
        valid = ["sedentary", "light", "moderate", "active", "very_active"]
        if normalized not in valid:
            raise ValueError(f"Activity level must be one of: {valid}")
        return normalized


# ============================================================
# CALCULATION FUNCTIONS
# ============================================================

def calculate_bmi(weight_kg: float, height_cm: float) -> dict:
    """
    Calculate BMI (Body Mass Index).

    Formula: BMI = weight_kg / (height_m)^2
    """
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal weight"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"

    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "bmi": round(bmi, 1),
        "category": category,
        "healthy_range": "18.5 - 24.9",
    }


def calculate_daily_calories(weight_kg: float, height_cm: float, age: int, activity_level: str) -> dict:
    """
    Calculate daily calorie needs using Mifflin-St Jeor equation.

    BMR = 10*weight + 6.25*height_cm - 5*age + s
    where s = +5 for male, -161 for female (we'll use male as default)
    """
    activity_level = activity_level.lower().strip()

    bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5

    activity_multipliers = {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "active": 1.725,
        "very_active": 1.9,
    }

    multiplier = activity_multipliers.get(activity_level, 1.2)
    daily_calories = bmr * multiplier

    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "age": age,
        "activity_level": activity_level,
        "bmr": round(bmr),
        "daily_calories": round(daily_calories),
        "note": "Mifflin-St Jeor equation (male). For female, subtract ~166 from BMR.",
    }


# ============================================================
# STRUCTURED TOOLS
# ============================================================

bmi_tool = StructuredTool.from_function(
    func=calculate_bmi,
    name="calculate_bmi",
    description="Calculate BMI (Body Mass Index) from weight and height. Returns BMI value and weight category.",
    args_schema=BMIInput,
)

calorie_tool = StructuredTool.from_function(
    func=calculate_daily_calories,
    name="calculate_daily_calories",
    description="Calculate daily calorie needs using Mifflin-St Jeor equation. Requires weight, height, age, and activity level.",
    args_schema=CalorieInput,
)


# ============================================================
# HEALTH TOOLKIT CLASS
# ============================================================

class HealthToolkit:
    """
    Toolkit grouping health-related tools.
    Provides a get_tools() method to easily bind all tools to a model.
    """

    def __init__(self):
        self.tools = [bmi_tool, calorie_tool]

    def get_tools(self):
        """Return list of all tools in the toolkit."""
        return self.tools

    def get_tool_names(self):
        """Return list of tool names."""
        return [tool.name for tool in self.tools]


# ============================================================
# PIPELINE
# ============================================================

def run_health_assessment(user_query: str):
    """Run the health metrics assessment flow."""
    print(f"\nUser Query: {user_query}")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.1,
        api_key=API_KEY,
    )

    toolkit = HealthToolkit()
    tools_by_name = {t.name: t for t in toolkit.get_tools()}
    llm_with_tools = llm.bind_tools(toolkit.get_tools())

    print(f"\nToolkit loaded with tools: {toolkit.get_tool_names()}")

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
                tool_fn = tools_by_name.get(tc["name"])

                if tool_fn is None:
                    result = {"error": f"Unknown tool: {tc['name']}"}
                else:
                    try:
                        result = tool_fn.invoke(tc["args"])
                    except Exception as e:
                        result = {"error": str(e)}

                label = "BMI" if tc["name"] == "calculate_bmi" else "Calories"
                print(f"{label}: {json.dumps(result)}")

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
                "Provide a concise combined health assessment from these results."
            )
            final_text = (
                llm.invoke([HumanMessage(content=summary_prompt)]).content or ""
            ).strip()

        print("\nFINAL HEALTH ASSESSMENT")
        print(final_text)

        return response

    except Exception as e:
        print(f"\nError: {e}")
        return None


def demonstrate_toolkit():
    """Demonstrate toolkit functionality directly."""
    print("\nHEALTH TOOLKIT DEMONSTRATION")

    toolkit = HealthToolkit()
    print(f"\nTools in toolkit: {toolkit.get_tool_names()}")

    print("\nManual BMI Calculation:")
    bmi_result = bmi_tool.invoke({"weight_kg": 70, "height_cm": 175})
    print(json.dumps(bmi_result, indent=2))

    print("\nManual Calorie Calculation:")
    calorie_result = calorie_tool.invoke({
        "weight_kg": 70,
        "height_cm": 175,
        "age": 25,
        "activity_level": "moderate"
    })
    print(json.dumps(calorie_result, indent=2))


def main():
    print("Initializing Health Metrics Toolkit...")
    print("HealthToolkit with BMI + Calorie tools ready.\n")

    print("Health Metrics Toolkit (BMI + Daily Calories)")

    demonstrate_toolkit()

    try:
        user_query = input(
            "\nEnter query (or press Enter for default "
            "'I'm 70kg, 175cm tall, 25 years old, moderately active. "
            "What's my BMI and daily calorie need?'): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not user_query:
        user_query = (
            "I'm 70kg, 175cm tall, 25 years old, moderately active. "
            "What's my BMI and daily calorie need?"
        )

    run_health_assessment(user_query)

    print("\nDone!")


if __name__ == "__main__":
    main()
