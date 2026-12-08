import os
import sys
import time
from typing import List, Literal, Optional

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# PYDANTIC MODELS
# ============================================================

class GoalDetails(BaseModel):
    """Step 1: Extracted fitness goal details."""
    goal_type: Literal["strength", "hypertrophy", "endurance", "weight_loss", "mobility", "general_fitness"] = Field(description="Primary fitness goal")
    fitness_level: Literal["beginner", "intermediate", "advanced"] = Field(description="Current fitness level")
    days_available: int = Field(description="Number of days per week available for training")
    equipment_access: Literal["none", "minimal", "dumbbells", "full_gym", "home_gym"] = Field(description="Equipment available")

class DayPlan(BaseModel):
    """Single day in weekly plan."""
    day: str = Field(description="Day name (Monday, Tuesday, etc.)")
    focus: str = Field(description="Training focus for the day")
    exercises: List[str] = Field(description="List of exercises with sets/reps")
    duration_minutes: int = Field(description="Estimated workout duration")
    notes: Optional[str] = Field(default=None, description="Optional coaching notes")

class WeeklyPlan(BaseModel):
    """Step 2: Complete weekly workout plan."""
    weekly_schedule: List[DayPlan] = Field(description="Day-by-day plan for the week")
    progression_notes: str = Field(description="How to progress week over week")
    recovery_guidelines: str = Field(description="Rest, sleep, nutrition reminders")

# ============================================================
# PROMPT TEMPLATES
# ============================================================

# Step 1: PromptTemplate + PydanticOutputParser
step1_parser = PydanticOutputParser(pydantic_object=GoalDetails)

step1_prompt = PromptTemplate(
    template="""Extract fitness goal details from the free-form description.

{format_instructions}

Fitness Goal Description:
{fitness_goal_text}

Days per week available: {days_per_week}""",
    input_variables=["fitness_goal_text", "days_per_week"],
    partial_variables={"format_instructions": step1_parser.get_format_instructions()},
)

# Step 2: ChatPromptTemplate + PydanticOutputParser
step2_parser = PydanticOutputParser(pydantic_object=WeeklyPlan)

step2_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a certified personal trainer.
Generate a structured weekly workout plan using ONLY the extracted goal details.
Follow ACSM guidelines and progressive overload principles.

Constraints:
- Match the exact days_available from goal details
- Equipment must match equipment_access level
- Volume/intensity appropriate for fitness_level
- Each day: 3-6 exercises, realistic duration
- Include warm-up and cool-down implicitly"""),
    ("human", "Goal Details:\n{goal_details}\n\n{format_instructions}"),
]).partial(format_instructions=step2_parser.get_format_instructions())

# ============================================================
# PIPELINE
# ============================================================

def build_pipeline():
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        api_key=API_KEY,
    )

    step1_chain = step1_prompt | llm | step1_parser
    step2_chain = step2_prompt | llm | step2_parser

    return step1_chain, step2_chain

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
    print("Initializing Workout Goal → Weekly Plan Pipeline (LangChain)...")

    step1_chain, step2_chain = build_pipeline()
    print(" Pipeline ready.\n")

    print(" Workout Goal → Weekly Plan Pipeline")

    try:
        fitness_goal_text = read_input("\nEnter fitness goal description: ")
    except (EOFError, KeyboardInterrupt):
        return

    if not fitness_goal_text:
        return

    try:
        days_per_week = input("\nDays per week available (number): ").strip()
        days_per_week_int = int(days_per_week)
        if not 1 <= days_per_week_int <= 7:
            print("Days per week must be between 1 and 7.")
            return
    except (EOFError, KeyboardInterrupt):
        return
    except ValueError:
        print("Must be a number.")
        return

    print("\n Running pipeline...")

    try:
        # Step 1
        print("\n Step 1: Extract Goal Details (PromptTemplate + PydanticOutputParser)")
        goal_details = step1_chain.invoke({
            "fitness_goal_text": fitness_goal_text,
            "days_per_week": days_per_week_int
        })
        print(f"   Goal Type: {goal_details.goal_type}")
        print(f"   Fitness Level: {goal_details.fitness_level}")
        print(f"   Days Available: {goal_details.days_available}")
        print(f"   Equipment Access: {goal_details.equipment_access}")

        # Step 2
        print("\n Step 2: Generate Weekly Plan (ChatPromptTemplate + PydanticOutputParser)")
        weekly_plan = step2_chain.invoke({"goal_details": goal_details.model_dump_json()})

        print()
        print(" WEEKLY WORKOUT PLAN")

        for day in weekly_plan.weekly_schedule:
            print(f"\n{day.day.upper()} — {day.focus} ({day.duration_minutes} min)")
            for ex in day.exercises:
                print(f"  • {ex}")
            if day.notes:
                print(f"   {day.notes}")

        print(f"\n PROGRESSION: {weekly_plan.progression_notes}")
        print(f" RECOVERY: {weekly_plan.recovery_guidelines}")

    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()