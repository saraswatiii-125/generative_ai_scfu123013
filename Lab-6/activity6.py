import os
import json

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage, ToolMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")


# ============================================================
# PYDANTIC ARGS SCHEMA
# ============================================================

class SplitInput(BaseModel):
    """Input schema for expense splitting with strict validation."""
    total_amount: float = Field(
        gt=0,
        description="Total bill amount to split (must be positive)"
    )
    num_people: int = Field(
        gt=0,
        description="Number of people to split between (must be positive)"
    )


# ============================================================
# SPLIT CALCULATION FUNCTION
# ============================================================

def split_expense(total_amount: float, num_people: int) -> dict:
    """
    Split a total bill amount equally among a given number of people.

    Args:
        total_amount: Total bill amount
        num_people: Number of people to split between

    Returns:
        Dictionary with per-person amount and details
    """
    if total_amount <= 0:
        raise ValueError("Total amount must be greater than 0")
    if num_people <= 0:
        raise ValueError("Number of people must be greater than 0")

    per_person = total_amount / num_people

    return {
        "total_amount": total_amount,
        "num_people": num_people,
        "per_person": round(per_person, 2),
        "exact_per_person": per_person,
        "currency": "₹",
        "split_method": "equal",
    }


# ============================================================
# STRUCTURED TOOL
# ============================================================

split_tool = StructuredTool.from_function(
    func=split_expense,
    name="split_expense",
    description="Split a total bill amount equally among a given number of people. Returns the amount each person owes.",
    args_schema=SplitInput,
)


# ============================================================
# PIPELINE
# ============================================================

def run_manual_call(total_amount: float, num_people: int):
    """Run the tool manually (without LLM)."""
    print(f"\nMANUAL CALL: split_expense({total_amount}, {num_people})")
    result = split_tool.invoke({"total_amount": total_amount, "num_people": num_people})
    print(f"Result: {json.dumps(result, indent=2)}")
    return result


def run_llm_bound_flow(user_query: str):
    """Run the LLM-bound flow for natural language query."""
    print("\nLLM-BOUND FLOW")
    print(f"User Query: {user_query}")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        api_key=API_KEY,
    )

    llm_with_tools = llm.bind_tools([split_tool])

    try:
        print("\nStep 1: Model suggests tool call...")
        messages = [HumanMessage(content=user_query)]
        response = llm_with_tools.invoke(messages)

        print(f"Tool calls: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"- {tc['name']}({tc['args']})")

        tool_results = []
        for step_num in range(5):
            if not response.tool_calls:
                break

            print("\nStep 2: Executing tool...")
            messages.append(response)
            for tc in response.tool_calls:
                if tc["name"] == "split_expense":
                    result = split_tool.invoke(tc["args"])
                    tool_results.append(result)
                    print(f"Result: {json.dumps(result, indent=2)}")
                else:
                    result = {"error": f"Unknown tool: {tc['name']}"}
                messages.append(
                    ToolMessage(
                        content=json.dumps(result),
                        tool_call_id=tc["id"]
                    )
                )

            print("\nStep 3: Model generates final answer...")
            response = (llm_with_tools if step_num < 4 else llm).invoke(messages)

        print("\nFINAL ANSWER")
        print((response.content or "").strip())

        return tool_results[0] if tool_results else None
    except Exception as e:
        print(f"\nError: {e}")
        return None


def compare_results(manual_result: dict, bound_result: dict):
    """Compare manual and bound-flow results."""
    print("\nRESULT COMPARISON")

    if manual_result is None or bound_result is None:
        print("Cannot compare - missing results")
        return

    match = True

    for key in ["total_amount", "num_people", "per_person"]:
        if key in manual_result and key in bound_result:
            if manual_result[key] != bound_result[key]:
                print(
                    f"MISMATCH: {key} - Manual: {manual_result[key]}, "
                    f"Bound: {bound_result[key]}"
                )
                match = False
            else:
                print(f"MATCH: {key} = {manual_result[key]}")

    if match:
        print("\nRESULTS MATCH! Manual and bound-flow give identical results.")
    else:
        print("\nRESULTS DIFFER!")


def main():
    print("Initializing Expense Splitter Tool...")

    print("StructuredTool with strict validation ready.\n")

    print("Expense Splitter Tool")

    default_total = 2400
    default_people = 4
    default_query = "Split ₹2400 between 4 friends"

    print(f"\nDefault test: {default_query}")

    print("\n1. MANUAL TOOL CALL")

    manual_result = run_manual_call(default_total, default_people)

    print("\n2. LLM-BOUND FLOW")

    try:
        user_query = input("\nEnter query (or press Enter for default): ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not user_query:
        user_query = default_query

    bound_result = run_llm_bound_flow(user_query)

    compare_results(manual_result, bound_result)

    print("\nVALIDATION TESTS")

    test_cases = [
        {"total_amount": -100, "num_people": 4, "desc": "Negative amount"},
        {"total_amount": 1000, "num_people": 0, "desc": "Zero people"},
        {"total_amount": 1000, "num_people": -2, "desc": "Negative people"},
    ]

    for case in test_cases:
        test_data = {k: v for k, v in case.items() if k != "desc"}
        desc = case["desc"]

        try:
            result = split_tool.invoke(test_data)
            print(f"{desc}: Should have failed but got: {result}")
        except Exception as e:
            print(f"{desc}: Correctly rejected - {type(e).__name__}")

    print("\nDone!")


if __name__ == "__main__":
    main()

