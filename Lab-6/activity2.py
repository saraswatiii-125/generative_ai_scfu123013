import os
import json

from pydantic import BaseModel, Field, field_validator
from langchain_groq import ChatGroq
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage, ToolMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# PYDANTIC ARGS SCHEMA WITH STRICT VALIDATION
# ============================================================

class EMIInput(BaseModel):
    """Input schema for EMI calculation with strict validation."""
    principal: float = Field(
        gt=0,
        description="Loan principal amount (must be positive)"
    )
    annual_rate: float = Field(
        ge=0, le=30,
        description="Annual interest rate as percentage (0-30)"
    )
    tenure_months: int = Field(
        gt=0,
        description="Loan tenure in months (must be positive)"
    )

    @field_validator('principal')
    @classmethod
    def validate_principal(cls, v):
        if v <= 0:
            raise ValueError("Principal must be greater than 0")
        return v

    @field_validator('annual_rate')
    @classmethod
    def validate_rate(cls, v):
        if v < 0 or v > 30:
            raise ValueError("Annual interest rate must be between 0 and 30")
        return v

    @field_validator('tenure_months')
    @classmethod
    def validate_tenure(cls, v):
        if v <= 0:
            raise ValueError("Tenure must be greater than 0 months")
        return v


# ============================================================
# EMI CALCULATION FUNCTION
# ============================================================

def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> dict:
    """
    Calculate monthly EMI for a loan.

    Formula: EMI = P * r * (1+r)^n / ((1+r)^n - 1)
    where r = monthly interest rate = annual_rate / (12 * 100)
          n = tenure in months
    """
    # Convert annual rate to monthly rate
    monthly_rate = annual_rate / (12 * 100)

    # EMI formula
    if monthly_rate == 0:
        emi = principal / tenure_months
    else:
        emi = principal * monthly_rate * (1 + monthly_rate) ** tenure_months / \
              ((1 + monthly_rate) ** tenure_months - 1)

    total_payment = emi * tenure_months
    total_interest = total_payment - principal

    return {
        "principal": principal,
        "annual_rate": annual_rate,
        "tenure_months": tenure_months,
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
        "monthly_rate_percent": round(monthly_rate * 100, 4),
    }


# ============================================================
# STRUCTURED TOOL
# ============================================================

emi_tool = StructuredTool.from_function(
    func=calculate_emi,
    name="calculate_emi",
    description="Calculate monthly EMI (equated monthly installment) for a loan given principal, annual interest rate, and tenure in months.",
    args_schema=EMIInput,
)


# ============================================================
# PIPELINE
# ============================================================

def main():
    print("Initializing Loan EMI Calculator Tool...")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        api_key=API_KEY,
    )

    # Bind tool to model
    llm_with_tools = llm.bind_tools([emi_tool])

    print(" StructuredTool bound to model.\n")

    print(" Loan EMI Calculator Tool")

    # Default test query
    try:
        user_query = input("\nEnter query (or press Enter for default 'What's my EMI for a 5 lakh loan at 9% for 24 months?'): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not user_query:
        user_query = "What's my EMI for a 5 lakh loan at 9% for 24 months?"

    print(f"\n User Query: {user_query}")

    try:
        # Step 1: Get model's tool call suggestion
        print("\n Step 1: Model suggests tool call...")
        messages = [HumanMessage(content=user_query)]
        response = llm_with_tools.invoke(messages)

        print(f"   Tool calls suggested: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"   - {tc['name']}({tc['args']})")

        # Step 2 & 3: Execute suggested tools in a loop until final answer
        for step_num in range(5):
            if not response.tool_calls:
                break
            print("\n  Step 2: Manually executing tool...")
            messages.append(response)
            for tc in response.tool_calls:
                if tc["name"] == "calculate_emi":
                    try:
                        result = emi_tool.invoke(tc["args"])
                        print(f"   Tool result: {json.dumps(result, indent=2)}")
                    except Exception as e:
                        result = {"error": str(e)}
                        print(f"   Tool error: {e}")
                    messages.append(
                        ToolMessage(content=json.dumps(result), tool_call_id=tc["id"])
                    )

            print("\n Step 3: Model generates final answer...")
            response = (llm_with_tools if step_num < 4 else llm).invoke(messages)

        print("\n FINAL ANSWER")
        print((response.content or "").strip())
    except Exception as e:
        print(f"\n Error: {e}")

    # Also demonstrate manual call
    print("\n MANUAL TOOL CALL DEMONSTRATION")

    # Manual call with same inputs
    manual_args = {"principal": 500000, "annual_rate": 9, "tenure_months": 24}
    print(f"\nManual call: calculate_emi({manual_args})")
    manual_result = emi_tool.invoke(manual_args)
    print(f"Manual result: {json.dumps(manual_result, indent=2)}")

    # Test validation errors
    print("\n VALIDATION TESTS:")
    test_cases = [
        {"principal": -1000, "annual_rate": 9, "tenure_months": 24, "desc": "Negative principal"},
        {"principal": 500000, "annual_rate": 35, "tenure_months": 24, "desc": "Rate > 30"},
        {"principal": 500000, "annual_rate": 9, "tenure_months": 0, "desc": "Zero tenure"},
    ]

    for case in test_cases:
        desc = case.pop("desc")
        try:
            result = emi_tool.invoke(case)
            print(f"   {desc}: Should have failed but got: {result}")
        except Exception as e:
            print(f"   {desc}: Correctly rejected - {type(e).__name__}")

    print("\nDone!")

if __name__ == "__main__":
    main()