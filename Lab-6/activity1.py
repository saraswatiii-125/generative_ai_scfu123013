import os
#!/usr/bin/env python3
"""
Lab 6 — Exercise 1: Order Status Lookup Tool
=============================================
Uses @tool decorator for simple order lookup, binds to model, answers natural language query.
"""

import json
import re

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

API_KEY = os.environ.get("GROQ_API_KEY", "")

# ============================================================
# MOCK ORDER DATABASE
# ============================================================

ORDER_DB = {
    "ORD-4521": {
        "status": "shipped",
        "carrier": "Delhivery",
        "tracking_number": "DLV89234567",
        "estimated_delivery": "2026-12-10",
        "last_update": "2026-12-08 14:30:00",
        "items": ["Wireless Headphones", "Phone Case"],
    },
    "ORD-7890": {
        "status": "delivered",
        "carrier": "Blue Dart",
        "tracking_number": "BDT44567890",
        "estimated_delivery": "2026-12-07",
        "last_update": "2026-12-07 10:15:00",
        "items": ["Laptop Stand"],
    },
    "ORD-1122": {
        "status": "processing",
        "carrier": None,
        "tracking_number": None,
        "estimated_delivery": "2026-12-12",
        "last_update": "2026-12-08 09:00:00",
        "items": ["Mechanical Keyboard", "Mouse Pad"],
    },
    "ORD-3344": {
        "status": "cancelled",
        "carrier": None,
        "tracking_number": None,
        "estimated_delivery": None,
        "last_update": "2026-12-05 16:45:00",
        "items": ["USB-C Hub"],
    },
}

# ============================================================
# TOOL DEFINITION
# ============================================================

@tool
def get_order_status(order_id: str) -> dict:
    """
    Look up the shipping status of an order given an order ID.

    Args:
        order_id: The order ID to look up (e.g., "ORD-4521")

    Returns:
        Dictionary with order status details or error message
    """
    order_id = order_id.strip().upper()

    if order_id not in ORDER_DB:
        return {"error": f"Order {order_id} not found in system"}

    order = ORDER_DB[order_id]
    return {
        "order_id": order_id,
        "status": order["status"],
        "carrier": order["carrier"],
        "tracking_number": order["tracking_number"],
        "estimated_delivery": order["estimated_delivery"],
        "last_update": order["last_update"],
        "items": order["items"],
    }

# ============================================================
# PIPELINE
# ============================================================

def extract_order_id(query: str) -> str:
    """Extract order ID from user query."""
    # Pattern to match ORD-XXXX format
    match = re.search(r'ORD-\d+', query.upper())
    if match:
        return match.group()
    return None

def main():
    print("Initializing Order Status Lookup Tool...")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        api_key=API_KEY,
    )

    # Bind tool to model
    llm_with_tools = llm.bind_tools([get_order_status])

    print("✅ Tool bound to model.\n")

    print("📦 Order Status Lookup Tool")

    # Default test query
    try:
        user_query = input("\nEnter query (or press Enter for default 'Where is my order ORD-4521?'): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not user_query:
        user_query = "Where is my order ORD-4521?"

    print(f"\n🔍 User Query: {user_query}")

    try:
        # Step 1: Get model's tool call suggestion
        print("\n🤖 Step 1: Model suggests tool call...")
        messages = [HumanMessage(content=user_query)]
        response = llm_with_tools.invoke(messages)

        print(f"   Tool calls suggested: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"   - {tc['name']}({tc['args']})")

        # Step 2 & 3: Execute suggested tools in a loop until final answer
        for step_num in range(5):
            if not response.tool_calls:
                break
            print("\n⚙️  Step 2: Manually executing tool...")
            messages.append(response)
            for tc in response.tool_calls:
                if tc["name"] == "get_order_status":
                    result = get_order_status.invoke(tc["args"])
                    print(f"   Tool result: {json.dumps(result, indent=2)}")
                    messages.append(
                        ToolMessage(content=json.dumps(result), tool_call_id=tc["id"])
                    )
            print("\n🤖 Step 3: Model generates final answer...")
            response = (llm_with_tools if step_num < 4 else llm).invoke(messages)

        print("\n✅ FINAL ANSWER")
        print((response.content or "").strip())
    except Exception as e:
        print(f"\n❌ Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()