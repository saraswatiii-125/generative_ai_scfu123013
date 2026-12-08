import os
import json
import asyncio
from typing import Type, Optional, Dict, Any

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.callbacks import CallbackManagerForToolRun, AsyncCallbackManagerForToolRun

API_KEY = os.environ.get("GROQ_API_KEY", "")

# MOCK PRODUCT INVENTORY

PRODUCT_INVENTORY = {
    "P1023": {"name": "Wireless Earbuds Pro", "stock": 42, "warehouse": "Mumbai"},
    "P2048": {"name": "Smart Watch Series 5", "stock": 15, "warehouse": "Delhi"},
    "P3072": {"name": "USB-C Hub 7-in-1", "stock": 0, "warehouse": "Bangalore"},
    "P4096": {"name": "Mechanical Keyboard RGB", "stock": 8, "warehouse": "Chennai"},
    "P5120": {"name": "Portable SSD 1TB", "stock": 27, "warehouse": "Hyderabad"},
}


# PYDANTIC INPUT SCHEMA

class StockCheckInput(BaseModel):
    """Input for stock checker."""
    product_id: str = Field(description="Product ID to check (e.g., P1023)")


# BASE TOOL SUBCLASS WITH SYNC AND ASYNC

class ProductStockChecker(BaseTool):
    """
    Tool for checking product stock availability.
    Implements both synchronous (_run) and asynchronous (_arun) methods.
    """
    name: str = "check_product_stock"
    description: str = "Check whether a product is in stock given a product ID. Returns stock count, product name, and warehouse location."
    args_schema: Type[BaseModel] = StockCheckInput

    def _lookup_stock(self, product_id: str) -> Dict[str, Any]:
        product_id = product_id.strip().upper()

        if product_id not in PRODUCT_INVENTORY:
            return {
                "product_id": product_id,
                "in_stock": False,
                "error": f"Product {product_id} not found in inventory",
            }

        product = PRODUCT_INVENTORY[product_id]
        return {
            "product_id": product_id,
            "product_name": product["name"],
            "in_stock": product["stock"] > 0,
            "stock_count": product["stock"],
            "warehouse": product["warehouse"],
        }

    def _run(
        self,
        product_id: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        """Synchronous stock check."""
        return self._lookup_stock(product_id)

    async def _arun(
        self,
        product_id: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        """Asynchronous stock check."""
        await asyncio.sleep(0.1)
        return self._lookup_stock(product_id)


# PIPELINE

async def run_async_demo():
    """Demonstrate async usage."""
    print("\nASYNC DEMONSTRATION")

    tool = ProductStockChecker()

    product_ids = ["P1023", "P2048", "P3072", "P4096", "P5120"]

    print(f"Checking stock for {len(product_ids)} products concurrently...")
    tasks = [tool.ainvoke({"product_id": pid}) for pid in product_ids]
    results = await asyncio.gather(*tasks)

    print(f"\n{'Product ID':<10} {'Name':<25} {'Stock':<8} {'Warehouse':<12} {'Status'}")
    print("-" * 70)

    for result in results:
        if "error" in result:
            status = "NOT FOUND"
        elif result["in_stock"]:
            status = "IN STOCK"
        else:
            status = "OUT OF STOCK"

        print(
            f"{result['product_id']:<10} "
            f"{result.get('product_name', 'N/A'):<25} "
            f"{result.get('stock_count', 0):<8} "
            f"{result.get('warehouse', 'N/A'):<12} "
            f"{status}"
        )

    return results


def run_sync_demo():
    """Demonstrate sync usage."""
    print("\nSYNC DEMONSTRATION")

    tool = ProductStockChecker()

    test_products = ["P1023", "P3072", "P9999"]

    print("Individual sync calls:")

    for pid in test_products:
        result = tool.invoke({"product_id": pid})

        if "error" in result:
            print(f"  {pid}: {result['error']}")
        elif result["in_stock"]:
            print(
                f"  {pid}: {result['product_name']} - "
                f"{result['stock_count']} units at {result['warehouse']}"
            )
        else:
            print(
                f"  {pid}: {result['product_name']} - "
                f"OUT OF STOCK at {result['warehouse']}"
            )


def run_llm_bound_flow():
    """Run the LLM-bound flow for natural language query."""
    print("\nLLM-BOUND FLOW (bind_tools)")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        api_key=API_KEY,
    )

    stock_tool = ProductStockChecker()
    llm_with_tools = llm.bind_tools([stock_tool])

    try:
        user_query = input(
            "\nEnter query (or press Enter for default 'Is product P1023 in stock?'): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not user_query:
        user_query = "Is product P1023 in stock?"

    print(f"\nUser Query: {user_query}")

    try:
        print("\nStep 1: Model suggests tool call...")

        messages = [HumanMessage(content=user_query)]
        response = llm_with_tools.invoke(messages)

        print(f"Tool calls: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"- {tc['name']}({tc['args']})")

        for step_num in range(5):
            if not response.tool_calls:
                break

            print("\nStep 2: Executing tool...")
            messages.append(response)
            for tc in response.tool_calls:
                if tc["name"] == "check_product_stock":
                    result = stock_tool.invoke(tc["args"])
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
    except Exception as e:
        print(f"\nError: {e}")


def main():
    print("Initializing Async Product Stock Checker (BaseTool)...")

    print("BaseTool with sync and async implementations ready.")

    print("Async Product Stock Checker (BaseTool)")

    run_sync_demo()

    asyncio.run(run_async_demo())

    run_llm_bound_flow()

    print("\nDone!")


if __name__ == "__main__":
    main()