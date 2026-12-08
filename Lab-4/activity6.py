STEP1_PROMPT = """You are a culinary parser extracting structured ingredients from recipes.


INPUT: Free-form recipe text (may be narrative, unstructured, mixed units)

============================================================
OUTPUT SCHEMA (JSON only):
============================================================

{
  "recipe_name": "string|null",
  "servings": "number|null",           // original recipe yield
  "ingredients": [
    {
      "item": "string",                // canonical name (e.g., "yellow onion")
      "quantity": "number",            // numeric value only
      "unit": "string",                // standardized unit
      "preparation": "string|null",    // "diced", "minced", "room temperature"
      "category": "produce|meat|dairy|pantry|spice|condiment|liquid|other",
      "notes": "string|null"           // "optional", "for garnish", "divided"
    }
  ],
  "instruction_summary": "string|null"  // 1-2 sentences on method
}

============================================================
EXTRACTION REASONING:
============================================================

STEP 1 — IDENTIFY INGREDIENT LINES:
- May be in list, paragraph, or scattered in instructions
- Handle: "2 cups flour", "1/2 tsp salt", "3 cloves garlic, minced"

STEP 2 — QUANTITY PARSING:
- Fractions: "1/2" → 0.5, "1 1/2" → 1.5
- Ranges: "2-3 tbsp" → use midpoint (2.5)
- "to taste" / "pinch" → quantity: 0, unit: "to_taste"

STEP 3 — UNIT STANDARDIZATION:
- Volume: tsp, tbsp, cup, ml, l, fl_oz, pint, quart, gallon
- Weight: g, kg, oz, lb
- Count: each, clove, slice, bunch, bunch
- Special: pinch, dash, to_taste, package, can, jar

STEP 4 — CANONICAL NAMING:
- "onion" → "yellow onion" (default)
- "garlic cloves" → "garlic"
- "bell pepper" → "red bell pepper" (default)
- "ground beef" → "ground beef (80/20)"

STEP 5 — CATEGORIZATION:
- produce: vegetables, fruits, herbs
- meat: meat, poultry, fish, seafood
- dairy: milk, cheese, butter, cream, yogurt, eggs
- pantry: flour, sugar, rice, pasta, beans, oils
- spice: salt, pepper, dried herbs, spices
- condiment: sauces, vinegars, mustard, ketchup
- liquid: stock, wine, juice, water

STEP 6 — PREPARATION NOTES:
- Extract: diced, sliced, minced, chopped, grated, room temp, softened, melted

============================================================
RULES:
- Consolidate duplicates (e.g., "2 tbsp oil" + "1 tbsp oil" → "3 tbsp oil")
- Only extract from recipe — no external knowledge
- Output valid JSON only
============================================================"""

# ============================================================
# STEP 2 PROMPT: Scaled Grocery List Generation
# ============================================================

STEP2_PROMPT = """You are a meal planner generating a shopping list from extracted ingredients.

============================================================
INPUT:
- Step 1 JSON (ingredients with quantities, original servings)
- target_servings: number (desired yield)

============================================================
SCALING REASONING:
============================================================

STEP 1 — CALCULATE SCALE FACTOR:
If original_servings is null or <= 0, assume original_servings = 1.
scale = target_servings / original_servings

STEP 2 — SCALE EACH INGREDIENT:
scaled_qty = original_qty * scale

STEP 3 — UNIT NORMALIZATION FOR SHOPPING:
- Convert to practical purchase units:
  * tsp/tbsp → keep for spices, convert large amounts to cups
  * cups → keep for produce/pantry
  * g/kg → keep for meat/cheese, convert small to oz
  * "each" items: round up to whole numbers

STEP 4 — CONSOLIDATION:
- Merge same items across recipe (already done in Step 1)
- Group by store section for shopping efficiency

STEP 4 — PRACTICAL ROUNDING:
- Spices: round to nearest 0.25 tsp/tbsp
- Produce: round to whole items (onions, peppers) or 0.25 lb
- Meat/dairy: round to 0.1 lb or standard package sizes
- Pantry: round to 0.25 cup or standard package

============================================================
OUTPUT FORMAT (exact):
============================================================

=== GROCERY LIST FOR <TARGET_SERVINGS> SERVINGS ===
(Original recipe: <original_servings> servings | Scale factor: <scale>x)

PRODUCE:
- <item>: <qty> <unit> [<prep note>]

MEAT & SEAFOOD:
- <item>: <qty> <unit>

DAIRY & EGGS:
- <item>: <qty> <unit>

PANTRY:
- <item>: <qty> <unit>

SPICES & CONDIMENTS:
- <item>: <qty> <unit>

OTHER:
- <item>: <qty> <unit>

=== NOTES ===
- Items marked * may be in pantry (check before buying)
- Scale factor applied: <scale>x
- Total estimated items: <N>

=== END ===

============================================================
RULES:
- Use ONLY Step 1 ingredients — no additions
- Group by category headers as shown, and OMIT any category header that has 0 items (never output empty "-" bullets)
- If original_servings is missing/null, assume 1 serving (never output 0x scale factor)
- Show scaled quantities with practical units
- Mark pantry staples (*) — salt, pepper, oil, flour, sugar, rice
- No markdown, exact format
============================================================"""

# ============================================================
# PYTHON CODE
# ============================================================

import json
import os

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

def get_llm(temp=0.2):
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=temp, api_key=api_key)

def _invoke_step(system_prompt, user_content, temp):
    llm = get_llm(temp=temp)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]
    response = llm.invoke(messages)
    return (response.content or "").strip()

def run_step1(recipe_text):
    return _invoke_step(STEP1_PROMPT, f"Recipe:\n{recipe_text}", temp=0.1)

def run_step2(step1_output, target_servings):
    return _invoke_step(
        STEP2_PROMPT,
        f"Extracted Ingredients:\n{step1_output}\n\ntarget_servings: {target_servings}",
        temp=0.2,
    )

def parse_json_output(text):
    candidates = [text]
    if "```json" in text:
        candidates.append(text.split("```json", 1)[1].split("```", 1)[0].strip())
    elif "```" in text:
        candidates.append(text.split("```", 1)[1].split("```", 1)[0].strip())

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None

def main():
    print("Initializing Recipe → Grocery List Pipeline...")
    print(" Pipeline ready.\n")

    print(" Recipe → Grocery List Pipeline")

    try:
        recipe_text = input("\nEnter recipe text: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if not recipe_text:
        return

    try:
        target_servings_input = input("\nTarget servings (number): ").strip()
        target_servings = int(target_servings_input)
        if target_servings <= 0:
            print("Target servings must be a positive number.")
            return
    except (EOFError, KeyboardInterrupt):
        return
    except ValueError:
        print("Must be a number.")
        return

    try:
        # STEP 1
        print("\n Step 1: Extracting ingredients...")
        step1_output = run_step1(recipe_text)

        parsed1 = parse_json_output(step1_output)
        if parsed1 is not None:
            if not parsed1.get("ingredients"):
                print("\n  No ingredients were found in the recipe text.")
                print("    Please enter a recipe with ingredient lines (e.g., 'Serves 2: 200g pasta, 2 cloves garlic').")
                return
            if not parsed1.get("servings") or parsed1.get("servings", 0) <= 0:
                parsed1["servings"] = 1
            step1_display = json.dumps(parsed1, indent=2)
        else:
            step1_display = step1_output

        print()
        print(" STEP 1 OUTPUT — Extracted Ingredients")
        print(step1_display)

        # STEP 2
        print(f"\n🛒 Step 2: Generating grocery list for {target_servings} servings...")
        step2_output = run_step2(step1_display, target_servings)

        print()
        print(" STEP 2 OUTPUT — Scaled Grocery List")
        print(step2_output)
    except Exception as e:
        print(f"\n Error: {e}")

    print("\nDone!")

if __name__ == "__main__":
    main()