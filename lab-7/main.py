"""Initialize and print the lab's inventory and transaction data frames."""

from typing import Any
import json
import re

import duckdb
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

from inventory_utils import (
    create_inventory_dataframe,
    create_transaction_dataframe,
)
import tools
import utils

def create_duckdb_with_views(
    inventory_df: pd.DataFrame,
    transaction_df: pd.DataFrame,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection with both data frames registered."""
    con = duckdb.connect()
    con.register("inventory_df", inventory_df)
    con.register("transaction_df", transaction_df)
    return con

def execute_plan_tools_only(
    plan: dict[str, Any],
    inventory_df: pd.DataFrame,
    transaction_df: pd.DataFrame,
    return_updated_frames: bool = True,
    stop_on_failed_validation: bool = True  # <-- new flag
) -> dict[str, Any]:
    """
    Executes a plan based ONLY on tools (no SQL visible in the plan).
    - Runs tools step by step and stores results in the context.
    - Performs validations using tools.
    - Write tools return updated DataFrames and the executor applies them automatically.
    - If stop_on_failed_validation=True, execution halts at the first failed validation.
    """
    con = create_duckdb_with_views(inventory_df, transaction_df)
    ctx: dict[str, Any] = {
        "__con__": con,
        "__frames__": {"inventory_df": inventory_df.copy(), "transaction_df": transaction_df.copy()}
    }

    report: dict[str, Any] = {"ok": True, "steps": []}
    try:
        for step in plan.get("steps", []):
            step_number = step.get("step_number")
            description = step.get("description", "")

            # tools
            tool_error = None
            try:
                ran = tools.run_tools_for_step(step, ctx)
            except Exception as e:
                ran = {}
                tool_error = str(e)
                report["ok"] = False

            # validations
            validations = [tools.run_tool_validation(v, ctx) for v in step.get("validations", [])]
            step_ok = (tool_error is None) and all(v.get("ok", False) for v in validations)
            if not step_ok:
                report["ok"] = False

            # record the step
            report["steps"].append({
                "step_number": step_number,
                "description": description,
                "tools_run": list(ran.keys()),
                "tool_error": tool_error,
                "validations": validations,
            })

            # stop execution if a validation failed
            if stop_on_failed_validation and any(not v.get("ok", False) for v in validations):
                report["aborted"] = True
                report["abort_step"] = step_number
                report["abort_reason"] = "validation_failed"
                break

    finally:
        con.close()

    if return_updated_frames:
        report["updated_frames"] = {
            "inventory_df": ctx["__frames__"]["inventory_df"],
            "transaction_df": ctx["__frames__"]["transaction_df"],
        }

    return report

# =========================
# Planning spec (TOOLS-ONLY) and planning workflow
# =========================

# Shared planning spec: TOOLS ONLY (no raw SQL in the plan)
PLANNING_SPEC_TOOLS_ONLY = """
    You are a planning system for a sunglasses store. Produce a FULL, AUTONOMOUS plan using TOOLS ONLY.
    We will run this plan against two pandas DataFrames registered in DuckDB as views:
    - inventory_df(name, item_id, description, quantity_in_stock, price)
    - transaction_df(transaction_id, customer_name, transaction_summary, transaction_amount, balance_after_transaction)

    Customer intents include:
    - Purchase: "I want to buy 3 Aviators"
    - Return: "I'd like to return two Sport sunglasses"
    - Inquiry: "Do you have Mystique glasses?"
    - Browse: "Show me what's available"

    IMPORTANT: ALLOWED TOOLS ONLY (do NOT invent new tools)
    Tool catalog (names, exact args, outputs):
    1) get_inventory_data
    - args: { product_name?: string, item_id?: string }
    - returns: { rows: DataFrame, match_count: int, item: dict|null }
    - notes: Use this for product lookup (case-insensitive by name) or by item_id.
    2) get_transaction_data
    - args: { mode?: "last_balance" }
    - returns: { mode: string, last_txn_id: string|null, last_balance: number }
    3) compute_total
    - args: { qty: number, price: number }
    - returns: { amount: number }
    4) compute_refund
    - args: { qty: number, price: number }   # Refund is negative by design
    - returns: { amount: number }
    5) update_inventory
    - args: { item_id: string, delta?: number, quantity_new?: number }
    - returns: { inventory_df: DataFrame, updated: { item_id: string, quantity_in_stock: number } }
    - notes: For purchase use delta = -qty. For return use delta = +qty.
    6) append_transaction
    - args: { customer_name: string, summary: string, amount: number }
    - returns: { transaction_df: DataFrame, transaction: { ... } }
    7) assert_true
    - args: { value: any }                    # passes if truthy (non-null/non-zero/non-empty)
    - returns: { ok: boolean }
    8) assert_nonnegative_stock
    - args: { inventory_df: DataFrame, item_id: string }
    - returns: { ok: boolean, qty: number }

    STRICT RULES:
    1) Return VALID JSON ONLY with keys: reasoning, steps.
    2) Each step MUST contain:
    - "step_number": integer
    - "description": short human text
    - "tools": an array of tool calls in order. Each tool call is:
        {"use": "<tool_name>", "args": {...}, "result_key": "<context_key>"}
        * You MAY reference previous results using dotted paths starting with "context.", e.g., "context.prod.item.price".
        * Use *_from to resolve from context, e.g., {"price_from": "context.prod.item.price"}.
        * Use ONLY the tools listed above. Do NOT use names like assert_one, assert_gt, assert_contains, format_return_summary, lookup_product, propose_transaction, etc.
        * Strings like the transaction summary MUST be composed inline by you (e.g., "Return 2 Sport sunglasses").
    - "validations": array of tool validations:
        {"name": "...", "use_tool": "<tool_name>", "args": {...}}
        * Allowed validation tools: assert_true, assert_nonnegative_stock ONLY.
        * Examples:
            - product_found: assert_true with {"value_from": "context.prod.item"} (non-null)
            - nonnegative_stock_after_update: assert_nonnegative_stock with {"inventory_df_from": "context.__frames__.inventory_df", "item_id_from": "context.prod.item.item_id"}
    3) Do NOT include raw SQL in the plan. Tools run any needed SQL internally.
    4) For purchases/returns, include tool calls to:
    - Lookup product via get_inventory_data (case-insensitive by name)
    - (Purchase only) compute_total; (Return only) compute_refund
    - Create a clear summary STRING inline (e.g., "Purchase 3 Aviator sunglasses" / "Return 2 Sport sunglasses")
    - Update inventory via update_inventory (delta = -qty for purchases, +qty for returns)
    - Append the transaction via append_transaction (amount from compute_total/compute_refund)
    5) Use canonical arg names exactly as in the Tool catalog:
    - quantity -> use qty
    - unit_price -> use price
    - Do NOT add extra args like sign; compute_refund already returns negative amounts.

    OUTPUT JSON SHAPE:
    {
    "reasoning": "...",
    "steps": [
        {
        "step_number": 1,
        "description": "...",
        "tools": [ {"use": "...", "args": {...}, "result_key": "..."} ],
        "validations": [ {"name": "...", "use_tool": "...", "args": {...}} ]
        }
    ]
    }

    EXAMPLE (Return 2 Sport sunglasses for a walk-in):
    {
    "reasoning": "User requests a return of 2 Sport units. We'll lookup product, compute a negative refund, update stock (+2), and append a refund transaction.",
    "steps": [
        {
        "step_number": 1,
        "description": "Lookup product 'Sport' and capture item details",
        "tools": [
            {"use": "get_inventory_data", "args": {"product_name": "Sport"}, "result_key": "prod"}
        ],
        "validations": [
            {"name": "product_found", "use_tool": "assert_true", "args": {"value_from": "context.prod.item"}}
        ]
        },
        {
        "step_number": 2,
        "description": "Compute refund amount for qty=2",
        "tools": [
            {"use": "compute_refund", "args": {"qty": 2, "price_from": "context.prod.item.price"}, "result_key": "refund"}
        ],
        "validations": []
        },
        {
        "step_number": 3,
        "description": "Update inventory by adding returned quantity",
        "tools": [
            {"use": "update_inventory", "args": {"item_id_from": "context.prod.item.item_id", "delta": 2}, "result_key": "inv_after"}
        ],
        "validations": [
            {"name": "stock_nonnegative", "use_tool": "assert_nonnegative_stock",
            "args": {"inventory_df_from": "context.__frames__.inventory_df", "item_id_from": "context.prod.item.item_id"}}
        ]
        },
        {
        "step_number": 4,
        "description": "Append the refund transaction for a walk-in customer",
        "tools": [
            {"use": "append_transaction",
            "args": {
            "customer_name": "WALK_IN_CUSTOMER",
            "summary": "Return 2 Sport sunglasses",
            "amount_from": "context.refund.amount"
            },
            "result_key": "txn"}
        ],
        "validations": [
            {"name": "transaction_created", "use_tool": "assert_true",
            "args": {"value_from": "context.txn.transaction.transaction_id"}}
        ]
        }
    ]
    }
"""

def generate_plan(
    user_query: str,
    model: str = "gemini-3.5-flash-lite",
    client: genai.Client | None = None,
) -> dict[str, Any]:
    """Generate a tools-only plan as JSON using the Gemini API."""
    if client is None:
        load_dotenv()
        client = genai.Client()

    context = f"{PLANNING_SPEC_TOOLS_ONLY}\n\nCustomer query: {user_query}\nProduce the plan now."
    response = client.models.generate_content(
        model=model,
        contents=context,
        config=types.GenerateContentConfig(
            system_instruction="Return JSON only, following the TOOLS-ONLY planning spec.",
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response while generating the plan.")

    plan = json.loads(response.text)
    if not isinstance(plan, dict):
        raise ValueError("Gemini plan response must be a JSON object.")
    return plan

# =========================
# Reflection step (enforces the same TOOLS-ONLY spec)
# =========================
_ALLOWED_ESC = r'["\\/bfnrtu]'
def _repair_invalid_json_escapes(s: str) -> str:
    s = s.replace("\\'", "'")
    return re.sub(rf'\\(?!{_ALLOWED_ESC})', r'', s)

def _parse_json_or_repair(s: str) -> dict[str, Any]:
    try:
        return json.loads(s)
    except Exception:
        return json.loads(_repair_invalid_json_escapes(s))

def explain_execution_error(
    user_query: str,
    execution_report: dict[str, Any],
    model: str = "gemini-3.5-flash-lite",
    client: genai.Client | None = None,
) -> str:
    """Explain a failed plan execution in plain language using Gemini."""
    if client is None:
        load_dotenv()
        client = genai.Client()

    sys = (
        "You are a senior plan reviewer. Given a json with the report, "
        "explain in simple terms what went wrong and how to fix it."
    )
    user = (
        "Customer query:\n"
        f"{user_query}\n\n"
        "Execution report (JSON):\n"
        f"{json.dumps(execution_report, ensure_ascii=False, default=str)}\n\n"
        "Task: Explain in simple terms what went wrong and how to fix it."
    )
    response = client.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=sys,
            temperature=0.2,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty explanation for the execution error.")
    return response.text.strip()

def reflect_on_plan(
    user_query: str,
    draft_plan: dict[str, Any],
    model: str = "gemini-3.5-flash-lite",
    client: genai.Client | None = None,
) -> dict[str, Any]:
    """Review a draft plan and return a JSON critique and revised plan via Gemini."""
    if client is None:
        load_dotenv()
        client = genai.Client()

    sys = (
        "You are a senior plan reviewer. Return STRICT JSON with keys "
        "'critique' (string) and 'revised_plan' (object). The revised_plan MUST follow the TOOLS-ONLY spec."
    )
    user = (
        "TOOLS-ONLY PLANNING SPEC (enforce exactly):\n"
        f"{PLANNING_SPEC_TOOLS_ONLY}\n\n"
        "Customer query:\n"
        f"{user_query}\n\n"
        "Draft plan (JSON):\n"
        f"{json.dumps(draft_plan, ensure_ascii=False)}\n\n"
        "Task: Critique the draft against the spec and return a corrected 'revised_plan' if needed. "
        "Ensure valid JSON and that no raw SQL appears in the plan (only tool calls)."
    )
    response = client.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=sys,
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response while reviewing the plan.")

    data = _parse_json_or_repair(response.text)
    if "revised_plan" not in data or not isinstance(data["revised_plan"], dict):
        if "steps" in data:
            data = {"critique": "No explicit critique provided.", "revised_plan": data}
        else:
            data = {"critique": "Malformed reflection output; falling back to draft.", "revised_plan": draft_plan}
    return data


def demo_dataframes_and_duckdb() -> None:
    """Print the starting frames and a sample DuckDB query result."""
    inventory_df = create_inventory_dataframe()
    transaction_df = create_transaction_dataframe()
    utils.print_console(inventory_df, "Inventory DataFrame")
    print()
    utils.print_console(transaction_df, "Transaction DataFrame")

    con = create_duckdb_with_views(inventory_df, transaction_df)
    try:
        result = con.execute("SELECT * FROM inventory_df").df()
        print()
        utils.print_console(result, "DuckDB SELECT * FROM inventory_df")
    finally:
        con.close()


def demo_product_lookup_and_total() -> None:
    """Demonstrate a read tool followed by a calculation tool."""
    inventory_df = create_inventory_dataframe()
    transaction_df = create_transaction_dataframe()
    con = create_duckdb_with_views(inventory_df, transaction_df)
    try:
        product = tools.TOOL_REGISTRY["get_inventory_data"](
            con=con, product_name="Aviator"
        )
        utils.print_console(product, "Product Lookup")

        total = tools.TOOL_REGISTRY["compute_total"](
            qty=3, price=product["item"]["price"]
        )
        utils.print_console(total, "Purchase Total")
    finally:
        con.close()


def demo_valid_plan_execution() -> None:
    """Run a small valid plan through the tools-only executor."""
    plan = {
        "reasoning": "Check whether Aviator sunglasses are in the inventory.",
        "steps": [{
            "step_number": 1,
            "description": "Look up Aviator sunglasses",
            "tools": [{
                "use": "get_inventory_data",
                "args": {"product_name": "Aviator"},
                "result_key": "prod",
            }],
            "validations": [{
                "name": "product_found",
                "use_tool": "assert_true",
                "args": {"value_from": "context.prod.item"},
            }],
        }],
    }
    report = execute_plan_tools_only(
        plan, create_inventory_dataframe(), create_transaction_dataframe()
    )
    utils.print_console(report, "Valid Plan Execution")


def demo_plan_generation() -> None:
    """Ask Gemini to create a plan for a customer request."""
    query = "I'd like to return two Aviator sunglasses"
    plan = generate_plan(query)
    utils.print_console(json.dumps(plan, indent=2), "Generated Plan")


def demo_plan_reflection() -> None:
    """Ask Gemini to repair an intentionally flawed draft plan."""
    query = "I'd like to buy 2 Aviator sunglasses for a walk-in customer"
    flawed_plan = {
        "reasoning": "Buy two Aviators.",
        "steps": [{
            "step_number": 1,
            "description": "Compute the purchase total",
            "tools": [{
                "use": "compute_total",
                "args": {"quantity": 2, "price": 100},
                "result_key": "total",
            }],
            "validations": [],
        }],
    }
    reflection = reflect_on_plan(query, flawed_plan)
    utils.print_console(reflection.get("critique"), "Reflection Critique")
    utils.print_console(
        json.dumps(reflection.get("revised_plan"), indent=2),
        "Revised Plan",
    )


def demo_failed_execution_explanation() -> None:
    """Execute an invalid stock change and ask Gemini to explain the failure."""
    query = "Buy 999 Aviator sunglasses"
    failing_plan = {
        "reasoning": "This intentionally requests more stock than is available.",
        "steps": [
            {
                "step_number": 1,
                "description": "Look up Aviator sunglasses",
                "tools": [{
                    "use": "get_inventory_data",
                    "args": {"product_name": "Aviator"},
                    "result_key": "prod",
                }],
                "validations": [{
                    "name": "product_found",
                    "use_tool": "assert_true",
                    "args": {"value_from": "context.prod.item"},
                }],
            },
            {
                "step_number": 2,
                "description": "Intentionally subtract more stock than available",
                "tools": [{
                    "use": "update_inventory",
                    "args": {
                        "item_id_from": "context.prod.item.item_id",
                        "delta": -999,
                    },
                    "result_key": "updated_inventory",
                }],
                "validations": [{
                    "name": "stock_nonnegative",
                    "use_tool": "assert_nonnegative_stock",
                    "args": {
                        "inventory_df_from": "context.__frames__.inventory_df",
                        "item_id_from": "context.prod.item.item_id",
                    },
                }],
            },
        ],
    }
    report = execute_plan_tools_only(
        failing_plan, create_inventory_dataframe(), create_transaction_dataframe()
    )
    utils.print_console(report, "Expected Failed Execution")
    explanation = explain_execution_error(query, report)
    utils.print_console(explanation, "Error Explanation")


def run_end_to_end(
    user_prompt: str = "I'd like to return two Aviator sunglasses for a walk-in customer",
    model: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    """Generate, review, execute, and report one complete customer request."""
    inventory_df = create_inventory_dataframe()
    transaction_df = create_transaction_dataframe()
    utils.print_console(user_prompt, title="User Prompt")
    utils.print_console(inventory_df, title="Initial Inventory (sample)")
    utils.print_console(transaction_df, title="Initial Transactions (tail)")

    # 1) Generate a tools-only plan.
    draft_plan = generate_plan(user_prompt, model=model)
    utils.print_console(json.dumps(draft_plan, indent=2), title="Draft Plan")

    # 2) Review and, if needed, revise the plan.
    reflection = reflect_on_plan(user_prompt, draft_plan, model=model)
    utils.print_console(reflection.get("critique"), title="Reflection Critique")
    final_plan = reflection.get("revised_plan", draft_plan)
    utils.print_console(json.dumps(final_plan, indent=2), title="Final Plan (After Reflection)")

    # 3) Execute against fresh in-memory data frames.
    report = execute_plan_tools_only(
        final_plan,
        inventory_df,
        transaction_df,
        return_updated_frames=True,
    )

    utils.print_console(f"Overall execution status: {'SUCCESS' if report['ok'] else 'FAILED'}", title="Execution Status")
    for step in report["steps"]:
        utils.print_console(step, title=f"Execution Report Step {step['step_number']}: {step['description']}")

    error_explanation = None
    if report["ok"]:
        updated_frames = report.get("updated_frames", {})
        if "inventory_df" in updated_frames:
            utils.print_console(updated_frames["inventory_df"], title="Updated Inventory")
        if "transaction_df" in updated_frames:
            utils.print_console(updated_frames["transaction_df"], title="Updated Transactions")
    else:
        error_explanation = explain_execution_error(
            user_prompt, report, model=model
        )
        utils.print_console(error_explanation, title="Error Explanation")

    return {
        "draft_plan": draft_plan,
        "reflection": reflection,
        "execution_report": report,
        "error_explanation": error_explanation,
    }


def main() -> None:
    # Uncomment one method to run that flow:
    # demo_dataframes_and_duckdb()
    # demo_product_lookup_and_total()
    # demo_valid_plan_execution()
    # demo_plan_generation()
    # demo_plan_reflection()
    # demo_failed_execution_explanation()

    # Run that passes with the default prompt
    run_end_to_end()

    # Run that fails because there is no stock
    # run_end_to_end(user_prompt="I'd like to buy five Mystique sunglasses for a walk-in customer")

    # Run that passes because there is stock
    #run_end_to_end(user_prompt="I'd like to buy ten Sport sunglasses for a walk-in customer")

    pass


if __name__ == "__main__":
    main()

