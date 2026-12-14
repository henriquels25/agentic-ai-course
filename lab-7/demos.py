"""Small, opt-in examples for the lab-7 workflow."""

import json

import tools
import utils
from inventory_utils import create_inventory_dataframe, create_transaction_dataframe
from workflow import (
    create_duckdb_with_views,
    execute_plan_tools_only,
    explain_execution_error,
    generate_plan,
    reflect_on_plan,
    run_end_to_end,
)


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




def demo_pass_return() -> dict:
    """E2E pass case: return two Aviators."""
    return run_end_to_end("I'd like to return two Aviator sunglasses for a walk-in customer")


def demo_fail_insufficient_stock() -> dict:
    """E2E fail case: request more Mystique units than the seeded stock."""
    return run_end_to_end("I'd like to buy five Mystique sunglasses for a walk-in customer")


def demo_pass_purchase() -> dict:
    """E2E pass case: buy ten Sport units from the seeded stock of eleven."""
    return run_end_to_end("I'd like to buy ten Sport sunglasses for a walk-in customer")
