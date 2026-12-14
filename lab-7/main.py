"""Uncomment one lab-7 demo call at a time to run it."""

import demos
from workflow import run_end_to_end


def main() -> None:
    # Local data and DuckDB examples:
    # demos.demo_dataframes_and_duckdb()
    # demos.demo_product_lookup_and_total()
    # demos.demo_valid_plan_execution()

    # Gemini planning examples:
    # demos.demo_plan_generation()
    # demos.demo_plan_reflection()
    # demos.demo_failed_execution_explanation()
    # demos.demo_pass_return()
    # demos.demo_fail_insufficient_stock()
    # demos.demo_pass_purchase()

    run_end_to_end(
        user_prompt="I'd like to return two Aviator sunglasses for a walk-in customer"
    )


if __name__ == "__main__":
    main()
