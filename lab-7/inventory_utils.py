"""Factories for the sample inventory and transaction data frames."""

import random

import pandas as pd


def create_inventory_dataframe() -> pd.DataFrame:
    """Create the deterministic sample inventory used in lab-7."""
    rng = random.Random(42)
    sunglasses_data = {
        "name": ["Aviator", "Wayfarer", "Mystique", "Sport", "Round"],
        "item_id": ["SG001", "SG002", "SG003", "SG004", "SG005"],
        "description": [
            "Originally designed for pilots, these teardrop-shaped lenses with thin metal frames offer timeless appeal. The large lenses provide excellent coverage while the lightweight construction ensures comfort during long wear.",
            "Featuring thick, angular frames that make a statement, these sunglasses combine retro charm with modern edge. The rectangular lenses and sturdy acetate construction create a confident look.",
            "Inspired by 1950s glamour, these frames sweep upward at the outer corners to create an elegant, feminine silhouette. The subtle curves and often embellished temples add sophistication to any outfit.",
            "Designed for active lifestyles, these wraparound sunglasses feature a single curved lens that provides maximum coverage and wind protection. The lightweight, flexible frames include rubber grips.",
            "Circular lenses set in minimalist frames create a thoughtful, artistic appearance. These sunglasses evoke a scholarly or creative vibe while remaining effortlessly stylish.",
        ],
        "quantity_in_stock": [rng.randint(3, 25) for _ in range(5)],
        "price": [rng.randint(75, 150) for _ in range(5)],
    }
    return pd.DataFrame(sunglasses_data)


def create_transaction_dataframe(
    opening_balance: float = 500.00,
) -> pd.DataFrame:
    """Create the initial transaction row for the register's opening balance."""
    return pd.DataFrame(
        {
            "transaction_id": ["TXN001"],
            "customer_name": ["OPENING_BALANCE"],
            "transaction_summary": ["Daily opening register balance"],
            "transaction_amount": [opening_balance],
            "balance_after_transaction": [opening_balance],
        }
    )
