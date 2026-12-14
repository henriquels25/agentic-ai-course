"""Console display helpers for lab-7."""

from typing import Any

import pandas as pd


def print_console(content: Any, title: str | None = None) -> None:
    """Print a value or pandas object in a readable console format."""
    if title:
        print(f"{title}:")

    if isinstance(content, (pd.DataFrame, pd.Series)):
        print(content.to_string(index=False))
    else:
        print(content)
