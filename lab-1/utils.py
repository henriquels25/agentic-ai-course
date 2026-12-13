"""Helpers used by the coffee sales charting exercise."""

from __future__ import annotations

import os
import base64
import re
from pathlib import Path
from typing import Any

import pandas as pd

# Load local secrets from .env when python-dotenv is installed.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def load_and_prepare_data(csv_path: str | Path) -> pd.DataFrame:
    """Load coffee sales and add the date-derived columns used by the lab."""
    path = Path(csv_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    df = pd.read_csv(path, parse_dates=["date"])
    df["quarter"] = df["date"].dt.quarter
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    return df


def print_html(value: Any, title: str | None = None) -> None:
    """Display a value as HTML in notebooks, with a terminal fallback."""
    try:
        from IPython.display import HTML, display

        if title:
            display(HTML(f"<h3>{title}</h3>"))
        if isinstance(value, pd.DataFrame):
            display(HTML(value.to_html(index=False, escape=True)))
        else:
            display(HTML(f"<pre>{str(value)}</pre>"))
    except ImportError:
        if title:
            print(title)
        print(value.to_string(index=False) if isinstance(value, pd.DataFrame) else value)


def run_chart_code(response: str, df: pd.DataFrame) -> None:
    """Extract and run the chart code returned inside execute_python tags."""
    match = re.search(r"<execute_python>\s*(.*?)\s*</execute_python>", response, re.DOTALL)
    if not match:
        raise ValueError("Gemini's response did not contain <execute_python> tags.")

    generated_code = match.group(1)
    exec(generated_code, {"df": df})


def write_chart_html(image_path: str | Path, output_path: str | Path) -> Path:
    """Create a standalone HTML file with the chart image embedded."""
    image_file = Path(image_path)
    if not image_file.is_absolute():
        image_file = Path(__file__).resolve().parent / image_file
    if not image_file.is_file():
        raise FileNotFoundError(f"Generated chart image was not found: {image_file}")

    output_file = Path(output_path)
    if not output_file.is_absolute():
        output_file = Path(__file__).resolve().parent / output_file

    image_data = base64.b64encode(image_file.read_bytes()).decode("ascii")
    page = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Coffee sales chart</title>
  <style>
    body {{ max-width: 1100px; margin: 40px auto; padding: 0 20px; font: 16px/1.5 system-ui, sans-serif; color: #1f2937; background: #f3f4f6; }}
    main {{ padding: 24px; border-radius: 12px; background: white; box-shadow: 0 2px 8px #0000000d; }}
    img {{ display: block; width: 100%; height: auto; }}
  </style>
</head>
<body><main><h1>Coffee sales chart</h1><img alt="Generated coffee sales chart" src="data:image/png;base64,{image_data}"></main></body>
</html>
'''
    output_file.write_text(page, encoding="utf-8")
    return output_file


def get_response(model: str, prompt: str) -> str:
    """Send a prompt to an OpenAI model and return its text response.

    Set OPENAI_API_KEY in the project .env file or environment before calling.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add your API key to the project .env file "
            "or environment before calling get_response()."
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The OpenAI Python package is missing. Install it with: pip install openai"
        ) from exc

    client = OpenAI()
    response = client.responses.create(model=model, input=prompt)
    return response.output_text


def get_response_gemini(model: str, prompt: str) -> str:
    """Send a prompt to Gemini using GEMINI_API_KEY from the environment or .env."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to the project .env file or "
            "environment before calling get_response_gemini()."
        )

    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The Google Gen AI SDK is missing. Install it with: pip install google-genai"
        ) from exc

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or ""
