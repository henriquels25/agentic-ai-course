"""Package campaign assets into an executive summary Markdown file."""

from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai

import utils


load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def packaging_agent(
    trend_summary: str,
    image_url: str,
    quote: str,
    justification: str,
    output_path: str = "campaign_summary.md",
) -> str:
    """Create an executive campaign report and return its file path."""
    utils.log_agent_title("Packaging Agent", "📦")

    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"""Rewrite this market trend summary to be clear, professional, and engaging for a CEO audience. Keep all product names and factual details unchanged.

Trend summary:
{trend_summary.strip()}""",
    )
    refined_summary = response.text or trend_summary.strip()

    markdown_content = f"""# Summer Sunglasses Campaign – Executive Summary

## Refined Trend Insights
{refined_summary}

## Campaign Visual
![Generated campaign visual]({image_url})

## Campaign Quote
{quote.strip()}

## Why This Works
{justification.strip()}

---

*Report generated on {datetime.now().strftime('%Y-%m-%d')}*
"""

    report_path = Path(output_path)
    report_path.write_text(markdown_content, encoding="utf-8")
    utils.log_final_summary(f"Campaign summary saved to {report_path}")
    return str(report_path)
