"""Write a campaign quote from the generated visual and trend summary."""

import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai

import utils


load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def copywriter_agent(image_path: str, trend_summary: str) -> dict[str, str]:
    """Return a short quote and its justification as JSON fields."""
    utils.log_agent_title("Copywriter Agent", "✍️")

    image = Path(image_path)
    if not image.is_absolute():
        image = Path(__file__).resolve().parents[1] / image

    prompt = f"""You are a copywriter creating an elegant campaign quote from a visual and trend summary.

Trend summary:
{trend_summary}

Campaign visual (SVG):
{image.read_text(encoding="utf-8")}

Return only a JSON object with:
- "quote": an elegant campaign phrase of no more than 12 words
- "justification": why the quote matches the visual and trend"""

    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    result = json.loads(response.text)
    result["image_path"] = str(image)
    utils.log_final_summary(response.text)
    return result
