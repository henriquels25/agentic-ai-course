"""Gemini powered market researcher for the sunglasses catalog."""

from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai

import tools


load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def market_research_agent() -> str:
    """Research sunglasses trends and recommend matching catalog products."""
    prompt = f"""\
You are a fashion market research agent tasked with preparing a trend analysis for a summer sunglasses campaign.

Your goal:
1. Explore current fashion trends related to sunglasses using web search.
2. Review the internal product catalog to identify items that align with those trends.
3. Recommend one or more products from the catalog that best match emerging trends.
4. If needed, today date is {datetime.now().strftime("%Y-%m-%d")}.

You can call the following tools:
- tavily_search_tool: to discover external web trends.
- product_catalog_tool: to inspect the internal sunglasses catalog.

Once your analysis is complete, summarize:
- The top 2–3 trends you found.
- The product(s) from the catalog that fit these trends.
- A justification of why they are a good fit for the summer campaign.
"""

    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [tools.tavily_search_tool, tools.product_catalog_tool]},
    )
    response = chat.send_message(prompt)
    return response.text or "Gemini returned no text response."
