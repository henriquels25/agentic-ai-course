"""Gemini research agent with arXiv, web, and Wikipedia tools."""

from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from google import genai

import research_tools


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL = "gemini-3.5-flash-lite"


def find_references(task: str) -> str:
    """Research a topic using arXiv, Tavily, and Wikipedia."""
    prompt = f"""
You are a research assistant. Use the available tools to find reliable,
relevant sources, then summarize the findings and include source links.

Task: {task}
Today's date: {date.today().isoformat()}

List all tools you used in the end of the response.
""".strip()

    client = genai.Client()
    chat = client.chats.create(
        model=MODEL,
        config={
            "tools": [
                research_tools.arxiv_search_tool,
                research_tools.tavily_search_tool,
                research_tools.wikipedia_search_tool,
            ]
        },
    )
    response = chat.send_message(prompt)
    return response.text or "Gemini returned no text response."
