"""Tools used by the sunglasses market researcher."""

import os
import time

from dotenv import load_dotenv
from tavily import TavilyClient

from inventory_utils import create_inventory_dataframe


load_dotenv()


def tavily_search_tool(
    query: str,
    max_results: int = 5,
    include_images: bool = False,
) -> list[dict[str, str]]:
    """Search the web for current sunglasses trends."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY not found in environment variables.")

    client = TavilyClient(
        api_key=api_key,
        api_base_url=os.getenv("DLAI_TAVILY_BASE_URL"),
    )
    last_error = None

    for attempt in range(3):
        try:
            response = client.search(
                query=query,
                max_results=max_results,
                include_images=include_images,
            )
            results = [
                {
                    "title": item.get("title", ""),
                    "content": item.get("content", ""),
                    "url": item.get("url", ""),
                }
                for item in response.get("results", [])
            ]
            if include_images:
                results.extend(
                    {"image_url": image_url}
                    for image_url in response.get("images", [])
                )
            return results
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))

    return [{"error": str(last_error)}]


def product_catalog_tool(max_items: int = 10) -> list[dict[str, object]]:
    """Return products from the sunglasses catalog."""
    inventory = create_inventory_dataframe()
    return inventory.head(max_items).to_dict(orient="records")
