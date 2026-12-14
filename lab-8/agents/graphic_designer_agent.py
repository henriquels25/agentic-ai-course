"""Create a lightweight SVG campaign visual and caption with Gemini."""

import json
import re
import xml.etree.ElementTree as ET
from html import unescape
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

import utils


load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def graphic_designer_agent(
    trend_insights: str,
    caption_style: str = "short punchy",
    size: str = "1024x1024",
) -> dict[str, str]:
    """Generate a self-contained SVG campaign visual and a caption."""
    utils.log_agent_title("Graphic Designer Agent", "🎨")

    dimension_match = re.fullmatch(r"\s*(\d+)x(\d+)\s*", size)
    width, height = dimension_match.groups() if dimension_match else ("1024", "1024")
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"""You are a visual designer for a summer sunglasses campaign. Create a polished, colorful, original vector poster as self-contained SVG markup, plus a short marketing caption.

Trend insights:
{trend_insights}

Caption style: {caption_style}
Canvas: {width} by {height} pixels.

Return JSON with exactly these string fields:
- prompt: a brief description of the visual concept
- caption: the marketing caption
- svg: a complete SVG document sized {width}x{height}

SVG requirements: include the SVG namespace, use only basic SVG shapes, paths, and text, make the design visually balanced, and include no scripts, foreignObject elements, event handlers, or external resources.""",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "prompt": {"type": "STRING"},
                    "caption": {"type": "STRING"},
                    "svg": {"type": "STRING"},
                },
                "required": ["prompt", "caption", "svg"],
            },
        ),
    )

    try:
        result = json.loads(response.text or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("Gemini did not return valid JSON for the campaign visual.") from exc

    svg = result["svg"].strip()
    svg_match = re.search(r"<svg\b[\s\S]*?</svg\s*>", svg)
    if not svg_match:
        raise ValueError("Gemini did not return a complete SVG document.")
    svg = svg_match.group(0)

    # XML only defines five named entities; convert HTML entities such as
    # &nbsp; to Unicode before parsing the SVG.
    xml_entities = {"amp", "lt", "gt", "quot", "apos"}

    def decode_entity(match: re.Match[str]) -> str:
        entity = match.group(0)
        name = entity[1:-1]
        if name in xml_entities:
            return entity
        decoded = unescape(entity)
        return decoded if decoded != entity else f"&amp;{name};"

    svg = re.sub(r"&([A-Za-z][A-Za-z0-9]+);", decode_entity, svg)
    svg_root = ET.fromstring(svg)
    if svg_root.tag.split("}")[-1] != "svg":
        raise ValueError("Gemini did not return an SVG document.")

    # Strip active or embedded content before saving the model-generated SVG.
    for parent in svg_root.iter():
        for child in list(parent):
            if child.tag.split("}")[-1].lower() in {"script", "foreignobject"}:
                parent.remove(child)
        for attribute in list(parent.attrib):
            local_name = attribute.split("}")[-1].lower()
            value = parent.attrib[attribute].strip().lower()
            if local_name.startswith("on") or (local_name in {"href", "src"} and not value.startswith("#")):
                del parent.attrib[attribute]

    image_path = "generated_image.svg"
    ET.ElementTree(svg_root).write(image_path, encoding="unicode", xml_declaration=True)

    utils.log_final_summary(
        f"Campaign visual saved to {image_path}\n"
        f"Visual concept: {result['prompt']}\n"
        f"Caption: {result['caption']}"
    )

    return {
        "image_path": image_path,
        "prompt": result["prompt"],
        "caption": result["caption"],
    }
