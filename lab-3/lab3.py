import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


# Resolve .env relative to the project so this works from any working directory.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def get_current_time() -> str:
    """Return the current local time as a string."""
    return datetime.now().strftime("%H:%M:%S")


def pretty_print_interaction(
    function_events: list[tuple[str, object, str]], response_text: str
) -> None:
    """Print Gemini tool calls, their results, and the final response."""
    for name, arguments, result in function_events:
        print(f"Tool call: {name}({arguments})")
        print(f"Tool result: {result}")
    print(f"Response: {response_text or 'Gemini returned no text response.'}")


def main() -> None:
    """Ask Gemini what time it is and let it call the time tool."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The Google Gen AI SDK is missing. Install it with: pip install google-genai"
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to the project .env file or environment."
        )

    current_time_tool = {
        "type": "function",
        "name": "get_current_time",
        "description": "Gets the current local time.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    }

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input="What time is it?",
        tools=[current_time_tool],
    )

    function_events = []
    # Return the results of every requested call, then let Gemini respond.
    for _ in range(5):
        function_results = []
        for step in interaction.steps:
            if step.type != "function_call" or step.name != "get_current_time":
                continue

            result = get_current_time()
            function_events.append((step.name, step.arguments, result))
            function_results.append(
                {
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,
                    "result": result,
                }
            )
        if not function_results:
            break

        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            previous_interaction_id=interaction.id,
            tools=[current_time_tool],
            input=function_results,
        )

    pretty_print_interaction(function_events, interaction.output_text)


if __name__ == "__main__":
    main()
