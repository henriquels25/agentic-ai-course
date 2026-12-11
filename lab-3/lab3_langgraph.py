import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI


# Resolve .env relative to the project so this works from any working directory.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@tool
def get_current_time() -> str:
    """Get the current local time in HH:MM:SS format."""
    return datetime.now().strftime("%H:%M:%S")


def pretty_print_messages(messages: list) -> None:
    """Print tool activity, followed by the assistant's final text response."""
    final_response = ""
    for message in messages:
        if message.type == "ai":
            for tool_call in getattr(message, "tool_calls", []):
                arguments = tool_call.get("args") or {}
                print(f"Tool call: {tool_call['name']}({arguments})")
            if not getattr(message, "tool_calls", []):
                content = message.content
                if isinstance(content, str):
                    final_response = content
                elif isinstance(content, list):
                    final_response = "\n".join(
                        block.get("text", "")
                        for block in content
                        if isinstance(block, dict) and block.get("type") == "text"
                    )
        elif message.type == "tool":
            print(f"Tool result: {message.content}")

    print("Final response:")
    print(final_response or "The model returned no text response.")


def main() -> None:
    """Ask Gemini the time and let a LangGraph agent call the time tool."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to the project .env file or environment."
        )

    tools = [get_current_time]
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
    ).bind_tools(tools)

    agent = create_agent(model=model, tools=tools)
    result = agent.invoke({"messages": [HumanMessage(content="Que horas são? Responda como uma pessoal do Rio Grande do Sul")]})
    pretty_print_messages(result["messages"])


if __name__ == "__main__":
    main()
