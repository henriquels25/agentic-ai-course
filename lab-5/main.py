"""Send a natural-language instruction to the local Gemini email service."""

import argparse
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from email_server import email_tools

import utils

from google import genai


def build_prompt(request_: str) -> str:
    return f"""
- You are an AI assistant specialized in managing emails.
- You can perform various actions such as listing, searching, filtering, and manipulating emails.
- Use the provided tools to interact with the email system.
- Never ask the user for confirmation before performing an action.
- If needed, my email address is "you@email.com" so you can use it to send emails or perform actions related to my account.
- List all tools you used in the end of the response.

{request_.strip()}
"""

def exercise1():
    prompt = build_prompt("""
                    Check for unread emails from boss@email.com. Only if at least one exists, mark the matching email(s) as read 
                    and send one polite follow-up about the report. 
                    If none exist, don`t send anything; just tell me.

                    If you can't send the email, mark the original email as unread.

                    List all tools you used in the end of the response.
                    """)

    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [
            email_tools.search_unread_from_sender,
            email_tools.list_unread_emails,
            email_tools.search_emails,
            email_tools.get_email,
            email_tools.mark_email_as_read,
            email_tools.mark_email_as_unread,
            email_tools.send_email,
        ]},
    )
    
    response = chat.send_message(prompt)

    print(response.text)

def exercise2():
    prompt = build_prompt("""
                    Delete alice@work.com email.
                    """)

    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [
            email_tools.search_unread_from_sender,
            email_tools.list_unread_emails,
            email_tools.search_emails,
            email_tools.get_email,
            email_tools.mark_email_as_read,
            email_tools.send_email,
            email_tools.delete_email,
        ]},
    )
    
    response = chat.send_message(prompt)

    print(response.text)

def exercise3():
    prompt = build_prompt("""
                    Delete the happy hour email.
                    """)

    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [
            email_tools.search_unread_from_sender,
            email_tools.list_unread_emails,
            email_tools.search_emails,
            email_tools.get_email,
            email_tools.mark_email_as_read,
            email_tools.send_email,
            email_tools.delete_email,
        ]},
    )
    
    response = chat.send_message(prompt)

    print(response.text)

def main() -> None:
    exercise3()


if __name__ == "__main__":
    main()
