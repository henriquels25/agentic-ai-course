import os
from pathlib import Path

import markdown
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .email_tools import (
    delete_email,
    filter_emails,
    get_email,
    list_all_emails,
    list_unread_emails,
    mark_email_as_read,
    mark_email_as_unread,
    search_emails,
    search_unread_from_sender,
    send_email,
)

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

app = FastAPI(title="Gemini Email Prompt Executor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PromptInput(BaseModel):
    prompt: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/prompt")
def handle_prompt(payload: PromptInput):
    try:
        from google import genai
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="Google Gen AI SDK is missing. Install it with: pip install google-genai",
        ) from exc

    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured")

    prompt = f"""You are an assistant that manages a simulated email inbox.
Use the provided tools to list, search, filter, read, send, or delete emails.
The account owner's address is you@email.com.

User request: {payload.prompt}"""

    try:
        client = genai.Client()
        chat = client.chats.create(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            config={
                "tools": [
                    list_all_emails,
                    list_unread_emails,
                    search_emails,
                    filter_emails,
                    get_email,
                    mark_email_as_read,
                    mark_email_as_unread,
                    send_email,
                    delete_email,
                    search_unread_from_sender,
                ]
            },
        )
        response = chat.send_message(prompt)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini request failed: {exc}") from exc

    text = response.text or "Gemini returned no text response."
    return {"response": text, "html_response": markdown.markdown(text)}
