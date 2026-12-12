from pathlib import Path

from dotenv import load_dotenv

from tools import generate_qr_code, get_weather_from_ip, write_txt_file

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from google import genai

def exercise1():
    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [get_weather_from_ip, write_txt_file, generate_qr_code]},
    )

    response = chat.send_message("Can you get the weather for my location?")
    print(response.text)


def exercise2():
    prompt = "Can you make a txt note for me called reminders.txt that reminds me to call Daniel tomorrow at 7PM?"

    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [get_weather_from_ip, write_txt_file, generate_qr_code]},
    )

    response = chat.send_message(prompt)
    print(response.text)

def exercise3():
    prompt = "Can you make a QR code for me using my company's logo that goes to www.deeplearning.ai? The logo is located at `dl_logo.jpg`. You can call it dl_qr_code."

    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [get_weather_from_ip, write_txt_file, generate_qr_code]},
    )

    response = chat.send_message(prompt)
    print(response.text)

def exercise4():
    prompt = """
        Can you help me create a qr code that goes to www.deeplearning.com from the image dl_logo.jpg? 
        Also write me a txt note with the current weather please.
        """

    client = genai.Client()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config={"tools": [get_weather_from_ip, write_txt_file, generate_qr_code]},
    )

    response = chat.send_message(prompt)
    print(response.text)

exercise4()