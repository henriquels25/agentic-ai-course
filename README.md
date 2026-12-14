# Agentic AI Course Exercises

This repository contains my exercises and projects as I learn artificial intelligence and agentic development through [DeepLearning.AI's Agentic AI course](https://www.deeplearning.ai/courses/agentic-ai/).

Each lab explores a practical topic, including working with language models, tools, data, and agents. The exercises are for learning and experimentation.

## What I learned

I learned to connect AI models to tools and data, organize multi-step work, and use reflection, evals, and error analysis to make agents more reliable.

I built these exercises with Gemini and Tavily on their free tiers.

## Labs

- **Lab 1:** Generate a chart with Python, then apply the reflection pattern to critique and improve it.
- **Lab 2:** Turn a question into SQL, run it against an inventory database, and apply the reflection pattern to refine the query.
- **Lab 3:** Let Gemini call a Python function, then build the same time agent with LangGraph.
- **Lab 4:** Let Gemini use Python tools for weather, notes, and QR codes.
- **Lab 5:** Build an agent that handles email requests using tools and a local API.
- **Lab 6:** Retrieve research from arXiv, web search, and Wikipedia, then evaluate source quality and analyze errors in the results.
- **Lab 7:** Apply the Planning Design Pattern to inventory workflows with tool execution, validation, and reflection.
- **Lab 8:** Coordinate research, design, copywriting, and packaging in a multi-agent sunglasses campaign.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API keys. Keep `.env` private and out of Git.

The Gemini and research exercises use these keys:

```env
GEMINI_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
```

## Run a lab

Run commands from the repository root after activating `.venv`. Labs 4 and 8 change into their folders because they use local files.

```bash
python lab-1/main.py
python lab-2/lab2.py
python lab-3/lab3.py
(cd lab-4 && python main.py)
python lab-6/main.py
python lab-7/main.py
(cd lab-8 && python main.py)
```

Lab 5 needs its email API running in a separate terminal. Start the API from the repository root:

```bash
uvicorn email_server.email_service:app --app-dir lab-5 --port 5000
```

Then run the email agent from another terminal:

```bash
python lab-5/main.py
```
