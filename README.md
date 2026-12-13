# Agentic AI Course Exercises

This repository contains my exercises and projects as I learn artificial intelligence and agentic development through [DeepLearning.AI's Agentic AI course](https://www.deeplearning.ai/courses/agentic-ai/).

Each lab explores a practical topic, including working with language models, tools, data, and agents. The exercises are for learning and experimentation.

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

Run an exercise from the repository root, for example:

```bash
python lab-1/main.py
python lab-6/main.py
```
