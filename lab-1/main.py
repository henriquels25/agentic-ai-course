# Local helper module
import json
import os
from pathlib import Path
import re

import utils

MODEL_CREATION = "gemini-3.5-flash-lite"
MODEL_REFLECTION = "gemini-3.8-flash"

# Load the dataset stored in this lab's folder.
data_path = Path(__file__).resolve().parent / "coffee_sales.csv"
df = utils.load_and_prepare_data(data_path)

print("Random sample of coffee sales:")
print(df.sample(n=5).to_string(index=False))

def generate_chart_code(instruction: str, model: str, out_path_v1: str) -> str:
    """Generate Python code to make a plot with matplotlib using tag-based wrapping."""

    prompt = f"""
    You are a data visualization expert.

    Return your answer *strictly* in this format:

    <execute_python>
    # valid python code here
    </execute_python>

    Do not add explanations, only the tags and the code.

    The code should create a visualization from a DataFrame 'df' with these columns:
    - date   (datetime64 — already parsed; use df['date'].dt.year, df['date'].dt.month, etc.)
    - time   (string, HH:MM — do NOT concatenate or combine with the date column)
    - cash_type (string: 'card' or 'cash')
    - card (string)
    - price (number)
    - coffee_name (string)
    - quarter (int, 1–4 — already computed, use directly)
    - month  (int, 1–12 — already computed, use directly)
    - year   (int, e.g. 2024 — already computed, use directly)

    User instruction: {instruction}

    Requirements for the code:
    1. Assume the DataFrame is already loaded as 'df'.
    2. Use matplotlib for plotting.
    3. Add clear title, axis labels, and legend if needed.
    4. Save the figure as '{out_path_v1}' with dpi=300.
    5. Do not call plt.show().
    6. Close all plots with plt.close().
    7. Add all necessary import python statements
    8. CRITICAL: 'date' is datetime64 — never use string concatenation on it.
       Filter by year/quarter using the 'year' and 'quarter' integer columns.
    9. Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    10. Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    11. Stick to basic, widely supported matplotlib functions (bar, plot, legend, title, xlabel, ylabel, tight_layout, savefig).
    
    Return ONLY the code wrapped in <execute_python> tags.
    """

    response = utils.get_response_gemini(model, prompt)
    return response


# Generate initial code after defining the function.
chart_image_path = Path(__file__).resolve().parent / "chart_v1.png"
print(f"Chart Image Path: {chart_image_path}")

code_v1 = generate_chart_code(
    instruction="Create a plot comparing Q1 coffee sales in 2024 and 2025 using the data in coffee_sales.csv.",
    model=MODEL_CREATION,
    out_path_v1=str(chart_image_path),
)

utils.run_chart_code(code_v1, df)

def reflect_on_image_and_regenerate(
    chart_path: str,
    instruction: str,
    model_name: str,
    out_path_v2: str,
    code_v1: str,  
) -> tuple[str, str]:
    """
    Critique the chart IMAGE and the original code against the instruction, 
    then return refined matplotlib code.
    Returns (feedback, refined_code_with_tags).
    Uses Gemini's multimodal API to inspect the chart and return revised code.
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "The Google Gen AI SDK is missing. Install it with: pip install google-genai"
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to the project .env file or environment."
        )

    chart_file = Path(chart_path)
    if not chart_file.is_absolute():
        chart_file = Path(__file__).resolve().parent / chart_file
    if not chart_file.is_file():
        raise FileNotFoundError(f"Chart image was not found: {chart_file}")

    prompt = f"""
    You are a data visualization expert.
    Your task: critique the attached chart and the original code against the given instruction,
    then return improved matplotlib code.

    Original code (for context):
    {code_v1}

    OUTPUT FORMAT (STRICT):
    1) First line: a valid JSON object with ONLY the "feedback" field.
    Example: {{"feedback": "The legend is unclear and the axis labels overlap."}}

    2) After a newline, output ONLY the refined Python code wrapped in:
    <execute_python>
    ...
    </execute_python>

    3) Import all necessary libraries in the code. Don't assume any imports from the original code.

    HARD CONSTRAINTS:
    - Do NOT include Markdown, backticks, or any extra prose outside the two parts above.
    - Use pandas/matplotlib only (no seaborn).
    - Assume df already exists; do not read from files.
    - Save to '{out_path_v2}' with dpi=300.
    - Always call plt.close() at the end (no plt.show()).
    - Include all necessary import statements.
    - Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    - Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    - Stick to basic, widely supported matplotlib functions.
    
    IMPORTANT: The 'date' column is already a pandas datetime64 type.
    - Do NOT concatenate 'date' with 'time' using string operations.
    - To filter by year/quarter, use: df[df['year'] == 2024] or df['date'].dt.year == 2024
    - The 'quarter' and 'year' columns already exist as integers; use them directly.

    Schema (columns available in df):
    - date   (datetime64 — already parsed; use df['date'].dt.year, etc.)
    - time   (string, HH:MM — do NOT concatenate with date)
    - cash_type (string: 'card' or 'cash')
    - card   (string)
    - price  (float)
    - coffee_name (string)
    - quarter (int, 1–4)
    - month  (int, 1–12)
    - year   (int)
    
    CRITICAL TYPE RULE: 'date' is already datetime64.
    - NEVER do: df['date'] + ' ' + df['time']  ← this will crash
    - ALWAYS filter by year/quarter using the integer columns: df[df['year'] == 2024]

    Instruction:
    {instruction}
    """


    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=[
            prompt,
            types.Part.from_bytes(
                data=chart_file.read_bytes(), mime_type="image/png"
            ),
        ],
    )
    content = response.text or ""

    # --- Parse ONLY the first JSON line (feedback) ---
    lines = content.strip().splitlines()
    json_line = lines[0].strip() if lines else ""

    try:
        obj = json.loads(json_line)
    except json.JSONDecodeError as e:
        # Fallback: try to capture the first {...} in all the content
        m_json = re.search(r"\{.*?\}", content, flags=re.DOTALL)
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
            except json.JSONDecodeError as e2:
                obj = {"feedback": f"Failed to parse JSON: {e2}"}
        else:
            obj = {"feedback": f"Failed to find JSON: {e}"}

    # --- Extract refined code from <execute_python>...</execute_python> ---
    m_code = re.search(r"<execute_python>([\s\S]*?)</execute_python>", content)
    refined_code_body = m_code.group(1).strip() if m_code else ""
    if not refined_code_body:
        raise ValueError("Gemini's response did not contain <execute_python> tags.")
    refined_code = f"<execute_python>\n{refined_code_body}\n</execute_python>"

    feedback = str(obj.get("feedback", "")).strip()
    return feedback, refined_code


chart_v2_path = Path(__file__).resolve().parent / "chart_v2.png"
feedback, code_v2 = reflect_on_image_and_regenerate(
    chart_path=str(chart_image_path),
    instruction="Create a plot comparing Q1 coffee sales in 2024 and 2025 using the data in coffee_sales.csv.",
    model_name=MODEL_REFLECTION,
    out_path_v2=str(chart_v2_path),
    code_v1=code_v1,
)

print("Gemini feedback:")
print(feedback)
utils.run_chart_code(code_v2, df)
