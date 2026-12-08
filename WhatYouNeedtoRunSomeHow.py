import os
import re
import json

import utils

def generate_chart_code(
    instruction: str,
    model: str,
    out_path_v1: str,
    prompt_variant: str = "detailed",
) -> str:
    """Generate Python code to make a plot with matplotlib using tag-based wrapping."""

    if prompt_variant == "minimal":
        prompt = f"""
        You are a Python data visualization assistant.
        Return ONLY valid Python code wrapped strictly in <execute_python>...</execute_python> tags (no prose).
        Assume a pandas DataFrame 'df' is already loaded with columns:
        date (datetime64), time, cash_type, card, price, coffee_name, quarter, month, year.

        Task: {instruction}

        Requirements:
        - Use matplotlib only (no seaborn).
        - Save the figure to '{out_path_v1}' with dpi=300.
        - Do not call plt.show(); call plt.close() at the end.
        - Include all required imports.
        """
    else:
        prompt = f"""
    You are a data visualization expert.

    Return your answer *strictly* in this format:

    <execute_python>
    # valid python code here
    </execute_python>

    Do not add explanations, only the tags and the code.

    The code should create a visualization from a DataFrame 'df' with these columns:
    - date   (datetime64, already parsed; use df['date'].dt.year, df['date'].dt.month, etc.)
    - time   (string, HH:MM; do NOT concatenate or combine with the date column)
    - cash_type (string: 'card' or 'cash')
    - card (string)
    - price (number)
    - coffee_name (string)
    - quarter (int, 1 to 4, already computed, use directly)
    - month  (int, 1 to 12, already computed, use directly)
    - year   (int, e.g. 2024, already computed, use directly)

    User instruction: {instruction}

    Requirements for the code:
    1. Assume the DataFrame is already loaded as 'df'.
    2. Use matplotlib for plotting.
    3. Add clear title, axis labels, and legend if needed.
    4. Save the figure as '{out_path_v1}' with dpi=300.
    5. Do not call plt.show().
    6. Close all plots with plt.close().
    7. Add all necessary import python statements
    8. CRITICAL: 'date' is datetime64, so never use string concatenation on it.
       Filter by year/quarter using the 'year' and 'quarter' integer columns.
    9. Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    10. Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    11. Stick to basic, widely supported matplotlib functions (bar, plot, legend, title, xlabel, ylabel, tight_layout, savefig).
    12. Never put two or more unescaped '$' characters in the same matplotlib title, subtitle, or text string (matplotlib treats '$...$' as LaTeX math mode); write 'USD' or escape as '\\$' instead.
    
    Return ONLY the code wrapped in <execute_python> tags.
    """

    return utils.get_response(model, prompt)


def summarize_data_coverage(df) -> str:
    """Return a short text summary of which months/years exist in df (row counts and total price)."""
    lines = [f"Overall date range: {df['date'].min().date()} to {df['date'].max().date()} ({len(df)} rows)."]
    grouped = df.groupby(["year", "month"])["price"].agg(["count", "sum"])
    for (year, month), row in grouped.iterrows():
        lines.append(f"- {int(year)}-{int(month):02d}: {int(row['count'])} sales, total ${row['sum']:,.0f}")
    last = df["date"].max()
    lines.append(f"Note: data ends {last.date()}; months with no rows above have NO data (not zero sales).")
    return "\n".join(lines)


def reflect_on_image_and_regenerate(
    chart_path: str,
    instruction: str,
    model_name: str,
    out_path_v2: str,
    code_v1: str,
    data_summary: str = "",
) -> tuple[str, str]:
    """
    Critique the chart image and the original code against the instruction,
    then return refined matplotlib code.
    Returns (feedback, refined_code_with_tags).
    Supports OpenAI-compatible (OpenRouter) and Anthropic (Claude) models.
    """
    media_type, b64 = utils.encode_image_b64(chart_path)
    

    prompt = f"""
    You are a data visualization expert.
    Your task: critique the attached chart and the original code against the given instruction,
    then return improved matplotlib code.

    Original code (for context):
    {code_v1}

    Data coverage (computed from the real DataFrame; trust this over the chart):
    {data_summary or "not provided"}

    CRITIQUE CHECKLIST: check each item against the image and the data coverage above:
    1. Fair comparison: do both series cover the same time span? If a month or year has
       no data, do NOT draw it as 0 and do not compare unequal periods as if they were equal.
       Compare only periods present in both years, or show the gap explicitly and say so in the title/subtitle.
    2. Chart type: is it the best choice for the question being asked?
    3. Message: does the title state the takeaway? Do axis labels include units (e.g. "Total sales ($)")?
    4. Color: colorblind-safe palette, one consistent color per year, legend clear.
    5. Readability: no overlapping text, legible value labels, light gridlines, no clutter.
    Name every concrete problem you find in "feedback". The refined code MUST fix each problem you
    name, so the new chart is visibly different from the original. Do not return the same code.

    OUTPUT FORMAT (STRICT):
    1) First line: a valid JSON object with ONLY the "feedback" field, written on a single line.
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
    - Never put two or more unescaped '$' characters in the same matplotlib title, subtitle, or text string (matplotlib treats '$...$' as LaTeX math mode); write 'USD' or escape as '\\$' instead.
    
    IMPORTANT: The 'date' column is already a pandas datetime64 type.
    - Do NOT concatenate 'date' with 'time' using string operations.
    - To filter by year/quarter, use: df[df['year'] == 2024] or df['date'].dt.year == 2024
    - The 'quarter' and 'year' columns already exist as integers; use them directly.

    Schema (columns available in df):
    - date   (datetime64, already parsed; use df['date'].dt.year, etc.)
    - time   (string, HH:MM; do NOT concatenate with date)
    - cash_type (string: 'card' or 'cash')
    - card   (string)
    - price  (float)
    - coffee_name (string)
    - quarter (int, 1 to 4)
    - month  (int, 1 to 12)
    - year   (int)
    
    CRITICAL TYPE RULE: 'date' is already datetime64.
    - NEVER do: df['date'] + ' ' + df['time'] (this will crash)
    - ALWAYS filter by year/quarter using the integer columns: df[df['year'] == 2024]

    Instruction:
    {instruction}
    """


    lower = model_name.lower()
    if ("claude" in lower or "anthropic" in lower) and "/" not in lower and not lower.endswith(":free"):
        content = utils.image_anthropic_call(model_name, prompt, media_type, b64)
    else:
        content = utils.image_openai_call(model_name, prompt, media_type, b64)

    obj = {}
    cleaned = re.sub(r"```(?:json)?\s*", "", content, flags=re.IGNORECASE).strip()
    brace_idx = cleaned.find("{")
    if brace_idx != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(cleaned, brace_idx)
        except Exception as e:
            obj = {"feedback": f"Failed to parse JSON: {e}"}
    else:
        obj = {"feedback": "Failed to find JSON feedback object in model response."}

    # Extract refined code from <execute_python>...</execute_python>
    m_code = re.search(r"<execute_python>([\s\S]*?)</execute_python>", content)
    refined_code_body = m_code.group(1).strip() if m_code else ""
    refined_code = utils.ensure_execute_python_tags(refined_code_body) if refined_code_body else ""

    feedback = str(obj.get("feedback", "")).strip()
    return feedback, refined_code

def run_workflow(
    dataset_path: str,
    user_instructions: str,
    generation_model: str,
    reflection_model: str,   
    image_basename: str = "chart",
    prompt_variant: str = "detailed",
    use_data_summary: bool = True,
):
    """
    End-to-end pipeline:
      1) load dataset
      2) generate V1 code
      3) execute V1 to produce chart_v1.png
      4) reflect on V1 (image + original code) to get feedback + refined code
      5) execute V2 to produce chart_v2.png

    Returns a dict with all artifacts (codes, feedback, image paths).
    """
    df = utils.load_and_prepare_data(dataset_path)
    utils.print_html(df.sample(n=5), title="Random Sample of Dataset")

    out_v1 = f"{image_basename}_v1.png"
    out_v2 = f"{image_basename}_v2.png"

    utils.print_html("Step 1: Generating chart code (V1)...")
    code_v1 = generate_chart_code(
        instruction=user_instructions,
        model=generation_model,
        out_path_v1=out_v1,
        prompt_variant=prompt_variant,
    )
    utils.print_html(code_v1, title="LLM output with first draft code (V1)")

    utils.print_html("Step 2: Executing chart code (V1)...")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v1)
    if match:
        initial_code = match.group(1).strip()
        utils.run_generated_code(initial_code, df, model=generation_model)
    else:
        utils.print_html("No <execute_python> block found in V1 output.", title="V1 Parse Error")

    if not os.path.exists(out_v1):
        utils.print_html(f"V1 chart '{out_v1}' was not generated; stopping workflow.", title="Missing V1 Chart")
        return {"code_v1": code_v1, "chart_v1": None, "feedback": "", "code_v2": "", "chart_v2": None}
    utils.print_html(out_v1, is_image=True, title="Generated Chart (V1)")

    utils.print_html("Step 3: Reflecting on V1 (image + code) and generating improvements...")
    feedback, code_v2 = reflect_on_image_and_regenerate(
        chart_path=out_v1,
        instruction=user_instructions,
        model_name=reflection_model,
        out_path_v2=out_v2,
        code_v1=code_v1,
        data_summary=summarize_data_coverage(df) if use_data_summary else "",
    )
    utils.print_html(feedback, title="Reflection feedback on V1")
    utils.print_html(code_v2, title="LLM output with revised code (V2)")

    utils.print_html("Step 4: Executing refined chart code (V2)...")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v2)
    if match:
        reflected_code = match.group(1).strip()
        utils.run_generated_code(reflected_code, df, model=reflection_model)
    else:
        utils.print_html("No <execute_python> block found in V2 output.", title="V2 Parse Error")

    if os.path.exists(out_v2):
        utils.print_html(out_v2, is_image=True, title="Regenerated Chart (V2)")
    else:
        utils.print_html(f"V2 chart '{out_v2}' was not generated.", title="Missing V2 Chart")

    return {
        "code_v1": code_v1,
        "chart_v1": out_v1,
        "feedback": feedback,
        "code_v2": code_v2,
        "chart_v2": out_v2 if os.path.exists(out_v2) else None,
    }


if __name__ == "__main__":
    results = run_workflow(
        dataset_path="coffee_sales.csv",
        user_instructions="Create a plot comparing Q1 coffee sales in 2024 and 2025 using the data in coffee_sales.csv.",
        generation_model="nvidia/nemotron-3.5-super-vl:free",
        reflection_model="nvidia/nemotron-3.5-super-vl:free",
        image_basename="chart_nemotron_vl",
    )
