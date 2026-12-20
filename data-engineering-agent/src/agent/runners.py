from langchain_google_genai import ChatGoogleGenerativeAI

from agent.config import ensure_google_api_key, resolve_model
from agent.presentation import render_result
from agent.service import AgentService, save_report
from agent.tools.data_quality_tools import (
    check_duplicates,
    check_invalid_emails,
    check_missing_values,
    inspect_schema,
    profile_dataset,
    validate_business_rules,
)


def _invoke_agent(question: str, recursion_limit: int = 15) -> dict:
    return AgentService(recursion_limit=recursion_limit).invoke(question)


def run_agent_tool() -> None:
    result = _invoke_agent(
        "Use the inspect_schema tool to inspect my customer CSV. Explain the result."
    )

    print("\nFINAL RESPONSE:")
    print(render_result(result))
    print("\nEXECUTION TRACE:")
    for message in result["messages"]:
        print("Message type:", type(message).__name__)
        if getattr(message, "tool_calls", None):
            print("Tool calls:", message.tool_calls)
        if getattr(message, "name", None):
            print("Tool name:", message.name)


def run_data_quality() -> None:
    question = """
Perform a data quality assessment of my customers.csv file.

Check:
1. Dataset schema
2. Missing values
3. Duplicate customer IDs and duplicate rows
4. Invalid email addresses
5. Dataset statistics

Explain all issues and recommend corrective actions.
"""
    result = _invoke_agent(question)

    print("\n========== DATA QUALITY REPORT ==========\n")
    print(render_result(result))
    if result.get("report"):
        print("Report saved:", save_report(result["report"]))
    print("\n========== EXECUTION TRACE ==========\n")
    for message in result["messages"]:
        print(type(message).__name__)
        if getattr(message, "tool_calls", None):
            for tool_call in message.tool_calls:
                print("Tool:", tool_call["name"])


def run_gemini() -> None:
    model_name = resolve_model()
    ensure_google_api_key()
    llm = ChatGoogleGenerativeAI(model=model_name)
    response = llm.invoke(
        "You are a data engineering expert. "
        "Explain what data quality means in three points."
    )

    print("\nGemini Response:")
    print(response.content)
    print("\nModel:", model_name)


def run_investigation() -> None:
    question = """
Perform a comprehensive data quality investigation of the customer dataset.

Investigate dataset schema and statistics, missing values, duplicate records,
invalid email addresses, and business rule violations.

Identify severity, potential root causes, business impact, and
corrective and preventive actions. Base conclusions only on evidence.
"""
    result = _invoke_agent(question)

    print("\n========== INVESTIGATION REPORT ==========\n")
    print(render_result(result))
    if result.get("report"):
        print("Report saved:", save_report(result["report"]))
    print("\n========== EXECUTION TRACE ==========\n")
    for message in result["messages"]:
        print("Message:", type(message).__name__)
        if getattr(message, "tool_calls", None):
            for tool_call in message.tool_calls:
                print("Tool:", tool_call["name"])
                print("Arguments:", tool_call["args"])
        if getattr(message, "usage_metadata", None):
            print("Token usage:", message.usage_metadata)


def run_tools() -> None:
    checks = (
        ("SCHEMA", inspect_schema),
        ("MISSING VALUES", check_missing_values),
        ("DUPLICATES", check_duplicates),
        ("DATASET PROFILE", profile_dataset),
        ("INVALID EMAILS", check_invalid_emails),
        ("BUSINESS RULES", validate_business_rules),
    )

    for title, tool in checks:
        print(f"\n--- {title} ---")
        print(tool.invoke({}))
