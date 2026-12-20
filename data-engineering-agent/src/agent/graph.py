from __future__ import annotations

import os

from agent.config import ensure_google_api_key
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START
)
from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

from agent.tools.data_quality_tools import (
    inspect_schema,
    check_missing_values,
    check_duplicates,
    profile_dataset,
    check_invalid_emails,
    validate_business_rules
)

from langchain_core.messages import SystemMessage
from agent.prompts.system_prompt import DATA_QUALITY_SYSTEM_PROMPT

tools = [
    inspect_schema,
    check_missing_values,
    check_duplicates,
    profile_dataset,
    check_invalid_emails,
    validate_business_rules
]


def build_agent(model_name: str | None = None):
    ensure_google_api_key()
    llm = ChatGoogleGenerativeAI(
        model=model_name or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    )
    llm_with_tools = llm.bind_tools(tools)

    def assistant(state: MessagesState):
        messages = [
            SystemMessage(content=DATA_QUALITY_SYSTEM_PROMPT)
        ] + state["messages"]

        response = llm_with_tools.invoke(messages)
        if response.tool_calls:
            for tool_call in response.tool_calls:
                print(f" - {tool_call['name']}: {tool_call['args']}")

        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    return builder.compile()