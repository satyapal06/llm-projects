import os

from dotenv import load_dotenv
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

from tools.data_quality_tools import (
    inspect_schema,
    check_missing_values,
    check_duplicates,
    profile_dataset,
    check_invalid_emails,
    validate_business_rules
)

from langchain_core.messages import SystemMessage
from prompts.system_prompt import DATA_QUALITY_SYSTEM_PROMPT

# STEP 1: Load environment variables

load_dotenv()


# STEP 2: Register tools

tools = [
    inspect_schema,
    check_missing_values,
    check_duplicates,
    profile_dataset,
    check_invalid_emails,
    validate_business_rules
]


# STEP 3: Initialize Gemini

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL"),
    temperature=0
)


# STEP 4: Bind tools to Gemini

llm_with_tools = llm.bind_tools(tools)


# STEP 5: Define assistant node

def assistant(state: MessagesState):

    print("\n[AGENT] Analyzing investigation request...")

    messages = [
        SystemMessage(
            content=DATA_QUALITY_SYSTEM_PROMPT
        )
    ] + state["messages"]

    response = llm_with_tools.invoke(messages)

    if response.tool_calls:

        print("\n[AGENT] Tools requested:")

        for tool_call in response.tool_calls:
            print(
                f" - {tool_call['name']}: "
                f"{tool_call['args']}"
            )

    else:
        print("\n[AGENT] Investigation completed.")

    return {
        "messages": [response]
    }


# STEP 6: Build graph

# PyCharm can't match TypedDict to LangGraph's TypedDictLike protocol (false positive)
# noinspection PyTypeChecker
builder = StateGraph(MessagesState)


# STEP 7: Register nodes

# noinspection PyTypeChecker
builder.add_node("assistant", assistant)

builder.add_node(
    "tools",
    ToolNode(tools)
)


# STEP 8: Define edges

builder.add_edge(START, "assistant")

builder.add_conditional_edges(
    "assistant",
    tools_condition
)

builder.add_edge("tools", "assistant")


# STEP 9: Compile graph

agent = builder.compile()