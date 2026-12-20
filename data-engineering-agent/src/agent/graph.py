import logging

from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.config import ensure_google_api_key, resolve_model
from agent.nodes.report_generator import report_node
from agent.prompts.system_prompt import DATA_QUALITY_SYSTEM_PROMPT
from agent.state import AgentState
from agent.tools.data_quality_tools import RunContext, graph_tools

logger = logging.getLogger(__name__)


def build_agent(model_name: str | None = None, *, llm=None, checkpointer=None):
    if llm is None:
        model = resolve_model(model_name)
        ensure_google_api_key()
        llm = ChatGoogleGenerativeAI(model=model, max_retries=2, timeout=60)
    tools = graph_tools()
    bound = llm.bind_tools(tools)

    def assistant(state: AgentState):
        response = bound.invoke(
            [SystemMessage(content=DATA_QUALITY_SYSTEM_PROMPT)] + state["messages"]
        )
        for call in response.tool_calls:
            logger.info("Tool requested: %s", call["name"])
        if response.usage_metadata:
            logger.info("Token usage: %s", response.usage_metadata)
        return {"messages": [response]}

    def route(state: AgentState):
        return "tools" if state["messages"][-1].tool_calls else "generate_report"

    graph = StateGraph(AgentState, context_schema=RunContext)
    graph.add_node("assistant", assistant)
    graph.add_node(
        "tools",
        ToolNode(
            tools,
            handle_tool_errors="Data-quality check failed; report missing evidence.",
        ),
    )
    graph.add_node("generate_report", report_node(llm))
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges(
        "assistant", route, {"tools": "tools", "generate_report": "generate_report"}
    )
    graph.add_edge("tools", "assistant")
    graph.add_edge("generate_report", END)
    return graph.compile(checkpointer=checkpointer)
