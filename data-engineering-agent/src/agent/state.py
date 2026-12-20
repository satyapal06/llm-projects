from typing import NotRequired

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    report: NotRequired[dict | None]
    report_error: NotRequired[str | None]
