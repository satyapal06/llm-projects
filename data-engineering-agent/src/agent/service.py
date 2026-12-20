"""Shared application service for CLI and demonstrations."""

from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from agent.config import configure
from agent.graph import build_agent
from agent.models.data_quality_report import DataQualityReport
from agent.tools.data_quality_tools import RunContext


class AgentService:
    def __init__(self, *, llm=None, memory=False, recursion_limit=20):
        configure()
        self.agent = build_agent(
            llm=llm, checkpointer=InMemorySaver() if memory else None
        )
        self.memory = memory
        self.thread_id = str(uuid4())
        self.recursion_limit = recursion_limit

    def new_session(self):
        self.thread_id = str(uuid4())

    def invoke(self, question: str):
        if not question.strip():
            raise ValueError("Question cannot be empty")
        config = {"recursion_limit": self.recursion_limit}
        if self.memory:
            config["configurable"] = {"thread_id": self.thread_id}
        return self.agent.invoke(
            {
                "messages": [{"role": "user", "content": question}],
                "report": None,
                "report_error": None,
            },
            config=config,
            context=RunContext(),
        )


def save_report(report_data: dict, directory: Path = Path("reports")) -> Path:
    report = DataQualityReport.model_validate(report_data)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"data_quality_report_{report.report_id}.json"
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
