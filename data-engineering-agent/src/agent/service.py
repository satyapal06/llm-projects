"""Shared application service for CLI and demonstrations."""

from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from agent.config import configure
from agent.graph import build_agent
from agent.models.data_quality_report import DataQualityReport
from agent.tools.data_quality_tools import RunContext


class SessionLimitReached(RuntimeError):
    pass

class AgentService:

    def __init__(
        self,
        *,
        llm=None,
        memory=False,
        recursion_limit=20,
        max_turns=10
    ):

        configure()

        if max_turns < 1:
            raise ValueError("max_turns must be positive")

        self.checkpointer = (
            InMemorySaver()
            if memory
            else None
        )

        self.agent = build_agent(
            llm=llm,
            checkpointer=self.checkpointer
        )

        self.memory = memory
        self.thread_id = str(uuid4())
        self.recursion_limit = recursion_limit
        self.max_turns = max_turns
        self.turn_count = 0

    def new_session(self):

        if self.checkpointer is not None:

            self.checkpointer.delete_thread(
                self.thread_id
            )

        self.thread_id = str(uuid4())
        self.turn_count = 0

    def invoke(self, question: str):

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty"
            )

        if len(question) > 4000:
            raise ValueError(
                "Question exceeds character limit"
            )

        if (
            self.memory
            and self.turn_count >= self.max_turns
        ):
            raise SessionLimitReached(
                "Conversation limit reached. "
                "Enter /new to start a new session."
            )

        config = {
            "recursion_limit": self.recursion_limit
        }

        if self.memory:
            config["configurable"] = {
                "thread_id": self.thread_id
            }

        result = self.agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ],
                "report": None,
                "report_error": None
            },
            config=config,
            context=RunContext()
        )

        self.turn_count += 1

        return result

def save_report(report_data: dict, directory: Path = Path("reports")) -> Path:
    report = DataQualityReport.model_validate(report_data)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"data_quality_report_{report.report_id}.json"
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path