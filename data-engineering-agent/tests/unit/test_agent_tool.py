import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.models.data_quality_report import ReportAdvice
from agent.service import AgentService, SessionLimitReached, save_report
from agent.tools import data_quality_tools
from agent.tools.data_quality_tools import CHECKS, PandasDataQualityEngine


class FakeModel:
    def __init__(self, fail_advice=False):
        self.fail_advice = fail_advice
        self.history = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def with_structured_output(self, schema, **kwargs):
        assert schema is ReportAdvice
        return self

    def invoke(self, messages):
        if messages[0].content.startswith("\nYou explain"):
            if self.fail_advice:
                raise ValueError("simulated parser failure")
            return ReportAdvice(
                executive_summary="Verified results",
                potential_root_causes=[],
                business_impact=[],
                recommended_actions=[],
                preventive_measures=[],
            )
        self.history.append(messages)
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Investigation completed")
        if messages[-1].content == "investigate":
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": name, "args": {}, "id": f"call-{i}"}
                    for i, (name, _, _) in enumerate(CHECKS)
                ],
            )
        return AIMessage(content="Follow-up answer")


def test_full_graph_snapshot_and_report(monkeypatch, tmp_path):
    calls = []
    original = data_quality_tools.read_customer_data

    def counted(path=None):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(data_quality_tools, "read_customer_data", counted)
    service = AgentService(llm=FakeModel())
    result = service.invoke("investigate")
    assert len(calls) == 1
    report = result["report"]
    assert report["overall_status"] == "FAIL"
    assert report["total_records"] == 8
    assert len(report["findings"]) == 3
    assert len(report["checks_performed"]) == 6
    assert report["advice"]["executive_summary"] == "Verified results"
    assert save_report(report, tmp_path).is_file()


def test_advice_failure_preserves_report():
    result = AgentService(llm=FakeModel(fail_advice=True)).invoke("investigate")
    assert result["report"]["overall_status"] == "FAIL"
    assert result["report"]["advice"] is None


def test_thread_isolation_and_stale_report_reset():
    model = FakeModel()
    service = AgentService(llm=model, memory=True)
    service.invoke("investigate")
    result = service.invoke("follow up")
    assert result["report"] is None
    assert sum(isinstance(m, HumanMessage) for m in model.history[-1]) == 2
    service.new_session()
    service.invoke("follow up")
    assert sum(isinstance(m, HumanMessage) for m in model.history[-1]) == 1


def test_tool_runtime_is_not_exposed_to_model():
    tools = data_quality_tools.graph_tools()
    assert all(
        not t.tool_call_schema.model_json_schema().get("properties") for t in tools
    )


def test_validated_report_is_authoritative():

    service = AgentService(llm=FakeModel())

    result = service.invoke("investigate")

    result["messages"][-1] = AIMessage(content="Everything passed.")

    from agent.presentation import render_result

    output = render_result(result)

    assert "Status: FAIL" in output
    assert "Everything passed." not in output


def test_session_limit_and_cleanup():

    service = AgentService(llm=FakeModel(), memory=True, max_turns=1)

    service.invoke("investigate")

    old_thread = service.thread_id

    with pytest.raises(SessionLimitReached):
        service.invoke("follow up")

    service.new_session()

    assert service.turn_count == 0
    assert service.thread_id != old_thread

    old_checkpoint = service.checkpointer.get_tuple(
        {"configurable": {"thread_id": old_thread}}
    )

    assert old_checkpoint is None


def test_injectable_engine(dataset):

    service = AgentService(
        llm=FakeModel(), engine_factory=lambda: PandasDataQualityEngine(path=dataset)
    )

    result = service.invoke("investigate")

    assert result["report"]["total_records"] == 8
    assert result["report"]["overall_status"] == "FAIL"


@pytest.mark.parametrize(
    "question",
    [" ", "x" * 4001],
)
def test_rejects_invalid_questions(question):
    with pytest.raises(ValueError):
        AgentService(llm=FakeModel()).invoke(question)


class IncompleteEngine:
    def run_check(self, check_name):
        if check_name == "inspect_schema":
            return {
                "columns": ["customer_id", "name", "email", "age"],
                "data_types": {
                    "customer_id": "string",
                    "name": "str",
                    "email": "str",
                    "age": "int64",
                },
                "row_count": 1,
            }
        return {}

    def metadata(self):
        return {
            "dataset_name": "incomplete.csv",
            "row_count": 1,
            "columns": ["customer_id", "name", "email", "age"],
        }


def test_incomplete_engine_cannot_pass():
    service = AgentService(llm=FakeModel(), engine_factory=IncompleteEngine)
    result = service.invoke("investigate")
    report = result["report"]
    assert report is not None
    assert report["overall_status"] == "UNKNOWN"
    assert report["checks_performed"] == ["inspect_schema"]
    assert len(report["limitations"]) == 10


class EmptyEngine(IncompleteEngine):
    def run_check(self, check_name):
        return {}


def test_all_failed_checks_have_no_report():
    result = AgentService(llm=FakeModel(), engine_factory=EmptyEngine).invoke(
        "investigate"
    )
    assert result["report"] is None
    assert result["report_error"]


class ContradictoryEngine(PandasDataQualityEngine):
    def run_check(self, check_name):
        result = super().run_check(check_name)
        if check_name == "check_duplicates":
            result["duplicate_customer_ids"] = (
                0 if result["duplicate_customer_ids"] else 1
            )
        return result


def test_contradictory_engine_has_no_report(dataset):
    result = AgentService(
        llm=FakeModel(), engine_factory=lambda: ContradictoryEngine(path=dataset)
    ).invoke("investigate")
    assert result["report"] is None
    assert result["report_error"] == "Invalid or inconsistent tool evidence"


class UnauthorizedProfileEngine(PandasDataQualityEngine):
    def run_check(self, check_name):
        result = super().run_check(check_name)
        if check_name == "profile_dataset":
            result["numeric_summary"]["customer_id"] = {
                "count": 8,
                "mean": 987654.0,
            }
        return result


def test_invalid_profile_does_not_reach_model(dataset):
    model = FakeModel()
    result = AgentService(
        llm=model,
        engine_factory=lambda: UnauthorizedProfileEngine(path=dataset),
    ).invoke("investigate")
    assert "profile_dataset" not in result["report"]["checks_performed"]
    profile_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == "profile_dataset"
    ]
    assert len(profile_messages) == 1
    assert profile_messages[0].status == "error"
    assert "987654" not in str(profile_messages[0].content)
