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
