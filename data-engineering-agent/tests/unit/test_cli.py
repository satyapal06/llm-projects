from agent import cli


def test_cli_handles_blank_new_and_exit(monkeypatch, capsys):
    turns = iter([" ", "/new", "inspect", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(turns))

    class FakeService:
        def __init__(self, **kwargs):
            assert kwargs["memory"]

        def new_session(self):
            pass

        def invoke(self, question):
            assert question == "inspect"
            from langchain_core.messages import AIMessage

            return {"messages": [AIMessage(content="done")]}

    monkeypatch.setattr(cli, "AgentService", FakeService)
    cli.main()
    output = capsys.readouterr().out
    assert "New conversation started" in output
    assert "done" in output
    assert "Agent stopped" in output
