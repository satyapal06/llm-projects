from main.agent.graph import agent


def test_agent_graph_is_compiled():
    assert agent is not None
    assert callable(agent.invoke)