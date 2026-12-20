from agent.graph import build_agent


def test_agent_graph_builder_is_callable():
    assert callable(build_agent)