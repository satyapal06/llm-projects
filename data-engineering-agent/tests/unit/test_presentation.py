from agent.presentation import render_result


def test_render_error():
    result = {
        "report": None,
        "report_error": "Invalid tool evidence",
    }

    output = render_result(result)

    assert "Invalid tool evidence" in output