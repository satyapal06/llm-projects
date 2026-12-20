from agent.prompts.system_prompt import DATA_QUALITY_SYSTEM_PROMPT


def test_investigation_prompt_defines_evidence_based_report():
    assert (
        "Evidence-based" in DATA_QUALITY_SYSTEM_PROMPT
        or "evidence-based" in DATA_QUALITY_SYSTEM_PROMPT
    )
    assert "Executive Summary" in DATA_QUALITY_SYSTEM_PROMPT
    assert "Preventive Measures" in DATA_QUALITY_SYSTEM_PROMPT
