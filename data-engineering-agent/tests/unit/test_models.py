import pytest
from pydantic import ValidationError

from agent.models.data_quality_report import DataQualityReport, Finding
from agent.nodes.report_generator import assemble_report


def test_partial_evidence_is_unknown():
    report = assemble_report(
        {"inspect_schema": {"row_count": 8, "columns": ["email"]}}, set(), "sample.csv"
    )
    assert report.overall_status == "UNKNOWN"


def test_rejects_inconsistent_counts():
    with pytest.raises(ValueError, match="disagree"):
        assemble_report(
            {
                "inspect_schema": {"row_count": 8, "columns": []},
                "profile_dataset": {"total_rows": 9},
            },
            set(),
            "sample.csv",
        )


def test_rejects_impossible_percentage():
    f = Finding(
        column="email",
        issue_type="MISSING_VALUE",
        severity="HIGH",
        affected_records=2,
        affected_percentage=99,
        evidence="test",
    )
    with pytest.raises(ValidationError, match="percentage"):
        DataQualityReport(
            dataset_name="sample.csv",
            total_records=8,
            columns=["email"],
            overall_status="FAIL",
            findings=[f],
            checks_performed=[],
            limitations=[],
        )


def test_invalid_severity():
    with pytest.raises(ValidationError):
        Finding(
            column="email",
            issue_type="MISSING_VALUE",
            severity="EXTREME",
            affected_records=2,
            affected_percentage=25,
            evidence="test",
        )


def test_rejects_contradictory_report():
    finding = Finding(
        column="email",
        issue_type="MISSING_VALUE",
        severity="HIGH",
        affected_records=1,
        affected_percentage=100,
        evidence="check_missing_values",
    )

    with pytest.raises(ValidationError):
        DataQualityReport(
            dataset_name="sample.csv",
            total_records=1,
            columns=["email"],
            overall_status="PASS",
            findings=[finding],
            checks_performed=["check_missing_values"],
            limitations=[],
        )
