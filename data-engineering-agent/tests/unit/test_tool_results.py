from copy import deepcopy

import pytest
from pydantic import ValidationError

from agent.models.tool_results import (
    TOOL_RESULT_MODELS,
    DatasetMetadata,
    validate_tool_result,
)
from agent.nodes.report_generator import assemble_report
from agent.quality_policy import REQUIRED_CHECKS
from agent.tools.data_quality_tools import CHECKS, PandasDataQualityEngine
from agent.validation.evidence_validator import validate_evidence


def test_registry_matches_required_checks():
    assert set(TOOL_RESULT_MODELS) == REQUIRED_CHECKS == {name for name, _, _ in CHECKS}


@pytest.mark.parametrize("tool_name", sorted(TOOL_RESULT_MODELS))
def test_valid_tool_results(dataset, tool_name):
    engine = PandasDataQualityEngine(path=dataset)
    result = engine.run_check(tool_name)
    assert validate_tool_result(tool_name, result) == result


@pytest.mark.parametrize("tool_name", sorted(TOOL_RESULT_MODELS))
def test_empty_tool_results_rejected(tool_name):
    with pytest.raises(ValidationError):
        validate_tool_result(tool_name, {})


@pytest.mark.parametrize(
    "tool_name, invalid_result",
    [
        ("inspect_schema", {"columns": ["id"], "data_types": {}, "row_count": 8}),
        ("check_missing_values", {"email": -1}),
        ("check_missing_values", {"email": "0"}),
        ("check_missing_values", {"email": False}),
        ("check_duplicates", {"duplicate_customer_ids": -1, "duplicate_rows": 0}),
        ("check_duplicates", {"duplicate_customer_ids": 0}),
        (
            "check_duplicates",
            {"duplicate_customer_ids": 0, "duplicate_rows": 0, "raw": "secret"},
        ),
        (
            "profile_dataset",
            {
                "total_rows": 8,
                "total_columns": 4,
                "numeric_summary": {},
                "suppressed_columns": [],
                "unique_customers": 100,
            },
        ),
        (
            "profile_dataset",
            {
                "total_rows": 8,
                "total_columns": 4,
                "numeric_summary": {"age": {"count": 8, "mean": float("nan")}},
                "suppressed_columns": [],
                "unique_customers": 8,
            },
        ),
        (
            "check_invalid_emails",
            {
                "invalid_email_count": 3,
                "invalid_records": [],
                "records_truncated": False,
            },
        ),
        (
            "check_invalid_emails",
            {
                "invalid_email_count": 2,
                "invalid_records": [{"record_number": 1}] * 2,
                "records_truncated": False,
            },
        ),
        (
            "validate_business_rules",
            {
                "total_records": 8,
                "total_rules": 0,
                "failed_rules": 0,
                "total_violations": 0,
                "rule_results": [],
            },
        ),
    ],
)
def test_invalid_tool_results(tool_name, invalid_result):
    with pytest.raises(ValidationError):
        validate_tool_result(tool_name, invalid_result)


@pytest.mark.parametrize("tool_name", sorted(TOOL_RESULT_MODELS))
def test_inconsistent_metadata(dataset, tool_name):
    engine = PandasDataQualityEngine(path=dataset)
    result = engine.run_check(tool_name)
    metadata = DatasetMetadata(
        dataset_name="sample.csv", row_count=0, columns=["unrelated_column"]
    )
    validated, rejected = validate_evidence({tool_name: result}, set(), metadata)
    assert validated == {}
    assert rejected == {tool_name}


def _snapshot(dataset):
    engine = PandasDataQualityEngine(path=dataset)
    evidence = {name: engine.run_check(name) for name in TOOL_RESULT_MODELS}
    return evidence, engine.metadata()


def test_contradictory_duplicate_evidence(dataset):
    evidence, metadata = _snapshot(dataset)
    duplicates = evidence["check_duplicates"]
    duplicates["duplicate_customer_ids"] = (
        0 if duplicates["duplicate_customer_ids"] else 1
    )
    with pytest.raises(ValueError, match="disagree"):
        validate_evidence(evidence, set(), DatasetMetadata.model_validate(metadata))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["rule_results"].pop(),
        lambda r: r["rule_results"][0].update(severity="LOW"),
        lambda r: r.update(total_violations=r["total_violations"] + 1),
        lambda r: r.update(failed_rules=r["failed_rules"] + 1),
        lambda r: r["rule_results"].append(deepcopy(r["rule_results"][0])),
    ],
)
def test_business_rules_cannot_be_omitted_or_reclassified(dataset, mutation):
    evidence, _ = _snapshot(dataset)
    result = evidence["validate_business_rules"]
    mutation(result)
    with pytest.raises(ValidationError):
        validate_tool_result("validate_business_rules", result)


@pytest.mark.parametrize("tool_name", sorted(TOOL_RESULT_MODELS))
def test_any_incomplete_check_prevents_pass(dataset, tool_name):
    dataset.write_text("customer_id,name,email,age\n1,A,a@example.com,30\n")
    evidence, metadata = _snapshot(dataset)
    evidence[tool_name] = {}
    report = assemble_report(
        evidence, set(), metadata["dataset_name"], snapshot_metadata=metadata
    )
    assert report.overall_status == "UNKNOWN"
    assert tool_name not in report.checks_performed
    assert (
        f"Tool failed or returned invalid evidence: {tool_name}" in report.limitations
    )


@pytest.mark.parametrize(
    "rows, expected",
    [
        ("", "UNKNOWN"),
        ("1,A,a@example.com,30\n", "PASS"),
        ("1,A,bad,30\n", "WARNING"),
        ("1,A,a@example.com,12\n", "FAIL"),
        ("1,A,a@example.com,30\n1,B,b@example.com,30\n", "FAIL"),
        ("1, ,a@example.com,30\n", "FAIL"),
    ],
)
def test_report_status_with_complete_valid_results(dataset, rows, expected):
    dataset.write_text("customer_id,name,email,age\n" + rows)
    evidence, metadata = _snapshot(dataset)
    result = assemble_report(
        evidence, set(), metadata["dataset_name"], snapshot_metadata=metadata
    )
    assert result.overall_status == expected
    assert set(result.checks_performed) == REQUIRED_CHECKS


def test_invalid_check_preserves_confirmed_failure(dataset):
    evidence, metadata = _snapshot(dataset)
    evidence["profile_dataset"] = {}
    report = assemble_report(
        evidence, set(), metadata["dataset_name"], snapshot_metadata=metadata
    )
    assert report.overall_status == "FAIL"
    assert "profile_dataset" not in report.checks_performed


def test_all_invalid_results_produce_no_report(dataset):
    _, metadata = _snapshot(dataset)
    assert (
        assemble_report(
            {name: {} for name in TOOL_RESULT_MODELS},
            set(),
            metadata["dataset_name"],
            snapshot_metadata=metadata,
        )
        is None
    )


def test_dataset_identity_must_match(dataset):
    evidence, metadata = _snapshot(dataset)
    with pytest.raises(ValueError, match="identity"):
        assemble_report(evidence, set(), "another.csv", snapshot_metadata=metadata)


def test_duplicate_metadata_columns_rejected():
    with pytest.raises(ValidationError):
        DatasetMetadata(dataset_name="sample.csv", row_count=1, columns=["id", "id"])


def test_profile_privacy_is_enforced_for_other_engines(dataset):
    evidence, metadata = _snapshot(dataset)
    result = evidence["profile_dataset"]
    result["numeric_summary"]["customer_id"] = {"count": 8, "mean": 2.0}
    validated, failed = validate_evidence(
        {"profile_dataset": result}, set(), DatasetMetadata.model_validate(metadata)
    )
    assert validated == {}
    assert failed == {"profile_dataset"}


def test_unsupported_tool_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        validate_tool_result("unexpected", {})


def test_invalid_email_count_cannot_exceed_non_missing(dataset):
    dataset.write_text("customer_id,name,email,age\n1,A,,30\n")
    evidence, metadata = _snapshot(dataset)
    evidence["check_invalid_emails"] = {
        "invalid_email_count": 1,
        "invalid_records": [{"record_number": 1}],
        "records_truncated": False,
    }
    with pytest.raises(ValueError, match="non-missing"):
        validate_evidence(evidence, set(), DatasetMetadata.model_validate(metadata))
