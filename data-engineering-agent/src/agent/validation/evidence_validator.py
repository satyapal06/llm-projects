"""Validate check results against one snapshot and one another."""

from agent.models.tool_results import (
    EXPECTED_CUSTOMER_RULES,
    DatasetMetadata,
    validate_tool_result,
)
from agent.privacy_policy import ALLOWED_NUMERIC_COLUMNS, MIN_AGGREGATION_COUNT


def validate_against_metadata(
    tool_name: str, result: dict, metadata: DatasetMetadata
) -> None:
    total = metadata.row_count
    columns = set(metadata.columns)

    if tool_name == "inspect_schema":
        if result["row_count"] != total or result["columns"] != metadata.columns:
            raise ValueError("Schema disagrees with snapshot metadata")

    elif tool_name == "check_missing_values":
        if set(result) != columns:
            raise ValueError("Missing-value check must cover every column")
        if any(count > total for count in result.values()):
            raise ValueError("Missing count exceeds dataset size")

    elif tool_name == "check_duplicates":
        if "customer_id" not in columns:
            raise ValueError("Required customer_id missing")
        if max(result.values()) > max(total - 1, 0):
            raise ValueError("Duplicate count exceeds dataset size")

    elif tool_name == "profile_dataset":
        if result["total_rows"] != total or result["total_columns"] != len(columns):
            raise ValueError("Profile disagrees with snapshot metadata")
        summary = result["numeric_summary"]
        suppressed = set(result["suppressed_columns"])
        if not (set(summary) | suppressed).issubset(columns):
            raise ValueError("Unknown profiled or suppressed column")
        if not set(summary).issubset(ALLOWED_NUMERIC_COLUMNS):
            raise ValueError("Unauthorized numeric statistics")
        for stats in summary.values():
            if stats["count"] < MIN_AGGREGATION_COUNT:
                raise ValueError("Insufficient records for aggregation")
        if ("customer_id" in columns) != (result["unique_customers"] is not None):
            raise ValueError("Incorrect unique customer metric")

    elif tool_name == "check_invalid_emails":
        if "email" not in columns:
            raise ValueError("Required email column missing")
        if result["invalid_email_count"] > total:
            raise ValueError("Invalid email count exceeds dataset size")
        if any(r["record_number"] > total for r in result["invalid_records"]):
            raise ValueError("Invalid record number")

    elif tool_name == "validate_business_rules":
        if result["total_records"] != total:
            raise ValueError("Business rule row count disagrees")
        required = {definition[0] for definition in EXPECTED_CUSTOMER_RULES.values()}
        if not required.issubset(columns):
            raise ValueError("Required business rule columns missing")
    else:
        raise ValueError("Unsupported data quality tool")


def validate_cross_check_consistency(evidence: dict, metadata: DatasetMetadata) -> None:
    missing = evidence.get("check_missing_values")
    duplicates = evidence.get("check_duplicates")
    profile = evidence.get("profile_dataset")
    emails = evidence.get("check_invalid_emails")
    rules = evidence.get("validate_business_rules")
    total = metadata.row_count

    if rules is not None:
        counts = {r["rule"]: r["violations"] for r in rules["rule_results"]}
        if missing is not None:
            for rule, column in (
                ("customer_id_required", "customer_id"),
                ("name_required", "name"),
                ("email_required", "email"),
            ):
                if counts[rule] != missing[column]:
                    raise ValueError(
                        "Business rules disagree with missing-value evidence"
                    )
            if counts["age_range"] < missing["age"]:
                raise ValueError("Age violations cannot be less than missing ages")
        if duplicates is not None and (
            counts["customer_id_unique"] != duplicates["duplicate_customer_ids"]
        ):
            raise ValueError("Business rules disagree with duplicate evidence")
        if counts["customer_id_unique"] > max(
            total - counts["customer_id_required"] - 1, 0
        ):
            raise ValueError("Duplicate rule exceeds non-missing IDs")
        if emails is not None and (
            emails["invalid_email_count"] > total - counts["email_required"]
        ):
            raise ValueError("Invalid emails exceed non-missing emails")

    if missing is None:
        return
    if emails is not None and emails["invalid_email_count"] > total - missing["email"]:
        raise ValueError("Invalid emails exceed non-missing emails")
    if duplicates is not None and (
        duplicates["duplicate_customer_ids"]
        > max(total - missing["customer_id"] - 1, 0)
    ):
        raise ValueError("Duplicate count exceeds non-missing IDs")

    if profile is not None:
        for column, stats in profile["numeric_summary"].items():
            if stats["count"] > total - missing[column]:
                raise ValueError("Profile count exceeds non-missing records")
        unique = profile["unique_customers"]
        if unique is not None:
            non_missing = total - missing["customer_id"]
            if unique > non_missing or (non_missing > 0 and unique == 0):
                raise ValueError(
                    "Unique customer count disagrees with missing-value evidence"
                )
            if duplicates is not None and (
                non_missing - unique != duplicates["duplicate_customer_ids"]
            ):
                raise ValueError("Profile and duplicate evidence disagree")


def validate_evidence(
    evidence: dict, failed: set, snapshot_metadata: DatasetMetadata
) -> tuple[dict, set]:
    """Reject individual invalid checks; fail closed on conflicting valid checks."""
    validated = {}
    rejected = set(failed)
    for tool_name, result in evidence.items():
        if tool_name in rejected:
            continue
        try:
            clean_result = validate_tool_result(tool_name, result)
            validate_against_metadata(tool_name, clean_result, snapshot_metadata)
            validated[tool_name] = clean_result
        except (ValueError, TypeError):
            rejected.add(tool_name)

    validate_cross_check_consistency(validated, snapshot_metadata)
    return validated, rejected
