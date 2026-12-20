REQUIRED_CHECKS = frozenset({
    "inspect_schema",
    "check_missing_values",
    "check_duplicates",
    "profile_dataset",
    "check_invalid_emails",
    "validate_business_rules"
})


def derive_quality_status(
    total_records: int,
    checks_performed,
    severities
) -> str:

    severities = set(severities)

    if severities.intersection({
        "CRITICAL",
        "HIGH"
    }):
        return "FAIL"

    if total_records == 0:
        return "UNKNOWN"

    if not REQUIRED_CHECKS.issubset(
        checks_performed
    ):
        return "UNKNOWN"

    if severities:
        return "WARNING"

    return "PASS"
