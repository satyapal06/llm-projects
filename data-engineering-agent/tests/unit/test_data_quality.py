from agent.tools.data_quality_tools import (
    check_invalid_emails,
    check_missing_values,
    validate_business_rules,
)


def test_missing_and_invalid_values_are_reported():
    missing = check_missing_values.invoke({})
    invalid_emails = check_invalid_emails.invoke({})
    rules = validate_business_rules.invoke({})

    assert missing["email"] == 2
    assert invalid_emails["invalid_email_count"] == 1
    assert rules["total_violations"] > 0
