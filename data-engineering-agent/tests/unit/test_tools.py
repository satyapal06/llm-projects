from agent.tools.data_quality_tools import (
    check_duplicates,
    check_invalid_emails,
    check_missing_values,
    inspect_schema,
    profile_dataset,
    validate_business_rules,
)


def test_inspect_schema():
    result = inspect_schema.invoke({})

    assert result["row_count"] == 8
    assert result["columns"] == [
        "customer_id",
        "name",
        "email",
        "city",
        "age",
    ]
    assert result["data_types"]["customer_id"] in {"str", "string"}


def test_check_missing_values():
    result = check_missing_values.invoke({})

    assert result["name"] == 1
    assert result["email"] == 2
    assert result["city"] == 0


def test_check_duplicates():
    result = check_duplicates.invoke({})

    assert result["duplicate_customer_ids"] == 0
    assert result["duplicate_rows"] == 0


def test_profile_dataset():
    result = profile_dataset.invoke({})

    assert result["total_rows"] == 8
    assert result["total_columns"] == 5
    assert result["unique_customers"] == 8


def test_check_invalid_emails():
    result = check_invalid_emails.invoke({})

    assert result["invalid_email_count"] == 1
    assert result["invalid_records"][0]["record_number"] == 7


def test_validate_business_rules():
    result = validate_business_rules.invoke({})

    assert result["total_records"] == 8
    assert result["total_rules"] == 5
    assert result["failed_rules"] == 2

def test_invalid_email_logical_record_number(dataset):

    dataset.write_text(
        "customer_id,email\n"
        "\n"
        "1,invalid-email\n"
    )

    result = check_invalid_emails.invoke({})

    assert result["invalid_email_count"] == 1

    assert result["invalid_records"] == [
        {"record_number": 1}
    ]
