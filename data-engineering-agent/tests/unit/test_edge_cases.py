import pytest

from agent.tools.data_quality_tools import (
    check_duplicates,
    check_invalid_emails,
    check_missing_values,
    inspect_schema,
    profile_dataset,
    validate_business_rules,
)


def test_blank_and_missing_values(dataset):
    dataset.write_text("customer_id,name,email,age\n1,   , ,30\n2,A,a@example.com,31\n")
    assert check_missing_values.invoke({})["name"] == 1
    assert check_missing_values.invoke({})["email"] == 1


def test_duplicate_ids_preserve_leading_zero(dataset):
    dataset.write_text(
        "customer_id,name,email,age\n001,A,a@example.com,30\n1,B,b@example.com,30\n001,C,c@example.com,30\n"
    )
    assert check_duplicates.invoke({})["duplicate_customer_ids"] == 1


def test_missing_column(dataset):
    dataset.write_text("id,name\n1,A\n")
    with pytest.raises(ValueError, match="Required columns"):
        check_invalid_emails.invoke({})


def test_bad_age(dataset):
    dataset.write_text("customer_id,name,email,age\n1,A,a@example.com,bad\n")
    assert validate_business_rules.invoke({})["total_violations"] == 1


def test_missing_file(dataset):
    dataset.unlink()
    with pytest.raises(FileNotFoundError, match="customers.csv"):
        inspect_schema.invoke({})


def test_empty_file(dataset):
    dataset.write_text("")
    with pytest.raises(ValueError, match="CSV file is empty"):
        inspect_schema.invoke({})


def test_header_only(dataset):
    dataset.write_text("customer_id,name,email,age\n")
    assert profile_dataset.invoke({})["total_rows"] == 0


def test_no_pii_in_email_results(dataset):
    dataset.write_text("customer_id,email\n1,secret-invalid-address\n")
    result = check_invalid_emails.invoke({})
    assert result["invalid_email_count"] == 1
    assert "secret-invalid-address" not in str(result)


def test_malformed_csv(dataset):
    dataset.write_text('customer_id,name\n1,"unclosed\n')
    with pytest.raises(ValueError, match="Malformed CSV near line 2"):
        inspect_schema.invoke({})
