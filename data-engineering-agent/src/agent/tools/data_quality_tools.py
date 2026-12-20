import re
import os
from pathlib import Path

import pandas as pd

from langchain_core.tools import tool
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

def get_data_path() -> Path:
    configured_path = os.getenv("DATA_FILE_PATH")
    if not configured_path:
        raise RuntimeError("DATA_FILE_PATH is not configured")

    path = Path(configured_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_customer_data() -> pd.DataFrame:
    data_path = get_data_path()
    if not data_path.is_file():
        raise FileNotFoundError("Customer dataset not found: {data_path}")
    return pd.read_csv(data_path)


@tool
def inspect_schema() -> dict:
    """Inspect dataset columns, data types, and row count."""

    df = read_customer_data()

    return {
        "columns": list(df.columns),
        "data_types": df.dtypes.astype(str).to_dict(),
        "row_count": len(df)
    }


@tool
def check_missing_values() -> dict:
    """Find missing values in each dataset column."""

    df = read_customer_data()

    return {
        column: int(count)
        for column, count in df.isnull().sum().items()
    }


@tool
def check_duplicates() -> dict:
    """Find duplicate customer IDs and duplicate rows."""

    df = read_customer_data()

    return {
        "duplicate_customer_ids":
            int(df["customer_id"].duplicated().sum()),

        "duplicate_rows":
            int(df.duplicated().sum())
    }


@tool
def profile_dataset() -> dict:
    """Generate basic dataset statistics."""

    df = read_customer_data()

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "numeric_summary":
            df.describe().to_dict(),
        "unique_customers":
            int(df["customer_id"].nunique())
    }

@tool
def check_invalid_emails() -> dict:
    """Find invalid email addresses and return their row numbers and values."""
    df = read_customer_data()

    email_pattern = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"

    invalid_records = []

    for index, email in df["email"].items():
        if pd.isna(email) or str(email).strip() == "":
            continue

        email = str(email).strip()

        if not re.match(email_pattern, email):
            invalid_records.append({
                "row_number": int(index + 2),
                "email": email
            })

    return {
        "invalid_email_count": len(invalid_records),
        "invalid_records": invalid_records
    }


@tool
def validate_business_rules() -> dict:
    """
    Validate customer data against mandatory
    business rules and identify violations.
    """

    df = read_customer_data()

    def is_missing(column):
        return (
            column.isna()
            | column.astype(str).str.strip().eq("")
        )

    age = pd.to_numeric(
        df["age"],
        errors="coerce"
    )

    invalid_age = (
        age.isna()
        | (age < 18)
        | (age > 100)
    )

    rules = [
        {
            "rule": "Customer ID is mandatory",
            "severity": "CRITICAL",
            "violations": int(
                is_missing(df["customer_id"]).sum()
            )
        },
        {
            "rule": "Customer ID must be unique",
            "severity": "CRITICAL",
            "violations": int(
                df["customer_id"]
                .dropna()
                .duplicated()
                .sum()
            )
        },
        {
            "rule": "Customer name is mandatory",
            "severity": "HIGH",
            "violations": int(
                is_missing(df["name"]).sum()
            )
        },
        {
            "rule": "Customer email is mandatory",
            "severity": "HIGH",
            "violations": int(
                is_missing(df["email"]).sum()
            )
        },
        {
            "rule": "Age must be between 18 and 100",
            "severity": "HIGH",
            "violations": int(invalid_age.sum())
        }
    ]

    return {
        "total_records": len(df),
        "total_rules": len(rules),
        "failed_rules": sum(
            rule["violations"] > 0
            for rule in rules
        ),
        "total_violations": sum(
            rule["violations"]
            for rule in rules
        ),
        "rule_results": rules
    }
