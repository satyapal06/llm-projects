"""Deterministic read-only checks; graph tools share an invocation snapshot."""

from __future__ import annotations

import re
from _thread import LockType
from collections.abc import Callable
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from threading import Lock

import pandas as pd
from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from agent.config import get_data_path
from agent.engines.base import DataQualityEngine
from agent.models.tool_results import (
    EXPECTED_CUSTOMER_RULES,
    DatasetMetadata,
    validate_tool_result,
)
from agent.privacy_policy import ALLOWED_NUMERIC_COLUMNS, MIN_AGGREGATION_COUNT
from agent.state import AgentState
from agent.validation.csv_validator import CSVValidationError, read_validated_csv
from agent.validation.evidence_validator import validate_against_metadata

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def read_customer_data(path: Path | None = None) -> pd.DataFrame:
    path = path or get_data_path()

    content = read_validated_csv(path)

    try:
        return pd.read_csv(
            StringIO(content),
            dtype={"customer_id": "string"},
            keep_default_na=False,
            na_values=[""],
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        raise CSVValidationError("Dataset is empty or malformed") from None


@dataclass
class PandasDataQualityEngine:
    """One lazy snapshot per invocation, shared by concurrent tool calls."""

    path: Path = field(default_factory=get_data_path)
    _frame: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _lock: LockType = field(default_factory=Lock, init=False, repr=False)

    def read(self) -> pd.DataFrame:
        with self._lock:
            if self._frame is None:
                self._frame = read_customer_data(self.path)
            return self._frame

    def run_check(self, check_name: str) -> dict:

        checks = {name: function for name, _, function in CHECKS}

        if check_name not in checks:
            raise ValueError("Unsupported data quality check")

        return checks[check_name](self.read())

    def metadata(self) -> dict:

        df = self.read()

        return {
            "dataset_name": self.path.name,
            "row_count": len(df),
            "columns": list(df.columns),
        }


@dataclass
class RunContext:
    engine: DataQualityEngine = field(default_factory=PandasDataQualityEngine)


def require_columns(df: pd.DataFrame, *columns: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Required columns missing: {', '.join(missing)}")


def is_missing(column: pd.Series) -> pd.Series:
    return column.isna() | column.astype("string").str.strip().eq("").fillna(False)


def _inspect(df):
    return {
        "columns": list(df.columns),
        "data_types": df.dtypes.astype(str).to_dict(),
        "row_count": len(df),
    }


def _missing(df):
    return {column: int(is_missing(df[column]).sum()) for column in df.columns}


def _duplicates(df):
    require_columns(df, "customer_id")
    ids = df.loc[~is_missing(df["customer_id"]), "customer_id"].str.strip()
    return {
        "duplicate_customer_ids": int(ids.duplicated().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def _profile(df):

    numeric = df.select_dtypes(include="number")

    summary = {}
    suppressed_columns = []

    for column in numeric.columns:
        if column not in ALLOWED_NUMERIC_COLUMNS:
            suppressed_columns.append(column)
            continue

        values = numeric[column].dropna()

        if len(values) < MIN_AGGREGATION_COUNT:
            suppressed_columns.append(column)
            continue

        mean = float(values.mean())

        if not pd.notna(mean) or abs(mean) == float("inf"):
            suppressed_columns.append(column)
            continue

        summary[column] = {"count": len(values), "mean": round(mean, 1)}

    unique_customers = None

    if "customer_id" in df:
        valid_ids = df.loc[~is_missing(df["customer_id"]), "customer_id"]

        unique_customers = int(valid_ids.str.strip().nunique())

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "numeric_summary": summary,
        "suppressed_columns": suppressed_columns,
        "unique_customers": unique_customers,
    }


def _emails(df):

    require_columns(df, "email")

    invalid_records = []

    for record_number, email in enumerate(df["email"], start=1):
        if pd.isna(email):
            continue

        value = str(email).strip()

        if not value:
            continue

        if not EMAIL_PATTERN.fullmatch(value):
            invalid_records.append({"record_number": record_number})

    return {
        "invalid_email_count": len(invalid_records),
        "invalid_records": invalid_records[:20],
        "records_truncated": len(invalid_records) > 20,
    }


def _rules(df):
    require_columns(df, "customer_id", "name", "email", "age")
    ids = df.loc[~is_missing(df["customer_id"]), "customer_id"].str.strip()
    age = pd.to_numeric(df["age"], errors="coerce")
    counts = {
        "customer_id_required": is_missing(df["customer_id"]).sum(),
        "customer_id_unique": ids.duplicated().sum(),
        "name_required": is_missing(df["name"]).sum(),
        "email_required": is_missing(df["email"]).sum(),
        "age_range": (age.isna() | ~age.between(18, 100)).sum(),
    }
    results = [
        {
            "rule": rule,
            "column": column,
            "issue_type": issue,
            "severity": severity,
            "violations": int(counts[rule]),
        }
        for rule, (column, issue, severity) in EXPECTED_CUSTOMER_RULES.items()
    ]
    return {
        "total_records": len(df),
        "total_rules": len(results),
        "failed_rules": sum(r["violations"] > 0 for r in results),
        "total_violations": sum(r["violations"] for r in results),
        "rule_results": results,
    }


CHECKS: tuple[tuple[str, str, Callable], ...] = (
    ("inspect_schema", "Inspect dataset columns, data types, and row count.", _inspect),
    ("check_missing_values", "Find null or blank values per column.", _missing),
    (
        "check_duplicates",
        "Count duplicate customer IDs and exact duplicate rows.",
        _duplicates,
    ),
    (
        "profile_dataset",
        "Summarize dataset dimensions and numeric statistics.",
        _profile,
    ),
    (
        "check_invalid_emails",
        "Count invalid email formats and record row numbers; excludes missing emails.",
        _emails,
    ),
    (
        "validate_business_rules",
        "Validate required IDs, unique IDs, names, emails and age range.",
        _rules,
    ),
)


def _standalone(name, description, check):
    def run() -> dict:
        return validate_tool_result(name, check(read_customer_data()))

    return tool(name, description=description)(run)


def _graph_tool(name, description, check):

    def run(runtime: ToolRuntime[RunContext, AgentState]) -> dict:

        context = runtime.context

        if not isinstance(context, RunContext):
            raise TypeError("RunContext is required")

        result = validate_tool_result(name, context.engine.run_check(name))
        metadata = DatasetMetadata.model_validate(context.engine.metadata())
        validate_against_metadata(name, result, metadata)
        return result

    return tool(name, description=description)(run)


(
    inspect_schema,
    check_missing_values,
    check_duplicates,
    profile_dataset,
    check_invalid_emails,
    validate_business_rules,
) = [_standalone(*spec) for spec in CHECKS]


def graph_tools():
    return [_graph_tool(*spec) for spec in CHECKS]
