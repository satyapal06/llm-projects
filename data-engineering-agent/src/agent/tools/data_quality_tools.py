"""Deterministic read-only checks; graph tools share an invocation snapshot."""

import re
from _thread import LockType
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import pandas as pd
from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from agent.config import get_data_path
from agent.state import AgentState

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def read_customer_data(path: Path | None = None) -> pd.DataFrame:
    path = path or get_data_path()
    if not path.is_file():
        raise FileNotFoundError(f"Customer dataset not found: {path}")
    try:
        return pd.read_csv(path, dtype={"customer_id": "string"})
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError("Dataset is empty or malformed") from exc


@dataclass
class RunContext:
    """One lazy snapshot per invocation, shared by concurrent tool calls."""

    path: Path = field(default_factory=get_data_path)
    _frame: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _lock: LockType = field(default_factory=Lock, init=False, repr=False)

    def read(self) -> pd.DataFrame:
        with self._lock:
            if self._frame is None:
                self._frame = read_customer_data(self.path)
            return self._frame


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
    summary = {} if numeric.empty else numeric.describe().to_dict()
    # No non-standard JSON NaN/Infinity values.
    summary = {
        k: {
            metric: (
                float(value) if pd.notna(value) and abs(value) != float("inf") else None
            )
            for metric, value in stats.items()
        }
        for k, stats in summary.items()
    }
    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "numeric_summary": summary,
        "unique_customers": int(
            df.loc[~is_missing(df["customer_id"]), "customer_id"].str.strip().nunique()
        )
        if "customer_id" in df
        else None,
    }


def _emails(df):
    require_columns(df, "email")
    invalid = [
        int(i + 2)
        for i, value in df["email"].items()
        if pd.notna(value)
        and str(value).strip()
        and not EMAIL_PATTERN.fullmatch(str(value).strip())
    ]
    return {
        "invalid_email_count": len(invalid),
        "invalid_records": [{"row_number": row} for row in invalid],
    }


def _rules(df):
    require_columns(df, "customer_id", "name", "email", "age")
    ids = df.loc[~is_missing(df["customer_id"]), "customer_id"].str.strip()
    age = pd.to_numeric(df["age"], errors="coerce")
    rules = [
        (
            "customer_id_required",
            "customer_id",
            "MISSING_VALUE",
            "CRITICAL",
            is_missing(df["customer_id"]).sum(),
        ),
        (
            "customer_id_unique",
            "customer_id",
            "DUPLICATE",
            "CRITICAL",
            ids.duplicated().sum(),
        ),
        (
            "name_required",
            "name",
            "MISSING_VALUE",
            "HIGH",
            is_missing(df["name"]).sum(),
        ),
        (
            "email_required",
            "email",
            "MISSING_VALUE",
            "HIGH",
            is_missing(df["email"]).sum(),
        ),
        (
            "age_range",
            "age",
            "BUSINESS_RULE",
            "HIGH",
            (age.isna() | ~age.between(18, 100)).sum(),
        ),
    ]
    results = [
        {
            "rule": rule,
            "column": col,
            "issue_type": issue,
            "severity": severity,
            "violations": int(count),
        }
        for rule, col, issue, severity, count in rules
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
        return check(read_customer_data())

    return tool(name, description=description)(run)


def _graph_tool(name, description, check):
    def run(runtime: ToolRuntime[RunContext, AgentState]) -> dict:
        context = runtime.context
        if not isinstance(context, RunContext):
            raise TypeError("RunContext is required; invoke via AgentService")
        return check(context.read())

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
