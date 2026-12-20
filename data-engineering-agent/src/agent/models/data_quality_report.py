"""Validated, versioned report contract."""
from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.quality_policy import (
    derive_quality_status
)

class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class IssueType(StrEnum):
    MISSING_VALUE = "MISSING_VALUE"
    DUPLICATE = "DUPLICATE"
    INVALID_FORMAT = "INVALID_FORMAT"
    BUSINESS_RULE = "BUSINESS_RULE"


class QualityStatus(StrEnum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    issue_type: IssueType
    severity: Severity
    affected_records: int = Field(gt=0)
    affected_percentage: float = Field(ge=0, le=100)
    evidence: str


class ReportAdvice(BaseModel):
    """LLM owns narrative only, never metrics or quality status."""

    executive_summary: str
    potential_root_causes: list[str]
    business_impact: list[str]
    recommended_actions: list[str]
    preventive_measures: list[str]


class DataQualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1.0"] = "1.0"
    report_id: UUID = Field(default_factory=uuid4)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset_name: str
    total_records: int = Field(ge=0)
    columns: list[str]
    overall_status: QualityStatus
    findings: list[Finding]
    checks_performed: list[str]
    limitations: list[str]
    advice: ReportAdvice | None = None

    @model_validator(mode="after")
    def validate_counts(self):
        seen = set()
        for finding in self.findings:
            key = (finding.column, finding.issue_type)
            if key in seen:
                raise ValueError("Duplicate finding")
            seen.add(key)
            if not self.total_records or finding.affected_records > self.total_records:
                raise ValueError("Affected count exceeds dataset size")
            expected = 100 * finding.affected_records / self.total_records
            if abs(expected - finding.affected_percentage) > 0.01:
                raise ValueError("Inconsistent affected percentage")
        return self

    @model_validator(mode="after")
    def validate_status(self):

        expected_status = derive_quality_status(
            total_records=self.total_records,
            checks_performed=self.checks_performed,
            severities=[
                finding.severity.value
                for finding in self.findings
            ]
        )

        if self.overall_status.value != expected_status:
            raise ValueError(
                f"Overall status must be "
                f"{expected_status}"
            )

        return self

