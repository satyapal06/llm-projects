"""Strict contracts for the six customer data-quality check results."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonEmptyString = Annotated[str, Field(min_length=1)]

EXPECTED_CUSTOMER_RULES = {
    "customer_id_required": ("customer_id", "MISSING_VALUE", "CRITICAL"),
    "customer_id_unique": ("customer_id", "DUPLICATE", "CRITICAL"),
    "name_required": ("name", "MISSING_VALUE", "HIGH"),
    "email_required": ("email", "MISSING_VALUE", "HIGH"),
    "age_range": ("age", "BUSINESS_RULE", "HIGH"),
}


class StrictResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class SchemaCheckResult(StrictResult):
    columns: list[NonEmptyString] = Field(min_length=1)
    data_types: dict[str, NonEmptyString]
    row_count: NonNegativeInt

    @model_validator(mode="after")
    def validate_schema(self):
        if len(self.columns) != len(set(self.columns)):
            raise ValueError("Duplicate schema columns")
        if set(self.columns) != set(self.data_types):
            raise ValueError("Data types must cover every schema column")
        return self


class MissingValuesCheckResult(RootModel[dict[NonEmptyString, NonNegativeInt]]):
    model_config = ConfigDict(strict=True)

    @model_validator(mode="after")
    def validate_counts(self):
        if not self.root:
            raise ValueError("Missing-value results cannot be empty")
        return self


class DuplicateCheckResult(StrictResult):
    duplicate_customer_ids: NonNegativeInt
    duplicate_rows: NonNegativeInt


class NumericColumnSummary(StrictResult):
    count: PositiveInt
    mean: float


class ProfileCheckResult(StrictResult):
    total_rows: NonNegativeInt
    total_columns: PositiveInt
    numeric_summary: dict[str, NumericColumnSummary]
    suppressed_columns: list[str]
    unique_customers: NonNegativeInt | None

    @model_validator(mode="after")
    def validate_profile(self):
        if len(self.suppressed_columns) != len(set(self.suppressed_columns)):
            raise ValueError("Duplicate suppressed columns")
        if set(self.numeric_summary).intersection(self.suppressed_columns):
            raise ValueError("A column cannot be profiled and suppressed")
        if (
            self.unique_customers is not None
            and self.unique_customers > self.total_rows
        ):
            raise ValueError("Unique customers exceed total records")
        for summary in self.numeric_summary.values():
            if summary.count > self.total_rows:
                raise ValueError("Numeric count exceeds total records")
        return self


class InvalidRecord(StrictResult):
    record_number: PositiveInt


class InvalidEmailCheckResult(StrictResult):
    invalid_email_count: NonNegativeInt
    invalid_records: list[InvalidRecord] = Field(max_length=20)
    records_truncated: bool

    @model_validator(mode="after")
    def validate_email_counts(self):
        if len(self.invalid_records) != min(self.invalid_email_count, 20):
            raise ValueError("Inconsistent invalid-email record count")
        if self.records_truncated != (self.invalid_email_count > 20):
            raise ValueError("Incorrect records_truncated flag")
        numbers = [record.record_number for record in self.invalid_records]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Duplicate record references")
        return self


class BusinessRuleResult(StrictResult):
    rule: NonEmptyString
    column: NonEmptyString
    issue_type: Literal["MISSING_VALUE", "DUPLICATE", "INVALID_FORMAT", "BUSINESS_RULE"]
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    violations: NonNegativeInt


class BusinessRulesCheckResult(StrictResult):
    total_records: NonNegativeInt
    total_rules: NonNegativeInt
    failed_rules: NonNegativeInt
    total_violations: NonNegativeInt
    rule_results: list[BusinessRuleResult]

    @model_validator(mode="after")
    def validate_business_rules(self):
        names = [result.rule for result in self.rule_results]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate business rule")
        if set(names) != set(EXPECTED_CUSTOMER_RULES):
            raise ValueError("Incomplete or unexpected business rules")
        if self.total_rules != len(self.rule_results):
            raise ValueError("Incorrect total_rules")
        if self.failed_rules != sum(r.violations > 0 for r in self.rule_results):
            raise ValueError("Incorrect failed_rules")
        if self.total_violations != sum(r.violations for r in self.rule_results):
            raise ValueError("Incorrect total_violations")
        for result in self.rule_results:
            actual = (result.column, result.issue_type, result.severity)
            if actual != EXPECTED_CUSTOMER_RULES[result.rule]:
                raise ValueError("Invalid business rule definition")
            if result.violations > self.total_records:
                raise ValueError("Rule violations exceed dataset size")
        return self


class DatasetMetadata(StrictResult):
    dataset_name: NonEmptyString
    row_count: NonNegativeInt
    columns: list[NonEmptyString] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_columns(self):
        if len(self.columns) != len(set(self.columns)):
            raise ValueError("Duplicate metadata columns")
        return self


TOOL_RESULT_MODELS = {
    "inspect_schema": SchemaCheckResult,
    "check_missing_values": MissingValuesCheckResult,
    "check_duplicates": DuplicateCheckResult,
    "profile_dataset": ProfileCheckResult,
    "check_invalid_emails": InvalidEmailCheckResult,
    "validate_business_rules": BusinessRulesCheckResult,
}


def validate_tool_result(tool_name: str, result: dict) -> dict:
    model = TOOL_RESULT_MODELS.get(tool_name)
    if model is None:
        raise ValueError("Unsupported data quality tool")
    return model.model_validate(result).model_dump()
