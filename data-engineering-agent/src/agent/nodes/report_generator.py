"""Deterministic report assembly followed by optional structured LLM advice."""

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime

from agent.models.data_quality_report import (
    DataQualityReport,
    Finding,
    IssueType,
    QualityStatus,
    ReportAdvice,
)
from agent.models.tool_results import DatasetMetadata, validate_tool_result
from agent.prompts.report_prompt import REPORT_PROMPT
from agent.quality_policy import REQUIRED_CHECKS, derive_quality_status
from agent.state import AgentState
from agent.tools.data_quality_tools import RunContext
from agent.validation.evidence_validator import validate_evidence

logger = logging.getLogger(__name__)
REQUIRED = REQUIRED_CHECKS


def current_evidence(messages):
    evidence = {}
    failed = set()
    # Only consider tool results for the current user turn.
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.name in REQUIRED:
            if message.name in evidence or message.name in failed:
                continue
            try:
                if message.status != "success":
                    raise ValueError("Tool failed")
                result = json.loads(message.content)
                if not isinstance(result, dict):
                    raise TypeError("Expected object")
                evidence[message.name] = validate_tool_result(message.name, result)
            except (ValueError, TypeError):
                failed.add(message.name)
    return evidence, failed


def assemble_report(evidence, failed, dataset_name, *, snapshot_metadata):
    metadata = DatasetMetadata.model_validate(snapshot_metadata)
    if dataset_name != metadata.dataset_name:
        raise ValueError("Dataset identity disagrees")
    evidence, failed = validate_evidence(evidence, failed, metadata)
    if not evidence:
        return None
    rules = evidence.get("validate_business_rules")
    total = metadata.row_count
    findings = {}

    def add(column, issue, severity, count, source):
        if not count:
            return
        item = Finding(
            column=column,
            issue_type=issue,
            severity=severity,
            affected_records=count,
            affected_percentage=round(100 * count / total, 4),
            evidence=source,
        )
        findings[(column, issue)] = item

    for column, count in evidence.get("check_missing_values", {}).items():
        severity = (
            "CRITICAL"
            if column == "customer_id"
            else ("HIGH" if column in {"name", "email"} else "MEDIUM")
        )
        add(column, IssueType.MISSING_VALUE, severity, count, "check_missing_values")
    duplicates = evidence.get("check_duplicates", {})
    add(
        "customer_id",
        IssueType.DUPLICATE,
        "CRITICAL",
        duplicates.get("duplicate_customer_ids", 0),
        "check_duplicates",
    )
    add(
        "*",
        IssueType.DUPLICATE,
        "MEDIUM",
        duplicates.get("duplicate_rows", 0),
        "check_duplicates",
    )
    add(
        "email",
        IssueType.INVALID_FORMAT,
        "MEDIUM",
        evidence.get("check_invalid_emails", {}).get("invalid_email_count", 0),
        "check_invalid_emails",
    )
    for rule in (rules or {}).get("rule_results", []):
        add(
            rule["column"],
            IssueType(rule["issue_type"]),
            rule["severity"],
            rule["violations"],
            "validate_business_rules",
        )
    # Age-range check already includes missing age; avoid counting the same issue twice.
    if ("age", IssueType.BUSINESS_RULE) in findings:
        findings.pop(("age", IssueType.MISSING_VALUE), None)

    missing = sorted(REQUIRED - set(evidence))
    limitations = [f"Check not completed: {name}" for name in missing]
    limitations.extend(
        f"Tool failed or returned invalid evidence: {name}" for name in sorted(failed)
    )
    status = QualityStatus(
        derive_quality_status(
            total_records=total,
            checks_performed=evidence.keys(),
            severities=[finding.severity.value for finding in findings.values()],
        )
    )

    return DataQualityReport(
        dataset_name=dataset_name,
        total_records=total,
        columns=metadata.columns,
        overall_status=status,
        findings=list(findings.values()),
        checks_performed=sorted(evidence),
        limitations=limitations,
    )


def report_node(llm):
    def generate_report(state: AgentState, runtime: Runtime[RunContext]):
        evidence, failed = current_evidence(state["messages"])
        if not evidence:
            return {
                "report": None,
                "report_error": "No successful data quality checks" if failed else None,
            }
        try:
            context = runtime.context
            metadata = context.engine.metadata()
            report = assemble_report(
                evidence, failed, metadata["dataset_name"], snapshot_metadata=metadata
            )

            if report is None:
                return {
                    "report": None,
                    "report_error": "No valid data quality evidence",
                }
        except (ValueError, KeyError, TypeError, ZeroDivisionError, OSError):
            logger.warning("Report evidence validation failed")
            return {
                "report": None,
                "report_error": "Invalid or inconsistent tool evidence",
            }
        try:
            structured = llm.with_structured_output(ReportAdvice, method="json_schema")
            advice = structured.invoke(
                [
                    SystemMessage(content=REPORT_PROMPT),
                    HumanMessage(content=report.model_dump_json(exclude={"advice"})),
                ]
            )
            report.advice = ReportAdvice.model_validate(advice)
        except Exception:  # noqa: BLE001 - optional provider boundary
            # Keep the validated deterministic report even when optional narrative fails.
            logger.warning("Structured report advice unavailable")
            report.limitations.append("Optional AI advice generation failed")
        return {"report": report.model_dump(mode="json"), "report_error": None}

    return generate_report
