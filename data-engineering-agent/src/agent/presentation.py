
from agent.models.data_quality_report import (
    DataQualityReport
)


def render_report(report_data: dict) -> str:

    report = DataQualityReport.model_validate(
        report_data
    )

    lines = [
        "=" * 45,
        "VALIDATED DATA QUALITY REPORT",
        "=" * 45,
        f"Dataset: {report.dataset_name}",
        f"Records: {report.total_records}",
        f"Status: {report.overall_status.value}",
        f"Findings: {len(report.findings)}",
        ""
    ]

    for finding in report.findings:

        lines.extend([
            f"Column: {finding.column}",
            f"Issue: {finding.issue_type.value}",
            f"Severity: {finding.severity.value}",
            f"Affected records: {finding.affected_records}",
            f"Percentage: {finding.affected_percentage:.2f}%",
            ""
        ])

    if report.advice:

        lines.append(
            "AI-generated recommendations:"
        )

        for action in report.advice.recommended_actions:
            lines.append(f"- {action}")

    if report.limitations:

        lines.append("Limitations:")

        for limitation in report.limitations:
            lines.append(f"- {limitation}")

    return "\n".join(lines)


def render_result(result: dict) -> str:

    if result.get("report"):
        return render_report(result["report"])

    if result.get("report_error"):
        return (
            "Investigation could not produce a "
            "validated report: "
            + result["report_error"]
        )

    return (
        "Conversational response "
        "(no newly verified report):\n"
        + str(result["messages"][-1].content)
    )
