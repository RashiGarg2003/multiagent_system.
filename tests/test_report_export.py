"""Safe completed-only PDF report export tests."""

import pytest

from utils.report_export import build_pdf_report


def test_pdf_export_contains_report_but_excludes_secret_fields() -> None:
    response = {
        "status": "completed",
        "question": "Show revenue by month.",
        "business_summary": "Revenue increased over the period.",
        "key_findings": ["The latest month had the highest total."],
        "recommendations": [
            {"title": "Investigate", "description": "Review the trend."}
        ],
        "limitations": ["The data contains a limited period."],
        "generated_sql": (
            "SELECT * FROM Orders WHERE CustomerEmail = 'private@example.test'"
        ),
        "query_result": {
            "columns": ["Month", "Revenue"],
            "rows": [["2025-01", 100.0]],
        },
        "chart": {
            "chart_type": "line",
            "title": "Monthly Revenue",
        },
        "output_quality": {
            "unified_decision": "allow",
            "overall_score": 0.98,
        },
        "execution_trace": [
            {
                "stage": "sql_validation_execution",
                "status": "completed",
                "message": "Validated query executed.",
                "duration_ms": 3,
                "mcp_tool": "execute_validated_read_query",
            }
        ],
        "access_token": "do-not-export-token",
        "password": "do-not-export-password",
        "prompt": "do-not-export-prompt",
        "database_path": "C:\\private\\northwind.db",
        "error": {"message": "do-not-export-raw-error"},
    }

    pdf = build_pdf_report(response)
    assert pdf.startswith(b"%PDF")
    for secret in (
        b"do-not-export-token",
        b"do-not-export-password",
        b"do-not-export-prompt",
        b"northwind.db",
        b"do-not-export-raw-error",
        b"private@example.test",
    ):
        assert secret not in pdf
    assert b"Validated SQL" in pdf


@pytest.mark.parametrize(
    "status",
    [
        "failed",
        "clarification_required",
        "security_blocked",
        "security_review_required",
        "output_blocked",
        "output_review_required",
    ],
)
def test_pdf_export_rejects_non_completed_status(status: str) -> None:
    with pytest.raises(ValueError):
        build_pdf_report({"status": status})
