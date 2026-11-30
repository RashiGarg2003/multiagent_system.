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
            {
                "action": "Review Product A's pricing and sales mix.",
                "rationale": "Product A has the highest returned revenue.",
                "priority": "medium",
            }
        ],
        "limitations": [
            "The data contains a limited period.",
            "The ranking only includes the returned top products.",
        ],
        "generated_sql": (
            "SELECT * FROM Orders WHERE CustomerEmail = 'private@example.test'"
        ),
        "chart": {
            "chart_type": "bar",
            "title": "Top Products by Revenue",
            "x_column": "Product",
            "y_columns": ["Revenue"],
            "category_column": None,
            "rationale": "Compare revenue across products.",
        },
        "query_result": {
            "columns": ["Product", "Revenue"],
            "rows": [
                {"Product": "Product A", "Revenue": 100.0},
                {"Product": "Product B", "Revenue": 72.0},
            ],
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
    assert b"Review Product A" in pdf
    assert b"Product A has the highest returned revenue" in pdf
    assert b"Priority: Medium" in pdf
    assert b"Visualization" in pdf
    assert b"Top Products by Revenue" in pdf
    assert b"Chart specification" not in pdf


def test_pdf_export_builds_a_chart_from_results_when_spec_is_missing() -> None:
    response = {
        "status": "completed",
        "business_summary": "Product A leads the returned values.",
        "query_result": {
            "columns": ["Product", "Revenue"],
            "rows": [
                ["Product A", 100.0],
                ["Product B", 72.0],
            ],
        },
    }

    pdf = build_pdf_report(response)

    assert b"Visualization" in pdf
    assert b"Revenue by Product" in pdf
    assert b"Product A" in pdf


@pytest.mark.parametrize("chart_type", ["line", "area", "scatter", "pie"])
def test_pdf_export_renders_other_chart_types(chart_type: str) -> None:
    response = {
        "status": "completed",
        "business_summary": "Revenue varies over time.",
        "chart": {
            "chart_type": chart_type,
            "title": "Monthly Revenue",
            "x_column": "Month",
            "y_columns": ["Revenue"],
            "category_column": None,
        },
        "query_result": {
            "columns": ["Month", "Revenue"],
            "rows": [
                {"Month": "Jan", "Revenue": 100.0},
                {"Month": "Feb", "Revenue": 130.0},
                {"Month": "Mar", "Revenue": 90.0},
            ],
        },
    }

    pdf = build_pdf_report(response)

    assert b"Visualization" in pdf
    assert b"Monthly Revenue" in pdf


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
