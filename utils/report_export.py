"""Create a safe in-memory PDF export from a completed API response."""

import json
import re
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


SAFE_QUALITY_FIELDS = (
    "unified_decision",
    "deterministic_decision",
    "deterministic_valid",
    "numerical_claims_valid",
    "ranking_valid",
    "chart_valid",
    "redaction_count",
    "relevance_score",
    "groundedness_score",
    "accuracy_score",
    "overall_score",
)
SAFE_TRACE_FIELDS = (
    "stage",
    "status",
    "duration_ms",
    "mcp_tool",
    "sql_retry_count",
    "report_retry_count",
    "message",
)


def _text(value: Any) -> str:
    return escape(str(value if value is not None else ""))


def _redact_sql_literals(sql: str) -> str:
    return re.sub(
        r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"",
        lambda match: (
            match.group(0)
            if match.group(0).startswith('"')
            else "'[redacted]'"
        ),
        sql,
    )


def build_pdf_report(response: dict[str, Any]) -> bytes:
    if response.get("status") != "completed":
        raise ValueError(
            "A complete report is available only for completed analyses."
        )

    output = BytesIO()
    styles = getSampleStyleSheet()
    story: list[Any] = [
        Paragraph("Analytics Report", styles["Title"]),
        Spacer(1, 0.18 * inch),
        Paragraph(
            f"<b>Question:</b> {_text(response.get('question'))}",
            styles["BodyText"],
        ),
        Paragraph(
            (
                "<b>Generated:</b> "
                + _text(
                    response.get(
                        "generated_at",
                        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                    )
                )
            ),
            styles["BodyText"],
        ),
        Spacer(1, 0.12 * inch),
        Paragraph("Executive summary", styles["Heading2"]),
        Paragraph(_text(response.get("business_summary")), styles["BodyText"]),
    ]

    def add_list(title: str, values: Any) -> None:
        if not isinstance(values, list) or not values:
            return
        story.append(Paragraph(title, styles["Heading2"]))
        for index, value in enumerate(values, 1):
            if isinstance(value, dict):
                label = value.get("title", value.get("priority", ""))
                description = value.get(
                    "description",
                    value.get("recommendation", ""),
                )
                content = f"{label}: {description}".strip(": ")
            else:
                content = str(value)
            story.append(
                Paragraph(
                    f"{index}. {_text(content)}",
                    styles["BodyText"],
                )
            )

    add_list("Key findings", response.get("key_findings"))
    add_list(
        "Root-cause indicators",
        response.get("root_cause_indicators"),
    )
    add_list("Recommendations", response.get("recommendations"))
    add_list("Limitations", response.get("limitations"))

    sql = response.get("generated_sql")
    if isinstance(sql, str) and sql.strip():
        story.extend(
            [
                Paragraph("Validated SQL (literal values redacted)", styles["Heading2"]),
                Paragraph(
                    _text(_redact_sql_literals(sql)).replace("\n", "<br/>"),
                    styles["Code"],
                ),
            ]
        )

    query_result = response.get("query_result")
    if isinstance(query_result, dict):
        columns = query_result.get("columns", [])
        rows = query_result.get("rows", [])
        if isinstance(columns, list) and isinstance(rows, list) and columns:
            story.append(PageBreak())
            story.append(Paragraph("Result table", styles["Heading2"]))
            table_data = [
                [str(column) for column in columns],
                *[
                    [
                        str(row.get(column, ""))
                        if isinstance(row, dict)
                        else str(row[index] if index < len(row) else "")
                        for index, column in enumerate(columns)
                    ]
                    for row in rows
                ],
            ]
            table = Table(
                table_data,
                repeatRows=1,
                hAlign="LEFT",
            )
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#23415c")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                        ("FONTSIZE", (0, 0), (-1, -1), 7),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
                    ]
                )
            )
            story.append(table)

    chart = response.get("chart")
    if isinstance(chart, dict):
        story.extend(
            [
                Spacer(1, 0.2 * inch),
                Paragraph("Chart specification", styles["Heading2"]),
                Paragraph(
                    _text(json.dumps(chart, ensure_ascii=True, indent=2)),
                    styles["Code"],
                ),
            ]
        )

    quality = response.get("output_quality")
    if isinstance(quality, dict):
        safe_quality = {
            key: quality[key]
            for key in SAFE_QUALITY_FIELDS
            if key in quality
        }
        story.extend(
            [
                Paragraph("Quality summary", styles["Heading2"]),
                Paragraph(
                    _text(json.dumps(safe_quality, ensure_ascii=True)),
                    styles["BodyText"],
                ),
            ]
        )

    trace = response.get("execution_trace")
    if isinstance(trace, list):
        safe_trace = [
            {
                key: event.get(key)
                for key in SAFE_TRACE_FIELDS
                if key in event
            }
            for event in trace
            if isinstance(event, dict)
        ]
        story.extend(
            [
                Paragraph("Safe execution summary", styles["Heading2"]),
                Paragraph(
                    _text(json.dumps(safe_trace, ensure_ascii=True)),
                    styles["BodyText"],
                ),
            ]
        )

    SimpleDocTemplate(
        output,
        pagesize=landscape(letter),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title="Analytics Report",
        pageCompression=0,
    ).build(story)
    return output.getvalue()
