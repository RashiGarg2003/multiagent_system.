"""Create a safe in-memory PDF export from a completed API response."""

import json
import math
import re
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.graphics.shapes import (
    Circle,
    Drawing,
    Line,
    Polygon,
    PolyLine,
    Rect,
    String,
    Wedge,
)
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

CHART_COLORS = (
    colors.HexColor("#3274a1"),
    colors.HexColor("#e1812c"),
    colors.HexColor("#3a923a"),
    colors.HexColor("#c03d3e"),
    colors.HexColor("#9372b2"),
    colors.HexColor("#845b53"),
)


def _text(value: Any) -> str:
    return escape(str(value if value is not None else ""))


def _report_item_text(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value)

    action = value.get("action") or value.get("title")
    rationale = value.get("rationale") or value.get("description")
    priority = value.get("priority")

    parts = []
    if priority:
        parts.append(f"Priority: {str(priority).title()}")
    if action:
        parts.append(str(action))
    if rationale:
        parts.append(f"Rationale: {rationale}")

    if parts:
        return " | ".join(parts)

    description = value.get("recommendation")
    if description:
        return str(description)
    return "No recommendation details are available."


def _numeric_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _result_records(query_result: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if not isinstance(query_result, dict):
        return [], []
    columns = query_result.get("columns")
    rows = query_result.get("rows")
    if not isinstance(columns, list) or not isinstance(rows, list):
        return [], []

    normalized_columns = [str(column) for column in columns]
    records = []
    for row in rows:
        if isinstance(row, dict):
            records.append(row)
        elif isinstance(row, (list, tuple)):
            records.append(dict(zip(normalized_columns, row)))
    return normalized_columns, records


def _build_pdf_chart(
    chart_specification: Any,
    query_result: Any,
) -> Drawing | None:
    columns, records = _result_records(query_result)
    if not columns or not records:
        return None

    specification = (
        chart_specification
        if isinstance(chart_specification, dict)
        else {}
    )
    x_column = specification.get("x_column")
    if x_column not in columns:
        x_column = specification.get("category_column")
    if x_column not in columns:
        x_column = None

    requested_y_columns = specification.get("y_columns")
    if not isinstance(requested_y_columns, list):
        requested_y_columns = []
    y_column = next(
        (
            column
            for column in requested_y_columns
            if column in columns
        ),
        None,
    )

    numeric_columns = [
        column
        for column in columns
        if any(
            _numeric_value(record.get(column)) is not None
            for record in records
        )
    ]
    if y_column not in numeric_columns:
        y_column = next(
            (
                column
                for column in numeric_columns
                if column != x_column
            ),
            None,
        )
    if y_column is None:
        return None

    if x_column is None or x_column == y_column:
        x_column = next(
            (
                column
                for column in columns
                if column != y_column
            ),
            None,
        )
    if x_column is None:
        return None

    points = []
    for record in records:
        value = _numeric_value(record.get(y_column))
        category = record.get(x_column)
        if value is not None and category is not None:
            points.append((str(category), value))
    points = points[:20]
    if not points:
        return None

    chart_type = specification.get("chart_type")
    title = str(
        specification.get("title")
        or f"{y_column} by {x_column}"
    )

    if chart_type == "pie" and all(value >= 0 for _, value in points):
        total = sum(value for _, value in points)
        if total > 0:
            width = 510
            height = max(250, min(420, 65 + len(points) * 17))
            drawing = Drawing(width, height)
            drawing.add(
                String(
                    width / 2,
                    height - 20,
                    title,
                    fontName="Helvetica-Bold",
                    fontSize=12,
                    textAnchor="middle",
                    fillColor=colors.HexColor("#23415c"),
                )
            )
            center_x, center_y, radius = 145, 118, 78
            angle = 90.0
            for index, (category, value) in enumerate(points):
                next_angle = angle + 360.0 * value / total
                drawing.add(
                    Wedge(
                        center_x,
                        center_y,
                        radius,
                        angle,
                        next_angle,
                        fillColor=CHART_COLORS[index % len(CHART_COLORS)],
                        strokeColor=colors.white,
                        strokeWidth=1,
                    )
                )
                legend_y = height - 55 - index * 17
                drawing.add(
                    Rect(
                        270,
                        legend_y - 2,
                        9,
                        9,
                        fillColor=CHART_COLORS[index % len(CHART_COLORS)],
                        strokeColor=None,
                    )
                )
                drawing.add(
                    String(
                        285,
                        legend_y,
                        f"{category[:30]} ({value / total:.0%})",
                        fontName="Helvetica",
                        fontSize=8,
                        fillColor=colors.HexColor("#263746"),
                    )
                )
                angle = next_angle
            return drawing

    if chart_type in {"line", "area", "scatter"}:
        return _build_pdf_line_chart(
            title=title,
            x_column=x_column,
            y_column=y_column,
            records=records,
            chart_type=chart_type,
        )

    return _build_pdf_bar_chart(
        title=title,
        x_column=x_column,
        y_column=y_column,
        records=records,
    )


def _build_pdf_bar_chart(
    *,
    title: str,
    x_column: str,
    y_column: str,
    records: list[dict[str, Any]],
) -> Drawing | None:
    points = [
        (str(record.get(x_column)), number)
        for record in records
        if record.get(x_column) is not None
        and (number := _numeric_value(record.get(y_column))) is not None
    ][:20]
    if not points:
        return None

    width = 510
    height = max(190, min(390, 82 + len(points) * 16))
    drawing = Drawing(width, height)
    drawing.add(
        String(
            width / 2,
            height - 19,
            title,
            fontName="Helvetica-Bold",
            fontSize=12,
            textAnchor="middle",
            fillColor=colors.HexColor("#23415c"),
        )
    )

    left = 160
    right = width - 25
    top = height - 38
    bottom = 28
    plot_width = right - left
    plot_height = top - bottom
    minimum = min(0.0, min(value for _, value in points))
    maximum = max(0.0, max(value for _, value in points))
    span = maximum - minimum or 1.0
    zero_x = left + plot_width * (0.0 - minimum) / span
    row_height = plot_height / len(points)

    for tick in range(5):
        fraction = tick / 4
        x = left + plot_width * fraction
        tick_value = minimum + span * fraction
        drawing.add(
            Line(
                x,
                bottom,
                x,
                top,
                strokeColor=colors.HexColor("#dce3e9"),
                strokeWidth=0.5,
            )
        )
        drawing.add(
            String(
                x,
                12,
                _format_number(tick_value),
                fontName="Helvetica",
                fontSize=7,
                textAnchor="middle",
                fillColor=colors.HexColor("#516273"),
            )
        )

    for index, (category, value) in enumerate(points):
        y = top - row_height * (index + 0.5)
        label = category if len(category) <= 23 else category[:20] + "..."
        drawing.add(
            String(
                left - 7,
                y - 3,
                label,
                fontName="Helvetica",
                fontSize=8,
                textAnchor="end",
                fillColor=colors.HexColor("#263746"),
            )
        )
        value_x = left + plot_width * (value - minimum) / span
        bar_x = min(zero_x, value_x)
        drawing.add(
            Rect(
                bar_x,
                y - min(5.5, row_height * 0.32),
                max(0.8, abs(value_x - zero_x)),
                min(11, row_height * 0.64),
                fillColor=CHART_COLORS[index % len(CHART_COLORS)],
                strokeColor=None,
            )
        )
        value_label_x = min(right - 2, value_x + 4)
        drawing.add(
            String(
                value_label_x,
                y - 3,
                _format_number(value),
                fontName="Helvetica",
                fontSize=7,
                fillColor=colors.HexColor("#263746"),
            )
        )
    return drawing


def _build_pdf_line_chart(
    *,
    title: str,
    x_column: str,
    y_column: str,
    records: list[dict[str, Any]],
    chart_type: str,
) -> Drawing | None:
    points = [
        (str(record.get(x_column)), number)
        for record in records
        if record.get(x_column) is not None
        and (number := _numeric_value(record.get(y_column))) is not None
    ][:30]
    if not points:
        return None

    width, height = 510, 250
    drawing = Drawing(width, height)
    drawing.add(
        String(
            width / 2,
            height - 19,
            title,
            fontName="Helvetica-Bold",
            fontSize=12,
            textAnchor="middle",
            fillColor=colors.HexColor("#23415c"),
        )
    )

    left, right = 54, width - 18
    bottom, top = 43, height - 38
    minimum = min(0.0, min(value for _, value in points))
    maximum = max(value for _, value in points)
    span = maximum - minimum or 1.0
    coordinates = [
        (
            left + (right - left) * index / max(1, len(points) - 1),
            bottom + (top - bottom) * (value - minimum) / span,
        )
        for index, (_, value) in enumerate(points)
    ]

    for tick in range(5):
        fraction = tick / 4
        y = bottom + (top - bottom) * fraction
        tick_value = minimum + span * fraction
        drawing.add(
            Line(
                left,
                y,
                right,
                y,
                strokeColor=colors.HexColor("#dce3e9"),
                strokeWidth=0.5,
            )
        )
        drawing.add(
            String(
                left - 5,
                y - 2,
                _format_number(tick_value),
                fontName="Helvetica",
                fontSize=7,
                textAnchor="end",
                fillColor=colors.HexColor("#516273"),
            )
        )

    if chart_type == "area":
        polygon_points = [
            coordinates[0][0],
            bottom,
            *[coordinate for point in coordinates for coordinate in point],
            coordinates[-1][0],
            bottom,
        ]
        drawing.add(
            Polygon(
                polygon_points,
                fillColor=colors.HexColor("#dcebf5"),
                strokeColor=None,
            )
        )

    if chart_type != "scatter" and len(coordinates) > 1:
        drawing.add(
            PolyLine(
                [coordinate for point in coordinates for coordinate in point],
                strokeColor=CHART_COLORS[0],
                strokeWidth=2,
            )
        )

    for index, ((category, _), (x, y)) in enumerate(zip(points, coordinates)):
        drawing.add(
            Circle(
                x,
                y,
                3,
                fillColor=CHART_COLORS[0],
                strokeColor=colors.white,
                strokeWidth=0.5,
            )
        )
        if index % max(1, math.ceil(len(points) / 8)) == 0:
            label = category if len(category) <= 13 else category[:10] + "..."
            drawing.add(
                String(
                    x,
                    bottom - 14,
                    label,
                    fontName="Helvetica",
                    fontSize=7,
                    textAnchor="middle",
                    fillColor=colors.HexColor("#516273"),
                )
            )
    return drawing


def _format_number(value: float) -> str:
    if value.is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}"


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
            content = _report_item_text(value)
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

    chart = response.get("chart")
    chart_drawing = _build_pdf_chart(
        chart_specification=chart,
        query_result=response.get("query_result"),
    )
    if chart_drawing is not None:
        story.extend(
            [
                Spacer(1, 0.15 * inch),
                Paragraph("Visualization", styles["Heading2"]),
                chart_drawing,
            ]
        )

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
