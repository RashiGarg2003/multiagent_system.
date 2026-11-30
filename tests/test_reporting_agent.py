"""Reporting-agent guidance and ranking-limitation regressions."""

from agents.reporting_agent import ReportingAgent
from models.schemas import (
    AnalysisResult,
    FinalReport,
    IntentResult,
    QueryExecutionResult,
)


def _ranking_intent(limit: int | None = 3) -> IntentResult:
    return IntentResult(
        original_question="Show the top products by revenue.",
        rewritten_question="Rank products by revenue.",
        analysis_type="ranking",
        metrics=["revenue"],
        dimensions=["product"],
        sort_order="descending",
        limit=limit,
    )


def _query_result(row_count: int = 3) -> QueryExecutionResult:
    return QueryExecutionResult(
        columns=["Product", "Revenue"],
        rows=[
            {"Product": "Product A", "Revenue": 100.0},
            {"Product": "Product B", "Revenue": 75.0},
            {"Product": "Product C", "Revenue": 50.0},
        ][:row_count],
        row_count=row_count,
        execution_time_ms=1.0,
        query="SELECT Product, Revenue FROM Sales ORDER BY Revenue DESC LIMIT 3",
    )


def test_report_prompt_requests_more_grounded_recommendations_and_limits() -> None:
    prompt = ReportingAgent()._build_user_prompt(
        user_question="Show the top products by revenue.",
        intent=_ranking_intent(),
        analysis_result=AnalysisResult(summary="Product A leads revenue."),
        query_result=_query_result(),
    )

    assert "Aim for 3 distinct, actionable recommendations" in prompt
    assert "at least 2 specific limitations" in prompt
    assert "Return fewer rather than adding generic or unsupported advice." in prompt


def test_ranking_limit_is_added_as_a_specific_report_limitation() -> None:
    agent = ReportingAgent()
    report = FinalReport(
        business_summary="Product A leads the ranking.",
        limitations=["The ranking does not establish causation."],
    )

    result = agent._add_missing_limitations(
        report=report,
        intent=_ranking_intent(limit=3),
        analysis_result=AnalysisResult(summary="Product A leads revenue."),
        query_result=_query_result(row_count=3),
    )

    assert any("top 3 returned rows" in item for item in result.limitations)
    assert "The ranking does not establish causation." in result.limitations
