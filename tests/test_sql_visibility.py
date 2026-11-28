"""Generated SQL is prohibited on all non-completed API outcomes."""

import pytest
from pydantic import ValidationError

from api.schemas import (
    APIErrorDetail,
    AnalyticsQueryResponse,
    SecurityResponse,
    TechnicalDetailsResponse,
)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "status": "failed",
            "error": APIErrorDetail(
                error_type="WorkflowError",
                message="The request could not be completed.",
            ),
        },
        {
            "status": "clarification_required",
            "clarification_required": True,
            "clarification_question": "Which period should be reviewed?",
        },
        {
            "status": "security_blocked",
            "security": SecurityResponse(
                decision="block",
                message="This request was blocked.",
            ),
        },
        {
            "status": "security_review_required",
            "security": SecurityResponse(
                decision="review",
                requires_review=True,
                message="Review is required.",
            ),
        },
        {
            "status": "output_blocked",
            "security": SecurityResponse(
                decision="block",
                message="This output was blocked.",
            ),
        },
        {
            "status": "output_review_required",
            "security": SecurityResponse(
                decision="review",
                requires_review=True,
                message="Review is required.",
            ),
        },
    ],
)
def test_sql_is_rejected_for_non_completed_responses(payload: dict) -> None:
    with pytest.raises(ValidationError):
        AnalyticsQueryResponse(
            question="A safe question",
            generated_sql="SELECT secret FROM private_table",
            **payload,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {
            "status": "failed",
            "error": APIErrorDetail(
                error_type="WorkflowError",
                message="The request could not be completed.",
            ),
        },
        {
            "status": "clarification_required",
            "clarification_required": True,
            "clarification_question": "Which period should be reviewed?",
        },
    ],
)
def test_nested_sql_is_rejected_for_non_completed_responses(
    payload: dict,
) -> None:
    with pytest.raises(ValidationError, match="Non-completed responses"):
        AnalyticsQueryResponse(
            question="A safe question",
            technical_details=TechnicalDetailsResponse(
                generated_sql="SELECT secret FROM private_table",
            ),
            **payload,
        )
