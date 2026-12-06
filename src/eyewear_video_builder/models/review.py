"""Product Fidelity Screening and Human Review / Approval models (Sections 16, 17)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ScreeningCheckStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    UNVERIFIABLE_NEEDS_HUMAN_REVIEW = "unverifiable_needs_human_review"


class ScreeningCheck(BaseModel):
    check_name: str
    status: ScreeningCheckStatus
    measured_value: float | None = None
    threshold: str | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ScreeningOverallStatus(str, Enum):
    PASSED = "passed"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    FAILED = "failed"


class FidelityScreeningReport(BaseModel):
    report_id: str
    job_id: str
    product_id: str
    variant_id: str
    source_asset_ids: list[str]
    overall_status: ScreeningOverallStatus
    checks: list[ScreeningCheck] = Field(default_factory=list)
    detected_inconsistencies: list[str] = Field(default_factory=list)
    unverifiable_views: list[str] = Field(default_factory=list)
    frames_inspected: int = 0
    created_at: str


class ReviewAction(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    REVISE = "revise"
    REGENERATE = "regenerate"


class ReviewDecisionRequest(BaseModel):
    action: ReviewAction
    reviewer_id: str
    notes: str = ""
    expected_product_id: str
    expected_variant_id: str


class ReviewDecisionRecord(BaseModel):
    decision_id: str
    job_id: str
    product_id: str
    variant_id: str
    screening_report_id: str | None
    action: ReviewAction
    reviewer_id: str
    notes: str = ""
    eligible_for_storefront: bool = False
    created_at: str
