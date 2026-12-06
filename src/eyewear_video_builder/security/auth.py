"""Security, Operator Authentication, HMAC Signed Job Claims & Ownership Guards (Section 18)."""

from __future__ import annotations

import hashlib
import hmac

from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.render import RenderJob


def sign_job_claim(
    secret: str,
    *,
    job_id: str,
    product_id: str,
    variant_id: str,
    draft_id: str,
    draft_version: int,
    operator_id: str,
) -> str:
    payload = f"{job_id}|{product_id}|{variant_id}|{draft_id}|{draft_version}|{operator_id}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def verify_job_claim(secret: str, job: RenderJob) -> None:
    expected = sign_job_claim(
        secret,
        job_id=job.job_id,
        product_id=job.product_id,
        variant_id=job.variant_id,
        draft_id=job.draft_id,
        draft_version=job.draft_version,
        operator_id=job.operator_id,
    )
    if not hmac.compare_digest(expected, job.signed_claim):
        raise BuilderError(
            BuilderErrorCode.OWNERSHIP_VIOLATION,
            f"Signed job claim verification failed for job '{job.job_id}'.",
            http_status=403,
            details={"job_id": job.job_id},
        )


def assert_variant_ownership(
    *,
    actual_product_id: str,
    actual_variant_id: str,
    expected_product_id: str,
    expected_variant_id: str,
    context: str,
) -> None:
    if actual_product_id != expected_product_id or actual_variant_id != expected_variant_id:
        raise BuilderError(
            BuilderErrorCode.OWNERSHIP_VIOLATION,
            f"Cross-variant or cross-product ownership violation during {context}.",
            http_status=403,
            details={
                "actual_product_id": actual_product_id,
                "actual_variant_id": actual_variant_id,
                "expected_product_id": expected_product_id,
                "expected_variant_id": expected_variant_id,
            },
        )


def verify_operator_token(configured_token: str | None, provided_header: str | None) -> str:
    """Validate operator authorisation header when an operator token is configured."""
    if not configured_token:
        return "local-admin-operator"
    if not provided_header:
        raise BuilderError(
            BuilderErrorCode.UNAUTHORIZED,
            "Authorised administrative operator credentials are required.",
            http_status=401,
        )
    token = provided_header.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, configured_token):
        raise BuilderError(
            BuilderErrorCode.UNAUTHORIZED,
            "Invalid administrative operator token.",
            http_status=403,
        )
    return "authorized-admin-operator"
