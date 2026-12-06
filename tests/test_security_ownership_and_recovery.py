"""Acceptance Tests #2, #10, #11, #12, #13: Ownership, signed claims, stale job guards & crash recovery."""

from __future__ import annotations

import pytest

from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.customization import DraftConfiguration, StudioEnvironmentConfig
from eyewear_video_builder.models.render import OutputSpec, RenderJobStatus, RenderMode, ResolutionPreset
from eyewear_video_builder.models.review import ReviewAction
from eyewear_video_builder.storage.repository import utc_now


def _create_sample_draft(state) -> DraftConfiguration:
    now = utc_now()
    draft = DraftConfiguration(
        draft_id="drf_sec_test_01",
        name="Security Test Draft",
        collection_id="col_foldables_fixture",
        product_id="prod_fold_alpha",
        variant_id="var_alpha_obsidian",
        source_asset_ids=["ast_alpha_front", "ast_alpha_folded"],
        studio=StudioEnvironmentConfig(),
        motion_profile="folding_demonstration",
        output_config=OutputSpec(
            resolution=ResolutionPreset.PREVIEW_720P,
            fps=24,
            duration_seconds=1.0,
        ).model_dump(),
        created_at=now,
        updated_at=now,
    )
    return state.repo.save_draft(draft)


def test_idempotent_submission_approval_boundary_and_cross_variant_blocking(fixture_env):
    state = fixture_env["state"]
    draft = _create_sample_draft(state)

    # Idempotency key prevents duplicate render commits
    j1 = state.job_manager.submit_render_job(
        draft_id=draft.draft_id,
        operator_id="op_1",
        mode=RenderMode.PRODUCTION,
        idempotency_key="idem-fold-001",
    )
    j2 = state.job_manager.submit_render_job(
        draft_id=draft.draft_id,
        operator_id="op_1",
        mode=RenderMode.PRODUCTION,
        idempotency_key="idem-fold-001",
    )
    assert j1.job_id == j2.job_id

    finished = state.job_manager.wait_for_job(j1.job_id, timeout=60.0)
    assert finished.status == RenderJobStatus.AWAITING_REVIEW
    # Generation success NEVER implies automatic approval or storefront eligibility!
    assert finished.review_status == "pending"
    assert finished.eligible_for_storefront is False

    # Unapproved publication is strictly blocked
    with pytest.raises(BuilderError) as exc_unapproved:
        state.repo.verify_storefront_assignment_eligibility(
            job_id=finished.job_id,
            target_product_id="prod_fold_alpha",
            target_variant_id="var_alpha_obsidian",
        )
    assert exc_unapproved.value.code == BuilderErrorCode.OWNERSHIP_VIOLATION

    # Cross-variant review attempt is strictly blocked
    with pytest.raises(BuilderError) as exc_cross:
        state.repo.record_review_decision(
            job_id=finished.job_id,
            action=ReviewAction.APPROVE,
            reviewer_id="rev_1",
            expected_product_id="prod_fold_alpha",
            expected_variant_id="var_alpha_tortoise",  # WRONG VARIANT!
        )
    assert exc_cross.value.code == BuilderErrorCode.OWNERSHIP_VIOLATION

    # Explicit human approval unlocks eligibility ONLY for the exact owning variant
    approved_job, decision = state.repo.record_review_decision(
        job_id=finished.job_id,
        action=ReviewAction.APPROVE,
        reviewer_id="rev_1",
        expected_product_id="prod_fold_alpha",
        expected_variant_id="var_alpha_obsidian",
        notes="Verified folding mechanics and silhouette fidelity.",
    )
    assert approved_job.eligible_for_storefront is True
    assert decision.eligible_for_storefront is True

    elig = state.repo.verify_storefront_assignment_eligibility(
        job_id=finished.job_id,
        target_product_id="prod_fold_alpha",
        target_variant_id="var_alpha_obsidian",
    )
    assert elig["eligible"] is True

    # Cross-variant assignment still blocked even after approval!
    with pytest.raises(BuilderError) as exc_cross_pub:
        state.repo.verify_storefront_assignment_eligibility(
            job_id=finished.job_id,
            target_product_id="prod_fold_alpha",
            target_variant_id="var_alpha_tortoise",
        )
    assert exc_cross_pub.value.code == BuilderErrorCode.OWNERSHIP_VIOLATION

    # Stale job publication blocked once draft moves to newer version
    state.repo.save_draft(draft.model_copy(update={"version": 2, "updated_at": utc_now()}))
    with pytest.raises(BuilderError) as exc_stale:
        state.repo.verify_storefront_assignment_eligibility(
            job_id=finished.job_id,
            target_product_id="prod_fold_alpha",
            target_variant_id="var_alpha_obsidian",
        )
    assert exc_stale.value.code == BuilderErrorCode.OWNERSHIP_VIOLATION


def test_source_immutability_blocks_writes_into_catalog_root(fixture_env):
    state = fixture_env["state"]
    catalog_root = fixture_env["catalog_root"]
    with pytest.raises(BuilderError) as exc:
        state.catalog.verify_source_immutability(catalog_root / "assets" / "overwrite.mp4")
    assert exc.value.code == BuilderErrorCode.SOURCE_IMMUTABILITY_VIOLATION


def test_interrupted_job_recovery_and_safe_retry(fixture_env):
    state = fixture_env["state"]
    draft = _create_sample_draft(state)

    # Simulate an in-flight job left running during an unexpected server crash
    j = state.job_manager.submit_render_job(draft_id=draft.draft_id, operator_id="op_rec")
    state.job_manager.wait_for_job(j.job_id, timeout=60.0)
    stale_running = state.repo.get_job(j.job_id).model_copy(
        update={"status": RenderJobStatus.RUNNING, "current_stage": "rendering_frames", "progress_pct": 42.0}
    )
    state.repo.save_job(stale_running)

    # Startup recovery marks it interrupted & recoverable
    recovered = state.repo.recover_interrupted_jobs()
    assert len(recovered) == 1
    assert recovered[0].status == RenderJobStatus.INTERRUPTED
    assert recovered[0].error_code == BuilderErrorCode.JOB_INTERRUPTED_RECOVERABLE.value

    # Safe retry executes cleanly and reaches awaiting_review
    retried = state.job_manager.retry_job(j.job_id, operator_id="op_rec")
    assert retried.retry_count == 1
    final_job = state.job_manager.wait_for_job(j.job_id, timeout=60.0)
    assert final_job.status == RenderJobStatus.AWAITING_REVIEW
    assert final_job.output is not None
