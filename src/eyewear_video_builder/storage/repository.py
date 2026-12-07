"""SQLite WAL Repository for Masks, Non-Destructive Drafts, Jobs, Screening & Review Queue."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.components import ComponentMaskBundle
from eyewear_video_builder.models.customization import DraftConfiguration
from eyewear_video_builder.models.presets import ProductionPreset, get_builtin_production_presets
from eyewear_video_builder.models.render import RenderJob, RenderJobStatus
from eyewear_video_builder.models.review import (
    FidelityScreeningReport,
    ReviewAction,
    ReviewDecisionRecord,
    ScreeningOverallStatus,
)
from eyewear_video_builder.security.auth import assert_variant_ownership


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BuilderRepository:
    """Thread-safe SQLite WAL persistence enforcing ownership and audit trails."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path.resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS component_masks (
                bundle_id TEXT PRIMARY KEY,
                product_id TEXT NOT NULL,
                variant_id TEXT NOT NULL,
                source_asset_id TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_masks_lookup
                ON component_masks(product_id, variant_id, source_asset_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS drafts (
                draft_id TEXT PRIMARY KEY,
                collection_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                variant_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_drafts_variant
                ON drafts(product_id, variant_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS render_jobs (
                job_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE,
                product_id TEXT NOT NULL,
                variant_id TEXT NOT NULL,
                draft_id TEXT NOT NULL,
                draft_version INTEGER NOT NULL,
                status TEXT NOT NULL,
                review_status TEXT NOT NULL,
                eligible_for_storefront INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_variant
                ON render_jobs(product_id, variant_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS screening_reports (
                report_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL UNIQUE,
                product_id TEXT NOT NULL,
                variant_id TEXT NOT NULL,
                overall_status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS review_decisions (
                decision_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                variant_id TEXT NOT NULL,
                action TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS production_presets (
                preset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                builtin INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()
        # Seed built-in reusable presets if absent
        for preset in get_builtin_production_presets():
            self._conn.execute(
                """
                INSERT OR IGNORE INTO production_presets
                    (preset_id, name, category, builtin, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    preset.preset_id,
                    preset.name,
                    preset.category,
                    1,
                    preset.model_dump_json(),
                    preset.updated_at,
                ),
            )
        self._conn.commit()

    # --- Component Masks ---

    def save_mask_bundle(self, bundle: ComponentMaskBundle) -> ComponentMaskBundle:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO component_masks
                    (bundle_id, product_id, variant_id, source_asset_id, source_sha256, verified, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bundle_id) DO UPDATE SET
                    verified=excluded.verified,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    bundle.bundle_id,
                    bundle.product_id,
                    bundle.variant_id,
                    bundle.source_asset_id,
                    bundle.source_sha256,
                    1 if bundle.verified else 0,
                    bundle.model_dump_json(),
                    bundle.updated_at,
                ),
            )
            self._conn.commit()
        return bundle

    def get_latest_mask_bundle(
        self,
        product_id: str,
        variant_id: str,
        source_asset_id: str,
    ) -> ComponentMaskBundle | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT payload_json FROM component_masks
                WHERE product_id = ? AND variant_id = ? AND source_asset_id = ?
                ORDER BY verified DESC, updated_at DESC
                LIMIT 1
                """,
                (product_id, variant_id, source_asset_id),
            ).fetchone()
        if not row:
            return None
        return ComponentMaskBundle.model_validate_json(row["payload_json"])

    def get_mask_bundles_for_variant(
        self,
        product_id: str,
        variant_id: str,
    ) -> dict[str, ComponentMaskBundle]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT source_asset_id, payload_json FROM component_masks
                WHERE product_id = ? AND variant_id = ?
                ORDER BY verified DESC, updated_at DESC
                """,
                (product_id, variant_id),
            ).fetchall()
        out: dict[str, ComponentMaskBundle] = {}
        for row in rows:
            aid = row["source_asset_id"]
            if aid not in out:
                out[aid] = ComponentMaskBundle.model_validate_json(row["payload_json"])
        return out

    # --- Draft Configurations ---

    def save_draft(self, draft: DraftConfiguration) -> DraftConfiguration:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO drafts
                    (draft_id, collection_id, product_id, variant_id, version, status, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(draft_id) DO UPDATE SET
                    version=excluded.version,
                    status=excluded.status,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    draft.draft_id,
                    draft.collection_id,
                    draft.product_id,
                    draft.variant_id,
                    draft.version,
                    draft.status.value,
                    draft.model_dump_json(),
                    draft.updated_at,
                ),
            )
            self._conn.commit()
        return draft

    def get_draft(self, draft_id: str) -> DraftConfiguration:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM drafts WHERE draft_id = ?",
                (draft_id,),
            ).fetchone()
        if not row:
            raise BuilderError(
                BuilderErrorCode.NOT_FOUND,
                f"Draft configuration '{draft_id}' not found.",
                http_status=404,
            )
        return DraftConfiguration.model_validate_json(row["payload_json"])

    def list_drafts(self, *, product_id: str | None = None, variant_id: str | None = None) -> list[DraftConfiguration]:
        query = "SELECT payload_json FROM drafts WHERE 1=1"
        params: list[Any] = []
        if product_id:
            query += " AND product_id = ?"
            params.append(product_id)
        if variant_id:
            query += " AND variant_id = ?"
            params.append(variant_id)
        query += " ORDER BY updated_at DESC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [DraftConfiguration.model_validate_json(r["payload_json"]) for r in rows]

    def duplicate_draft(self, draft_id: str, *, new_name: str | None = None) -> DraftConfiguration:
        orig = self.get_draft(draft_id)
        now = utc_now()
        copy = orig.model_copy(
            update={
                "draft_id": f"drf_{uuid.uuid4().hex[:12]}",
                "name": new_name or f"{orig.name} (Copy)",
                "version": 1,
                "created_at": now,
                "updated_at": now,
            }
        )
        return self.save_draft(copy)

    # --- Render Jobs ---

    def find_job_by_idempotency_key(self, idempotency_key: str) -> RenderJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM render_jobs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        if not row:
            return None
        return RenderJob.model_validate_json(row["payload_json"])

    def save_job(self, job: RenderJob) -> RenderJob:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO render_jobs
                    (job_id, idempotency_key, product_id, variant_id, draft_id, draft_version,
                     status, review_status, eligible_for_storefront, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    review_status=excluded.review_status,
                    eligible_for_storefront=excluded.eligible_for_storefront,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    job.job_id,
                    job.idempotency_key,
                    job.product_id,
                    job.variant_id,
                    job.draft_id,
                    job.draft_version,
                    job.status.value,
                    job.review_status,
                    1 if job.eligible_for_storefront else 0,
                    job.model_dump_json(),
                    job.created_at,
                    job.updated_at,
                ),
            )
            self._conn.commit()
        return job

    def get_job(self, job_id: str) -> RenderJob:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM render_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not row:
            raise BuilderError(
                BuilderErrorCode.NOT_FOUND,
                f"Render job '{job_id}' not found.",
                http_status=404,
            )
        return RenderJob.model_validate_json(row["payload_json"])

    def list_jobs(
        self,
        *,
        product_id: str | None = None,
        variant_id: str | None = None,
        status: str | None = None,
    ) -> list[RenderJob]:
        query = "SELECT payload_json FROM render_jobs WHERE 1=1"
        params: list[Any] = []
        if product_id:
            query += " AND product_id = ?"
            params.append(product_id)
        if variant_id:
            query += " AND variant_id = ?"
            params.append(variant_id)
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [RenderJob.model_validate_json(r["payload_json"]) for r in rows]

    def recover_interrupted_jobs(self) -> list[RenderJob]:
        """Mark any in-flight jobs left over from an unexpected process crash as recoverable."""
        recovered: list[RenderJob] = []
        now = utc_now()
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM render_jobs WHERE status IN (?, ?, ?)",
                (RenderJobStatus.QUEUED.value, RenderJobStatus.RUNNING.value, RenderJobStatus.SCREENING.value),
            ).fetchall()
            for row in rows:
                job = RenderJob.model_validate_json(row["payload_json"])
                updated = job.model_copy(
                    update={
                        "status": RenderJobStatus.INTERRUPTED,
                        "current_stage": "interrupted_recoverable",
                        "error_code": BuilderErrorCode.JOB_INTERRUPTED_RECOVERABLE.value,
                        "error_message": "Render worker stopped before completion; job state preserved for safe retry.",
                        "updated_at": now,
                    }
                )
                self.save_job(updated)
                recovered.append(updated)
        return recovered

    # --- Screening Reports ---

    def save_screening_report(self, report: FidelityScreeningReport) -> FidelityScreeningReport:
        job = self.get_job(report.job_id)
        assert_variant_ownership(
            actual_product_id=report.product_id,
            actual_variant_id=report.variant_id,
            expected_product_id=job.product_id,
            expected_variant_id=job.variant_id,
            context="screening_report_association",
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO screening_reports
                    (report_id, job_id, product_id, variant_id, overall_status, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    report_id=excluded.report_id,
                    overall_status=excluded.overall_status,
                    payload_json=excluded.payload_json,
                    created_at=excluded.created_at
                """,
                (
                    report.report_id,
                    report.job_id,
                    report.product_id,
                    report.variant_id,
                    report.overall_status.value,
                    report.model_dump_json(),
                    report.created_at,
                ),
            )
            self._conn.commit()
        return report

    def get_screening_report_for_job(self, job_id: str) -> FidelityScreeningReport | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM screening_reports WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not row:
            return None
        return FidelityScreeningReport.model_validate_json(row["payload_json"])

    # --- Human Review & Approval ---

    def record_review_decision(
        self,
        *,
        job_id: str,
        action: ReviewAction,
        reviewer_id: str,
        expected_product_id: str,
        expected_variant_id: str,
        notes: str = "",
    ) -> tuple[RenderJob, ReviewDecisionRecord]:
        """Apply explicit human review decision with strict ownership, screening & staleness guards."""
        job = self.get_job(job_id)
        assert_variant_ownership(
            actual_product_id=job.product_id,
            actual_variant_id=job.variant_id,
            expected_product_id=expected_product_id,
            expected_variant_id=expected_variant_id,
            context="human_review_decision",
        )
        if job.status != RenderJobStatus.AWAITING_REVIEW:
            raise BuilderError(
                BuilderErrorCode.CONFLICT,
                f"Job '{job_id}' is in status '{job.status.value}' and cannot be reviewed.",
                http_status=409,
            )

        report = self.get_screening_report_for_job(job_id)
        if report is None:
            raise BuilderError(
                BuilderErrorCode.FIDELITY_SCREENING_FAILED,
                f"Job '{job_id}' has no verified fidelity screening report.",
                http_status=409,
            )
        assert_variant_ownership(
            actual_product_id=report.product_id,
            actual_variant_id=report.variant_id,
            expected_product_id=job.product_id,
            expected_variant_id=job.variant_id,
            context="screening_job_association",
        )

        # Prevent stale job publication if the underlying draft has moved to a newer version
        draft = self.get_draft(job.draft_id)
        if action == ReviewAction.APPROVE:
            if draft.version != job.draft_version:
                raise BuilderError(
                    BuilderErrorCode.OWNERSHIP_VIOLATION,
                    (
                        f"Stale job approval blocked: job '{job_id}' was rendered from draft v{job.draft_version}, "
                        f"but draft '{draft.draft_id}' is now at v{draft.version}."
                    ),
                    http_status=409,
                )
            if report.overall_status == ScreeningOverallStatus.FAILED:
                raise BuilderError(
                    BuilderErrorCode.FIDELITY_SCREENING_FAILED,
                    "Cannot approve a render that failed mandatory product fidelity screening.",
                    http_status=422,
                    details={"inconsistencies": report.detected_inconsistencies},
                )

        eligible = action == ReviewAction.APPROVE
        review_status_map = {
            ReviewAction.APPROVE: "approved",
            ReviewAction.REJECT: "rejected",
            ReviewAction.REVISE: "revision_requested",
            ReviewAction.REGENERATE: "regenerate_requested",
        }
        now = utc_now()
        record = ReviewDecisionRecord(
            decision_id=f"rev_{uuid.uuid4().hex[:12]}",
            job_id=job_id,
            product_id=job.product_id,
            variant_id=job.variant_id,
            screening_report_id=report.report_id,
            action=action,
            reviewer_id=reviewer_id,
            notes=notes,
            eligible_for_storefront=eligible,
            created_at=now,
        )
        updated_job = job.model_copy(
            update={
                "review_status": review_status_map[action],
                "eligible_for_storefront": eligible,
                "updated_at": now,
            }
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO review_decisions
                    (decision_id, job_id, product_id, variant_id, action, reviewer_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.decision_id,
                    record.job_id,
                    record.product_id,
                    record.variant_id,
                    record.action.value,
                    record.reviewer_id,
                    record.model_dump_json(),
                    record.created_at,
                ),
            )
            self.save_job(updated_job)
        return updated_job, record

    def list_review_decisions(self, job_id: str) -> list[ReviewDecisionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM review_decisions WHERE job_id = ? ORDER BY created_at DESC",
                (job_id,),
            ).fetchall()
        return [ReviewDecisionRecord.model_validate_json(r["payload_json"]) for r in rows]

    # --- Reusable Production Presets ---

    def list_presets(self) -> list[ProductionPreset]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM production_presets ORDER BY builtin DESC, category ASC, name ASC"
            ).fetchall()
        return [ProductionPreset.model_validate_json(r["payload_json"]) for r in rows]

    def get_preset(self, preset_id: str) -> ProductionPreset:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM production_presets WHERE preset_id = ?",
                (preset_id,),
            ).fetchone()
        if not row:
            raise BuilderError(
                BuilderErrorCode.NOT_FOUND,
                f"Production preset '{preset_id}' not found.",
                http_status=404,
            )
        return ProductionPreset.model_validate_json(row["payload_json"])

    def save_preset(self, preset: ProductionPreset) -> ProductionPreset:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO production_presets
                    (preset_id, name, category, builtin, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(preset_id) DO UPDATE SET
                    name=excluded.name,
                    category=excluded.category,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    preset.preset_id,
                    preset.name,
                    preset.category,
                    1 if preset.builtin else 0,
                    preset.model_dump_json(),
                    preset.updated_at,
                ),
            )
            self._conn.commit()
        return preset

    def duplicate_preset(self, preset_id: str, *, new_name: str | None = None) -> ProductionPreset:
        orig = self.get_preset(preset_id)
        now = utc_now()
        copy = orig.model_copy(
            update={
                "preset_id": f"preset_{uuid.uuid4().hex[:10]}",
                "name": new_name or f"{orig.name} (Copy)",
                "builtin": False,
                "created_at": now,
                "updated_at": now,
            }
        )
        return self.save_preset(copy)

    def delete_preset(self, preset_id: str) -> None:
        preset = self.get_preset(preset_id)
        if preset.builtin:
            raise BuilderError(
                BuilderErrorCode.CONFLICT,
                "Built-in presets cannot be deleted; duplicate and modify instead.",
                http_status=409,
            )
        with self._lock:
            self._conn.execute("DELETE FROM production_presets WHERE preset_id = ?", (preset_id,))
            self._conn.commit()

    def verify_storefront_assignment_eligibility(
        self,
        *,
        job_id: str,
        target_product_id: str,
        target_variant_id: str,
    ) -> dict[str, Any]:
        """Strict publication boundary check: only approved, non-stale, exact-variant renders qualify."""
        job = self.get_job(job_id)
        assert_variant_ownership(
            actual_product_id=job.product_id,
            actual_variant_id=job.variant_id,
            expected_product_id=target_product_id,
            expected_variant_id=target_variant_id,
            context="storefront_variant_assignment",
        )
        if not job.eligible_for_storefront or job.review_status != "approved":
            raise BuilderError(
                BuilderErrorCode.OWNERSHIP_VIOLATION,
                f"Unapproved render '{job_id}' cannot be assigned to storefront variant '{target_variant_id}'.",
                http_status=403,
            )
        draft = self.get_draft(job.draft_id)
        if draft.version != job.draft_version:
            raise BuilderError(
                BuilderErrorCode.OWNERSHIP_VIOLATION,
                f"Stale render '{job_id}' (draft v{job.draft_version} vs v{draft.version}) cannot be published.",
                http_status=409,
            )
        return {
            "eligible": True,
            "job_id": job.job_id,
            "product_id": job.product_id,
            "variant_id": job.variant_id,
            "draft_id": job.draft_id,
            "draft_version": job.draft_version,
            "output": job.output.model_dump() if job.output else None,
            "screening_report_id": job.screening_report_id,
        }
