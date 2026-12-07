"""Asynchronous Background Render & Screening Job Manager with Crash Recovery (Sections 08, 14)."""

from __future__ import annotations

import gc
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from eyewear_video_builder.catalog.base import CatalogAdapter
from eyewear_video_builder.catalog.readiness import assert_motion_supported, evaluate_readiness
from eyewear_video_builder.engine.encoder import validate_output_constraints
from eyewear_video_builder.engine.motion_engine import max_zoom_for_profile
from eyewear_video_builder.engine.pipeline import EyewearRenderPipeline, RenderCancelledError
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.motion import MotionProfile
from eyewear_video_builder.models.render import OutputSpec, RenderJob, RenderJobStatus, RenderMode
from eyewear_video_builder.screening.fidelity import screen_rendered_video
from eyewear_video_builder.security.auth import sign_job_claim, verify_job_claim
from eyewear_video_builder.storage.repository import BuilderRepository, utc_now


class RenderJobManager:
    """Executes bounded-memory video rendering and fidelity screening off the API request thread."""

    def __init__(
        self,
        *,
        catalog: CatalogAdapter,
        pipeline: EyewearRenderPipeline,
        repo: BuilderRepository,
        output_root: Path,
        signing_secret: str,
        max_workers: int = 1,
    ) -> None:
        self.catalog = catalog
        self.pipeline = pipeline
        self.repo = repo
        self.output_root = output_root.resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.signing_secret = signing_secret
        self.max_workers = max(1, max_workers)
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="eyb-render")
        self._futures: dict[str, Future] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self.recovered_jobs = self.repo.recover_interrupted_jobs()

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    def submit_render_job(
        self,
        *,
        draft_id: str,
        operator_id: str,
        mode: RenderMode = RenderMode.PRODUCTION,
        idempotency_key: str | None = None,
        output_override: OutputSpec | None = None,
    ) -> RenderJob:
        """Idempotently enqueue a signed render job after synchronous preflight validation."""
        if idempotency_key:
            existing = self.repo.find_job_by_idempotency_key(idempotency_key)
            if existing is not None:
                return existing

        draft = self.repo.get_draft(draft_id)
        product = self.catalog.get_product(draft.product_id)
        variant = self.catalog.get_variant(draft.product_id, draft.variant_id)
        readiness = evaluate_readiness(product, variant, catalog=self.catalog)
        profile = MotionProfile(draft.motion_profile)
        assert_motion_supported(readiness, profile)

        output_spec = output_override or OutputSpec.model_validate(draft.output_config or {})
        output_spec = output_spec.model_copy(update={"mode": mode})
        eff_spec = output_spec
        if mode == RenderMode.PREVIEW and not output_spec.is_still_image() and output_spec.resolution.value != "720p":
            eff_spec = output_spec.model_copy(update={"resolution": "720p"})
        validate_output_constraints(
            eff_spec,
            draft.studio.background_mode,
            readiness.max_native_width,
            readiness.max_native_height,
            usable_source_width=readiness.usable_native_width,
            usable_source_height=readiness.usable_native_height,
            max_zoom_factor=max_zoom_for_profile(profile),
        )

        now = utc_now()
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        claim = sign_job_claim(
            self.signing_secret,
            job_id=job_id,
            product_id=draft.product_id,
            variant_id=draft.variant_id,
            draft_id=draft.draft_id,
            draft_version=draft.version,
            operator_id=operator_id,
        )
        total_frames = 1 if eff_spec.is_still_image() else max(2, int(round(max(0.5, eff_spec.duration_seconds) * eff_spec.fps)))
        job = RenderJob(
            job_id=job_id,
            idempotency_key=idempotency_key,
            collection_id=draft.collection_id,
            product_id=draft.product_id,
            variant_id=draft.variant_id,
            draft_id=draft.draft_id,
            draft_version=draft.version,
            operator_id=operator_id,
            signed_claim=claim,
            mode=mode,
            status=RenderJobStatus.QUEUED,
            progress_pct=0.0,
            current_stage="queued",
            frames_rendered=0,
            total_frames=total_frames,
            created_at=now,
            updated_at=now,
        )
        self.repo.save_job(job)
        self._schedule_execution(job_id, output_spec)
        return job

    def retry_job(self, job_id: str, *, operator_id: str) -> RenderJob:
        """Safely recover an interrupted, failed, or cancelled job without duplicating approved media."""
        job = self.repo.get_job(job_id)
        verify_job_claim(self.signing_secret, job)
        if job.status not in (RenderJobStatus.INTERRUPTED, RenderJobStatus.FAILED, RenderJobStatus.CANCELLED):
            raise BuilderError(
                BuilderErrorCode.CONFLICT,
                f"Job '{job_id}' is in status '{job.status.value}' and does not require recovery retry.",
                http_status=409,
            )
        draft = self.repo.get_draft(job.draft_id)
        output_spec = OutputSpec.model_validate(draft.output_config or {}).model_copy(update={"mode": job.mode})
        updated = job.model_copy(
            update={
                "status": RenderJobStatus.QUEUED,
                "progress_pct": 0.0,
                "current_stage": "retrying_after_recovery",
                "frames_rendered": 0,
                "cancel_requested": False,
                "retry_count": job.retry_count + 1,
                "error_code": None,
                "error_message": None,
                "error_details": {},
                "updated_at": utc_now(),
            }
        )
        self.repo.save_job(updated)
        self._schedule_execution(job_id, output_spec)
        return updated

    def cancel_job(self, job_id: str) -> RenderJob:
        job = self.repo.get_job(job_id)
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
        if job.status in (RenderJobStatus.QUEUED, RenderJobStatus.RUNNING, RenderJobStatus.SCREENING):
            updated = job.model_copy(
                update={
                    "cancel_requested": True,
                    "status": RenderJobStatus.CANCELLED if job.status == RenderJobStatus.QUEUED else job.status,
                    "current_stage": "cancelling",
                    "updated_at": utc_now(),
                }
            )
            return self.repo.save_job(updated)
        return job

    def wait_for_job(self, job_id: str, timeout: float = 120.0) -> RenderJob:
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)
        return self.repo.get_job(job_id)

    def _schedule_execution(self, job_id: str, output_spec: OutputSpec) -> None:
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = cancel_ev
            fut = self._executor.submit(self._run_job, job_id, output_spec, cancel_ev)
            self._futures[job_id] = fut

    def _run_job(self, job_id: str, output_spec: OutputSpec, cancel_ev: threading.Event) -> None:
        try:
            job = self.repo.get_job(job_id)
            verify_job_claim(self.signing_secret, job)
            if cancel_ev.is_set() or job.cancel_requested:
                self._mark_cancelled(job)
                return

            job = self.repo.save_job(
                job.model_copy(
                    update={
                        "status": RenderJobStatus.RUNNING,
                        "current_stage": "preparing_assets",
                        "progress_pct": 2.0,
                        "updated_at": utc_now(),
                    }
                )
            )
            draft = self.repo.get_draft(job.draft_id)
            product = self.catalog.get_product(draft.product_id)
            variant = self.catalog.get_variant(draft.product_id, draft.variant_id)
            profile = MotionProfile(draft.motion_profile)
            bundles = self.repo.get_mask_bundles_for_variant(draft.product_id, draft.variant_id)
            job_dir = self.output_root / draft.product_id / draft.variant_id / job_id

            def _on_progress(done: int, total: int, stage: str) -> None:
                pct = round(5.0 + 75.0 * (done / float(max(1, total))), 1)
                curr = self.repo.get_job(job_id)
                self.repo.save_job(
                    curr.model_copy(
                        update={
                            "frames_rendered": done,
                            "total_frames": total,
                            "progress_pct": pct,
                            "current_stage": stage,
                            "updated_at": utc_now(),
                        }
                    )
                )

            def _is_cancelled() -> bool:
                return cancel_ev.is_set() or self.repo.get_job(job_id).cancel_requested

            artifacts = self.pipeline.render_video(
                product,
                variant,
                motion_profile=profile,
                frame_colors=draft.frame_colors,
                temple_colors=draft.temple_colors,
                lens_colors=draft.lens_colors,
                studio=draft.studio,
                output_spec=output_spec,
                output_dir=job_dir,
                basename=f"{draft.variant_id}_{profile.value}",
                persisted_bundles=bundles,
                on_new_bundle=self.repo.save_mask_bundle,
                on_progress=_on_progress,
                is_cancelled=_is_cancelled,
            )

            job = self.repo.get_job(job_id)
            verify_job_claim(self.signing_secret, job)
            job = self.repo.save_job(
                job.model_copy(
                    update={
                        "status": RenderJobStatus.SCREENING,
                        "current_stage": "fidelity_screening",
                        "progress_pct": 88.0,
                        "output": artifacts.media,
                        "updated_at": utc_now(),
                    }
                )
            )

            report = screen_rendered_video(
                job_id=job_id,
                product_id=job.product_id,
                variant_id=job.variant_id,
                motion_profile=profile,
                frame_colors=draft.frame_colors,
                temple_colors=draft.temple_colors,
                lens_colors=draft.lens_colors,
                studio=draft.studio,
                output_spec=output_spec,
                artifacts=artifacts,
            )
            self.repo.save_screening_report(report)

            # Release prepared full-res arrays immediately after screening
            artifacts.prepared_assets.clear()
            del artifacts
            gc.collect()

            now = utc_now()
            self.repo.save_job(
                job.model_copy(
                    update={
                        "status": RenderJobStatus.AWAITING_REVIEW,
                        "current_stage": "awaiting_human_review",
                        "progress_pct": 100.0,
                        "screening_report_id": report.report_id,
                        "review_status": "pending",
                        "eligible_for_storefront": False,
                        "updated_at": now,
                        "completed_at": now,
                    }
                )
            )

        except RenderCancelledError:
            self._mark_cancelled(self.repo.get_job(job_id))
            gc.collect()
        except BuilderError as exc:
            curr = self.repo.get_job(job_id)
            self.repo.save_job(
                curr.model_copy(
                    update={
                        "status": RenderJobStatus.FAILED,
                        "current_stage": "failed",
                        "error_code": exc.code.value,
                        "error_message": exc.message,
                        "error_details": exc.details,
                        "updated_at": utc_now(),
                    }
                )
            )
            gc.collect()
        except Exception as exc:
            curr = self.repo.get_job(job_id)
            self.repo.save_job(
                curr.model_copy(
                    update={
                        "status": RenderJobStatus.FAILED,
                        "current_stage": "failed",
                        "error_code": BuilderErrorCode.VIDEO_ENCODING_FAILED.value,
                        "error_message": str(exc),
                        "updated_at": utc_now(),
                    }
                )
            )
            gc.collect()

    def _mark_cancelled(self, job: RenderJob) -> None:
        self.repo.save_job(
            job.model_copy(
                update={
                    "status": RenderJobStatus.CANCELLED,
                    "current_stage": "cancelled",
                    "cancel_requested": True,
                    "updated_at": utc_now(),
                }
            )
        )
