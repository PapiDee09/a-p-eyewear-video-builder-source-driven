"""Runtime configuration for the A&P Eyewear Video Builder."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BuilderSettings:
    """Environment-driven settings with zero hardcoded product data."""

    catalog_mode: str  # "filesystem" or "http"
    catalog_root: Path | None
    ap_backend_url: str | None
    ap_backend_token: str | None
    data_dir: Path
    output_dir: Path
    db_path: Path
    job_signing_secret: str
    operator_api_token: str | None
    max_workers: int
    ffmpeg_bin: str
    ffprobe_bin: str

    @classmethod
    def from_env(cls) -> BuilderSettings:
        data_dir = Path(os.environ.get("EYB_DATA_DIR", "data")).resolve()
        output_dir = Path(os.environ.get("EYB_OUTPUT_DIR", str(data_dir / "outputs"))).resolve()
        db_path = Path(os.environ.get("EYB_DB_PATH", str(data_dir / "builder.db"))).resolve()
        catalog_root_raw = os.environ.get("EYB_CATALOG_ROOT")
        catalog_root = Path(catalog_root_raw).resolve() if catalog_root_raw else None
        return cls(
            catalog_mode=os.environ.get("EYB_CATALOG_MODE", "filesystem").lower(),
            catalog_root=catalog_root,
            ap_backend_url=os.environ.get("EYB_AP_BACKEND_URL"),
            ap_backend_token=os.environ.get("EYB_AP_BACKEND_TOKEN"),
            data_dir=data_dir,
            output_dir=output_dir,
            db_path=db_path,
            job_signing_secret=os.environ.get("EYB_JOB_SIGNING_SECRET", "ap-eyb-local-dev-signing-secret"),
            operator_api_token=os.environ.get("EYB_OPERATOR_TOKEN"),
            max_workers=max(1, int(os.environ.get("EYB_MAX_WORKERS", "2"))),
            ffmpeg_bin=os.environ.get("EYB_FFMPEG_BIN", "ffmpeg"),
            ffprobe_bin=os.environ.get("EYB_FFPROBE_BIN", "ffprobe"),
        )
