"""Runtime configuration for the Eyewear Video Builder with hardware-aware resource bounds."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


def detect_system_memory_gb() -> float:
    """Best-effort local RAM detection (macOS sysctl / Linux /proc/meminfo)."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
        return int(out) / float(1024 ** 3)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / float(1024 ** 2)
    except Exception:
        pass
    return 8.0


def recommended_max_workers() -> int:
    """Bound concurrent render workers to protect low-RAM / dual-core laptops (e.g. 8 GB i3 MacBook Air)."""
    cpus = os.cpu_count() or 2
    mem_gb = detect_system_memory_gb()
    if mem_gb <= 9.0 or cpus <= 4:
        return 1
    return min(2, max(1, cpus // 4))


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
    blender_bin: str = "blender"
    review_frame_max_width: int = 640

    @classmethod
    def from_env(cls) -> BuilderSettings:
        data_dir = Path(os.environ.get("EYB_DATA_DIR", "data")).resolve()
        output_dir = Path(os.environ.get("EYB_OUTPUT_DIR", str(data_dir / "outputs"))).resolve()
        db_path = Path(os.environ.get("EYB_DB_PATH", str(data_dir / "builder.db"))).resolve()
        catalog_mode = os.environ.get("EYB_CATALOG_MODE", "filesystem").lower()
        catalog_root_raw = os.environ.get("EYB_CATALOG_ROOT")
        if catalog_root_raw:
            catalog_root: Path | None = Path(catalog_root_raw).resolve()
        elif catalog_mode == "filesystem":
            # Standalone local workspace catalog so operators can import products without any live backend
            catalog_root = (data_dir / "catalog").resolve()
        else:
            catalog_root = None

        raw_workers = os.environ.get("EYB_MAX_WORKERS")
        workers = max(1, int(raw_workers)) if raw_workers else recommended_max_workers()

        return cls(
            catalog_mode=catalog_mode,
            catalog_root=catalog_root,
            ap_backend_url=os.environ.get("EYB_AP_BACKEND_URL"),
            ap_backend_token=os.environ.get("EYB_AP_BACKEND_TOKEN"),
            data_dir=data_dir,
            output_dir=output_dir,
            db_path=db_path,
            job_signing_secret=os.environ.get("EYB_JOB_SIGNING_SECRET", "ap-eyb-local-dev-signing-secret"),
            operator_api_token=os.environ.get("EYB_OPERATOR_TOKEN"),
            max_workers=workers,
            ffmpeg_bin=os.environ.get("EYB_FFMPEG_BIN", "ffmpeg"),
            ffprobe_bin=os.environ.get("EYB_FFPROBE_BIN", "ffprobe"),
            blender_bin=os.environ.get("EYB_BLENDER_BIN", "blender"),
            review_frame_max_width=max(240, int(os.environ.get("EYB_REVIEW_FRAME_MAX_WIDTH", "640"))),
        )
