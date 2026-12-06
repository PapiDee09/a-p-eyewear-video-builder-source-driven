"""Real local FFmpeg / ffprobe encoding and native resolution verification (Sections 14, 15)."""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from eyewear_video_builder.catalog.base import compute_file_sha256
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.customization import StudioBackgroundMode
from eyewear_video_builder.models.render import (
    OutputFormat,
    OutputSpec,
    RenderedMediaMetadata,
    ResolutionPreset,
)


def check_ffmpeg_available(ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe") -> tuple[str, str]:
    ff = shutil.which(ffmpeg_bin)
    fp = shutil.which(ffprobe_bin)
    if not ff or not fp:
        raise BuilderError(
            BuilderErrorCode.UNAVAILABLE_RENDER_ENGINE,
            "FFmpeg and ffprobe are required for real video encoding but were not found on PATH.",
            http_status=503,
            details={"ffmpeg_bin": ffmpeg_bin, "ffprobe_bin": ffprobe_bin},
        )
    return ff, fp


def validate_output_constraints(
    output_spec: OutputSpec,
    background_mode: StudioBackgroundMode,
    source_max_width: int,
    source_max_height: int,
) -> tuple[int, int]:
    """Validate FPS, transparent format support, and native 4K resolution enforcement."""
    if output_spec.fps not in (24, 30, 60):
        raise BuilderError(
            BuilderErrorCode.VIDEO_ENCODING_FAILED,
            f"Unsupported frame rate {output_spec.fps}. Allowed frame rates: 24, 30, 60 FPS.",
            http_status=400,
        )

    if background_mode == StudioBackgroundMode.TRANSPARENT and output_spec.format == OutputFormat.MP4_H264:
        raise BuilderError(
            BuilderErrorCode.UNSUPPORTED_TRANSPARENCY_FORMAT,
            "Transparent background is not supported in H.264 MP4. Select 'webm_alpha' or 'png_sequence'.",
            http_status=422,
        )

    target_w, target_h = output_spec.target_dimensions()
    if output_spec.resolution == ResolutionPreset.PRODUCTION_4K:
        if max(source_max_width, source_max_height) < 3840:
            raise BuilderError(
                BuilderErrorCode.NATIVE_RESOLUTION_EXCEEDED,
                (
                    f"Refusing to upscale source assets ({source_max_width}x{source_max_height}) "
                    f"and falsely label output as native 4K UHD ({target_w}x{target_h})."
                ),
                http_status=422,
                details={
                    "requested_width": target_w,
                    "requested_height": target_h,
                    "source_max_width": source_max_width,
                    "source_max_height": source_max_height,
                },
            )
    return target_w, target_h


def probe_video_stream(video_path: Path, ffprobe_bin: str = "ffprobe") -> dict:
    """Inspect real encoded output stream via ffprobe (never fabricates metadata)."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_frames,pix_fmt,duration:format=duration,size",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise BuilderError(
            BuilderErrorCode.VIDEO_ENCODING_FAILED,
            f"ffprobe failed to verify rendered video: {proc.stderr.strip()}",
            http_status=500,
        )
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise BuilderError(
            BuilderErrorCode.VIDEO_ENCODING_FAILED,
            "Encoded media contains no video stream.",
            http_status=500,
        )
    s0 = streams[0]
    fmt = data.get("format", {})
    r_fps = s0.get("r_frame_rate", "30/1")
    if "/" in r_fps:
        num, den = r_fps.split("/", 1)
        fps_val = float(num) / max(1.0, float(den))
    else:
        fps_val = float(r_fps)
    dur_raw = s0.get("duration") or fmt.get("duration") or "0"
    return {
        "codec": str(s0.get("codec_name", "unknown")),
        "width": int(s0.get("width", 0)),
        "height": int(s0.get("height", 0)),
        "fps": round(fps_val, 3),
        "pix_fmt": str(s0.get("pix_fmt", "")),
        "duration_seconds": round(float(dur_raw), 4),
        "nb_frames": int(s0["nb_frames"]) if str(s0.get("nb_frames", "")).isdigit() else None,
        "size_bytes": int(fmt.get("size", video_path.stat().st_size)),
    }


def encode_frames(
    frames_rgba: Iterable[np.ndarray],
    *,
    output_dir: Path,
    basename: str,
    width: int,
    height: int,
    output_spec: OutputSpec,
    source_max_width: int,
    source_max_height: int,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    save_review_frames_dir: Path | None = None,
) -> RenderedMediaMetadata:
    """Encode synthesized RGBA frames into MP4, transparent WebM, or RGBA PNG sequence."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_review_frames_dir is not None:
        save_review_frames_dir.mkdir(parents=True, exist_ok=True)

    if output_spec.format == OutputFormat.PNG_SEQUENCE:
        seq_dir = output_dir / f"{basename}_png_sequence"
        seq_dir.mkdir(parents=True, exist_ok=True)
        zip_path = output_dir / f"{basename}_png_sequence.zip"
        frame_count = 0
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, frame in enumerate(frames_rgba):
                png_name = f"frame_{idx:05d}.png"
                png_path = seq_dir / png_name
                Image.fromarray(frame, mode="RGBA").save(png_path)
                zf.write(png_path, arcname=png_name)
                if save_review_frames_dir is not None:
                    Image.fromarray(frame, mode="RGBA").save(save_review_frames_dir / png_name)
                frame_count += 1
        if frame_count == 0:
            raise BuilderError(BuilderErrorCode.VIDEO_ENCODING_FAILED, "Zero frames provided to encoder.", http_status=500)
        return RenderedMediaMetadata(
            output_path=str(zip_path),
            format=OutputFormat.PNG_SEQUENCE,
            codec="png_rgba",
            width=width,
            height=height,
            fps=float(output_spec.fps),
            frame_count=frame_count,
            duration_seconds=round(frame_count / float(output_spec.fps), 4),
            file_size_bytes=zip_path.stat().st_size,
            sha256=compute_file_sha256(zip_path),
            has_alpha=True,
            native_resolution_verified=(max(width, height) <= max(source_max_width, source_max_height) or output_spec.resolution != ResolutionPreset.PRODUCTION_4K),
            source_max_width=source_max_width,
            source_max_height=source_max_height,
            preview_frames_dir=str(save_review_frames_dir or seq_dir),
        )

    ff, fp = check_ffmpeg_available(ffmpeg_bin, ffprobe_bin)
    is_alpha = output_spec.format == OutputFormat.WEBM_VP9_ALPHA
    out_path = output_dir / (f"{basename}.webm" if is_alpha else f"{basename}.mp4")

    if is_alpha:
        cmd = [
            ff,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width}x{height}",
            "-r",
            str(output_spec.fps),
            "-i",
            "-",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-b:v",
            "0",
            "-crf",
            "24",
            "-auto-alt-ref",
            "0",
            str(out_path),
        ]
    else:
        cmd = [
            ff,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(output_spec.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    frame_count = 0
    try:
        for idx, frame in enumerate(frames_rgba):
            if frame.shape[0] != height or frame.shape[1] != width:
                raise BuilderError(
                    BuilderErrorCode.VIDEO_ENCODING_FAILED,
                    f"Frame {idx} shape {frame.shape[:2]} != target {(height, width)}",
                    http_status=500,
                )
            if save_review_frames_dir is not None:
                Image.fromarray(frame, mode="RGBA").save(save_review_frames_dir / f"frame_{idx:05d}.png")
            raw = frame.tobytes() if is_alpha else frame[:, :, :3].tobytes()
            proc.stdin.write(raw)
            frame_count += 1
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
    except Exception as exc:
        proc.kill()
        proc.wait()
        if isinstance(exc, BuilderError):
            raise
        raise BuilderError(
            BuilderErrorCode.VIDEO_ENCODING_FAILED,
            f"FFmpeg encoding interrupted: {exc}",
            http_status=500,
        ) from exc

    if ret != 0 or not out_path.is_file() or frame_count == 0:
        raise BuilderError(
            BuilderErrorCode.VIDEO_ENCODING_FAILED,
            f"FFmpeg failed with exit code {ret}: {stderr_out[-500:]}",
            http_status=500,
        )

    probe = probe_video_stream(out_path, ffprobe_bin=fp)
    return RenderedMediaMetadata(
        output_path=str(out_path),
        format=output_spec.format,
        codec=probe["codec"],
        width=probe["width"],
        height=probe["height"],
        fps=probe["fps"],
        frame_count=probe["nb_frames"] or frame_count,
        duration_seconds=probe["duration_seconds"] or round(frame_count / float(output_spec.fps), 4),
        file_size_bytes=probe["size_bytes"],
        sha256=compute_file_sha256(out_path),
        has_alpha=is_alpha or ("a" in probe["pix_fmt"]),
        native_resolution_verified=(
            max(probe["width"], probe["height"]) <= max(source_max_width, source_max_height)
            or output_spec.resolution != ResolutionPreset.PRODUCTION_4K
        ),
        source_max_width=source_max_width,
        source_max_height=source_max_height,
        preview_frames_dir=str(save_review_frames_dir) if save_review_frames_dir else None,
    )
