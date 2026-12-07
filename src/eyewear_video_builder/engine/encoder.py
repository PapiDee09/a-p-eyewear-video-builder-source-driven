"""Real local FFmpeg / ffprobe streaming encoder, still-image exporter & strict native 4K validation (Sections 08, 11)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import zipfile
from pathlib import Path
from typing import Iterable

import cv2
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
    *,
    usable_source_width: int | None = None,
    usable_source_height: int | None = None,
    max_zoom_factor: float = 1.0,
) -> tuple[int, int]:
    """Validate FPS, transparent format support, and genuine native-only 4K resolution enforcement.

    Native 4K enforcement checks BOTH image dimensions AND usable foreground crop dimensions
    accounting for aspect-ratio placement and camera zoom — never relies solely on longest image dimension.
    """
    if not output_spec.is_still_image() and output_spec.fps not in (24, 30, 60):
        raise BuilderError(
            BuilderErrorCode.VIDEO_ENCODING_FAILED,
            f"Unsupported frame rate {output_spec.fps}. Allowed frame rates: 24, 30, 60 FPS.",
            http_status=400,
        )

    if background_mode == StudioBackgroundMode.TRANSPARENT and output_spec.format in (
        OutputFormat.MP4_H264,
        OutputFormat.STILL_JPG,
    ):
        raise BuilderError(
            BuilderErrorCode.UNSUPPORTED_TRANSPARENCY_FORMAT,
            f"Transparent background is not supported in '{output_spec.format.value}'. Select 'webm_alpha', 'png_sequence', or 'still_png'.",
            http_status=422,
        )

    target_w, target_h = output_spec.target_dimensions()
    eff_w = usable_source_width if usable_source_width is not None else source_max_width
    eff_h = usable_source_height if usable_source_height is not None else source_max_height

    if output_spec.resolution == ResolutionPreset.PRODUCTION_4K:
        # Compute required un-upscaled product foreground pixels inside the target 4K frame
        # Studio framing fits eyewear inside ~82% of canvas width or ~72% of canvas height scaled by zoom
        req_fg_w = int(round(target_w * 0.68 * max(1.0, max_zoom_factor)))
        req_fg_h = int(round(target_h * 0.42 * max(1.0, max_zoom_factor)))
        has_native_dims = source_max_width >= target_w and source_max_height >= target_h
        has_native_fg = eff_w >= req_fg_w and eff_h >= req_fg_h
        if not (has_native_dims and has_native_fg):
            raise BuilderError(
                BuilderErrorCode.NATIVE_RESOLUTION_EXCEEDED,
                (
                    f"Refusing to upscale source assets (image {source_max_width}x{source_max_height}, "
                    f"usable foreground {eff_w}x{eff_h}, zoom={max_zoom_factor:.2f}x) and falsely label output "
                    f"as native 4K UHD ({target_w}x{target_h}; requires source >= {target_w}x{target_h} "
                    f"and usable foreground >= {req_fg_w}x{req_fg_h})."
                ),
                http_status=422,
                details={
                    "requested_width": target_w,
                    "requested_height": target_h,
                    "source_max_width": source_max_width,
                    "source_max_height": source_max_height,
                    "usable_source_width": eff_w,
                    "usable_source_height": eff_h,
                    "required_usable_fg_width": req_fg_w,
                    "required_usable_fg_height": req_fg_h,
                    "max_zoom_factor": max_zoom_factor,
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
        "stream=codec_name,width,height,r_frame_rate,nb_frames,pix_fmt,duration:stream_tags=alpha_mode:format=duration,size",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise BuilderError(
            BuilderErrorCode.VIDEO_ENCODING_FAILED,
            f"ffprobe failed to verify rendered media: {proc.stderr.strip()}",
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
    tags = s0.get("tags", {}) or {}
    fmt = data.get("format", {})
    r_fps = s0.get("r_frame_rate", "30/1")
    if "/" in r_fps:
        num, den = r_fps.split("/", 1)
        fps_val = float(num) / max(1.0, float(den))
    else:
        fps_val = float(r_fps)
    dur_raw = s0.get("duration") or fmt.get("duration") or "0"
    pix_fmt = str(s0.get("pix_fmt", ""))
    alpha_mode = str(tags.get("alpha_mode", "0"))
    return {
        "codec": str(s0.get("codec_name", "unknown")),
        "width": int(s0.get("width", 0)),
        "height": int(s0.get("height", 0)),
        "fps": round(fps_val, 3),
        "pix_fmt": pix_fmt,
        "has_alpha": ("a" in pix_fmt) or (alpha_mode == "1"),
        "alpha_mode": alpha_mode,
        "duration_seconds": round(float(dur_raw), 4),
        "nb_frames": int(s0["nb_frames"]) if str(s0.get("nb_frames", "")).isdigit() else None,
        "size_bytes": int(fmt.get("size", video_path.stat().st_size)),
    }


def _save_review_frame_fast(frame_rgba: np.ndarray, dest_path: Path, max_width: int = 640) -> None:
    """Write a compact, disk-bounded review frame quickly using OpenCV fast PNG compression."""
    h, w = frame_rgba.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        small = cv2.resize(frame_rgba, (max_width, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        small = frame_rgba
    bgra = cv2.cvtColor(small, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(str(dest_path), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])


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
    usable_source_width: int = 0,
    usable_source_height: int = 0,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    save_review_frames_dir: Path | None = None,
    review_frame_max_width: int = 640,
) -> RenderedMediaMetadata:
    """Stream synthesized RGBA frames into MP4, transparent WebM, PNG sequence, or still image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_review_frames_dir is not None:
        save_review_frames_dir.mkdir(parents=True, exist_ok=True)

    # --- Still Image Export (PNG or JPG) ---
    if output_spec.is_still_image():
        first_frame: np.ndarray | None = None
        for fr in frames_rgba:
            first_frame = fr
            break
        if first_frame is None:
            raise BuilderError(BuilderErrorCode.VIDEO_ENCODING_FAILED, "Zero frames provided for still export.", http_status=500)
        is_png = output_spec.format == OutputFormat.STILL_PNG
        out_path = output_dir / (f"{basename}.png" if is_png else f"{basename}.jpg")
        if is_png:
            Image.fromarray(first_frame, mode="RGBA").save(out_path, compress_level=3)
        else:
            Image.fromarray(first_frame[:, :, :3], mode="RGB").save(out_path, quality=94)
        if save_review_frames_dir is not None:
            _save_review_frame_fast(first_frame, save_review_frames_dir / "frame_00000.png", max_width=review_frame_max_width)
        # Verify independently with ffprobe when available, else PIL dimensions
        fp = shutil.which(ffprobe_bin)
        if fp:
            probe = probe_video_stream(out_path, ffprobe_bin=fp)
            p_codec, p_w, p_h = probe["codec"], probe["width"], probe["height"]
        else:
            with Image.open(out_path) as im:
                p_w, p_h = im.size
            p_codec = "png" if is_png else "mjpeg"
        return RenderedMediaMetadata(
            output_path=str(out_path),
            format=output_spec.format,
            codec=p_codec,
            width=p_w,
            height=p_h,
            fps=1.0,
            frame_count=1,
            duration_seconds=0.0,
            file_size_bytes=out_path.stat().st_size,
            sha256=compute_file_sha256(out_path),
            has_alpha=is_png,
            native_resolution_verified=(
                output_spec.resolution != ResolutionPreset.PRODUCTION_4K
                or (source_max_width >= p_w and source_max_height >= p_h)
            ),
            source_max_width=source_max_width,
            source_max_height=source_max_height,
            usable_source_width=usable_source_width or source_max_width,
            usable_source_height=usable_source_height or source_max_height,
            preview_frames_dir=str(save_review_frames_dir) if save_review_frames_dir else None,
        )

    # --- RGBA PNG Sequence Export ---
    if output_spec.format == OutputFormat.PNG_SEQUENCE:
        seq_dir = output_dir / f"{basename}_png_sequence"
        seq_dir.mkdir(parents=True, exist_ok=True)
        zip_path = output_dir / f"{basename}_png_sequence.zip"
        frame_count = 0
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, frame in enumerate(frames_rgba):
                png_name = f"frame_{idx:05d}.png"
                png_path = seq_dir / png_name
                bgra = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA)
                cv2.imwrite(str(png_path), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                zf.write(png_path, arcname=png_name)
                if save_review_frames_dir is not None:
                    _save_review_frame_fast(frame, save_review_frames_dir / png_name, max_width=review_frame_max_width)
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
            native_resolution_verified=(
                output_spec.resolution != ResolutionPreset.PRODUCTION_4K
                or (source_max_width >= width and source_max_height >= height)
            ),
            source_max_width=source_max_width,
            source_max_height=source_max_height,
            usable_source_width=usable_source_width or source_max_width,
            usable_source_height=usable_source_height or source_max_height,
            preview_frames_dir=str(save_review_frames_dir or seq_dir),
        )

    # --- Streaming FFmpeg Video Encoding (H.264 MP4 or VP9 Transparent WebM) ---
    ff, fp = check_ffmpeg_available(ffmpeg_bin, ffprobe_bin)
    is_alpha = output_spec.format == OutputFormat.WEBM_VP9_ALPHA
    out_path = output_dir / (f"{basename}.webm" if is_alpha else f"{basename}.mp4")

    if is_alpha:
        cmd = [
            ff,
            "-y",
            "-loglevel",
            "error",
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
            "26",
            "-deadline",
            "realtime",
            "-cpu-used",
            "5",
            "-threads",
            "2",
            "-auto-alt-ref",
            "0",
            str(out_path),
        ]
    else:
        cmd = [
            ff,
            "-y",
            "-loglevel",
            "error",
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
            "veryfast",
            "-crf",
            "18",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None

    # Drain stderr concurrently so FFmpeg can NEVER deadlock on a full pipe buffer
    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            stderr_chunks.append(chunk)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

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
                _save_review_frame_fast(
                    frame,
                    save_review_frames_dir / f"frame_{idx:05d}.png",
                    max_width=review_frame_max_width,
                )
            raw = frame.tobytes() if is_alpha else np.ascontiguousarray(frame[:, :, :3]).tobytes()
            proc.stdin.write(raw)
            frame_count += 1
        proc.stdin.close()
        ret = proc.wait()
        stderr_thread.join(timeout=5.0)
        stderr_out = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    except Exception as exc:
        try:
            proc.kill()
        except Exception:
            pass
        proc.wait()
        stderr_thread.join(timeout=2.0)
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
        has_alpha=bool(probe["has_alpha"]) if is_alpha else False,
        native_resolution_verified=(
            output_spec.resolution != ResolutionPreset.PRODUCTION_4K
            or (source_max_width >= probe["width"] and source_max_height >= probe["height"])
        ),
        source_max_width=source_max_width,
        source_max_height=source_max_height,
        usable_source_width=usable_source_width or source_max_width,
        usable_source_height=usable_source_height or source_max_height,
        preview_frames_dir=str(save_review_frames_dir) if save_review_frames_dir else None,
    )
