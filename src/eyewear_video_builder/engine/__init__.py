"""Core Eyewear Reconstruction, Colour Customisation, Motion, and Encoding Engine."""

from eyewear_video_builder.engine.encoder import (
    check_ffmpeg_available,
    encode_frames,
    probe_video_stream,
    validate_output_constraints,
)
from eyewear_video_builder.engine.foldables_kinematics import (
    FoldablesMechanicalEngine,
    MechanicalFrameTelemetry,
)
from eyewear_video_builder.engine.lens_recolor import apply_lens_recoloring
from eyewear_video_builder.engine.motion_engine import (
    MotionFrameResult,
    PreparedViewAsset,
    render_motion_frame,
)
from eyewear_video_builder.engine.pipeline import (
    EyewearRenderPipeline,
    RenderCancelledError,
    RenderExecutionArtifacts,
)
from eyewear_video_builder.engine.segmentation import (
    ComponentMaskManager,
    enforce_mask_boundaries,
    load_rgba_image,
    segment_eyewear_components,
)
from eyewear_video_builder.engine.studio import composite_in_studio
from eyewear_video_builder.engine.temple_recolor import apply_temple_recoloring, hex_to_rgb

__all__ = [
    "ComponentMaskManager",
    "EyewearRenderPipeline",
    "FoldablesMechanicalEngine",
    "MechanicalFrameTelemetry",
    "MotionFrameResult",
    "PreparedViewAsset",
    "RenderCancelledError",
    "RenderExecutionArtifacts",
    "apply_lens_recoloring",
    "apply_temple_recoloring",
    "check_ffmpeg_available",
    "composite_in_studio",
    "encode_frames",
    "enforce_mask_boundaries",
    "hex_to_rgb",
    "load_rgba_image",
    "probe_video_stream",
    "render_motion_frame",
    "segment_eyewear_components",
    "validate_output_constraints",
]
