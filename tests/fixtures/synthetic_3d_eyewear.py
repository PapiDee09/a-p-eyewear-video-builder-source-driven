"""TEST FIXTURE ONLY — Generates a valid component-tagged GLB & OBJ eyewear mesh for Level C testing.

IMPORTANT:
- Isolated strictly under `tests/fixtures/`.
- Explicitly marked synthetic — NEVER represents authentic A&P Foldables CAD or photography.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from eyewear_video_builder.engine.renderer_3d import (
    Pose3D,
    SoftwareMesh3DRenderer,
    load_eyewear_3d_scene,
)
from eyewear_video_builder.models.customization import StudioBackgroundMode, StudioEnvironmentConfig


def _box_mesh(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # -Z
            [4, 6, 5], [4, 7, 6],  # +Z
            [0, 4, 5], [0, 5, 1],  # -Y
            [2, 6, 7], [2, 7, 3],  # +Y
            [0, 3, 7], [0, 7, 4],  # -X
            [1, 5, 6], [1, 6, 2],  # +X
        ],
        dtype=np.uint16,
    )
    return verts, faces


def _merge_boxes(boxes: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    v_list, f_list = [], []
    offset = 0
    for v, f in boxes:
        v_list.append(v)
        f_list.append((f.astype(np.int32) + offset).astype(np.uint16))
        offset += v.shape[0]
    return np.vstack(v_list).astype(np.float32), np.vstack(f_list).astype(np.uint16)


def _eyewear_component_parts() -> list[tuple[str, np.ndarray, np.ndarray, list[float], float, float]]:
    """Build deterministic component-tagged synthetic eyewear geometry in millimeters (scaled to meters)."""
    # Front rims (4 bars per rim forming real open apertures around lenses)
    front_boxes = [
        # Left rim (x in [-0.066 .. -0.012], y in [-0.022 .. +0.022], z=0)
        _box_mesh(-0.039, 0.021, 0.0, 0.056, 0.006, 0.006),
        _box_mesh(-0.039, -0.021, 0.0, 0.056, 0.006, 0.006),
        _box_mesh(-0.065, 0.0, 0.0, 0.006, 0.048, 0.006),
        _box_mesh(-0.013, 0.0, 0.0, 0.006, 0.048, 0.006),
        # Right rim (x in [+0.012 .. +0.066])
        _box_mesh(0.039, 0.021, 0.0, 0.056, 0.006, 0.006),
        _box_mesh(0.039, -0.021, 0.0, 0.056, 0.006, 0.006),
        _box_mesh(0.065, 0.0, 0.0, 0.006, 0.048, 0.006),
        _box_mesh(0.013, 0.0, 0.0, 0.006, 0.048, 0.006),
    ]
    fv, ff = _merge_boxes(front_boxes)
    bv, bf = _box_mesh(0.0, 0.007, 0.0, 0.024, 0.007, 0.006)
    llv, llf = _box_mesh(-0.039, 0.0, -0.001, 0.046, 0.036, 0.002)
    rlv, rlf = _box_mesh(0.039, 0.0, -0.001, 0.046, 0.036, 0.002)
    # Left & right temples anchored cleanly at x = -0.065 / +0.065, extending along -Z
    # Slight vertical offset prevents left & right temple intersection when folded sequentially
    ltv, ltf = _box_mesh(-0.066, 0.007, -0.068, 0.005, 0.009, 0.132)
    rtv, rtf = _box_mesh(0.066, -0.004, -0.068, 0.005, 0.009, 0.132)
    # Metallic hinges & brand logos
    hv, hf = _merge_boxes(
        [
            _box_mesh(-0.066, 0.007, -0.003, 0.007, 0.011, 0.008),
            _box_mesh(0.066, -0.004, -0.003, 0.007, 0.011, 0.008),
        ]
    )
    lv, lf = _merge_boxes(
        [
            _box_mesh(-0.069, 0.007, -0.024, 0.002, 0.004, 0.016),
            _box_mesh(0.069, -0.004, -0.024, 0.002, 0.004, 0.016),
        ]
    )
    return [
        ("front_frame", fv, ff, [0.14, 0.13, 0.12, 1.0], 0.08, 0.22),
        ("bridge", bv, bf, [0.14, 0.13, 0.12, 1.0], 0.08, 0.22),
        ("left_lens", llv, llf, [0.60, 0.66, 0.72, 0.55], 0.05, 0.08),
        ("right_lens", rlv, rlf, [0.60, 0.66, 0.72, 0.55], 0.05, 0.08),
        ("left_temple", ltv, ltf, [0.18, 0.14, 0.11, 1.0], 0.08, 0.20),
        ("right_temple", rtv, rtf, [0.18, 0.14, 0.11, 1.0], 0.08, 0.20),
        ("hinges", hv, hf, [0.80, 0.82, 0.85, 1.0], 0.85, 0.18),
        ("logos_inscriptions", lv, lf, [0.86, 0.72, 0.36, 1.0], 0.90, 0.15),
    ]


def write_synthetic_eyewear_obj(out_path: Path) -> Path:
    """Write a valid component-tagged Wavefront OBJ synthetic eyewear test fixture."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# SYNTHETIC TEST FIXTURE EYEWEAR MESH — NOT AUTHENTIC A&P CAD"]
    v_offset = 1
    for name, verts, faces, _col, _m, _r in _eyewear_component_parts():
        lines.append(f"o {name}")
        for vx, vy, vz in verts:
            lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
        for a, b, c in faces:
            lines.append(f"f {int(a) + v_offset} {int(b) + v_offset} {int(c) + v_offset}")
        v_offset += verts.shape[0]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_synthetic_eyewear_glb(out_path: Path) -> Path:
    """Write a valid binary glTF 2.0 (.glb) component-tagged synthetic eyewear fixture."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts = _eyewear_component_parts()
    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def _pad4(b: bytearray) -> None:
        while len(b) % 4 != 0:
            b.append(0)

    for idx, (name, verts, faces, bcf, metallic, roughness) in enumerate(parts):
        # Vertices
        _pad4(bin_buf)
        v_off = len(bin_buf)
        v_bytes = verts.astype("<f4").tobytes()
        bin_buf.extend(v_bytes)
        bv_v = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": v_off, "byteLength": len(v_bytes), "target": 34962})
        acc_v = len(accessors)
        accessors.append(
            {
                "bufferView": bv_v,
                "componentType": 5126,
                "count": int(verts.shape[0]),
                "type": "VEC3",
                "min": [float(x) for x in verts.min(axis=0)],
                "max": [float(x) for x in verts.max(axis=0)],
            }
        )

        # Indices
        _pad4(bin_buf)
        i_off = len(bin_buf)
        flat_idx = faces.reshape(-1).astype("<u2")
        i_bytes = flat_idx.tobytes()
        bin_buf.extend(i_bytes)
        bv_i = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": i_off, "byteLength": len(i_bytes), "target": 34963})
        acc_i = len(accessors)
        accessors.append(
            {
                "bufferView": bv_i,
                "componentType": 5123,
                "count": int(flat_idx.size),
                "type": "SCALAR",
            }
        )

        materials.append(
            {
                "name": f"mat_{name}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": bcf,
                    "metallicFactor": metallic,
                    "roughnessFactor": roughness,
                },
            }
        )
        meshes.append(
            {
                "name": name,
                "primitives": [{"attributes": {"POSITION": acc_v}, "indices": acc_i, "material": idx}],
            }
        )
        nodes.append({"name": name, "mesh": idx})

    _pad4(bin_buf)
    gltf_json = {
        "asset": {"version": "2.0", "generator": "eyb-synthetic-test-fixture"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    out_path.write_bytes(header + json_chunk + bin_chunk)
    return out_path


def render_matching_synthetic_photos_from_glb(glb_path: Path, out_dir: Path) -> dict[str, Path]:
    """Render clean multi-angle synthetic reference PNGs matching the synthetic GLB for Level C tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = load_eyewear_3d_scene(glb_path)
    renderer = SoftwareMesh3DRenderer()
    studio = StudioEnvironmentConfig(background_mode=StudioBackgroundMode.TRANSPARENT)
    views = {
        "front": Pose3D(yaw_deg=0.0, pitch_deg=0.0),
        "left_three_quarter": Pose3D(yaw_deg=-35.0, pitch_deg=6.0),
        "right_three_quarter": Pose3D(yaw_deg=35.0, pitch_deg=6.0),
        "left_side": Pose3D(yaw_deg=-90.0, pitch_deg=0.0),
        "folded": Pose3D(yaw_deg=0.0, pitch_deg=0.0, left_temple_fold_deg=86.0, right_temple_fold_deg=86.0),
    }
    out_paths: dict[str, Path] = {}
    for name, pose in views.items():
        res = renderer.render_scene(scene, width=640, height=400, pose=pose, studio=studio)
        p = out_dir / f"{name}.png"
        Image.fromarray(res.frame_rgba, mode="RGBA").save(p)
        out_paths[name] = p
    return out_paths
