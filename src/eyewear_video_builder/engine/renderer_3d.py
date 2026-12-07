"""Modular Level C Genuine 3D Renderer & Evidence-Based Projection Verification (Section 04).

Provides:
- `Eyewear3DRenderer` modular abstract interface (Levels A & B remain completely independent).
- `SoftwareMesh3DRenderer`: lightweight, deterministic CPU 3D mesh renderer (NumPy/OpenCV)
  supporting authentic component-tagged `.glb`, `.gltf`, and `.obj` eyewear assets,
  parent-child rigid-body hierarchy, 3D camera/lighting, independent material overrides,
  z-sorted occlusion, 3D collision/hinge-gap verification, and multi-angle projection rendering.
- `BlenderHeadlessRenderer`: optional headless Blender adapter with real self-test probing
  so hardware incompatibilities (e.g. Metal GPU detection failures on older Intel Macs) are
  reported accurately without breaking the engine.
- `VerificationReceipt3D`: cryptographic, evidence-backed verification tying a 3D mesh's
  SHA-256 and rendered multi-angle projections against authentic product photographs.
  A raw boolean `verified_3d_projection=True` is NEVER sufficient to unlock Level C.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import shutil
import struct
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from eyewear_video_builder.catalog.base import compute_file_sha256
from eyewear_video_builder.engine.segmentation import load_rgba_image
from eyewear_video_builder.engine.temple_recolor import hex_to_rgb
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import SourceAsset, ViewAngle
from eyewear_video_builder.models.components import PROTECTED_COMPONENTS, EyewearComponent
from eyewear_video_builder.models.customization import (
    LensColorConfig,
    LensPreset,
    LightingMode,
    StudioEnvironmentConfig,
    TempleColorConfig,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Canonical mapping from common CAD / glTF / OBJ node names to the 12 eyewear components
COMPONENT_NAME_ALIASES: dict[str, EyewearComponent] = {
    "front_frame": EyewearComponent.FRONT_FRAME,
    "frame": EyewearComponent.FRONT_FRAME,
    "front": EyewearComponent.FRONT_FRAME,
    "rim": EyewearComponent.FRONT_FRAME,
    "rims": EyewearComponent.FRONT_FRAME,
    "front_left": EyewearComponent.FRONT_FRAME,
    "front_right": EyewearComponent.FRONT_FRAME,
    "left_lens": EyewearComponent.LEFT_LENS,
    "lens_left": EyewearComponent.LEFT_LENS,
    "lens_l": EyewearComponent.LEFT_LENS,
    "right_lens": EyewearComponent.RIGHT_LENS,
    "lens_right": EyewearComponent.RIGHT_LENS,
    "lens_r": EyewearComponent.RIGHT_LENS,
    "bridge": EyewearComponent.BRIDGE,
    "nose_bridge": EyewearComponent.BRIDGE,
    "left_temple": EyewearComponent.LEFT_TEMPLE,
    "temple_left": EyewearComponent.LEFT_TEMPLE,
    "temple_l": EyewearComponent.LEFT_TEMPLE,
    "arm_left": EyewearComponent.LEFT_TEMPLE,
    "right_temple": EyewearComponent.RIGHT_TEMPLE,
    "temple_right": EyewearComponent.RIGHT_TEMPLE,
    "temple_r": EyewearComponent.RIGHT_TEMPLE,
    "arm_right": EyewearComponent.RIGHT_TEMPLE,
    "temple_tips": EyewearComponent.TEMPLE_TIPS,
    "left_temple_tip": EyewearComponent.TEMPLE_TIPS,
    "right_temple_tip": EyewearComponent.TEMPLE_TIPS,
    "tip_left": EyewearComponent.TEMPLE_TIPS,
    "tip_right": EyewearComponent.TEMPLE_TIPS,
    "hinges": EyewearComponent.HINGES,
    "hinge": EyewearComponent.HINGES,
    "left_hinge": EyewearComponent.HINGES,
    "right_hinge": EyewearComponent.HINGES,
    "folding_joints": EyewearComponent.FOLDING_JOINTS,
    "folding_joint": EyewearComponent.FOLDING_JOINTS,
    "bridge_joint": EyewearComponent.FOLDING_JOINTS,
    "mid_joint": EyewearComponent.FOLDING_JOINTS,
    "nose_pads": EyewearComponent.NOSE_PADS,
    "nose_pad": EyewearComponent.NOSE_PADS,
    "decorative_hardware": EyewearComponent.DECORATIVE_HARDWARE,
    "hardware": EyewearComponent.DECORATIVE_HARDWARE,
    "logos_inscriptions": EyewearComponent.LOGOS_INSCRIPTIONS,
    "logo": EyewearComponent.LOGOS_INSCRIPTIONS,
    "logos": EyewearComponent.LOGOS_INSCRIPTIONS,
    "branding": EyewearComponent.LOGOS_INSCRIPTIONS,
}

# Standard viewing angle camera definitions (yaw_deg, pitch_deg)
VIEW_ANGLE_CAMERA_POSES: dict[ViewAngle, tuple[float, float]] = {
    ViewAngle.FRONT: (0.0, 0.0),
    ViewAngle.LEFT_THREE_QUARTER: (-35.0, 6.0),
    ViewAngle.RIGHT_THREE_QUARTER: (35.0, 6.0),
    ViewAngle.LEFT_SIDE: (-90.0, 0.0),
    ViewAngle.RIGHT_SIDE: (90.0, 0.0),
    ViewAngle.BACK: (180.0, 0.0),
    ViewAngle.TOP: (0.0, 82.0),
    ViewAngle.FOLDED: (0.0, 0.0),
}


def resolve_component_tag(node_name: str) -> EyewearComponent:
    norm = node_name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in COMPONENT_NAME_ALIASES:
        return COMPONENT_NAME_ALIASES[norm]
    for key, comp in COMPONENT_NAME_ALIASES.items():
        if key in norm:
            return comp
    return EyewearComponent.FRONT_FRAME


@dataclass
class ComponentMeshNode:
    node_name: str
    component: EyewearComponent
    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (M, 3) int32
    base_rgb: tuple[int, int, int] = (40, 38, 36)
    alpha: float = 1.0
    metallic: float = 0.05
    roughness: float = 0.25
    parent_name: str | None = None
    side: str = "center"  # left | right | center


@dataclass
class Eyewear3DScene:
    source_path: Path
    source_format: str
    source_sha256: str
    nodes: list[ComponentMeshNode]
    bbox_min: np.ndarray
    bbox_max: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return (self.bbox_min + self.bbox_max) * 0.5

    @property
    def extent(self) -> np.ndarray:
        return np.maximum(self.bbox_max - self.bbox_min, 1e-4)

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.extent) * 0.5)


class MeshInspectionReport(BaseModel):
    source_path: str
    source_format: str
    source_sha256: str
    vertex_count: int
    triangle_count: int
    node_count: int
    bbox_dimensions: tuple[float, float, float]
    detected_components: list[str]
    missing_core_components: list[str]
    protected_components_present: list[str]
    valid_for_eyewear_rendering: bool
    issues: list[str] = Field(default_factory=list)


class PhotoProjectionComparison(BaseModel):
    asset_id: str
    asset_sha256: str
    view_angle: str
    camera_yaw_deg: float
    camera_pitch_deg: float
    silhouette_iou: float
    aspect_ratio_error: float
    passed: bool


class VerificationReceipt3D(BaseModel):
    """Cryptographically verifiable evidence receipt required to unlock Level C."""

    receipt_version: str = "2.0"
    product_id: str
    variant_id: str
    model_asset_id: str
    model_sha256: str
    renderer_backend: str
    mesh_inspection: MeshInspectionReport
    photo_comparisons: list[PhotoProjectionComparison] = Field(default_factory=list)
    mean_silhouette_iou: float = 0.0
    min_silhouette_iou: float = 0.0
    verified: bool = False
    failure_reasons: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)
    receipt_digest: str = ""

    def compute_digest(self, signing_secret: str = "eyb-level-c-receipt-v2") -> str:
        payload = json.dumps(
            {
                "v": self.receipt_version,
                "product_id": self.product_id,
                "variant_id": self.variant_id,
                "model_asset_id": self.model_asset_id,
                "model_sha256": self.model_sha256,
                "renderer_backend": self.renderer_backend,
                "comparisons": [
                    {
                        "asset_id": c.asset_id,
                        "sha256": c.asset_sha256,
                        "view_angle": c.view_angle,
                        "iou": round(c.silhouette_iou, 4),
                        "passed": c.passed,
                    }
                    for c in self.photo_comparisons
                ],
                "verified": self.verified,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hmac.new(signing_secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


@dataclass
class Pose3D:
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    left_temple_fold_deg: float = 0.0
    right_temple_fold_deg: float = 0.0
    bridge_fold_deg: float = 0.0
    left_mid_temple_fold_deg: float = 0.0
    right_mid_temple_fold_deg: float = 0.0
    left_hinge_pivot: tuple[float, float, float] | None = None
    right_hinge_pivot: tuple[float, float, float] | None = None
    bridge_pivot: tuple[float, float, float] | None = None
    left_mid_pivot: tuple[float, float, float] | None = None
    right_mid_pivot: tuple[float, float, float] | None = None


@dataclass
class Render3DFrameResult:
    frame_rgba: np.ndarray
    renderer_backend: str
    triangles_rendered: int
    hinge_gap_left: float
    hinge_gap_right: float
    hinge_attached: bool
    collision_detected: bool
    collision_pairs: list[tuple[str, str]] = field(default_factory=list)
    depth_ordered: bool = True


def _infer_side(node_name: str, vertices: np.ndarray, scene_cx: float) -> str:
    low = node_name.lower()
    if "left" in low or low.endswith("_l"):
        return "left"
    if "right" in low or low.endswith("_r"):
        return "right"
    if vertices.size > 0:
        mx = float(vertices[:, 0].mean())
        if mx < scene_cx - 1e-3:
            return "left"
        if mx > scene_cx + 1e-3:
            return "right"
    return "center"


def _default_component_material(comp: EyewearComponent) -> tuple[tuple[int, int, int], float, float, float]:
    """Return (rgb, alpha, metallic, roughness) defaults when mesh file lacks PBR factors."""
    if comp in (EyewearComponent.LEFT_LENS, EyewearComponent.RIGHT_LENS):
        return ((155, 170, 185), 0.58, 0.05, 0.08)
    if comp in (EyewearComponent.HINGES, EyewearComponent.FOLDING_JOINTS, EyewearComponent.DECORATIVE_HARDWARE):
        return ((205, 208, 214), 1.0, 0.85, 0.18)
    if comp == EyewearComponent.LOGOS_INSCRIPTIONS:
        return ((218, 182, 92), 1.0, 0.90, 0.15)
    if comp == EyewearComponent.NOSE_PADS:
        return ((220, 224, 228), 0.75, 0.02, 0.25)
    if comp in (EyewearComponent.LEFT_TEMPLE, EyewearComponent.RIGHT_TEMPLE, EyewearComponent.TEMPLE_TIPS):
        return ((46, 36, 28), 1.0, 0.08, 0.20)
    return ((34, 32, 30), 1.0, 0.08, 0.22)


def _load_obj_scene(path: Path) -> Eyewear3DScene:
    vertices: list[tuple[float, float, float]] = []
    groups: dict[str, list[tuple[int, int, int]]] = {}
    current_group = "front_frame"
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag in ("o", "g") and len(parts) >= 2:
                current_group = "_".join(parts[1:])
                groups.setdefault(current_group, [])
            elif tag == "f" and len(parts) >= 4:
                idxs: list[int] = []
                for tok in parts[1:]:
                    v_idx = int(tok.split("/")[0])
                    idxs.append(v_idx - 1 if v_idx > 0 else len(vertices) + v_idx)
                groups.setdefault(current_group, [])
                for k in range(1, len(idxs) - 1):
                    groups[current_group].append((idxs[0], idxs[k], idxs[k + 1]))

    if not vertices or not any(groups.values()):
        raise BuilderError(
            BuilderErrorCode.MISSING_PRODUCT_ASSETS,
            f"OBJ 3D asset '{path.name}' contains no valid mesh geometry.",
            http_status=422,
        )

    v_all = np.array(vertices, dtype=np.float32)
    bmin = v_all.min(axis=0)
    bmax = v_all.max(axis=0)
    cx = float((bmin[0] + bmax[0]) * 0.5)

    nodes: list[ComponentMeshNode] = []
    for gname, flist in groups.items():
        if not flist:
            continue
        f_arr = np.array(flist, dtype=np.int32)
        uniq, inv = np.unique(f_arr.reshape(-1), return_inverse=True)
        local_v = v_all[uniq]
        local_f = inv.reshape(-1, 3).astype(np.int32)
        comp = resolve_component_tag(gname)
        rgb, alpha, met, rough = _default_component_material(comp)
        nodes.append(
            ComponentMeshNode(
                node_name=gname,
                component=comp,
                vertices=local_v,
                faces=local_f,
                base_rgb=rgb,
                alpha=alpha,
                metallic=met,
                roughness=rough,
                side=_infer_side(gname, local_v, cx),
            )
        )

    return Eyewear3DScene(
        source_path=path,
        source_format="obj",
        source_sha256=compute_file_sha256(path),
        nodes=nodes,
        bbox_min=bmin,
        bbox_max=bmax,
    )


def _gltf_component_dtype(component_type: int) -> np.dtype:
    mapping = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    if component_type not in mapping:
        raise BuilderError(BuilderErrorCode.MISSING_PRODUCT_ASSETS, f"Unsupported glTF componentType {component_type}", http_status=422)
    return np.dtype(mapping[component_type])


def _gltf_type_count(acc_type: str) -> int:
    return {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc_type]


def _read_gltf_accessor(gltf: dict[str, Any], buffers: list[bytes], accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]
    byte_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    dtype = _gltf_component_dtype(int(acc["componentType"]))
    n_comp = _gltf_type_count(acc["type"])
    count = int(acc["count"])
    stride = int(bv.get("byteStride", 0))
    elem_bytes = dtype.itemsize * n_comp
    if stride and stride != elem_bytes:
        out = np.empty((count, n_comp), dtype=dtype)
        for i in range(count):
            start = byte_offset + i * stride
            out[i] = np.frombuffer(buf[start : start + elem_bytes], dtype=dtype)
        return out if n_comp > 1 else out.reshape(-1)
    total_bytes = count * elem_bytes
    arr = np.frombuffer(buf[byte_offset : byte_offset + total_bytes], dtype=dtype)
    return arr.reshape(count, n_comp) if n_comp > 1 else arr.copy()


def _quat_to_mat3(q: list[float]) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _node_local_matrix(node_def: dict[str, Any]) -> np.ndarray:
    if "matrix" in node_def:
        return np.array(node_def["matrix"], dtype=np.float32).reshape(4, 4).T
    M = np.eye(4, dtype=np.float32)
    s = node_def.get("scale", [1.0, 1.0, 1.0])
    R = _quat_to_mat3(node_def.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    t = node_def.get("translation", [0.0, 0.0, 0.0])
    M[:3, :3] = R * np.array(s, dtype=np.float32)[None, :]
    M[:3, 3] = np.array(t, dtype=np.float32)
    return M


def _load_gltf_or_glb_scene(path: Path) -> Eyewear3DScene:
    raw = path.read_bytes()
    is_glb = len(raw) >= 12 and raw[:4] == b"glTF"
    bin_chunk: bytes | None = None
    if is_glb:
        _magic, version, _length = struct.unpack_from("<4sII", raw, 0)
        if version != 2:
            raise BuilderError(BuilderErrorCode.MISSING_PRODUCT_ASSETS, f"Unsupported GLB version {version}", http_status=422)
        offset = 12
        gltf = None
        while offset + 8 <= len(raw):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
            offset += 8
            chunk_data = raw[offset : offset + chunk_len]
            offset += chunk_len
            if chunk_type == 0x4E4F534A:  # JSON
                gltf = json.loads(chunk_data.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # BIN
                bin_chunk = chunk_data
        if gltf is None:
            raise BuilderError(BuilderErrorCode.MISSING_PRODUCT_ASSETS, f"GLB '{path.name}' missing JSON chunk.", http_status=422)
    else:
        gltf = json.loads(raw.decode("utf-8"))

    buffers: list[bytes] = []
    for idx, bdef in enumerate(gltf.get("buffers", [])):
        uri = bdef.get("uri")
        if uri is None and idx == 0 and bin_chunk is not None:
            buffers.append(bin_chunk)
        elif uri and uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        elif uri:
            bp = (path.parent / uri).resolve()
            if not bp.is_file():
                raise BuilderError(BuilderErrorCode.MISSING_PRODUCT_ASSETS, f"Missing glTF external buffer: {uri}", http_status=422)
            buffers.append(bp.read_bytes())
        else:
            buffers.append(b"")

    gltf_nodes = gltf.get("nodes", [])
    parent_map: dict[int, int] = {}
    for p_idx, nd in enumerate(gltf_nodes):
        for c_idx in nd.get("children", []):
            parent_map[c_idx] = p_idx

    world_mats: dict[int, np.ndarray] = {}

    def get_world_mat(n_idx: int) -> np.ndarray:
        if n_idx in world_mats:
            return world_mats[n_idx]
        local_m = _node_local_matrix(gltf_nodes[n_idx])
        if n_idx in parent_map:
            wm = get_world_mat(parent_map[n_idx]) @ local_m
        else:
            wm = local_m
        world_mats[n_idx] = wm
        return wm

    materials = gltf.get("materials", [])
    meshes = gltf.get("meshes", [])
    parsed_nodes: list[ComponentMeshNode] = []

    def _emit_mesh_primitives(mesh_idx: int, node_name: str, world_mat: np.ndarray, parent_name: str | None) -> None:
        mdef = meshes[mesh_idx]
        mname = node_name or mdef.get("name") or f"mesh_{mesh_idx}"
        for p_i, prim in enumerate(mdef.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_gltf_accessor(gltf, buffers, int(attrs["POSITION"])).astype(np.float32)
            ones = np.ones((pos.shape[0], 1), dtype=np.float32)
            pos_h = np.hstack([pos, ones]) @ world_mat.T
            verts = pos_h[:, :3].astype(np.float32)
            if "indices" in prim:
                idxs = _read_gltf_accessor(gltf, buffers, int(prim["indices"])).astype(np.int32).reshape(-1)
            else:
                idxs = np.arange(verts.shape[0], dtype=np.int32)
            if idxs.size < 3:
                continue
            faces = idxs[: (idxs.size // 3) * 3].reshape(-1, 3)

            tag_name = mname if p_i == 0 else f"{mname}_{p_i}"
            comp = resolve_component_tag(tag_name)
            rgb, alpha, met, rough = _default_component_material(comp)
            if "material" in prim and int(prim["material"]) < len(materials):
                mat_def = materials[int(prim["material"])]
                pbr = mat_def.get("pbrMetallicRoughness", {})
                bcf = pbr.get("baseColorFactor")
                if isinstance(bcf, list) and len(bcf) >= 3:
                    rgb = (
                        int(round(max(0.0, min(1.0, float(bcf[0]))) * 255)),
                        int(round(max(0.0, min(1.0, float(bcf[1]))) * 255)),
                        int(round(max(0.0, min(1.0, float(bcf[2]))) * 255)),
                    )
                    if len(bcf) >= 4:
                        alpha = float(max(0.05, min(1.0, float(bcf[3]))))
                if "metallicFactor" in pbr:
                    met = float(pbr["metallicFactor"])
                if "roughnessFactor" in pbr:
                    rough = float(pbr["roughnessFactor"])

            parsed_nodes.append(
                ComponentMeshNode(
                    node_name=tag_name,
                    component=comp,
                    vertices=verts,
                    faces=faces,
                    base_rgb=rgb,
                    alpha=alpha,
                    metallic=met,
                    roughness=rough,
                    parent_name=parent_name,
                )
            )

    if gltf_nodes:
        for n_idx, nd in enumerate(gltf_nodes):
            if "mesh" in nd:
                p_idx = parent_map.get(n_idx)
                p_name = gltf_nodes[p_idx].get("name") if p_idx is not None else None
                _emit_mesh_primitives(int(nd["mesh"]), nd.get("name", f"node_{n_idx}"), get_world_mat(n_idx), p_name)
    else:
        for m_idx in range(len(meshes)):
            _emit_mesh_primitives(m_idx, meshes[m_idx].get("name", f"mesh_{m_idx}"), np.eye(4, dtype=np.float32), None)

    if not parsed_nodes:
        raise BuilderError(
            BuilderErrorCode.MISSING_PRODUCT_ASSETS,
            f"glTF/GLB asset '{path.name}' contains no renderable mesh primitives.",
            http_status=422,
        )

    all_v = np.vstack([n.vertices for n in parsed_nodes])
    bmin = all_v.min(axis=0)
    bmax = all_v.max(axis=0)
    cx = float((bmin[0] + bmax[0]) * 0.5)
    for n in parsed_nodes:
        n.side = _infer_side(n.node_name, n.vertices, cx)

    return Eyewear3DScene(
        source_path=path,
        source_format="glb" if is_glb else "gltf",
        source_sha256=compute_file_sha256(path),
        nodes=parsed_nodes,
        bbox_min=bmin,
        bbox_max=bmax,
    )


def load_eyewear_3d_scene(path: Path) -> Eyewear3DScene:
    """Load an authentic component-tagged 3D eyewear mesh (.glb, .gltf, or .obj)."""
    if not path.is_file():
        raise BuilderError(
            BuilderErrorCode.MISSING_PRODUCT_ASSETS,
            f"3D asset file not found: {path}",
            http_status=404,
        )
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        return _load_gltf_or_glb_scene(path)
    if ext == ".obj":
        return _load_obj_scene(path)
    raise BuilderError(
        BuilderErrorCode.UNSUPPORTED_RECONSTRUCTION_LEVEL,
        f"Unsupported 3D asset format '{ext}'. Supported formats: .glb, .gltf, .obj.",
        http_status=422,
    )


def inspect_3d_mesh(path: Path) -> MeshInspectionReport:
    """Inspect 3D mesh topology, dimensions, and component hierarchy tags."""
    scene = load_eyewear_3d_scene(path)
    v_count = sum(int(n.vertices.shape[0]) for n in scene.nodes)
    t_count = sum(int(n.faces.shape[0]) for n in scene.nodes)
    detected = sorted({n.component.value for n in scene.nodes})
    core_required = [
        EyewearComponent.FRONT_FRAME.value,
        EyewearComponent.LEFT_TEMPLE.value,
        EyewearComponent.RIGHT_TEMPLE.value,
    ]
    missing_core = [c for c in core_required if c not in detected]
    protected_present = sorted({n.component.value for n in scene.nodes if n.component in PROTECTED_COMPONENTS})
    issues: list[str] = []
    if t_count < 12:
        issues.append(f"Mesh triangle count ({t_count}) is too low for authentic eyewear geometry.")
    if missing_core:
        issues.append(f"Missing core component mesh tags: {', '.join(missing_core)}.")
    ext = scene.extent
    if float(ext.max()) < 1e-5:
        issues.append("Degenerate zero-volume 3D mesh bounding box.")
    return MeshInspectionReport(
        source_path=str(path),
        source_format=scene.source_format,
        source_sha256=scene.source_sha256,
        vertex_count=v_count,
        triangle_count=t_count,
        node_count=len(scene.nodes),
        bbox_dimensions=(round(float(ext[0]), 4), round(float(ext[1]), 4), round(float(ext[2]), 4)),
        detected_components=detected,
        missing_core_components=missing_core,
        protected_components_present=protected_present,
        valid_for_eyewear_rendering=(len(issues) == 0),
        issues=issues,
    )


def _rotation_matrix_y(angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rotation_matrix_x(angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rotation_matrix_z(angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _rotate_around_pivot(verts: np.ndarray, pivot: np.ndarray, rot_mat: np.ndarray) -> np.ndarray:
    return (verts - pivot[None, :]) @ rot_mat.T + pivot[None, :]


def _aabb_overlap_volume(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> float:
    lo = np.maximum(a_min, b_min)
    hi = np.minimum(a_max, b_max)
    dims = np.maximum(0.0, hi - lo)
    return float(dims[0] * dims[1] * dims[2])


def _min_distance_point_to_box(pt: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    clamped = np.clip(pt, bmin, bmax)
    return float(np.linalg.norm(pt - clamped))


class Eyewear3DRenderer(ABC):
    """Modular renderer interface for Level C genuine 3D reconstruction."""

    backend_name: str = "abstract"

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        raise NotImplementedError

    @abstractmethod
    def render_scene(
        self,
        scene: Eyewear3DScene,
        *,
        width: int,
        height: int,
        pose: Pose3D,
        studio: StudioEnvironmentConfig,
        temple_colors: TempleColorConfig | None = None,
        lens_colors: LensColorConfig | None = None,
        frame_hex: str | None = None,
    ) -> Render3DFrameResult:
        raise NotImplementedError


class SoftwareMesh3DRenderer(Eyewear3DRenderer):
    """Lightweight deterministic CPU 3D mesh renderer (NumPy + OpenCV, zero GPU required)."""

    backend_name: str = "software_cpu_mesh_v2"

    def is_available(self) -> tuple[bool, str]:
        return True, "Pure CPU NumPy/OpenCV 3D mesh renderer ready (zero GPU/Metal dependency)."

    def _infer_hinge_pivots(self, scene: Eyewear3DScene, pose: Pose3D) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        center = scene.center
        ext = scene.extent
        # Estimate hinge pivots from actual hinge/temple junction vertices when not explicitly supplied
        front_nodes = [n for n in scene.nodes if n.component == EyewearComponent.FRONT_FRAME]
        if front_nodes:
            fv = np.vstack([n.vertices for n in front_nodes])
            fmin, fmax = fv.min(axis=0), fv.max(axis=0)
            f_cy = float((fmin[1] + fmax[1]) * 0.5)
            f_z = float(fmin[2])
            default_left = np.array([float(fmin[0]), f_cy, f_z], dtype=np.float32)
            default_right = np.array([float(fmax[0]), f_cy, f_z], dtype=np.float32)
            default_bridge = np.array([float(center[0]), f_cy, float((fmin[2] + fmax[2]) * 0.5)], dtype=np.float32)
        else:
            default_left = np.array([center[0] - ext[0] * 0.45, center[1], center[2]], dtype=np.float32)
            default_right = np.array([center[0] + ext[0] * 0.45, center[1], center[2]], dtype=np.float32)
            default_bridge = center.astype(np.float32)

        lp = np.array(pose.left_hinge_pivot, dtype=np.float32) if pose.left_hinge_pivot is not None else default_left
        rp = np.array(pose.right_hinge_pivot, dtype=np.float32) if pose.right_hinge_pivot is not None else default_right
        bp = np.array(pose.bridge_pivot, dtype=np.float32) if pose.bridge_pivot is not None else default_bridge
        return lp, rp, bp

    def _apply_kinematic_pose(
        self,
        scene: Eyewear3DScene,
        pose: Pose3D,
    ) -> tuple[list[tuple[ComponentMeshNode, np.ndarray]], float, float, bool, list[tuple[str, str]]]:
        lp, rp, bp = self._infer_hinge_pivots(scene, pose)
        transformed: list[tuple[ComponentMeshNode, np.ndarray]] = []
        ext_norm = max(1e-4, float(scene.extent[0]))

        # Rigid parent-child transforms
        # Left temple folds inward toward +X (around Y axis, positive or negative depending on -Z extending back)
        rot_l = _rotation_matrix_y(-pose.left_temple_fold_deg)
        rot_r = _rotation_matrix_y(pose.right_temple_fold_deg)
        rot_bl = _rotation_matrix_y(pose.bridge_fold_deg * 0.5)
        rot_br = _rotation_matrix_y(-pose.bridge_fold_deg * 0.5)

        left_temple_verts: list[np.ndarray] = []
        right_temple_verts: list[np.ndarray] = []
        front_verts: list[np.ndarray] = []

        for node in scene.nodes:
            v = node.vertices.copy()
            # Apply temple / mid-temple / tip rigid-body transforms
            is_left_arm = node.component == EyewearComponent.LEFT_TEMPLE or (
                node.component in (EyewearComponent.TEMPLE_TIPS, EyewearComponent.LOGOS_INSCRIPTIONS)
                and node.side == "left"
            )
            is_right_arm = node.component == EyewearComponent.RIGHT_TEMPLE or (
                node.component in (EyewearComponent.TEMPLE_TIPS, EyewearComponent.LOGOS_INSCRIPTIONS)
                and node.side == "right"
            )

            if is_left_arm:
                if abs(pose.left_mid_temple_fold_deg) > 0.05 and pose.left_mid_pivot is not None:
                    mp = np.array(pose.left_mid_pivot, dtype=np.float32)
                    distal = v[:, 2] < mp[2]
                    if np.any(distal):
                        v[distal] = _rotate_around_pivot(v[distal], mp, _rotation_matrix_y(pose.left_mid_temple_fold_deg))
                if abs(pose.left_temple_fold_deg) > 0.01:
                    v = _rotate_around_pivot(v, lp, rot_l)
                if abs(pose.bridge_fold_deg) > 0.01:
                    v = _rotate_around_pivot(v, bp, rot_bl)
                left_temple_verts.append(v)
            elif is_right_arm:
                if abs(pose.right_mid_temple_fold_deg) > 0.05 and pose.right_mid_pivot is not None:
                    mp = np.array(pose.right_mid_pivot, dtype=np.float32)
                    distal = v[:, 2] < mp[2]
                    if np.any(distal):
                        v[distal] = _rotate_around_pivot(v[distal], mp, _rotation_matrix_y(-pose.right_mid_temple_fold_deg))
                if abs(pose.right_temple_fold_deg) > 0.01:
                    v = _rotate_around_pivot(v, rp, rot_r)
                if abs(pose.bridge_fold_deg) > 0.01:
                    v = _rotate_around_pivot(v, bp, rot_br)
                right_temple_verts.append(v)
            else:
                if abs(pose.bridge_fold_deg) > 0.01:
                    left_mask = v[:, 0] < bp[0]
                    right_mask = ~left_mask
                    if np.any(left_mask):
                        v[left_mask] = _rotate_around_pivot(v[left_mask], bp, rot_bl)
                    if np.any(right_mask):
                        v[right_mask] = _rotate_around_pivot(v[right_mask], bp, rot_br)
                if node.component in (EyewearComponent.FRONT_FRAME, EyewearComponent.HINGES):
                    front_verts.append(v)

            transformed.append((node, v))

        # Evaluate actual 3D geometric hinge attachment & collision/intersection checks
        hinge_gap_l = 0.0
        hinge_gap_r = 0.0
        if front_verts:
            fv = np.vstack(front_verts)
            fmin, fmax = fv.min(axis=0), fv.max(axis=0)
            lp_eff = _rotate_around_pivot(lp[None, :], bp, rot_bl)[0] if abs(pose.bridge_fold_deg) > 0.01 else lp
            rp_eff = _rotate_around_pivot(rp[None, :], bp, rot_br)[0] if abs(pose.bridge_fold_deg) > 0.01 else rp
            if left_temple_verts:
                lv = np.vstack(left_temple_verts)
                hinge_gap_l = _min_distance_point_to_box(lp_eff, lv.min(axis=0), lv.max(axis=0)) / ext_norm
                # Also ensure front frame meets pivot
                hinge_gap_l = max(hinge_gap_l, _min_distance_point_to_box(lp_eff, fmin, fmax) / ext_norm)
            if right_temple_verts:
                rv = np.vstack(right_temple_verts)
                hinge_gap_r = _min_distance_point_to_box(rp_eff, rv.min(axis=0), rv.max(axis=0)) / ext_norm
                hinge_gap_r = max(hinge_gap_r, _min_distance_point_to_box(rp_eff, fmin, fmax) / ext_norm)

        collision_pairs: list[tuple[str, str]] = []
        if left_temple_verts and right_temple_verts:
            lv = np.vstack(left_temple_verts)
            rv = np.vstack(right_temple_verts)
            l_min, l_max = lv.min(axis=0), lv.max(axis=0)
            r_min, r_max = rv.min(axis=0), rv.max(axis=0)
            ov = _aabb_overlap_volume(l_min, l_max, r_min, r_max)
            l_vol = max(1e-9, float(np.prod(np.maximum(1e-4, l_max - l_min))))
            r_vol = max(1e-9, float(np.prod(np.maximum(1e-4, r_max - r_min))))
            # Only flag genuine deep penetration (>15% of temple bounding volume)
            if ov / min(l_vol, r_vol) > 0.15:
                collision_pairs.append(("left_temple", "right_temple"))

        hinge_attached = (hinge_gap_l <= 0.12) and (hinge_gap_r <= 0.12)
        return transformed, round(hinge_gap_l, 5), round(hinge_gap_r, 5), hinge_attached, collision_pairs

    def _resolve_node_color(
        self,
        node: ComponentMeshNode,
        temple_colors: TempleColorConfig | None,
        lens_colors: LensColorConfig | None,
        frame_hex: str | None,
    ) -> tuple[tuple[int, int, int], float]:
        # Protected components NEVER take colour overrides
        if node.component in PROTECTED_COMPONENTS:
            return node.base_rgb, node.alpha

        if node.component == EyewearComponent.FRONT_FRAME and frame_hex:
            return hex_to_rgb(frame_hex), node.alpha

        if temple_colors is not None:
            lt = temple_colors.effective_left()
            rt = temple_colors.effective_right()
            if node.component == EyewearComponent.LEFT_TEMPLE and lt.enabled and lt.hex_code:
                return hex_to_rgb(lt.hex_code), node.alpha
            if node.component == EyewearComponent.RIGHT_TEMPLE and rt.enabled and rt.hex_code:
                return hex_to_rgb(rt.hex_code), node.alpha
            if node.component == EyewearComponent.TEMPLE_TIPS:
                if node.side == "left" and lt.enabled and lt.hex_code:
                    return hex_to_rgb(lt.hex_code), node.alpha
                if node.side == "right" and rt.enabled and rt.hex_code:
                    return hex_to_rgb(rt.hex_code), node.alpha

        if lens_colors is not None:
            ll = lens_colors.effective_left()
            rl = lens_colors.effective_right()
            if node.component == EyewearComponent.LEFT_LENS and ll.preset != LensPreset.ORIGINAL:
                hx = ll.resolved_hex()
                if hx:
                    a = float(np.clip(1.0 - ll.light_transmission * 0.65, 0.22, 0.96))
                    return hex_to_rgb(hx), a
            if node.component == EyewearComponent.RIGHT_LENS and rl.preset != LensPreset.ORIGINAL:
                hx = rl.resolved_hex()
                if hx:
                    a = float(np.clip(1.0 - rl.light_transmission * 0.65, 0.22, 0.96))
                    return hex_to_rgb(hx), a

        return node.base_rgb, node.alpha

    def render_scene(
        self,
        scene: Eyewear3DScene,
        *,
        width: int,
        height: int,
        pose: Pose3D,
        studio: StudioEnvironmentConfig,
        temple_colors: TempleColorConfig | None = None,
        lens_colors: LensColorConfig | None = None,
        frame_hex: str | None = None,
    ) -> Render3DFrameResult:
        posed_nodes, gap_l, gap_r, attached, collisions = self._apply_kinematic_pose(scene, pose)

        # Normalize scene around center & radius for consistent perspective framing
        center = scene.center
        radius = max(1e-4, scene.radius)
        cam_rot = _rotation_matrix_z(pose.roll_deg) @ _rotation_matrix_x(pose.pitch_deg) @ _rotation_matrix_y(pose.yaw_deg)

        focal_mm = float(studio.camera_focal_length_mm)
        fov_scale = (focal_mm / 36.0) * min(width, height) * 0.85 * float(studio.product_scale)
        cam_dist = 3.2 * float(studio.camera_distance)

        # Studio lighting vector
        l_rad = math.radians(studio.lighting_angle_deg)
        if studio.lighting_mode == LightingMode.DIRECTIONAL:
            light_dir = np.array([math.cos(l_rad) * 0.65, 0.55, 0.72], dtype=np.float32)
        else:
            light_dir = np.array([0.22, 0.65, 0.82], dtype=np.float32)
        light_dir = light_dir / max(1e-6, float(np.linalg.norm(light_dir)))
        view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        half_vec = light_dir + view_dir
        half_vec = half_vec / max(1e-6, float(np.linalg.norm(half_vec)))

        opaque_tris: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
        trans_tris: list[tuple[float, np.ndarray, tuple[int, int, int], float]] = []

        for node, verts in posed_nodes:
            rgb, alpha = self._resolve_node_color(node, temple_colors, lens_colors, frame_hex)
            base_c = np.array(rgb, dtype=np.float32)
            # Transform into normalized camera space
            v_norm = (verts - center[None, :]) / radius
            v_cam = v_norm @ cam_rot.T
            z_cam = cam_dist - v_cam[:, 2]
            z_safe = np.maximum(0.15, z_cam)

            px = (v_cam[:, 0] / z_safe) * fov_scale + width * (0.5 + studio.product_offset_x)
            py = (-v_cam[:, 1] / z_safe) * fov_scale + height * (0.5 + studio.product_offset_y)

            v0 = v_cam[node.faces[:, 0]]
            v1 = v_cam[node.faces[:, 1]]
            v2 = v_cam[node.faces[:, 2]]
            e1 = v1 - v0
            e2 = v2 - v0
            normals = np.cross(e1, e2)
            n_len = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.maximum(1e-6, n_len)
            # Two-sided shading so thin eyewear shells render cleanly from all angles
            ndotl = np.abs(normals @ light_dir)
            ndoth = np.abs(normals @ half_vec)

            spec_pow = max(6.0, (1.0 - node.roughness) * 48.0)
            spec_gain = (0.35 + 0.55 * node.metallic) * (ndoth ** spec_pow)
            ambient = 0.34 + 0.14 * (1.0 - studio.lighting_intensity)
            diff_gain = ambient + (0.68 + 0.18 * studio.lighting_intensity) * ndotl

            tri_depths = (z_cam[node.faces[:, 0]] + z_cam[node.faces[:, 1]] + z_cam[node.faces[:, 2]]) / 3.0
            pts_2d = np.stack([px[node.faces], py[node.faces]], axis=2)  # (M, 3, 2)

            for i in range(node.faces.shape[0]):
                col = np.clip(base_c * diff_gain[i] + 255.0 * spec_gain[i], 0, 255).astype(np.uint8)
                poly = np.round(pts_2d[i]).astype(np.int32)
                c_tuple = (int(col[0]), int(col[1]), int(col[2]))
                if alpha >= 0.96:
                    opaque_tris.append((float(tri_depths[i]), poly, c_tuple))
                else:
                    trans_tris.append((float(tri_depths[i]), poly, c_tuple, float(alpha)))

        # Painter's depth sorting (far -> near) for exact 3D occlusion & depth ordering
        opaque_tris.sort(key=lambda item: item[0], reverse=True)
        trans_tris.sort(key=lambda item: item[0], reverse=True)

        canvas = np.zeros((height, width, 4), dtype=np.uint8)
        for _, poly, c_rgb in opaque_tris:
            cv2.fillConvexPoly(canvas, poly, (c_rgb[0], c_rgb[1], c_rgb[2], 255), lineType=cv2.LINE_AA)

        if trans_tris:
            for _, poly, c_rgb, a_val in trans_tris:
                x0 = max(0, int(poly[:, 0].min()) - 1)
                x1 = min(width, int(poly[:, 0].max()) + 2)
                y0 = max(0, int(poly[:, 1].min()) - 1)
                y1 = min(height, int(poly[:, 1].max()) + 2)
                if x1 <= x0 or y1 <= y0:
                    continue
                mask_roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                shifted = poly - np.array([[x0, y0]], dtype=np.int32)
                cv2.fillConvexPoly(mask_roi, shifted, 255, lineType=cv2.LINE_AA)
                sa = (mask_roi.astype(np.float32) / 255.0) * a_val
                roi = canvas[y0:y1, x0:x1]
                da = roi[:, :, 3].astype(np.float32) / 255.0
                out_a = sa + da * (1.0 - sa)
                safe = np.maximum(out_a, 1e-6)
                src_c = np.array(c_rgb, dtype=np.float32)[None, None, :]
                dst_c = roi[:, :, :3].astype(np.float32)
                out_rgb = (src_c * sa[:, :, None] + dst_c * (da * (1.0 - sa))[:, :, None]) / safe[:, :, None]
                roi[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
                roi[:, :, 3] = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)

        return Render3DFrameResult(
            frame_rgba=canvas,
            renderer_backend=self.backend_name,
            triangles_rendered=len(opaque_tris) + len(trans_tris),
            hinge_gap_left=gap_l,
            hinge_gap_right=gap_r,
            hinge_attached=attached,
            collision_detected=len(collisions) > 0,
            collision_pairs=collisions,
            depth_ordered=True,
        )


class BlenderHeadlessRenderer(Eyewear3DRenderer):
    """Optional headless Blender backend with safe self-test hardware probing."""

    backend_name: str = "blender_headless"

    def __init__(self, blender_bin: str = "blender") -> None:
        self.blender_bin = blender_bin
        self._cached_status: tuple[bool, str] | None = None

    def is_available(self) -> tuple[bool, str]:
        if self._cached_status is not None:
            return self._cached_status
        exe = shutil.which(self.blender_bin)
        if not exe:
            self._cached_status = (False, "Blender executable not found on PATH.")
            return self._cached_status
        try:
            proc = subprocess.run(
                [exe, "--background", "--factory-startup", "--python-expr", "import bpy; print('EYB_BLENDER_READY', bpy.app.version_string)"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            if proc.returncode == 0 and "EYB_BLENDER_READY" in combined:
                ver = combined.split("EYB_BLENDER_READY", 1)[1].strip().splitlines()[0]
                self._cached_status = (True, f"Headless Blender {ver} verified operational.")
            elif "blender.crash.txt" in combined or proc.returncode != 0:
                self._cached_status = (
                    False,
                    f"Blender binary found at {exe}, but headless startup crashed or exited ({proc.returncode}) on this host GPU/OS.",
                )
            else:
                self._cached_status = (False, f"Blender startup probe did not report ready: {combined[-200:]}")
        except Exception as exc:
            self._cached_status = (False, f"Blender probe error: {exc}")
        return self._cached_status

    def render_scene(
        self,
        scene: Eyewear3DScene,
        *,
        width: int,
        height: int,
        pose: Pose3D,
        studio: StudioEnvironmentConfig,
        temple_colors: TempleColorConfig | None = None,
        lens_colors: LensColorConfig | None = None,
        frame_hex: str | None = None,
    ) -> Render3DFrameResult:
        ok, reason = self.is_available()
        if not ok:
            raise BuilderError(
                BuilderErrorCode.UNAVAILABLE_RENDER_ENGINE,
                f"Blender headless renderer is unavailable: {reason}",
                http_status=503,
            )
        # Render via isolated Blender Python script using Cycles CPU
        exe = shutil.which(self.blender_bin)
        assert exe is not None
        with tempfile.TemporaryDirectory(prefix="eyb_blender_") as td:
            out_png = Path(td) / "frame.png"
            script_path = Path(td) / "render.py"
            ext = scene.source_format
            import_stmt = (
                f"bpy.ops.import_scene.gltf(filepath={str(scene.source_path)!r})"
                if ext in ("glb", "gltf")
                else f"bpy.ops.wm.obj_import(filepath={str(scene.source_path)!r})"
            )
            script = f"""
import math, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
{import_stmt}
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 16
scene.render.resolution_x = {width}
scene.render.resolution_y = {height}
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
cam_data = bpy.data.cameras.new('Cam')
cam_data.lens = {float(studio.camera_focal_length_mm)}
cam_obj = bpy.data.objects.new('Cam', cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
yaw = math.radians({pose.yaw_deg})
pitch = math.radians({pose.pitch_deg})
dist = {float(scene.radius * 3.2 * studio.camera_distance)}
cx, cy, cz = {float(scene.center[0])}, {float(scene.center[1])}, {float(scene.center[2])}
cam_obj.location = (cx + dist * math.sin(yaw) * math.cos(pitch), cy - dist * math.cos(yaw) * math.cos(pitch), cz + dist * math.sin(pitch))
light_data = bpy.data.lights.new('Key', type='AREA')
light_data.energy = 120
light_obj = bpy.data.objects.new('Key', light_data)
scene.collection.objects.link(light_obj)
light_obj.location = (cx + dist, cy - dist, cz + dist)
scene.render.filepath = {str(out_png)!r}
bpy.ops.render.render(write_still=True)
"""
            script_path.write_text(script, encoding="utf-8")
            proc = subprocess.run(
                [exe, "--background", "--factory-startup", "--python", str(script_path)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 or not out_png.is_file():
                raise BuilderError(
                    BuilderErrorCode.UNAVAILABLE_RENDER_ENGINE,
                    f"Blender headless render failed (code {proc.returncode}): {proc.stderr[-300:]}",
                    http_status=500,
                )
            rgba = load_rgba_image(out_png)
            # Evaluate geometric attachment via software scene metrics alongside Blender frame
            sw = SoftwareMesh3DRenderer()
            _, gap_l, gap_r, attached, collisions = sw._apply_kinematic_pose(scene, pose)
            return Render3DFrameResult(
                frame_rgba=rgba,
                renderer_backend=self.backend_name,
                triangles_rendered=sum(int(n.faces.shape[0]) for n in scene.nodes),
                hinge_gap_left=gap_l,
                hinge_gap_right=gap_r,
                hinge_attached=attached,
                collision_detected=len(collisions) > 0,
                collision_pairs=collisions,
                depth_ordered=True,
            )


def get_preferred_3d_renderer(prefer_blender: bool = False, blender_bin: str = "blender") -> Eyewear3DRenderer:
    """Return an operational local 3D renderer without silent fake fallbacks."""
    if prefer_blender:
        bl = BlenderHeadlessRenderer(blender_bin=blender_bin)
        ok, _ = bl.is_available()
        if ok:
            return bl
    return SoftwareMesh3DRenderer()


def diagnose_3d_renderers(blender_bin: str = "blender") -> dict[str, Any]:
    sw = SoftwareMesh3DRenderer()
    sw_ok, sw_msg = sw.is_available()
    bl = BlenderHeadlessRenderer(blender_bin=blender_bin)
    bl_ok, bl_msg = bl.is_available()
    return {
        "software_cpu_mesh_v2": {"available": sw_ok, "detail": sw_msg},
        "blender_headless": {"available": bl_ok, "detail": bl_msg},
        "active_level_c_backend": "blender_headless" if bl_ok else ("software_cpu_mesh_v2" if sw_ok else None),
    }


def _normalized_silhouette_iou_and_aspect(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    ya, xa = np.where(mask_a > 127)
    yb, xb = np.where(mask_b > 127)
    if ya.size == 0 or yb.size == 0:
        return 0.0, 1.0
    ha, wa = int(ya.max() - ya.min() + 1), int(xa.max() - xa.min() + 1)
    hb, wb = int(yb.max() - yb.min() + 1), int(xb.max() - xb.min() + 1)
    ar_a = wa / float(max(1, ha))
    ar_b = wb / float(max(1, hb))
    ar_err = abs(ar_a - ar_b) / max(0.1, ar_b)

    ca = mask_a[int(ya.min()) : int(ya.max()) + 1, int(xa.min()) : int(xa.max()) + 1]
    cb = mask_b[int(yb.min()) : int(yb.max()) + 1, int(xb.min()) : int(xb.max()) + 1]
    ra = cv2.resize(ca, (256, 128), interpolation=cv2.INTER_NEAREST) > 127
    rb = cv2.resize(cb, (256, 128), interpolation=cv2.INTER_NEAREST) > 127
    inter = int(np.logical_and(ra, rb).sum())
    union = int(np.logical_or(ra, rb).sum())
    return inter / float(max(1, union)), ar_err


def verify_3d_model_against_photos(
    *,
    product_id: str,
    variant_id: str,
    model_asset: SourceAsset,
    model_path: Path,
    photo_assets: list[tuple[SourceAsset, Path]],
    renderer: Eyewear3DRenderer | None = None,
    min_iou_threshold: float = 0.70,
    max_aspect_error: float = 0.28,
    signing_secret: str = "eyb-level-c-receipt-v2",
) -> VerificationReceipt3D:
    """Render genuine multi-angle 3D projections and verify them against authentic product photographs.

    Never fabricates verification: requires >= 2 distinct viewing angles passing silhouette & aspect checks.
    """
    active_renderer = renderer or SoftwareMesh3DRenderer()
    inspection = inspect_3d_mesh(model_path)
    scene = load_eyewear_3d_scene(model_path)
    studio = StudioEnvironmentConfig()

    comparisons: list[PhotoProjectionComparison] = []
    failures: list[str] = []
    if not inspection.valid_for_eyewear_rendering:
        failures.extend(inspection.issues)

    distinct_passed_angles: set[str] = set()
    for asset, photo_path in photo_assets:
        if not photo_path.is_file():
            continue
        if asset.view_angle == ViewAngle.TURNTABLE_FRAME and asset.turntable_angle_deg is not None:
            yaw, pitch = float(asset.turntable_angle_deg), 0.0
        elif asset.view_angle in VIEW_ANGLE_CAMERA_POSES:
            yaw, pitch = VIEW_ANGLE_CAMERA_POSES[asset.view_angle]
        else:
            continue

        photo_rgba = load_rgba_image(photo_path)
        photo_mask = (photo_rgba[:, :, 3] > 32).astype(np.uint8) * 255
        pose = Pose3D(
            yaw_deg=yaw,
            pitch_deg=pitch,
            left_temple_fold_deg=86.0 if asset.view_angle == ViewAngle.FOLDED else 0.0,
            right_temple_fold_deg=86.0 if asset.view_angle == ViewAngle.FOLDED else 0.0,
        )
        rendered = active_renderer.render_scene(
            scene,
            width=480,
            height=320,
            pose=pose,
            studio=studio,
        )
        proj_mask = (rendered.frame_rgba[:, :, 3] > 32).astype(np.uint8) * 255
        iou, ar_err = _normalized_silhouette_iou_and_aspect(proj_mask, photo_mask)
        ok = (iou >= min_iou_threshold) and (ar_err <= max_aspect_error)
        if ok:
            distinct_passed_angles.add(
                f"tt_{round(yaw)}" if asset.view_angle == ViewAngle.TURNTABLE_FRAME else asset.view_angle.value
            )
        comparisons.append(
            PhotoProjectionComparison(
                asset_id=asset.asset_id,
                asset_sha256=asset.sha256 or compute_file_sha256(photo_path),
                view_angle=asset.view_angle.value,
                camera_yaw_deg=yaw,
                camera_pitch_deg=pitch,
                silhouette_iou=round(iou, 4),
                aspect_ratio_error=round(ar_err, 4),
                passed=ok,
            )
        )

    if len(comparisons) < 2:
        failures.append("Level C verification requires at least 2 authentic photographs from distinct viewing angles.")
    if len(distinct_passed_angles) < 2:
        failures.append(
            f"Only {len(distinct_passed_angles)} distinct viewing angle(s) passed 3D-to-photo silhouette validation "
            f"(minimum 2 required, threshold IoU >= {min_iou_threshold:.2f})."
        )

    mean_iou = float(np.mean([c.silhouette_iou for c in comparisons])) if comparisons else 0.0
    min_iou = float(min(c.silhouette_iou for c in comparisons)) if comparisons else 0.0
    verified = len(failures) == 0 and len(distinct_passed_angles) >= 2

    receipt = VerificationReceipt3D(
        product_id=product_id,
        variant_id=variant_id,
        model_asset_id=model_asset.asset_id,
        model_sha256=scene.source_sha256,
        renderer_backend=active_renderer.backend_name,
        mesh_inspection=inspection,
        photo_comparisons=comparisons,
        mean_silhouette_iou=round(mean_iou, 4),
        min_silhouette_iou=round(min_iou, 4),
        verified=verified,
        failure_reasons=failures,
    )
    receipt = receipt.model_copy(update={"receipt_digest": receipt.compute_digest(signing_secret)})
    return receipt


def validate_3d_verification_receipt(
    model_asset: SourceAsset,
    *,
    product_id: str,
    variant_id: str,
    image_assets: list[SourceAsset],
    signing_secret: str = "eyb-level-c-receipt-v2",
) -> tuple[bool, str, VerificationReceipt3D | None]:
    """Independently verify that a 3D asset carries an authentic, untampered verification receipt.

    Explicitly REJECTS bare `verified_3d_projection=True` flags lacking photographic comparison evidence.
    """
    raw_receipt = model_asset.metadata.get("verification_receipt")
    if not raw_receipt or not isinstance(raw_receipt, dict):
        if model_asset.verified_3d_projection:
            return (
                False,
                "Rejected bare verified_3d_projection=True flag: missing evidence-based 3D verification receipt.",
                None,
            )
        return False, "3D model has not undergone multi-view photographic projection verification.", None

    try:
        receipt = VerificationReceipt3D.model_validate(raw_receipt)
    except Exception as exc:
        return False, f"Malformed 3D verification receipt: {exc}", None

    if not receipt.verified:
        return False, f"3D verification receipt recorded failure: {'; '.join(receipt.failure_reasons)}", receipt
    if receipt.product_id != product_id or receipt.variant_id != variant_id or receipt.model_asset_id != model_asset.asset_id:
        return False, "3D verification receipt ownership mismatch (product/variant/asset ID).", receipt
    if model_asset.sha256 and receipt.model_sha256.lower() != model_asset.sha256.lower():
        return False, "3D verification receipt SHA-256 does not match the current 3D asset file.", receipt

    expected_digest = receipt.compute_digest(signing_secret)
    if not receipt.receipt_digest or not hmac.compare_digest(expected_digest, receipt.receipt_digest):
        return False, "3D verification receipt cryptographic digest check failed (possible tampering).", receipt

    passed_comparisons = [c for c in receipt.photo_comparisons if c.passed and c.silhouette_iou >= 0.70]
    distinct_angles = {f"{c.view_angle}_{round(c.camera_yaw_deg)}" for c in passed_comparisons}
    if len(distinct_angles) < 2:
        return False, "3D verification receipt has fewer than 2 distinct passing photographic angle comparisons.", receipt

    # Verify referenced photos still belong to this variant and match checksums where available
    photo_by_id = {a.asset_id: a for a in image_assets}
    matched_photos = 0
    for comp in passed_comparisons:
        img = photo_by_id.get(comp.asset_id)
        if img is None:
            continue
        if img.sha256 and comp.asset_sha256 and img.sha256.lower() != comp.asset_sha256.lower():
            return False, f"Compared photograph '{comp.asset_id}' SHA-256 no longer matches verification receipt.", receipt
        matched_photos += 1
    if matched_photos < 2:
        return False, "3D verification receipt references fewer than 2 source photos currently attached to this variant.", receipt

    return True, f"Verified Level C 3D asset via {receipt.renderer_backend} (mean IoU {receipt.mean_silhouette_iou:.3f} across {matched_photos} angles).", receipt
