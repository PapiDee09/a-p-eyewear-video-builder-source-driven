# A&P — Eyewear Video Builder (Source-Driven Product Reconstruction & Motion Engine)

A dedicated, local-first, source-driven product reconstruction, component customisation, mechanical motion, video rendering, and fidelity screening engine designed for the **A&P Foldables** eyewear collection and extensible to all future A&P collections.

> **Architecture & Audit:** See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Key Capabilities

- **Dynamic Catalog Integration (Zero Hardcoding):** Connects dynamically via `HttpCatalogAdapter` (live A&P backend REST API) or `FilesystemCatalogAdapter` (local asset root). Never hardcodes product names, colours, URLs, or variant IDs.
- **Authoritative Source Fidelity:** Source assets are opened read-only and SHA-256 verified. Original pixels are preserved; generic eyewear substitution and uncontrolled generative hallucination are never used.
- **Reconstruction Readiness Gatekeeper (Levels A / B / C):**
  - **Level A:** Source-preserving photographic compositing.
  - **Level B:** Multi-view verified angle sequences.
  - **Level C:** Verified 3D reconstruction (strictly locked until a verified 3D projection passes photographic validation).
  - Unsupported motions (such as 360° rotation from a single photo or unverified folding) and fake 4K upscaling are transparently blocked.
- **12-Region Eyewear Component Intelligence:** Independent segmentation, boundary protection, persistence, and manual polygon refinement for `front_frame`, `left_lens`, `right_lens`, `bridge`, `left_temple`, `right_temple`, `temple_tips`, `hinges`, `folding_joints`, `nose_pads`, `decorative_hardware`, and `logos_inscriptions`.
- **Material-Preserving Temple Colour Editor:** Independent `both` / `left` / `right` editing with catalog swatches, custom HEX, and restore-original. Preserves glossy acetate specular highlights, matte grain, and metallic reflection ramps while protecting hinges, logos, and engravings.
- **Physically-Informed Lens Colour Editor:** Optical Beer-Lambert transmission model supporting `clear`, `smoke_grey`, `black_tinted`, `brown_tinted`, `blue_tinted`, `green_tinted`, custom HEX, vertical gradient tinting, adjustable tint intensity, and light transmission (VLT) while preserving environmental reflections and frame boundaries.
- **Foldables Rigid-Body Mechanical Motion:** Per-product verified kinematics (`left_hinge`, `right_hinge`, optional `bridge_joint` & `temple_mid_joints`, fold sequence order, unfolded & folded photographic references) maintaining rigid component geometry.
- **15 Dynamic Motion Profiles & Configurable Studio Environment:** Pure studio white (`#FFFFFF`) default, pure black, neutral grey, transparent alpha, and custom solid colours, plus controlled lighting, shadows, reflections, camera distance, and focal length.
- **Local-First Async Rendering & Native FFmpeg Encoding:** 720p draft previews, 1080p production output, native-only 4K UHD, 24/30/60 FPS, `1:1` / `9:16` / `16:9` / `4:5` aspect ratios, MP4 (`libx264`), WebM transparent (`libvpx-vp9`), and RGBA PNG sequence exports, with real progress tracking, cancellation, idempotency, and crash recovery.
- **CV Product Fidelity Screening & Human Review Queue:** Objective OpenCV/NumPy/`ffprobe` validation (identity silhouette, protected logo/hinge delta, chromaticity accuracy, temporal flicker, mechanical invariants, background consistency, stream integrity) with mandatory human review (`Approve`, `Reject`, `Revise`, `Regenerate`) and strict product/variant ownership enforcement.
- **3-Pane Administrative Workspace:** Left (Source & Assets), Centre (Live Preview, Before/After comparison, Timeline Scrubbing, Zoom, Component Mask Overlay & Refinement, Fullscreen), Right (Temple/Lens/Motion/Studio/Output Controls + Review Queue).

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- `ffmpeg` and `ffprobe` installed locally on `PATH`

### 2. Install Dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Connect Your A&P Catalog & Launch the Server

**Live A&P Backend (HTTP mode):**
```bash
export EYB_CATALOG_MODE=http
export EYB_AP_BACKEND_URL=https://admin.your-ap-backend.example/api
export EYB_AP_BACKEND_TOKEN=your-service-token
export EYB_OPERATOR_TOKEN=your-admin-operator-token
export EYB_JOB_SIGNING_SECRET=your-hmac-secret
.venv/bin/python -m eyewear_video_builder
```

**Local A&P Asset Directory (Filesystem mode):**
```bash
export EYB_CATALOG_MODE=filesystem
export EYB_CATALOG_ROOT=/path/to/your/ap-foldables-catalog
.venv/bin/python -m eyewear_video_builder
```

Open `http://127.0.0.1:8080` for the Administrative Eyewear Video Builder workspace.

### 4. Run Automated Regression Tests & Sample Render Verification
```bash
.venv/bin/pytest -v
.venv/bin/python scripts/verify_sample_renders.py
```
