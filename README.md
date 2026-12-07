# Eyewear Video Builder — Source-Driven Product Reconstruction & Production Engine (v2.0)

A reusable, local-first, source-driven eyewear product reconstruction, component customization, mechanical motion, video rendering, and independent fidelity screening engine — built for the **A&P Foldables** collection as its first authentic acceptance target and extensible to any eyewear brand or collection without editing Python source code.

> **Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · **Product Package Format:** [docs/PRODUCT_PACKAGE_FORMAT.md](docs/PRODUCT_PACKAGE_FORMAT.md)

---

## Core Capabilities (Phase II Complete)

- **Reusable & Brand-Agnostic Ingestion (Zero Hardcoding):**
  1. **Local Folder Import** (`--import-folder` CLI or Workspace UI) — non-destructively copies & SHA-256 checksums authentic photos, videos, masks, and optional 3D meshes.
  2. **Portable Product Package ZIP Import/Export** (`POST /api/catalog/import/package`, `GET .../export-package`) with zip-slip protection.
  3. **Optional Authenticated HTTP Catalog Adapter** (`EYB_CATALOG_MODE=http`) — standalone workspace launches with zero live backend required.
- **Strictly Enforced Reconstruction Levels (A / B / C):**
  - **Level A (`level_a_photographic`):** Source-preserving photographic compositing, component editing, studio presentation, macro detailing, and still exports.
  - **Level B (`level_b_multiview`):** Multi-view registration & alignment validating angular coverage (>=315°, max gap <=45° for 360° turntable), duplicate image/angle detection, orientation/scale consistency, and cross-view identity.
  - **Level C (`level_c_verified_3d`):** Modular 3D renderer interface (`SoftwareMesh3DRenderer` CPU glTF/GLB/OBJ engine + optional `BlenderHeadlessRenderer` with safe hardware probing). Strictly requires a cryptographic `VerificationReceipt3D` built from multi-angle 3D-to-photo comparisons — bare `verified_3d_projection=True` flags are rejected.
- **Differentiated Mechanical Motion Engine (`foldables_kinematics.py`):**
  - Explicitly distinguishes **Photographic Folding Approximation** from **Verified 3D Rigid-Body Mechanical Folding**.
  - Supports left/right temple hinges, bridge folding, and mid-temple folding joints.
  - Evaluates actual hinge attachment pixel/3D gap, temple length preservation, collision/intersection, floating components, and blend ghosting on every frame — zero hardcoded `hinge_attached=True` assertions.
- **12-Region Material & Component Engine:**
  - Independent and linked material-preserving editing for front frame, bridge, left/right temples, temple tips, and optical lenses (clear, smoke grey, black, brown, blue, green, custom HEX, vertical gradient, VLT) while strictly isolating untouched components and protected logos/hinges/hardware.
- **Bounded-Memory Rendering for Limited Hardware (Intel Core i3 / 8 GB RAM):**
  - Streams RGBA frames directly to FFmpeg without retaining full-resolution frame arrays in RAM.
  - Hardware-aware worker cap (`max_workers=1` on <=4 cores or <=8 GB RAM), ROI-bounded studio compositing, lazy view loading, and strict usable-foreground native-only 4K validation.
- **14 Portable Production Presets & Commercial Outputs:**
  - Readiness-gated presets (Save / Duplicate / Modify / Import / Export) covering pure white/black/transparent/floating studios, reveals, close-ups, folding/unfolding, and verified turntables.
  - Exports H.264 MP4, Transparent WebM (VP9 Alpha), RGBA PNG Sequences, and Commercial Still Images (PNG/JPG) at 720p / 1080p / Native-4K, 24/30/60 FPS, and `1:1` / `4:5` / `9:16` / `16:9`.
- **Independent CV Fidelity Screening & Mandatory Human Review:**
  - Independently re-probes and decodes output files on disk (`ffprobe` + OpenCV/PIL), validates component isolation, protected regions, geometry, temporal stability, mechanical joints, and angular coverage. Never auto-approves renders.

---

## Mac-Compatible Local Setup & Launch

### 1. Prerequisites
- **macOS (Intel or Apple Silicon)** or Linux with Python **3.11 or 3.12** (3.12 recommended on Intel Macs for prebuilt OpenCV/SciPy wheels)
- `ffmpeg` and `ffprobe` on `PATH` (e.g. `brew install ffmpeg`)
- *(Optional)* Headless Blender for Blender-backed Level C rendering (not required; CPU `SoftwareMesh3DRenderer` operates standalone when Blender Metal/GPU is unavailable)

### 2. Reproducible Dependency Installation
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Run Capability Diagnostics
```bash
.venv/bin/python -m eyewear_video_builder --diagnostics
```

### 4. Launch the Local Production Workspace
```bash
./scripts/launch_local.sh
```
Or directly via Python:
```bash
.venv/bin/python -m eyewear_video_builder --host 127.0.0.1 --port 8080
```
Open `http://127.0.0.1:8080` in your browser, click **+ Import** to import a local folder of eyewear photos (or a `.zip` product package), customize components/presets, render, inspect screening results, and approve manually.

### 5. Optional: Generate Explicitly Labelled Synthetic Sample Package
```bash
.venv/bin/python scripts/generate_synthetic_sample_package.py outputs/synthetic_foldables_sample_package.zip
```

### 6. Run Regression & Adversarial Suites + Sample Render Verification
```bash
.venv/bin/pytest -v
.venv/bin/python scripts/verify_sample_renders.py
```

---

## Known Limitations & Recovery

- **Authentic Product Validation:** No authentic A&P Foldables photographs or CAD models are committed to this repository (nor should private product assets be committed to a public repo). Use the **+ Import** workflow to load authentic product assets locally.
- **Photographic Folding vs. 3D Folding:** Without a verified Level C 3D asset, folding demonstrations run in **Photographic Approximation** mode and explicitly flag intermediate frames for human review.
- **Headless Blender on Intel Iris Plus Macs:** Blender 4.5 LTS requires Metal GPU detection that may crash on older Intel MacBook Air hardware; the diagnostics probe detects this cleanly and uses the built-in CPU `SoftwareMesh3DRenderer` so Levels A, B, and C remain operational.
- **Crash Recovery:** Any render job interrupted by power loss or process termination is automatically marked `interrupted` (`JOB_INTERRUPTED_RECOVERABLE`) on restart and can be safely resumed from the Review Queue via **Retry Recovery** without duplicating approved media.
