# A&P Eyewear Video Builder — Integration & System Architecture

> **Status:** Stage 1 Audit Complete → Standalone Engine with A&P Integration Adapters  
> **Collection Scope:** Foldables (initial source of truth), extensible to all A&P collections via dynamic catalog adapters.

---

## 1. Existing System Audit Summary

| Audit Area | Findings in `a-p-eyewear-video-builder-source-driven` | Architectural Decision |
|---|---|---|
| Existing A&P repository | Fresh standalone repository (contains only `README.md` and CI relay workflow). | Build clean, decoupled standalone engine + REST/UI module with explicit A&P backend adapter interfaces (`CatalogAdapter`, `AuthProvider`, `PublicationWebhook`). |
| Foldables assets & variants | No source product photographs or videos currently committed in this repository. | Zero hardcoded products, colours, URLs, or media paths. Dynamic discovery via `HttpCatalogAdapter` (A&P backend) or `FilesystemCatalogAdapter` (local asset root). Transparent failure when assets are missing or insufficient. |
| Compute environment | 4 vCPU (`Intel Xeon 6975P-C`), 15 GiB RAM, no GPU. | CPU-efficient, deterministic local-first stack: Python 3.14, OpenCV (`opencv-python-headless`), Pillow, NumPy, SciPy, FFmpeg/ffprobe, SQLite (WAL), FastAPI. |
| Screening & approval | No pre-existing workflow code in repo. | Provide self-contained fidelity screening + human review queue with webhook/adapter hooks so A&P's existing approval/storefront system can consume approved artifacts without duplicating ownership logic. |

---

## 2. Core Principles & Fidelity Contract

1. **Authoritative Source Pixels:** Source product photographs/videos are mounted read-only and SHA-256 verified. The engine never modifies original assets and never substitutes generic 3D eyewear or AI-generated frames.
2. **Reconstruction Level Gatekeeping (Levels A / B / C):**
   - **Level A (`LEVEL_A_PHOTOGRAPHIC`):** Source-preserving photographic compositing using verified photographs + component masks + controlled studio camera/reveal motion.
   - **Level B (`LEVEL_B_MULTIVIEW`):** Verified multi-angle photographs (front + 3/4 + side) with cross-view silhouette/scale alignment. Only verified viewing angles are exposed.
   - **Level C (`LEVEL_C_VERIFIED_3D`):** Requires an explicit product-owned 3D model asset whose projections pass silhouette verification against real product photographs before unrestricted 360° rotation is unlocked.
   - Unsupported motion profiles (e.g., 360° rotation from a single photo, or folding without verified hinge kinematics) are explicitly disabled with structured error codes.
3. **Component-Aware Isolation:** Every asset supports 12 independent regions (`front_frame`, `left_lens`, `right_lens`, `bridge`, `left_temple`, `right_temple`, `temple_tips`, `hinges`, `folding_joints`, `nose_pads`, `decorative_hardware`, `logos_inscriptions`). Protected hardware/markings are strictly excluded from all recolouring masks.
4. **Material-Preserving Colour Engines:**
   - **Temples:** Luminance/specular decomposition + perceptual CIELAB chromaticity transfer preserving glossy acetate highlights, matte grain, and metallic reflection ramps.
   - **Lenses:** Physically-informed Beer-Lambert optical transmission model preserving environmental specular reflections, curvature shading, optical markings, and optional vertical gradients.
5. **Foldables Rigid-Body Mechanical Motion:** Per-product kinematics (`hinge_left`, `hinge_right`, optional `bridge_joint` / `temple_mid_joints`, fold sequence order, min/max angles, verified unfolded & folded asset references). Components transform rigidly around verified hinge pivots with foreshortening — never stretching, bending, or detaching.
6. **Non-Destructive Drafts & Ownership Security:** All edits are stored as versioned draft configurations bound to `(collection_id, product_id, variant_id, source_asset_ids)`. Render jobs use idempotency keys and HMAC-SHA256 signed job claims. Only explicitly screened and human-approved renders are eligible for variant media assignment.

---

## 3. High-Level System Architecture

```mermaid
flowchart LR
    AP["Existing A&P Backend / Storage"] <-->|"CatalogAdapter (HTTP or FS)"| CAT["Dynamic Catalog & Readiness Evaluator"]
    CAT --> SEG["Component Intelligence & Mask Store"]
    SEG --> COLOR["Temple & Lens Colour Engines"]
    COLOR --> MOTION["Reconstruction & Motion Engine (Levels A/B/C + Foldables Kinematics)"]
    MOTION --> STUDIO["Studio Environment Compositor"]
    STUDIO --> ENC["FFmpeg / ffprobe Native Encoder"]
    ENC --> SCREEN["CV Product Fidelity Screener"]
    SCREEN --> REVIEW["Human Review & Approval Queue"]
    REVIEW -->|"Explicit Approval + Ownership Check"| ELIG["Storefront Variant Eligibility Export"]
    UI["Admin Eyewear Video Builder UI (3-Pane)"] <-->|"REST API + Signed Claims"| API["FastAPI Backend + Async Job Worker + SQLite WAL"]
    API <--> CAT
    API <--> SEG
    API <--> MOTION
    API <--> SCREEN
    API <--> REVIEW
```

---

## 4. A&P Backend Integration Contract

### 4.1 `CatalogAdapter` Interface
To connect the live A&P backend without modifying core engine code, configure `EYB_CATALOG_MODE=http` and `EYB_AP_BACKEND_URL`:
- `GET /collections` → list of collections (e.g., Foldables)
- `GET /collections/{collection_id}/products` → products with metadata and optional mechanical kinematics specs
- `GET /products/{product_id}` → single product details & verified kinematics spec
- `GET /products/{product_id}/variants` → variants with approved colour palettes and ownership IDs
- `GET /products/{product_id}/variants/{variant_id}` → variant record with verified source photographs (`view_angle`, `resolution`, `sha256`, `path_or_url`, `fold_state`), source videos, and optional 3D assets

For local asset directories, configure `EYB_CATALOG_MODE=filesystem` and `EYB_CATALOG_ROOT=/path/to/ap-catalog`.

### 4.2 Ownership & Security Boundaries
- Every draft, mask bundle, render job, screening report, and approval record stores immutable `(collection_id, product_id, variant_id)`.
- Render submission issues a signed `job_claim` token (`HMAC-SHA256(secret, job_id|product_id|variant_id|draft_id|operator_id)`). Workers verify the claim before executing and before committing outputs.
- Source assets are checksummed (SHA-256) at ingestion and verified before rendering; writes to source paths are disallowed at the storage layer.
- Stale jobs (superseded by newer draft versions or cancelled/failed) and cross-variant publication attempts are rejected with HTTP `409 Conflict` / `403 Forbidden`.

---

## 5. Transparent Failure Codes

| Code | Trigger Condition |
|---|---|
| `MISSING_PRODUCT_ASSETS` | Variant has no verified source photographs or files are unreadable |
| `INSUFFICIENT_SOURCE_ANGLES` | Selected motion requires viewing angles not present in source assets |
| `UNSUPPORTED_FOLDING_GEOMETRY` | Folding/unfolding requested without verified per-product kinematics and folded/unfolded references |
| `UNSUPPORTED_RECONSTRUCTION_LEVEL` | Motion requires Level B or verified Level C reconstruction not satisfied by source assets |
| `INVALID_COMPONENT_MASKS` | Masks are missing, empty, misaligned with asset dimensions, or overlap protected regions illegally |
| `NATIVE_RESOLUTION_EXCEEDED` | Requested output (e.g. 4K UHD) exceeds native source asset pixel resolution (upscaling refused) |
| `UNSUPPORTED_TRANSPARENCY_FORMAT` | Transparent background requested with non-alpha container/codec (e.g. H.264 MP4) |
| `UNAVAILABLE_RENDER_ENGINE` | `ffmpeg`/`ffprobe` unavailable in runtime environment |
| `VIDEO_ENCODING_FAILED` | FFmpeg exited non-zero or produced an invalid stream |
| `FIDELITY_SCREENING_FAILED` | Automated CV screening detected identity, geometry, logo, colour, flicker, or encoding failure |
| `OWNERSHIP_VIOLATION` | Cross-variant assignment, stale job publication, or invalid signed job claim |
| `JOB_INTERRUPTED_RECOVERABLE` | Worker terminated mid-render; job persisted for safe idempotent retry |

---

## 6. Staged Implementation Plan

1. **Stage 1:** Repository & compute audit + Architecture documentation (complete).
2. **Stage 2:** Core data models, dynamic catalog adapter, component intelligence/masking, material-preserving temple & optical lens colour engines, Level A/B/C readiness & single-product proof of capability.
3. **Stage 3:** Foldables rigid-body mechanical kinematics engine (verified hinge pivots, fold sequence, bridge folding support, invariant checks).
4. **Stage 4:** All 15 dynamic motion profiles, studio environment compositor, native FFmpeg/ffprobe encoder, async job runner with crash recovery & signed claims.
5. **Stage 5:** Automated CV Product Fidelity Screening engine & Human Review / Approval queue.
6. **Stage 6:** Dedicated 3-pane Administrative Eyewear Video Builder UI wired end-to-end to real backend state.
7. **Stage 7:** Comprehensive automated regression suite (all 14 acceptance tests), real rendered sample videos (from isolated test fixtures clearly marked as fixtures), and production hardening audit.
