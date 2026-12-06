/* A&P Eyewear Video Builder — Live Backend-Connected Workspace Controller */
(() => {
  const COMPONENTS = [
    "front_frame", "left_lens", "right_lens", "bridge",
    "left_temple", "right_temple", "temple_tips", "hinges",
    "folding_joints", "nose_pads", "decorative_hardware", "logos_inscriptions"
  ];

  const state = {
    collections: [],
    products: [],
    variants: [],
    drafts: [],
    selectedCollection: null,
    selectedProduct: null,
    selectedVariant: null,
    selectedDraft: null,
    readiness: null,
    activeViewAngle: null,
    activeAssetId: null,
    compareEnabled: false,
    compareSplitPct: 50,
    maskInspectEnabled: false,
    maskRefineEnabled: false,
    polygonPoints: [],
    playing: false,
    playTimer: null,
    progress: 0.5,
    templeTarget: "both",
    lensTarget: "both",
    temple_colors: {
      linked: true,
      left: { enabled: false, hex_code: null, material_mode: "auto", specular_preservation: 0.88, texture_preservation: 0.85 },
      right: { enabled: false, hex_code: null, material_mode: "auto", specular_preservation: 0.88, texture_preservation: 0.85 }
    },
    lens_colors: {
      linked: true,
      left: { preset: "original", hex_code: null, tint_intensity: 0.55, light_transmission: 0.35, gradient_enabled: false, reflection_preservation: 0.92 },
      right: { preset: "original", hex_code: null, tint_intensity: 0.55, light_transmission: 0.35, gradient_enabled: false, reflection_preservation: 0.92 }
    },
    studio: {
      background_mode: "pure_white",
      custom_background_hex: "#FFFFFF",
      lighting_mode: "soft_studio",
      contact_shadow_intensity: 0.28,
      floating_shadow_intensity: 0.22,
      reflection_intensity: 0.14,
      camera_distance: 1.0,
      camera_focal_length_mm: 85.0
    },
    motion_profile: "straight_front_reveal",
    output_config: {
      resolution: "1080p",
      aspect_ratio: "16:9",
      fps: 30,
      duration_seconds: 4.0,
      format: "mp4",
      mode: "production"
    },
    activeJobId: null,
    pollTimer: null
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, isError = false) {
    const t = $("toast");
    t.textContent = msg;
    t.style.background = isError ? "#b42318" : "#111111";
    t.hidden = false;
    clearTimeout(t._timer);
    t._timer = setTimeout(() => { t.hidden = true; }, 3500);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.message || data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  async function init() {
    bindEvents();
    populateRefineComponentSelect();
    try {
      const health = await api("/api/health");
      const badge = $("engineStatusBadge");
      badge.textContent = health.ffmpeg_available
        ? `Engine v${health.engine_version} · Local FFmpeg Ready`
        : "FFmpeg Unavailable";
      badge.className = `badge ${health.ffmpeg_available ? "badge-ok" : "badge-fail"}`;
    } catch (err) {
      $("engineStatusBadge").textContent = "Backend Unreachable";
    }
    await loadCollections();
    await refreshReviewBadge();
  }

  function populateRefineComponentSelect() {
    const sel = $("selectRefineComponent");
    sel.innerHTML = COMPONENTS.map((c) => `<option value="${c}">${c}</option>`).join("");
  }

  async function loadCollections() {
    try {
      const data = await api("/api/collections");
      state.collections = data.collections || [];
      const sel = $("selectCollection");
      if (!state.collections.length) {
        sel.innerHTML = `<option value="">No connected collections</option>`;
        return;
      }
      sel.innerHTML = state.collections
        .map((c) => `<option value="${c.collection_id}">${c.name}</option>`)
        .join("");
      state.selectedCollection = state.collections[0];
      await loadProducts(state.selectedCollection.collection_id);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function loadProducts(collectionId) {
    const data = await api(`/api/collections/${encodeURIComponent(collectionId)}/products`);
    state.products = data.products || [];
    const sel = $("selectProduct");
    if (!state.products.length) {
      sel.innerHTML = `<option value="">No products in collection</option>`;
      return;
    }
    sel.innerHTML = state.products.map((p) => `<option value="${p.product_id}">${p.name}</option>`).join("");
    state.selectedProduct = state.products[0];
    await loadVariants(state.selectedProduct.product_id);
  }

  async function loadVariants(productId) {
    const data = await api(`/api/products/${encodeURIComponent(productId)}/variants`);
    state.variants = data.variants || [];
    const sel = $("selectVariant");
    if (!state.variants.length) {
      sel.innerHTML = `<option value="">No variants available</option>`;
      return;
    }
    sel.innerHTML = state.variants
      .map((v) => `<option value="${v.variant_id}">${v.name} (${v.sku})</option>`)
      .join("");
    state.selectedVariant = state.variants[0];
    await onVariantSelected();
  }

  async function onVariantSelected() {
    const p = state.selectedProduct;
    const v = state.selectedVariant;
    if (!p || !v) return;
    state.readiness = await api(`/api/products/${encodeURIComponent(p.product_id)}/variants/${encodeURIComponent(v.variant_id)}/readiness`);
    renderReadiness();
    renderSourceAssets();
    renderApprovedSwatches();
    renderMotionProfiles();
    await loadDraftsForVariant();
    await refreshPreview();
  }

  function renderReadiness() {
    const r = state.readiness;
    const badge = $("reconLevelBadge");
    badge.textContent = r.supported_level.replace(/_/g, " ").toUpperCase();
    badge.className = "badge " + (
      r.supported_level === "insufficient" ? "badge-fail" :
      r.supported_level === "level_a_photographic" ? "badge-warn" : "badge-ok"
    );
    $("metaMaxRes").textContent = r.max_native_width ? `${r.max_native_width}×${r.max_native_height}` : "—";
    $("metaNative4k").textContent = r.supports_4k_native ? "Supported" : "Blocked";
    $("metaFoldMech").textContent = r.folding_kinematics_verified ? "Verified" : "Unverified";

    $("readinessWarnings").innerHTML = (r.warnings || []).map((w) => `<div>• ${w}</div>`).join("");
    $("missingViewsList").innerHTML = (r.missing_recommended_views || []).length
      ? `<div>Missing views: ${r.missing_recommended_views.join(", ")}</div>`
      : "";
  }

  function renderSourceAssets() {
    const p = state.selectedProduct;
    const v = state.selectedVariant;
    const images = (v.assets || []).filter((a) => a.media_type === "image");
    const videos = (v.assets || []).filter((a) => a.media_type === "video");

    $("sourcePhotoGrid").innerHTML = images.length
      ? images.map((a) => `
          <div class="asset-thumb ${state.activeAssetId === a.asset_id ? "active" : ""}" data-angle="${a.view_angle}" data-asset="${a.asset_id}">
            <img src="/api/products/${encodeURIComponent(p.product_id)}/variants/${encodeURIComponent(v.variant_id)}/assets/${encodeURIComponent(a.asset_id)}/file" alt="${a.view_angle}" />
            <span>${a.view_angle}</span>
          </div>
        `).join("")
      : `<p class="helper-text">No verified source photographs attached.</p>`;

    $("sourceVideoList").innerHTML = videos.length
      ? videos.map((a) => `<div class="helper-text">${a.asset_id} (${a.view_angle})</div>`).join("")
      : `<p class="helper-text">No source videos attached.</p>`;

    const angles = [...new Set(images.map((a) => a.view_angle))];
    if (!state.activeViewAngle || !angles.includes(state.activeViewAngle)) {
      state.activeViewAngle = angles[0] || null;
    }
    $("angleSwitcher").innerHTML = angles
      .map((ang) => `<button class="${ang === state.activeViewAngle ? "active" : ""}" data-angle="${ang}">${ang.replace(/_/g, " ")}</button>`)
      .join("");

    $("sourcePhotoGrid").querySelectorAll(".asset-thumb").forEach((el) => {
      el.addEventListener("click", () => {
        state.activeViewAngle = el.dataset.angle;
        state.activeAssetId = el.dataset.asset;
        renderSourceAssets();
        refreshPreview(false);
      });
    });
    $("angleSwitcher").querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeViewAngle = btn.dataset.angle;
        renderSourceAssets();
        refreshPreview(false);
      });
    });
  }

  function renderApprovedSwatches() {
    const swatches = (state.selectedVariant && state.selectedVariant.approved_temple_colors) || [];
    const row = $("templeSwatchRow");
    row.innerHTML = swatches.length
      ? swatches.map((s) => `<button class="swatch-btn" title="${s.name} (${s.hex_code})" data-hex="${s.hex_code}" data-id="${s.color_id}" style="background:${s.hex_code}"></button>`).join("")
      : `<span class="helper-text">No catalog swatches; use custom HEX.</span>`;
    row.querySelectorAll(".swatch-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyTempleColor(btn.dataset.hex, btn.dataset.id);
      });
    });
  }

  function renderMotionProfiles() {
    const list = (state.readiness && state.readiness.motion_eligibility) || [];
    const sel = $("motionProfileSelect");
    sel.innerHTML = list.map((m) => `
      <option value="${m.profile}" ${m.supported ? "" : "disabled"}>
        ${m.profile.replace(/_/g, " ")} ${m.supported ? "" : " [Blocked]"}
      </option>
    `).join("");
    const firstSupported = list.find((m) => m.supported);
    if (firstSupported && !list.some((m) => m.profile === state.motion_profile && m.supported)) {
      state.motion_profile = firstSupported.profile;
    }
    sel.value = state.motion_profile;
    updateMotionNote();
  }

  function updateMotionNote() {
    const list = (state.readiness && state.readiness.motion_eligibility) || [];
    const item = list.find((m) => m.profile === state.motion_profile);
    $("motionEligibilityNote").textContent = item ? `${item.reason}` : "";
  }

  async function loadDraftsForVariant() {
    const p = state.selectedProduct;
    const v = state.selectedVariant;
    const data = await api(`/api/drafts?product_id=${encodeURIComponent(p.product_id)}&variant_id=${encodeURIComponent(v.variant_id)}`);
    state.drafts = data.drafts || [];
    const sel = $("selectDraft");
    sel.innerHTML = `<option value="">— New Unsaved Draft —</option>` +
      state.drafts.map((d) => `<option value="${d.draft_id}">${d.name} (v${d.version})</option>`).join("");
    state.selectedDraft = null;
  }

  function applyTempleColor(hex, approvedId = null) {
    const mat = $("templeMaterialSelect").value;
    const patch = { enabled: true, hex_code: hex.toUpperCase(), approved_color_id: approvedId, material_mode: mat };
    if (state.templeTarget === "both") {
      state.temple_colors.linked = true;
      state.temple_colors.left = { ...state.temple_colors.left, ...patch };
      state.temple_colors.right = { ...state.temple_colors.right, ...patch };
    } else if (state.templeTarget === "left") {
      state.temple_colors.linked = false;
      state.temple_colors.left = { ...state.temple_colors.left, ...patch };
    } else {
      state.temple_colors.linked = false;
      state.temple_colors.right = { ...state.temple_colors.right, ...patch };
    }
    $("templeHexInput").value = hex.toUpperCase();
    $("templeColorPicker").value = hex;
    refreshPreview();
  }

  function applyLensState() {
    const preset = $("lensPresetSelect").value;
    $("lensCustomHexRow").hidden = preset !== "custom";
    const tint = parseFloat($("lensTintRange").value);
    const vlt = parseFloat($("lensVltRange").value);
    $("lensTintVal").textContent = tint.toFixed(2);
    $("lensVltVal").textContent = `${Math.round(vlt * 100)}%`;
    const patch = {
      preset,
      hex_code: preset === "custom" ? $("lensHexInput").value.toUpperCase() : null,
      tint_intensity: tint,
      light_transmission: vlt,
      gradient_enabled: $("lensGradientCheck").checked
    };
    if (state.lensTarget === "both") {
      state.lens_colors.linked = true;
      state.lens_colors.left = { ...state.lens_colors.left, ...patch };
      state.lens_colors.right = { ...state.lens_colors.right, ...patch };
    } else if (state.lensTarget === "left") {
      state.lens_colors.linked = false;
      state.lens_colors.left = { ...state.lens_colors.left, ...patch };
    } else {
      state.lens_colors.linked = false;
      state.lens_colors.right = { ...state.lens_colors.right, ...patch };
    }
    refreshPreview();
  }

  async function refreshPreview(useMotion = true) {
    if (!state.selectedProduct || !state.selectedVariant) return;
    if (!state.readiness || state.readiness.supported_level === "insufficient") {
      $("stageEmpty").hidden = false;
      $("stageViewport").hidden = true;
      return;
    }
    try {
      const payload = {
        product_id: state.selectedProduct.product_id,
        variant_id: state.selectedVariant.variant_id,
        temple_colors: state.temple_colors,
        lens_colors: state.lens_colors,
        studio: state.studio,
        motion_profile: useMotion ? state.motion_profile : null,
        view_angle: useMotion ? null : state.activeViewAngle,
        progress: state.progress,
        width: 960,
        height: 540
      };
      const res = await api("/api/preview/frame", { method: "POST", body: JSON.stringify(payload) });
      state.activeAssetId = res.active_asset_id;
      $("previewAfterImg").src = `data:image/png;base64,${res.customized_png_base64}`;
      $("previewBeforeImg").src = `data:image/png;base64,${res.original_png_base64}`;
      $("stageEmpty").hidden = true;
      $("stageViewport").hidden = false;
      if (state.maskInspectEnabled) {
        updateMaskOverlay();
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function updateMaskOverlay() {
    if (!state.selectedProduct || !state.selectedVariant || !state.activeAssetId) return;
    const p = state.selectedProduct.product_id;
    const v = state.selectedVariant.variant_id;
    const a = state.activeAssetId;
    $("maskOverlayImg").src = `/api/products/${encodeURIComponent(p)}/variants/${encodeURIComponent(v)}/assets/${encodeURIComponent(a)}/masks/overlay?t=${Date.now()}`;
  }

  async function ensureDraftSaved() {
    const p = state.selectedProduct;
    const v = state.selectedVariant;
    if (!p || !v) throw new Error("Select a product and variant first.");
    const outputCfg = {
      resolution: $("outputResolution").value,
      aspect_ratio: $("outputAspect").value,
      fps: parseInt($("outputFps").value, 10),
      duration_seconds: parseFloat($("outputDuration").value),
      format: $("outputFormat").value,
      mode: "production"
    };
    state.output_config = outputCfg;

    if (state.selectedDraft) {
      const updated = await api(`/api/drafts/${encodeURIComponent(state.selectedDraft.draft_id)}`, {
        method: "PUT",
        body: JSON.stringify({
          temple_colors: state.temple_colors,
          lens_colors: state.lens_colors,
          studio: state.studio,
          motion_profile: state.motion_profile,
          output_config: outputCfg
        })
      });
      state.selectedDraft = updated;
      return updated;
    }

    const created = await api("/api/drafts", {
      method: "POST",
      body: JSON.stringify({
        name: `${p.name} — ${v.name} (${state.motion_profile})`,
        collection_id: state.selectedCollection.collection_id,
        product_id: p.product_id,
        variant_id: v.variant_id,
        temple_colors: state.temple_colors,
        lens_colors: state.lens_colors,
        studio: state.studio,
        motion_profile: state.motion_profile,
        output_config: outputCfg
      })
    });
    state.selectedDraft = created;
    await loadDraftsForVariant();
    $("selectDraft").value = created.draft_id;
    return created;
  }

  async function submitRender(mode) {
    try {
      const draft = await ensureDraftSaved();
      const job = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({ draft_id: draft.draft_id, mode })
      });
      state.activeJobId = job.job_id;
      $("activeJobBanner").hidden = false;
      pollActiveJob();
      showToast(`Started ${mode} render job ${job.job_id}`);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function pollActiveJob() {
    clearTimeout(state.pollTimer);
    if (!state.activeJobId) return;
    api(`/api/jobs/${encodeURIComponent(state.activeJobId)}`).then((job) => {
      $("activeJobTitle").textContent = `${job.job_id} · ${job.current_stage}`;
      $("activeJobStats").textContent = `${job.progress_pct}% (${job.frames_rendered}/${job.total_frames})`;
      $("activeJobProgressFill").style.width = `${job.progress_pct}%`;
      if (["queued", "running", "screening"].includes(job.status)) {
        state.pollTimer = setTimeout(pollActiveJob, 600);
      } else {
        refreshReviewBadge();
        if (job.status === "awaiting_review") {
          showToast(`Render ${job.job_id} complete & screened — ready for human review.`);
        } else if (job.status === "failed") {
          showToast(`Render failed: ${job.error_message || job.error_code}`, true);
        }
      }
    }).catch(() => {});
  }

  async function refreshReviewBadge() {
    try {
      const data = await api("/api/jobs");
      const awaiting = (data.jobs || []).filter((j) => j.status === "awaiting_review" && j.review_status === "pending");
      $("reviewCountPill").textContent = String(awaiting.length);
    } catch (_) {}
  }

  async function openReviewModal() {
    $("reviewModal").hidden = false;
    const data = await api("/api/jobs");
    const jobs = data.jobs || [];
    const listEl = $("reviewJobList");
    listEl.innerHTML = jobs.length
      ? jobs.map((j) => `
          <div class="review-item" data-job="${j.job_id}">
            <div class="row-between"><strong>${j.job_id}</strong><span class="badge">${j.status}</span></div>
            <div class="helper-text">${j.product_id} / ${j.variant_id}</div>
            <div class="helper-text">Review: ${j.review_status} · Eligible: ${j.eligible_for_storefront ? "Yes" : "No"}</div>
          </div>
        `).join("")
      : `<p class="helper-text">No render jobs yet.</p>`;
    listEl.querySelectorAll(".review-item").forEach((el) => {
      el.addEventListener("click", () => loadReviewJobDetail(el.dataset.job));
    });
  }

  async function loadReviewJobDetail(jobId) {
    const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
    let screening = null;
    try { screening = await api(`/api/jobs/${encodeURIComponent(jobId)}/screening`); } catch (_) {}
    const pane = $("reviewDetailPane");
    const hasVideo = job.output && job.output.format !== "png_sequence";
    const checksHtml = screening
      ? screening.checks.map((c) => `
          <div class="check-row">
            <span><strong>${c.check_name}</strong>: ${c.message}</span>
            <span class="badge ${c.status === "pass" ? "badge-ok" : c.status === "fail" ? "badge-fail" : "badge-warn"}">${c.status}</span>
          </div>
        `).join("")
      : `<p class="helper-text">No screening report available yet.</p>`;

    pane.innerHTML = `
      <div class="row-between">
        <div>
          <h3>${job.job_id} (${job.product_id} / ${job.variant_id})</h3>
          <div class="helper-text">Draft ${job.draft_id} v${job.draft_version} · Review: <strong>${job.review_status}</strong></div>
        </div>
        <div>
          ${job.status === "interrupted" || job.status === "failed" ? `<button class="btn btn-secondary" id="btnRetryJob">Retry Recovery</button>` : ""}
        </div>
      </div>
      ${job.output ? `
        <div class="helper-text mono">
          Rendered: ${job.output.width}×${job.output.height} @ ${job.output.fps}fps · ${job.output.codec} · ${job.output.duration_seconds}s · ${(job.output.file_size_bytes / 1024).toFixed(1)} KB
        </div>
        <div class="review-compare">
          <div>
            <label>Rendered Output</label>
            ${hasVideo ? `<video controls loop src="/api/jobs/${encodeURIComponent(job.job_id)}/media"></video>` : `<a href="/api/jobs/${encodeURIComponent(job.job_id)}/media">Download PNG Sequence ZIP</a>`}
          </div>
          <div>
            <label>Frame-by-Frame Inspection (<span id="revFrameIdx">0</span>/${Math.max(0, job.output.frame_count - 1)})</label>
            <img id="revFrameImg" src="/api/jobs/${encodeURIComponent(job.job_id)}/frames/0" alt="Frame 0" />
            <input type="range" id="revFrameScrub" min="0" max="${Math.max(0, job.output.frame_count - 1)}" value="0" />
          </div>
        </div>
      ` : ""}
      <div>
        <h4>Product Fidelity Screening (${screening ? screening.overall_status : "pending"})</h4>
        ${checksHtml}
      </div>
      ${job.status === "awaiting_review" ? `
        <div class="row-between">
          <input type="text" id="reviewNotesInput" placeholder="Reviewer notes…" />
          <div class="toolbar-group">
            <button class="btn btn-primary" data-rev="approve">Approve</button>
            <button class="btn btn-secondary" data-rev="revise">Revise</button>
            <button class="btn btn-secondary" data-rev="regenerate">Regenerate</button>
            <button class="btn btn-ghost" data-rev="reject">Reject</button>
          </div>
        </div>
      ` : ""}
    `;

    const scrub = $("revFrameScrub");
    if (scrub) {
      scrub.addEventListener("input", () => {
        $("revFrameIdx").textContent = scrub.value;
        $("revFrameImg").src = `/api/jobs/${encodeURIComponent(job.job_id)}/frames/${scrub.value}`;
      });
    }
    const retryBtn = $("btnRetryJob");
    if (retryBtn) {
      retryBtn.addEventListener("click", async () => {
        await api(`/api/jobs/${encodeURIComponent(job.job_id)}/retry`, { method: "POST" });
        showToast("Recovery retry enqueued.");
        openReviewModal();
      });
    }
    pane.querySelectorAll("[data-rev]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await api(`/api/jobs/${encodeURIComponent(job.job_id)}/review`, {
            method: "POST",
            body: JSON.stringify({
              action: btn.dataset.rev,
              reviewer_id: "admin-reviewer",
              notes: $("reviewNotesInput").value,
              expected_product_id: job.product_id,
              expected_variant_id: job.variant_id
            })
          });
          showToast(`Recorded review decision: ${btn.dataset.rev}`);
          await refreshReviewBadge();
          await loadReviewJobDetail(job.job_id);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    });
  }

  function bindEvents() {
    $("selectCollection").addEventListener("change", (e) => {
      state.selectedCollection = state.collections.find((c) => c.collection_id === e.target.value);
      if (state.selectedCollection) loadProducts(state.selectedCollection.collection_id);
    });
    $("selectProduct").addEventListener("change", (e) => {
      state.selectedProduct = state.products.find((p) => p.product_id === e.target.value);
      if (state.selectedProduct) loadVariants(state.selectedProduct.product_id);
    });
    $("selectVariant").addEventListener("change", (e) => {
      state.selectedVariant = state.variants.find((v) => v.variant_id === e.target.value);
      onVariantSelected();
    });
    $("selectDraft").addEventListener("change", async (e) => {
      if (!e.target.value) { state.selectedDraft = null; return; }
      const d = await api(`/api/drafts/${encodeURIComponent(e.target.value)}`);
      state.selectedDraft = d;
      state.temple_colors = d.temple_colors;
      state.lens_colors = d.lens_colors;
      state.studio = d.studio;
      state.motion_profile = d.motion_profile;
      $("motionProfileSelect").value = d.motion_profile;
      refreshPreview();
    });

    // Temple controls
    $("templeTargetSeg").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        $("templeTargetSeg").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.templeTarget = b.dataset.target;
      });
    });
    $("templeColorPicker").addEventListener("input", (e) => applyTempleColor(e.target.value));
    $("templeHexInput").addEventListener("change", (e) => {
      if (/^#[0-9A-Fa-f]{6}$/.test(e.target.value)) applyTempleColor(e.target.value);
    });
    $("templeMaterialSelect").addEventListener("change", () => {
      const m = $("templeMaterialSelect").value;
      state.temple_colors.left.material_mode = m;
      state.temple_colors.right.material_mode = m;
      refreshPreview();
    });
    $("btnRestoreTemples").addEventListener("click", () => {
      state.temple_colors.left.enabled = false;
      state.temple_colors.right.enabled = false;
      refreshPreview();
    });

    // Lens controls
    $("lensTargetSeg").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        $("lensTargetSeg").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.lensTarget = b.dataset.target;
      });
    });
    ["lensPresetSelect", "lensTintRange", "lensVltRange", "lensGradientCheck", "lensHexInput"].forEach((id) => {
      $(id).addEventListener("change", applyLensState);
    });
    $("lensColorPicker").addEventListener("input", (e) => {
      $("lensHexInput").value = e.target.value.toUpperCase();
      applyLensState();
    });
    $("btnRestoreLenses").addEventListener("click", () => {
      $("lensPresetSelect").value = "original";
      applyLensState();
    });

    // Motion & Studio controls
    $("motionProfileSelect").addEventListener("change", (e) => {
      state.motion_profile = e.target.value;
      updateMotionNote();
      refreshPreview(true);
    });
    $("bgModeSelect").addEventListener("change", (e) => {
      state.studio.background_mode = e.target.value;
      $("bgCustomRow").hidden = e.target.value !== "custom";
      refreshPreview();
    });
    $("bgCustomHex").addEventListener("input", (e) => {
      state.studio.custom_background_hex = e.target.value.toUpperCase();
      refreshPreview();
    });
    $("lightingModeSelect").addEventListener("change", (e) => { state.studio.lighting_mode = e.target.value; refreshPreview(); });
    $("contactShadowRange").addEventListener("change", (e) => { state.studio.contact_shadow_intensity = parseFloat(e.target.value); refreshPreview(); });
    $("reflectionRange").addEventListener("change", (e) => { state.studio.reflection_intensity = parseFloat(e.target.value); refreshPreview(); });
    $("cameraDistanceRange").addEventListener("change", (e) => { state.studio.camera_distance = parseFloat(e.target.value); refreshPreview(); });
    $("focalLengthRange").addEventListener("change", (e) => { state.studio.camera_focal_length_mm = parseFloat(e.target.value); refreshPreview(); });

    // Preview toolbar controls
    $("btnCompareToggle").addEventListener("click", () => {
      state.compareEnabled = !state.compareEnabled;
      $("btnCompareToggle").classList.toggle("active", state.compareEnabled);
      $("beforeClip").hidden = !state.compareEnabled;
      $("splitHandle").hidden = !state.compareEnabled;
    });
    $("stageCanvasStack").addEventListener("pointermove", (e) => {
      if (!state.compareEnabled || e.buttons !== 1) return;
      const rect = $("stageCanvasStack").getBoundingClientRect();
      const pct = Math.max(5, Math.min(95, ((e.clientX - rect.left) / rect.width) * 100));
      $("beforeClip").style.width = `${pct}%`;
      $("splitHandle").style.left = `${pct}%`;
    });
    $("btnComponentInspect").addEventListener("click", () => {
      state.maskInspectEnabled = !state.maskInspectEnabled;
      $("btnComponentInspect").classList.toggle("active", state.maskInspectEnabled);
      $("maskOverlayImg").hidden = !state.maskInspectEnabled;
      if (state.maskInspectEnabled) updateMaskOverlay();
    });
    $("btnMaskRefineMode").addEventListener("click", () => {
      state.maskRefineEnabled = !state.maskRefineEnabled;
      $("btnMaskRefineMode").classList.toggle("active", state.maskRefineEnabled);
      $("maskRefineBar").hidden = !state.maskRefineEnabled;
      $("maskDrawCanvas").hidden = !state.maskRefineEnabled;
      state.polygonPoints = [];
      redrawPolygon();
    });
    $("maskDrawCanvas").addEventListener("click", (e) => {
      if (!state.maskRefineEnabled) return;
      const c = $("maskDrawCanvas");
      const rect = c.getBoundingClientRect();
      state.polygonPoints.push([(e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height]);
      redrawPolygon();
    });
    $("btnClearPolygon").addEventListener("click", () => { state.polygonPoints = []; redrawPolygon(); });
    $("btnSaveMaskPolygon").addEventListener("click", async () => {
      if (state.polygonPoints.length < 3 || !state.activeAssetId) {
        showToast("Click at least 3 polygon points on the preview first.", true);
        return;
      }
      const p = state.selectedProduct.product_id;
      const v = state.selectedVariant.variant_id;
      const comp = $("selectRefineComponent").value;
      const mode = $("selectRefineMode").value;
      try {
        await api(`/api/products/${encodeURIComponent(p)}/variants/${encodeURIComponent(v)}/assets/${encodeURIComponent(state.activeAssetId)}/masks/${encodeURIComponent(comp)}`, {
          method: "PUT",
          body: JSON.stringify({ polygons: [state.polygonPoints], mode, mark_verified: true })
        });
        state.polygonPoints = [];
        redrawPolygon();
        updateMaskOverlay();
        refreshPreview();
        showToast(`Saved verified mask refinement for ${comp}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("btnFullscreen").addEventListener("click", () => {
      const el = $("stageWrapper");
      if (!document.fullscreenElement) el.requestFullscreen?.();
      else document.exitFullscreen?.();
    });

    // Timeline & Zoom
    $("timelineScrubber").addEventListener("input", (e) => {
      state.progress = parseInt(e.target.value, 10) / 100;
      $("timelineReadout").textContent = `${e.target.value}%`;
      refreshPreview(true);
    });
    $("btnPlayToggle").addEventListener("click", () => {
      state.playing = !state.playing;
      $("btnPlayToggle").textContent = state.playing ? "Pause" : "Play";
      if (state.playing) {
        state.playTimer = setInterval(() => {
          state.progress = (state.progress + 0.08) % 1.0;
          const pct = Math.round(state.progress * 100);
          $("timelineScrubber").value = String(pct);
          $("timelineReadout").textContent = `${pct}%`;
          refreshPreview(true);
        }, 260);
      } else {
        clearInterval(state.playTimer);
      }
    });
    $("zoomSlider").addEventListener("input", (e) => {
      $("zoomReadout").textContent = `${e.target.value}%`;
      $("stageCanvasStack").style.transform = `scale(${parseInt(e.target.value, 10) / 100})`;
    });

    // Topbar actions
    $("btnSaveDraft").addEventListener("click", async () => {
      try { const d = await ensureDraftSaved(); showToast(`Saved draft ${d.draft_id} (v${d.version})`); }
      catch (err) { showToast(err.message, true); }
    });
    $("btnDuplicateDraft").addEventListener("click", async () => {
      if (!state.selectedDraft) { showToast("Save or select a draft first.", true); return; }
      const copy = await api(`/api/drafts/${encodeURIComponent(state.selectedDraft.draft_id)}/duplicate`, { method: "POST" });
      await loadDraftsForVariant();
      state.selectedDraft = copy;
      $("selectDraft").value = copy.draft_id;
      showToast(`Duplicated draft as ${copy.draft_id}`);
    });
    $("btnResetDraft").addEventListener("click", async () => {
      if (state.selectedDraft) {
        await api(`/api/drafts/${encodeURIComponent(state.selectedDraft.draft_id)}/reset`, { method: "POST" });
      }
      state.temple_colors.left.enabled = false;
      state.temple_colors.right.enabled = false;
      $("lensPresetSelect").value = "original";
      applyLensState();
      showToast("Reset colour configuration to original source.");
    });
    $("btnRenderPreview").addEventListener("click", () => submitRender("preview"));
    $("btnRenderProduction").addEventListener("click", () => submitRender("production"));
    $("btnCancelActiveJob").addEventListener("click", async () => {
      if (state.activeJobId) {
        await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
        showToast("Cancellation requested.");
      }
    });
    $("btnReviewQueue").addEventListener("click", openReviewModal);
    $("btnCloseReviewModal").addEventListener("click", () => { $("reviewModal").hidden = true; });
  }

  function redrawPolygon() {
    const c = $("maskDrawCanvas");
    c.width = c.clientWidth || 960;
    c.height = c.clientHeight || 540;
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    if (!state.polygonPoints.length) return;
    ctx.beginPath();
    state.polygonPoints.forEach(([nx, ny], i) => {
      const x = nx * c.width;
      const y = ny * c.height;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(245, 158, 11, 0.25)";
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
