/* Eyewear Video Builder — Live Backend-Connected Production Workspace Controller */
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
    evaluatedPresets: [],
    selectedCollection: null,
    selectedProduct: null,
    selectedVariant: null,
    selectedDraft: null,
    readiness: null,
    activeViewAngle: null,
    activeAssetId: null,
    activeVideoAssetId: null,
    lastVideoMaskOverlayB64: null,
    videoKeepOriginalBg: true,
    videoPreserveShadow: 0.85,
    protectMetallicHardware: true,
    compareEnabled: false,
    maskInspectEnabled: false,
    maskRefineEnabled: false,
    polygonPoints: [],
    playing: false,
    playTimer: null,
    progress: 0.5,
    templeTarget: "both",
    lensTarget: "both",
    frame_colors: {
      front_frame: { enabled: false, hex_code: null, material_mode: "auto", specular_preservation: 0.88, texture_preservation: 0.85 },
      bridge_linked_to_frame: true,
      bridge: { enabled: false, hex_code: null, material_mode: "auto", specular_preservation: 0.88, texture_preservation: 0.85 },
      temple_tips_linked_to_temples: false,
      temple_tips: { enabled: false, hex_code: null, material_mode: "auto", specular_preservation: 0.88, texture_preservation: 0.85 }
    },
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
      lighting_angle_deg: 35.0,
      lighting_intensity: 0.15,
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

  function setWorkflowState(label, tone = "badge-subtle") {
    const pill = $("workflowStatePill");
    if (!pill) return;
    pill.textContent = `STATE: ${label.toUpperCase()}`;
    pill.className = `badge ${tone}`;
  }

  function showToast(msg, isError = false) {
    const t = $("toast");
    t.textContent = msg;
    t.style.background = isError ? "#b42318" : "#111111";
    t.hidden = false;
    clearTimeout(t._timer);
    t._timer = setTimeout(() => { t.hidden = true; }, 3800);
  }

  async function api(path, options = {}) {
    const isForm = options.body instanceof FormData;
    const headers = isForm ? { ...(options.headers || {}) } : { "Content-Type": "application/json", ...(options.headers || {}) };
    const res = await fetch(path, { headers, ...options });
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
        ? `Engine v${health.engine_version} · FFmpeg Ready (${health.max_workers}w)`
        : "FFmpeg Unavailable";
      badge.className = `badge ${health.ffmpeg_available ? "badge-ok" : "badge-fail"}`;
    } catch (err) {
      $("engineStatusBadge").textContent = "Backend Unreachable";
    }
    await loadMinimumRequirements();
    await loadCollections();
    await refreshReviewBadge();
  }

  function populateRefineComponentSelect() {
    const sel = $("selectRefineComponent");
    sel.innerHTML = COMPONENTS.map((c) => `<option value="${c}">${c}</option>`).join("");
  }

  async function loadMinimumRequirements() {
    try {
      const data = await api("/api/catalog/minimum-requirements");
      const reqs = data.requirements || {};
      $("minRequirementsBox").innerHTML = Object.values(reqs).map((item) => `
        <div>
          <strong>${item.title}</strong>
          <ul style="margin:4px 0 4px 16px;padding:0">
            ${(item.minimum_assets || []).map((line) => `<li>${line}</li>`).join("")}
          </ul>
          <div class="mono">Filenames: ${(item.recommended_filenames || []).join(", ")}</div>
        </div>
      `).join("");
    } catch (_) {}
  }

  async function loadCollections() {
    try {
      const data = await api("/api/collections");
      state.collections = data.collections || [];
      const sel = $("selectCollection");
      if (!state.collections.length) {
        sel.innerHTML = `<option value="">No collections yet — click + Import</option>`;
        $("selectProduct").innerHTML = "";
        $("selectVariant").innerHTML = "";
        $("stageEmpty").hidden = false;
        $("stageViewport").hidden = true;
        return;
      }
      sel.innerHTML = state.collections
        .map((c) => `<option value="${c.collection_id}">${c.brand_name ? `${c.brand_name} · ` : ""}${c.name}</option>`)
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
    sel.innerHTML = state.products.map((p) => `<option value="${p.product_id}">${p.name}${p.is_synthetic_fixture ? " [Synthetic]" : ""}</option>`).join("");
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
    setWorkflowState("Preview", "badge-subtle");
    state.readiness = await api(`/api/products/${encodeURIComponent(p.product_id)}/variants/${encodeURIComponent(v.variant_id)}/readiness`);
    const images = (v.assets || []).filter((a) => a.media_type === "image");
    const videos = (v.assets || []).filter((a) => a.media_type === "video");
    state.activeVideoAssetId = (!images.length && videos.length) ? videos[0].asset_id : null;
    updateVideoModeUI();
    renderReadiness();
    renderSourceAssets();
    renderApprovedSwatches();
    renderMotionProfiles();
    await loadPresetsForVariant();
    await loadDraftsForVariant();
    await refreshPreview();
  }

  function updateVideoModeUI() {
    const isVid = Boolean(state.activeVideoAssetId);
    const keepRow = $("keepVideoBgRow");
    const shadRow = $("videoShadowRow");
    if (keepRow) keepRow.hidden = !isVid;
    if (shadRow) shadRow.hidden = !isVid;
    if (isVid) {
      setWorkflowState("Source Video Recolour", "badge-ok");
    }
  }

  function buildVideoRecolorConfig() {
    const fHex = state.frame_colors.front_frame.enabled && state.frame_colors.front_frame.hex_code
      ? state.frame_colors.front_frame.hex_code
      : (state.temple_colors.left.enabled && state.temple_colors.left.hex_code ? state.temple_colors.left.hex_code : null);
    const lens = state.lens_colors.left;
    return {
      frame_enabled: Boolean(fHex),
      frame_hex: fHex,
      frame_specular_preservation: 0.90,
      frame_texture_preservation: 0.80,
      protect_metallic_hardware: state.protectMetallicHardware,
      lens_preset: lens.preset || "original",
      lens_hex: lens.preset === "custom" ? lens.hex_code : null,
      lens_tint_intensity: lens.tint_intensity ?? 0.62,
      lens_light_transmission: lens.light_transmission ?? 0.32,
      lens_reflection_preservation: 0.90,
      keep_original_background: state.videoKeepOriginalBg,
      background_mode: state.studio.background_mode || "pure_white",
      custom_background_hex: state.studio.custom_background_hex || "#FFFFFF",
      preserve_floor_shadow: state.videoPreserveShadow
    };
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
    $("metaUsableFg").textContent = r.usable_native_width ? `${r.usable_native_width}×${r.usable_native_height}` : "—";
    $("metaNative4k").textContent = r.supports_4k_native ? "Native Ready" : "Blocked";
    $("metaFoldMech").textContent = (r.mechanical_motion_mode || "unsupported").replace(/_/g, " ");
    const m3dCount = (r.evidence && r.evidence.model_3d_count) || 0;
    $("meta3dCount").textContent = String(m3dCount);
    $("verify3dActionRow").hidden = m3dCount === 0;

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
    const models = (v.assets || []).filter((a) => a.media_type === "model_3d");

    $("sourcePhotoGrid").innerHTML = images.length
      ? images.map((a) => `
          <div class="asset-thumb ${state.activeAssetId === a.asset_id ? "active" : ""}" data-angle="${a.view_angle}" data-asset="${a.asset_id}" title="SHA-256: ${a.sha256 || "n/a"} | ${a.width || "?"}×${a.height || "?"}">
            <img src="/api/products/${encodeURIComponent(p.product_id)}/variants/${encodeURIComponent(v.variant_id)}/assets/${encodeURIComponent(a.asset_id)}/file" alt="${a.view_angle}" />
            <span>${a.view_angle} (${a.width || "?"}×${a.height || "?"})</span>
          </div>
        `).join("")
      : `<p class="helper-text">No verified source photographs attached.</p>`;

    $("sourceVideoList").innerHTML = videos.length
      ? videos.map((a) => `
          <button class="btn btn-xs ${state.activeVideoAssetId === a.asset_id ? "btn-primary" : "btn-secondary"}" data-video-asset="${a.asset_id}" style="width:100%;text-align:left;margin-bottom:4px">
            ${state.activeVideoAssetId === a.asset_id ? "▶ Active Video: " : "🎬 Recolour Video: "}${a.asset_id}
          </button>
        `).join("")
      : `<p class="helper-text">No source videos attached.</p>`;

    $("source3dList").innerHTML = models.length
      ? models.map((a) => `<div class="helper-text">3D Mesh: ${a.asset_id} (${a.path_or_url.split("/").pop()})</div>`).join("")
      : "";

    const angles = [...new Set(images.map((a) => a.view_angle))];
    if (!state.activeViewAngle || !angles.includes(state.activeViewAngle)) {
      state.activeViewAngle = angles[0] || null;
    }
    $("angleSwitcher").innerHTML = angles
      .map((ang) => `<button class="${!state.activeVideoAssetId && ang === state.activeViewAngle ? "active" : ""}" data-angle="${ang}">${ang.replace(/_/g, " ")}</button>`)
      .join("");

    $("sourcePhotoGrid").querySelectorAll(".asset-thumb").forEach((el) => {
      el.addEventListener("click", () => {
        state.activeVideoAssetId = null;
        state.activeViewAngle = el.dataset.angle;
        state.activeAssetId = el.dataset.asset;
        updateVideoModeUI();
        renderSourceAssets();
        refreshPreview(false);
      });
    });
    $("sourceVideoList").querySelectorAll("[data-video-asset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeVideoAssetId = btn.dataset.videoAsset;
        updateVideoModeUI();
        renderSourceAssets();
        refreshPreview(true);
      });
    });
    $("angleSwitcher").querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeVideoAssetId = null;
        state.activeViewAngle = btn.dataset.angle;
        updateVideoModeUI();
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
      btn.addEventListener("click", () => applyTempleColor(btn.dataset.hex, btn.dataset.id));
    });
  }

  async function loadPresetsForVariant() {
    const p = state.selectedProduct;
    const v = state.selectedVariant;
    if (!p || !v) return;
    const data = await api(`/api/presets?product_id=${encodeURIComponent(p.product_id)}&variant_id=${encodeURIComponent(v.variant_id)}`);
    state.evaluatedPresets = data.presets || [];
    const sel = $("presetSelect");
    sel.innerHTML = state.evaluatedPresets.map((ev) => `
      <option value="${ev.preset.preset_id}" ${ev.supported ? "" : "disabled"}>
        ${ev.preset.name}${ev.supported ? "" : " [Unsupported]"}
      </option>
    `).join("");
    const firstOk = state.evaluatedPresets.find((ev) => ev.supported);
    if (firstOk) sel.value = firstOk.preset.preset_id;
    updatePresetNote();
  }

  function updatePresetNote() {
    const id = $("presetSelect").value;
    const ev = state.evaluatedPresets.find((item) => item.preset.preset_id === id);
    $("presetNote").textContent = ev
      ? `${ev.preset.description} — ${ev.supported ? "Ready" : `Disabled: ${ev.reason}`}`
      : "";
  }

  function applySelectedPreset() {
    const id = $("presetSelect").value;
    const ev = state.evaluatedPresets.find((item) => item.preset.preset_id === id);
    if (!ev || !ev.supported) {
      showToast(ev ? ev.reason : "Preset unsupported for this product.", true);
      return;
    }
    const pr = ev.preset;
    state.motion_profile = pr.motion_profile;
    state.studio = { ...state.studio, ...pr.studio };
    state.output_config = { ...state.output_config, ...pr.output_spec };
    syncControlsFromState();
    updateMotionNote();
    refreshPreview(true);
    showToast(`Applied preset: ${pr.name}`);
  }

  function syncControlsFromState() {
    $("motionProfileSelect").value = state.motion_profile;
    $("bgModeSelect").value = state.studio.background_mode;
    $("bgCustomRow").hidden = state.studio.background_mode !== "custom";
    $("bgCustomHex").value = state.studio.custom_background_hex || "#FFFFFF";
    $("lightingModeSelect").value = state.studio.lighting_mode;
    $("lightingAngleRange").value = String(state.studio.lighting_angle_deg ?? 35);
    $("lightingAngleVal").textContent = `${state.studio.lighting_angle_deg ?? 35}°`;
    $("lightingIntensityRange").value = String(state.studio.lighting_intensity ?? 0.15);
    $("lightingIntensityVal").textContent = Number(state.studio.lighting_intensity ?? 0.15).toFixed(2);
    $("contactShadowRange").value = String(state.studio.contact_shadow_intensity ?? 0.28);
    $("floatingShadowRange").value = String(state.studio.floating_shadow_intensity ?? 0.22);
    $("reflectionRange").value = String(state.studio.reflection_intensity ?? 0.14);
    $("cameraDistanceRange").value = String(state.studio.camera_distance ?? 1.0);
    $("focalLengthRange").value = String(state.studio.camera_focal_length_mm ?? 85);
    if (state.output_config) {
      $("outputResolution").value = state.output_config.resolution || "1080p";
      $("outputAspect").value = state.output_config.aspect_ratio || "16:9";
      $("outputFps").value = String(state.output_config.fps || 30);
      $("outputDuration").value = String(state.output_config.duration_seconds || 4);
      $("outputFormat").value = state.output_config.format || "mp4";
    }
  }

  function renderMotionProfiles() {
    const list = (state.readiness && state.readiness.motion_eligibility) || [];
    const sel = $("motionProfileSelect");
    sel.innerHTML = list.map((m) => `
      <option value="${m.profile}" ${m.supported ? "" : "disabled"}>
        ${m.profile.replace(/_/g, " ")}${m.motion_mode_disclosure ? ` (${m.motion_mode_disclosure})` : ""}${m.supported ? "" : " [Blocked]"}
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

  function applyFrameState() {
    const enabled = $("frameColorEnabled").checked;
    const hex = ($("frameHexInput").value || $("frameColorPicker").value).toUpperCase();
    const mat = $("frameMaterialSelect").value;
    state.frame_colors.front_frame = {
      ...state.frame_colors.front_frame,
      enabled,
      hex_code: enabled && /^#[0-9A-F]{6}$/.test(hex) ? hex : null,
      material_mode: mat
    };
    const linked = $("bridgeLinkedCheck").checked;
    state.frame_colors.bridge_linked_to_frame = linked;
    $("bridgeCustomRow").hidden = linked;
    if (!linked) {
      const bHex = ($("bridgeHexInput").value || $("bridgeColorPicker").value).toUpperCase();
      state.frame_colors.bridge = {
        ...state.frame_colors.bridge,
        enabled: true,
        hex_code: /^#[0-9A-F]{6}$/.test(bHex) ? bHex : null,
        material_mode: mat
      };
    } else {
      state.frame_colors.bridge.enabled = false;
    }
    refreshPreview();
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
    if (state.activeVideoAssetId) {
      try {
        const p = state.selectedProduct.product_id;
        const v = state.selectedVariant.variant_id;
        const a = state.activeVideoAssetId;
        const res = await api(`/api/products/${encodeURIComponent(p)}/variants/${encodeURIComponent(v)}/assets/${encodeURIComponent(a)}/video/preview`, {
          method: "POST",
          body: JSON.stringify({
            config: buildVideoRecolorConfig(),
            progress: state.progress,
            max_width: 720
          })
        });
        state.lastVideoMaskOverlayB64 = res.mask_overlay_png_base64;
        $("previewAfterImg").src = `data:image/png;base64,${res.customized_png_base64}`;
        $("previewBeforeImg").src = `data:image/png;base64,${res.original_png_base64}`;
        $("stageEmpty").hidden = true;
        $("stageViewport").hidden = false;
        if (state.maskInspectEnabled) updateMaskOverlay();
      } catch (err) {
        showToast(err.message, true);
      }
      return;
    }
    if (!state.readiness || state.readiness.supported_level === "insufficient") {
      $("stageEmpty").hidden = false;
      $("stageViewport").hidden = true;
      return;
    }
    try {
      const payload = {
        product_id: state.selectedProduct.product_id,
        variant_id: state.selectedVariant.variant_id,
        frame_colors: state.frame_colors,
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
      if (state.maskInspectEnabled) updateMaskOverlay();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function updateMaskOverlay() {
    if (state.activeVideoAssetId && state.lastVideoMaskOverlayB64) {
      $("maskOverlayImg").src = `data:image/png;base64,${state.lastVideoMaskOverlayB64}`;
      return;
    }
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
      mode: "production",
      still_progress: state.progress
    };
    state.output_config = outputCfg;

    if (state.selectedDraft) {
      const updated = await api(`/api/drafts/${encodeURIComponent(state.selectedDraft.draft_id)}`, {
        method: "PUT",
        body: JSON.stringify({
          frame_colors: state.frame_colors,
          temple_colors: state.temple_colors,
          lens_colors: state.lens_colors,
          studio: state.studio,
          motion_profile: state.motion_profile,
          output_config: outputCfg
        })
      });
      state.selectedDraft = updated;
      setWorkflowState(`Draft v${updated.version}`, "badge-subtle");
      return updated;
    }

    const created = await api("/api/drafts", {
      method: "POST",
      body: JSON.stringify({
        name: `${p.name} — ${v.name} (${state.motion_profile})`,
        collection_id: state.selectedCollection.collection_id,
        product_id: p.product_id,
        variant_id: v.variant_id,
        frame_colors: state.frame_colors,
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
    setWorkflowState(`Draft v${created.version}`, "badge-subtle");
    return created;
  }

  async function submitRender(mode) {
    try {
      if (state.activeVideoAssetId) {
        const p = state.selectedProduct.product_id;
        const v = state.selectedVariant.variant_id;
        const a = state.activeVideoAssetId;
        const fmt = $("outputFormat").value === "webm_alpha" ? "webm_alpha" : "mp4";
        const job = await api(`/api/products/${encodeURIComponent(p)}/variants/${encodeURIComponent(v)}/assets/${encodeURIComponent(a)}/video/render`, {
          method: "POST",
          body: JSON.stringify({
            config: buildVideoRecolorConfig(),
            mode,
            output_format: fmt,
            max_output_long_side: mode === "preview" ? 720 : null
          })
        });
        state.activeJobId = job.job_id;
        $("activeJobBanner").hidden = false;
        setWorkflowState("Recolouring Video", "badge-warn");
        pollActiveJob();
        showToast(`Started source-video ${mode} render ${job.job_id}`);
        return;
      }
      const draft = await ensureDraftSaved();
      const job = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({ draft_id: draft.draft_id, mode })
      });
      state.activeJobId = job.job_id;
      $("activeJobBanner").hidden = false;
      setWorkflowState("Rendering", "badge-warn");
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
          setWorkflowState("Screened · Awaiting Review", "badge-warn");
          showToast(`Render ${job.job_id} complete & screened — ready for human review.`);
        } else if (job.status === "failed") {
          setWorkflowState("Render Failed", "badge-fail");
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
    const fmt = job.output ? job.output.format : "";
    const isVideo = fmt === "mp4" || fmt === "webm_alpha";
    const isStill = fmt === "still_png" || fmt === "still_jpg";

    const checksHtml = screening
      ? screening.checks.map((c) => `
          <div class="check-row">
            <span><strong>${c.check_name}</strong>: ${c.message}</span>
            <span class="badge ${c.status === "pass" ? "badge-ok" : c.status === "fail" ? "badge-fail" : "badge-warn"}">${c.status}</span>
          </div>
        `).join("")
      : `<p class="helper-text">No screening report available yet.</p>`;

    const limsHtml = (job.output && job.output.rendering_limitations && job.output.rendering_limitations.length)
      ? `<div class="warning-list">${job.output.rendering_limitations.map((l) => `<div>• ${l}</div>`).join("")}</div>`
      : "";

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
          · Level: ${job.output.reconstruction_level || "—"} · Mech: ${job.output.mechanical_motion_mode || "—"} · ${job.output.render_duration_seconds}s / ${job.output.peak_rss_mb} MB RSS
        </div>
        ${limsHtml}
        <div class="review-compare">
          <div>
            <div class="row-between" style="margin-bottom:6px">
              <label>Rendered Output</label>
              <a class="btn btn-xs btn-secondary" id="btnDownloadJobMedia" href="/api/jobs/${encodeURIComponent(job.job_id)}/media?download=1" download>Download Output</a>
            </div>
            ${isVideo ? `<video controls loop src="/api/jobs/${encodeURIComponent(job.job_id)}/media"></video>`
              : isStill ? `<img src="/api/jobs/${encodeURIComponent(job.job_id)}/media" alt="Still export" />`
              : `<a href="/api/jobs/${encodeURIComponent(job.job_id)}/media?download=1" download>Download PNG Sequence ZIP</a>`}
          </div>
          <div>
            <label>Frame-by-Frame Inspection (<span id="revFrameIdx">0</span>/${Math.max(0, job.output.frame_count - 1)})</label>
            <img id="revFrameImg" src="/api/jobs/${encodeURIComponent(job.job_id)}/frames/0" alt="Frame 0" />
            <input type="range" id="revFrameScrub" min="0" max="${Math.max(0, job.output.frame_count - 1)}" value="0" />
          </div>
        </div>
      ` : ""}
      <div>
        <h4>Independent Product Fidelity Screening (${screening ? screening.overall_status : "pending"})</h4>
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
          if (btn.dataset.rev === "approve") setWorkflowState("Approved", "badge-ok");
          if (btn.dataset.rev === "reject") setWorkflowState("Rejected", "badge-fail");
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
      state.frame_colors = d.frame_colors || state.frame_colors;
      state.temple_colors = d.temple_colors;
      state.lens_colors = d.lens_colors;
      state.studio = d.studio;
      state.motion_profile = d.motion_profile;
      state.output_config = d.output_config || state.output_config;
      syncControlsFromState();
      setWorkflowState(`Draft v${d.version}`, "badge-subtle");
      refreshPreview();
    });

    // Import & Export Product Package
    const openImport = () => { $("importModal").hidden = false; };
    $("btnOpenImportModal").addEventListener("click", openImport);
    $("btnEmptyImport").addEventListener("click", openImport);
    $("btnCloseImportModal").addEventListener("click", () => { $("importModal").hidden = true; });
    $("btnRunFolderImport").addEventListener("click", async () => {
      try {
        const res = await api("/api/catalog/import/folder", {
          method: "POST",
          body: JSON.stringify({
            source_folder: $("impFolderPath").value.trim(),
            brand_name: $("impBrand").value.trim(),
            collection_name: $("impCollection").value.trim() || "Imported Eyewear",
            product_name: $("impProduct").value.trim() || null,
            variant_name: $("impVariant").value.trim() || "Default",
            is_foldable: $("impFoldable").checked
          })
        });
        $("importModal").hidden = true;
        showToast(`Imported ${res.package.product.name} (${res.readiness.supported_level})`);
        await loadCollections();
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("btnRunZipImport").addEventListener("click", async () => {
      const f = $("impPackageZipFile").files[0];
      if (!f) { showToast("Select a .zip product package first.", true); return; }
      const fd = new FormData();
      fd.append("file", f);
      try {
        const res = await api("/api/catalog/import/package", { method: "POST", body: fd });
        $("importModal").hidden = true;
        showToast(`Imported package ${res.package.product.name}`);
        await loadCollections();
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("btnRunVideoImport").addEventListener("click", async () => {
      const f = $("impSourceVideoFile").files[0];
      if (!f) { showToast("Select an .mp4/.mov eyewear video first.", true); return; }
      const fd = new FormData();
      fd.append("file", f);
      fd.append("brand_name", $("impBrand").value.trim() || "A&P");
      fd.append("collection_name", $("impCollection").value.trim() || "Source Video Studio");
      fd.append("product_name", $("impProduct").value.trim() || "");
      fd.append("variant_name", $("impVariant").value.trim() || "Master Video");
      fd.append("is_foldable", String($("impFoldable").checked));
      try {
        const res = await api("/api/catalog/import/video", { method: "POST", body: fd });
        $("importModal").hidden = true;
        showToast(`Imported source video '${res.package.product.name}' — ready to recolour!`);
        await loadCollections();
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("btnExportPackage").addEventListener("click", () => {
      if (!state.selectedProduct || !state.selectedVariant) return;
      window.location.href = `/api/products/${encodeURIComponent(state.selectedProduct.product_id)}/variants/${encodeURIComponent(state.selectedVariant.variant_id)}/export-package`;
    });
    $("btnVerify3dModel").addEventListener("click", async () => {
      if (!state.selectedProduct || !state.selectedVariant) return;
      try {
        const res = await api(`/api/products/${encodeURIComponent(state.selectedProduct.product_id)}/variants/${encodeURIComponent(state.selectedVariant.variant_id)}/verify-3d`, { method: "POST" });
        const r = res.receipt;
        showToast(r.verified ? `3D Verified (mean IoU ${r.mean_silhouette_iou})` : `3D Verification Failed: ${(r.failure_reasons || []).join("; ")}`, !r.verified);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Diagnostics Modal
    $("btnDiagnostics").addEventListener("click", async () => {
      $("diagModal").hidden = false;
      $("diagOutput").textContent = "Probing local environment & 3D renderers…";
      try {
        const d = await api("/api/diagnostics");
        $("diagOutput").textContent = JSON.stringify(d, null, 2);
      } catch (err) {
        $("diagOutput").textContent = err.message;
      }
    });
    $("btnCloseDiagModal").addEventListener("click", () => { $("diagModal").hidden = true; });

    // Presets
    $("presetSelect").addEventListener("change", updatePresetNote);
    $("btnApplyPreset").addEventListener("click", applySelectedPreset);
    $("btnSavePreset").addEventListener("click", async () => {
      const name = prompt("New portable preset name:");
      if (!name) return;
      try {
        await api("/api/presets", {
          method: "POST",
          body: JSON.stringify({
            name,
            description: "Operator custom reusable production preset",
            motion_profile: state.motion_profile,
            studio: state.studio,
            output_spec: state.output_config
          })
        });
        await loadPresetsForVariant();
        showToast(`Saved preset '${name}'`);
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("btnDuplicatePreset").addEventListener("click", async () => {
      const id = $("presetSelect").value;
      if (!id) return;
      await api(`/api/presets/${encodeURIComponent(id)}/duplicate`, { method: "POST" });
      await loadPresetsForVariant();
      showToast("Duplicated preset.");
    });
    $("btnExportPreset").addEventListener("click", () => {
      const id = $("presetSelect").value;
      if (id) window.location.href = `/api/presets/${encodeURIComponent(id)}/export`;
    });
    $("importPresetFile").addEventListener("change", async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        const parsed = JSON.parse(await f.text());
        await api("/api/presets/import", { method: "POST", body: JSON.stringify(parsed) });
        await loadPresetsForVariant();
        showToast("Imported portable preset.");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Front Frame & Bridge controls
    $("frameColorEnabled").addEventListener("change", applyFrameState);
    $("frameColorPicker").addEventListener("input", (e) => {
      $("frameHexInput").value = e.target.value.toUpperCase();
      $("frameColorEnabled").checked = true;
      applyFrameState();
    });
    $("frameHexInput").addEventListener("change", applyFrameState);
    $("frameMaterialSelect").addEventListener("change", applyFrameState);
    $("bridgeLinkedCheck").addEventListener("change", applyFrameState);
    $("protectHardwareCheck").addEventListener("change", (e) => {
      state.protectMetallicHardware = e.target.checked;
      refreshPreview();
    });
    $("keepVideoBgCheck").addEventListener("change", (e) => {
      state.videoKeepOriginalBg = e.target.checked;
      refreshPreview();
    });
    $("videoShadowPreserveRange").addEventListener("change", (e) => {
      state.videoPreserveShadow = parseFloat(e.target.value);
      $("videoShadowPreserveVal").textContent = `${Math.round(state.videoPreserveShadow * 100)}%`;
      refreshPreview();
    });
    $("bridgeColorPicker").addEventListener("input", (e) => {
      $("bridgeHexInput").value = e.target.value.toUpperCase();
      applyFrameState();
    });
    $("bridgeHexInput").addEventListener("change", applyFrameState);
    $("btnRestoreFrame").addEventListener("click", () => {
      $("frameColorEnabled").checked = false;
      $("bridgeLinkedCheck").checked = true;
      state.frame_colors.front_frame.enabled = false;
      state.frame_colors.bridge.enabled = false;
      applyFrameState();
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
    $("lightingAngleRange").addEventListener("change", (e) => {
      state.studio.lighting_angle_deg = parseFloat(e.target.value);
      $("lightingAngleVal").textContent = `${e.target.value}°`;
      refreshPreview();
    });
    $("lightingIntensityRange").addEventListener("change", (e) => {
      state.studio.lighting_intensity = parseFloat(e.target.value);
      $("lightingIntensityVal").textContent = Number(e.target.value).toFixed(2);
      refreshPreview();
    });
    $("contactShadowRange").addEventListener("change", (e) => { state.studio.contact_shadow_intensity = parseFloat(e.target.value); refreshPreview(); });
    $("floatingShadowRange").addEventListener("change", (e) => { state.studio.floating_shadow_intensity = parseFloat(e.target.value); refreshPreview(); });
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
      state.frame_colors.front_frame.enabled = false;
      state.frame_colors.bridge.enabled = false;
      $("frameColorEnabled").checked = false;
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
