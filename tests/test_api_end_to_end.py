"""End-to-end API and Administrative UI integration tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from eyewear_video_builder.api.app import create_app


def test_full_api_workflow_from_catalog_to_preview_render_screening_and_approval(fixture_env):
    client: TestClient = fixture_env["client"]
    state = fixture_env["state"]

    # 1. Health & Admin UI served cleanly
    assert client.get("/api/health").json()["ffmpeg_available"] is True
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "EYEWEAR VIDEO BUILDER" in ui_resp.text

    # 2. Dynamic catalog discovery
    cols = client.get("/api/collections").json()["collections"]
    assert cols[0]["collection_id"] == "col_foldables_fixture"
    prods = client.get("/api/collections/col_foldables_fixture/products").json()["products"]
    assert len(prods) == 2
    readiness = client.get("/api/products/prod_fold_alpha/variants/var_alpha_obsidian/readiness").json()
    assert readiness["supported_level"] == "level_b_multiview"
    assert readiness["folding_kinematics_verified"] is True

    # 3. Interactive live preview with before/after frames
    prev = client.post(
        "/api/preview/frame",
        json={
            "product_id": "prod_fold_alpha",
            "variant_id": "var_alpha_obsidian",
            "temple_colors": {"linked": True, "left": {"enabled": True, "hex_code": "#1E4B7A"}},
            "lens_colors": {"linked": True, "left": {"preset": "brown_tinted", "tint_intensity": 0.6, "light_transmission": 0.3}},
            "motion_profile": "straight_front_reveal",
            "progress": 0.5,
            "width": 640,
            "height": 360,
        },
    )
    assert prev.status_code == 200
    body = prev.json()
    assert len(body["customized_png_base64"]) > 500
    assert len(body["original_png_base64"]) > 500
    assert body["customized_png_base64"] != body["original_png_base64"]

    # 4. Mask overlay PNG & manual refinement API
    ov = client.get("/api/products/prod_fold_alpha/variants/var_alpha_obsidian/assets/ast_alpha_front/masks/overlay")
    assert ov.status_code == 200 and ov.headers["content-type"] == "image/png"

    # 5. Save, duplicate, and update non-destructive draft
    drf = client.post(
        "/api/drafts",
        json={
            "name": "Cobalt & Brown Reveal",
            "collection_id": "col_foldables_fixture",
            "product_id": "prod_fold_alpha",
            "variant_id": "var_alpha_obsidian",
            "temple_colors": {"linked": True, "left": {"enabled": True, "hex_code": "#1E4B7A"}},
            "lens_colors": {"linked": True, "left": {"preset": "brown_tinted", "tint_intensity": 0.6, "light_transmission": 0.3}},
            "motion_profile": "straight_front_reveal",
            "output_config": {"resolution": "720p", "aspect_ratio": "16:9", "fps": 24, "duration_seconds": 1.0, "format": "mp4"},
        },
    ).json()
    dup = client.post(f"/api/drafts/{drf['draft_id']}/duplicate").json()
    assert dup["draft_id"] != drf["draft_id"]

    # 6. Submit async render job, wait, inspect media & frame-by-frame PNG, inspect screening, approve
    job_res = client.post(
        "/api/jobs",
        headers={"Idempotency-Key": "api-e2e-001"},
        json={"draft_id": drf["draft_id"], "mode": "production"},
    )
    assert job_res.status_code == 200
    job_id = job_res.json()["job_id"]
    state.job_manager.wait_for_job(job_id, timeout=60.0)

    job_done = client.get(f"/api/jobs/{job_id}").json()
    assert job_done["status"] == "awaiting_review"
    assert job_done["output"]["codec"] == "h264"

    media_resp = client.get(f"/api/jobs/{job_id}/media")
    assert media_resp.status_code == 200 and media_resp.headers["content-type"] == "video/mp4"
    frame_resp = client.get(f"/api/jobs/{job_id}/frames/0")
    assert frame_resp.status_code == 200 and frame_resp.headers["content-type"] == "image/png"

    scr = client.get(f"/api/jobs/{job_id}/screening").json()
    assert scr["overall_status"] == "passed"

    rev = client.post(
        f"/api/jobs/{job_id}/review",
        json={
            "action": "approve",
            "reviewer_id": "qa-lead",
            "notes": "Approved after frame inspection.",
            "expected_product_id": "prod_fold_alpha",
            "expected_variant_id": "var_alpha_obsidian",
        },
    )
    assert rev.status_code == 200
    assert rev.json()["job"]["eligible_for_storefront"] is True

    elig = client.get(
        f"/api/jobs/{job_id}/storefront-eligibility",
        params={"product_id": "prod_fold_alpha", "variant_id": "var_alpha_obsidian"},
    )
    assert elig.status_code == 200 and elig.json()["eligible"] is True


def test_operator_token_authentication_blocks_unauthorized_requests(fixture_env):
    settings = fixture_env["settings"]
    secured_settings = type(settings)(
        **{**settings.__dict__, "operator_api_token": "super-secret-admin-token"}
    )
    secured_app = create_app(settings=secured_settings)
    try:
        c = TestClient(secured_app)
        assert c.get("/api/collections").status_code == 401
        assert c.get("/api/collections", headers={"Authorization": "Bearer wrong"}).status_code == 403
        assert c.get("/api/collections", headers={"Authorization": "Bearer super-secret-admin-token"}).status_code == 200
    finally:
        secured_app.state.builder.job_manager.shutdown(wait=True)
        secured_app.state.builder.repo.close()
