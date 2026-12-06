"""Shared pytest fixtures for the A&P Eyewear Video Builder test suite."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from eyewear_video_builder.api.app import create_app
from eyewear_video_builder.config import BuilderSettings
from tests.fixtures.synthetic_eyewear_fixture import build_test_catalog


@pytest.fixture()
def fixture_env(tmp_path: Path):
    catalog_root = tmp_path / "catalog"
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    build_test_catalog(catalog_root)

    settings = BuilderSettings(
        catalog_mode="filesystem",
        catalog_root=catalog_root,
        ap_backend_url=None,
        ap_backend_token=None,
        data_dir=data_dir,
        output_dir=output_dir,
        db_path=data_dir / "builder.db",
        job_signing_secret="test-signing-secret-xyz",
        operator_api_token=None,
        max_workers=2,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
    )
    app = create_app(settings=settings)
    yield {
        "tmp_path": tmp_path,
        "catalog_root": catalog_root,
        "settings": settings,
        "app": app,
        "state": app.state.builder,
        "client": TestClient(app),
    }
    app.state.builder.job_manager.shutdown(wait=True)
    app.state.builder.repo.close()
