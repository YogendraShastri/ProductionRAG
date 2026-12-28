import pytest
from pydantic import ValidationError

from app.config import Settings

PROD_BASE = {
    "QDRANT_CLUSTER_ENDPOINT": "https://example.invalid",
    "QDRANT_API_KEY": "k",
}


def _settings(monkeypatch, **env):
    for key in ("APP_ENV", "APP_API_KEY", "CHAT_DATABASE_URL"):
        monkeypatch.delenv(key, raising=False)
    for k, v in {**PROD_BASE, **env}.items():
        monkeypatch.setenv(k, v)
    return Settings(_env_file=None)


def test_development_allows_missing_key_and_history(monkeypatch):
    s = _settings(monkeypatch)
    assert s.app_env == "development"
    assert s.app_api_key is None


def test_production_requires_api_key(monkeypatch):
    with pytest.raises(ValidationError, match="APP_API_KEY"):
        _settings(monkeypatch, APP_ENV="production",
                  CHAT_DATABASE_URL="postgresql://u:p@h/db")


def test_production_requires_postgres_history(monkeypatch):
    with pytest.raises(ValidationError, match="CHAT_DATABASE_URL"):
        _settings(monkeypatch, APP_ENV="production", APP_API_KEY="secret")


def test_production_with_key_and_db_starts(monkeypatch):
    s = _settings(monkeypatch, APP_ENV="production", APP_API_KEY="secret",
                  CHAT_DATABASE_URL="postgresql://u:p@h/db")
    assert s.app_api_key.get_secret_value() == "secret"


def test_api_routes_reject_missing_or_wrong_key(monkeypatch):
    pytest.importorskip("fastapi.testclient")
    from fastapi import Depends, FastAPI
    from fastapi.testclient import TestClient
    import app.main as main

    main.settings = _settings(monkeypatch, APP_ENV="production", APP_API_KEY="secret",
                              CHAT_DATABASE_URL="postgresql://u:p@h/db")
    probe = FastAPI()
    probe.get("/probe", dependencies=[Depends(main.require_api_key)])(lambda: {"ok": True})
    client = TestClient(probe)

    assert client.get("/probe").status_code == 401
    assert client.get("/probe", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/probe", headers={"X-API-Key": "secret"}).status_code == 200
