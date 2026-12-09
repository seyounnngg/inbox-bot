import pytest
from fastapi.testclient import TestClient

from inbox.app import create_app

STRONG = "a" * 64


@pytest.fixture
def env(monkeypatch, tmp_path):
    for key in ("TELEGRAM_BOT_TOKEN", "ALLOWED_CHAT_ID", "OLLAMA_URL", "OLLAMA_MODEL", "WEB_PASSWORD", "API_TOKEN", "TIMEZONE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return monkeypatch


def post(client, token, text="내일 3시 치과"):
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    return client.post("/api/capture", json={"text": text}, headers=headers)


def test_capture_is_off_without_token(env):
    with TestClient(create_app()) as client:
        assert post(client, "").status_code == 404


def test_capture_is_off_with_weak_token(env):
    env.setenv("API_TOKEN", "short-token")
    with TestClient(create_app()) as client:
        assert post(client, "short-token").status_code == 404


def test_capture_requires_the_exact_token(env):
    env.setenv("API_TOKEN", STRONG)
    with TestClient(create_app()) as client:
        assert post(client, None).status_code == 401
        assert post(client, STRONG[:-1] + "b").status_code == 401
        assert post(client, STRONG).status_code == 503  # right token; bot not configured in this test


def test_healthz_reports_timezone_defaults(env):
    with TestClient(create_app()) as client:
        body = client.get("/healthz").json()
        assert body["status"] == "ok" and body["bot"] is False


def test_default_timezone_is_seoul(env):
    from inbox.config import load_settings

    assert load_settings().tz.key == "Asia/Seoul"


def test_web_requires_password(env):
    with TestClient(create_app()) as client:
        assert client.get("/").status_code == 404
    env.setenv("WEB_PASSWORD", "pw")
    with TestClient(create_app()) as client:
        assert client.get("/").status_code == 401
        assert client.get("/", auth=("admin", "pw")).status_code == 200
