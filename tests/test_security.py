import pytest
from fastapi.testclient import TestClient

from backend import main


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "model": "qwen2.5:0.5b",
            "response": "Mocked response",
            "done": True
        }


class FakeAsyncClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, *args, **kwargs):
        return FakeResponse()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "test-secret-key")
    main.request_history.clear()

    with TestClient(main.app) as test_client:
        yield test_client


def test_missing_api_key_returns_401(client):
    response = client.post(
        "/v1/generate",
        json={"prompt": "Hello"}
    )
    assert response.status_code == 401


def test_invalid_api_key_returns_401(client):
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "wrong-key"},
        json={"prompt": "Hello"}
    )
    assert response.status_code == 401


def test_empty_prompt_returns_422(client):
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": ""}
    )
    assert response.status_code == 422


def test_valid_request_returns_200(client, monkeypatch):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "Hello"}
    )

    assert response.status_code == 200
    assert response.json()["response"] == "Mocked response"


def test_rate_limit_blocks_sixth_request(client, monkeypatch):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    headers = {"X-API-Key": "test-secret-key"}
    payload = {"prompt": "Test rate limit"}

    statuses = []

    for _ in range(6):
        response = client.post(
            "/v1/generate",
            headers=headers,
            json=payload
        )
        statuses.append(response.status_code)

    assert statuses == [200, 200, 200, 200, 200, 429]
