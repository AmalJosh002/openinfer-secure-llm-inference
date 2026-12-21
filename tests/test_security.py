import pytest
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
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
def test_unapproved_model_is_rejected(client, monkeypatch):

    def unexpected_client(*args, **kwargs):
        raise AssertionError(
            "Ollama must not be called for an unapproved model"
        )

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        unexpected_client
    )

    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "prompt": "Test model restriction",
            "model": "unapproved-model"
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Requested model is not allowed"
    )
def test_metrics_without_api_key_returns_401(client):
    response = client.get("/metrics")
    assert response.status_code == 401


def test_metrics_with_valid_api_key_returns_200(client):
    response = client.get(
        "/metrics",
        headers={"X-API-Key": "test-secret-key"}
    )

    assert response.status_code == 200
    assert "openinfer_requests_total" in response.text
def test_oversized_prompt_returns_422(client):
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "A" * 4001}
    )

    assert response.status_code == 422


def test_non_string_prompt_returns_422(client):
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": 12345}
    )

    assert response.status_code == 422


def test_malformed_json_returns_422(client):
    response = client.post(
        "/v1/generate",
        headers={
            "X-API-Key": "test-secret-key",
            "Content-Type": "application/json"
        },
        content='{"prompt": '
    )

    assert response.status_code == 422


def test_empty_model_name_returns_422(client):
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "prompt": "Test model validation",
            "model": ""
        }
    )

    assert response.status_code == 422



def test_concurrent_requests_respect_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    headers = {"X-API-Key": "test-secret-key"}
    payload = {"prompt": "Concurrent rate limit test"}

    def send_request(_):
        response = client.post(
            "/v1/generate",
            headers=headers,
            json=payload
        )
        return response.status_code

    with ThreadPoolExecutor(max_workers=10) as executor:
        statuses = list(executor.map(send_request, range(10)))

    assert statuses.count(200) == 5
    assert statuses.count(429) == 5


def test_oversized_http_body_returns_413(client):
    response = client.post(
        "/v1/generate",
        content=b"x" * 17000,
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Request body too large"


def test_security_headers_are_present(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"
    assert "default-src" in response.headers["content-security-policy"]
    assert "permissions-policy" in response.headers


def test_ollama_http_error_returns_502(client, monkeypatch):
    import httpx

    class FailingAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            request = httpx.Request(
                "POST",
                "http://127.0.0.1:11434/api/generate"
            )
            response = httpx.Response(500, request=request)
            response.raise_for_status()

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        FailingAsyncClient
    )

    failures_before = main.FAILED_REQUESTS_BY_REASON.labels(reason="http_error")._value.get()

    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "Test"}
    )

    assert response.status_code == 502
    failures_after = main.FAILED_REQUESTS_BY_REASON.labels(reason="http_error")._value.get()
    assert failures_after == failures_before + 1
    assert response.json()["detail"] == "Ollama returned an error"


def test_ollama_connection_error_returns_503(client, monkeypatch):
    import httpx

    class FailingAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            raise httpx.ConnectError(
                "Connection refused"
            )

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        FailingAsyncClient
    )

    failures_before = main.FAILED_REQUESTS_BY_REASON.labels(reason="connection_error")._value.get()

    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "Test"}
    )

    assert response.status_code == 503
    failures_after = main.FAILED_REQUESTS_BY_REASON.labels(reason="connection_error")._value.get()
    assert failures_after == failures_before + 1
    assert response.json()["detail"] == "Cannot connect to Ollama"


@pytest.mark.parametrize("bad_payload", [
    "__MALFORMED_JSON__",
    None,
    [],
    {"response": "Hello", "done": True},
    {"model": "qwen2.5:0.5b", "done": True},
    {"model": "qwen2.5:0.5b", "response": "Hello"},
    {"model": "qwen2.5:0.5b", "response": 123, "done": True},
    {"model": "qwen2.5:0.5b", "response": "Hello", "done": "true"},
    {
        "model": "qwen2.5:0.5b",
        "response": "Hello",
        "done": True,
        "eval_count": -1
    },
    {
        "model": "qwen2.5:0.5b",
        "response": "Hello",
        "done": True,
        "eval_duration": 1.5
    },
    {
        "model": "qwen2.5:0.5b",
        "response": "Hello",
        "done": True,
        "eval_count": True
    }
])
def test_invalid_ollama_responses_return_502(
    client, monkeypatch, bad_payload
):
    class BadResponse:
        def raise_for_status(self):
            pass

        def json(self):
            if bad_payload == "__MALFORMED_JSON__":
                raise ValueError("Invalid JSON")

            return bad_payload

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            return BadResponse()

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        FakeAsyncClient
    )

    failures_before = main.FAILED_REQUESTS_BY_REASON.labels(reason="invalid_response")._value.get()

    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "Test malformed response"}
    )

    assert response.status_code == 502
    failures_after = main.FAILED_REQUESTS_BY_REASON.labels(reason="invalid_response")._value.get()
    assert failures_after == failures_before + 1
    assert response.json()["detail"] == (
        "Ollama returned an invalid response"
    )


def test_ollama_timeout_returns_504(client, monkeypatch):
    import httpx

    class TimeoutAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("Inference timed out")

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        TimeoutAsyncClient
    )

    failures_before = main.FAILED_REQUESTS_BY_REASON.labels(reason="timeout")._value.get()

    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "Test timeout"}
    )

    assert response.status_code == 504
    failures_after = main.FAILED_REQUESTS_BY_REASON.labels(reason="timeout")._value.get()
    assert failures_after == failures_before + 1
    assert response.json()["detail"] == "Ollama inference timed out"

def test_concurrent_inference_limit(client, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    monkeypatch.setattr(main, "MAX_CONCURRENT_INFERENCES", 1)

    class SlowAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            started.set()
            completed = await asyncio.to_thread(
                release.wait,
                timeout=5
            )
            assert completed, "Timed out waiting to release inference"
            return FakeResponse()

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        SlowAsyncClient
    )

    headers = {"X-API-Key": "test-secret-key"}
    payload = {"prompt": "Concurrency test"}

    with ThreadPoolExecutor(max_workers=1) as executor:
        first_request = executor.submit(
            client.post,
            "/v1/generate",
            headers=headers,
            json=payload
        )

        assert started.wait(timeout=5), "First inference did not start"

        second_response = client.post(
            "/v1/generate",
            headers=headers,
            json=payload
        )

        assert second_response.status_code == 503

        release.set()
        first_response = first_request.result(timeout=10)

    assert first_response.status_code == 200
    assert main.active_inferences == 0



def test_concurrency_slot_released_after_timeout(client, monkeypatch):
    import httpx

    monkeypatch.setattr(main, "MAX_CONCURRENT_INFERENCES", 1)

    class TimeoutAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("Simulated timeout")

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        TimeoutAsyncClient
    )

    headers = {"X-API-Key": "test-secret-key"}

    failed_response = client.post(
        "/v1/generate",
        headers=headers,
        json={"prompt": "Simulate timeout"}
    )

    assert failed_response.status_code == 504
    assert main.active_inferences == 0

    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    recovery_response = client.post(
        "/v1/generate",
        headers=headers,
        json={"prompt": "Recovery test"}
    )

    assert recovery_response.status_code == 200
    assert main.active_inferences == 0


def test_health_returns_healthy_when_ollama_is_available(
    client, monkeypatch
):
    class HealthyAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        HealthyAsyncClient
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "ollama": "connected"
    }


def test_health_detects_ollama_failure_and_recovers(
    client, monkeypatch
):
    import httpx

    class UnavailableAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, *args, **kwargs):
            raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        UnavailableAsyncClient
    )

    failed_response = client.get("/health")

    assert failed_response.status_code == 503
    assert failed_response.json()["detail"] == "Ollama is unavailable"

    class RecoveredAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        RecoveredAsyncClient
    )

    recovered_response = client.get("/health")

    assert recovered_response.status_code == 200
    assert recovered_response.json()["status"] == "healthy"

def test_unexpected_inference_error_returns_500_and_releases_slot(
    monkeypatch
):
    monkeypatch.setattr(main, "API_KEY", "test-secret-key")
    main.request_history.clear()

    class UnexpectedAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            raise RuntimeError("Unexpected internal failure")

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        UnexpectedAsyncClient
    )

    failed_before = main.REQUESTS_FAILED._value.get()
    internal_before = (
        main.FAILED_REQUESTS_BY_REASON
        .labels(reason="internal_error")
        ._value.get()
    )
    active_before = main.ACTIVE_INFERENCES._value.get()

    with TestClient(
        main.app,
        raise_server_exceptions=False
    ) as test_client:
        response = test_client.post(
            "/v1/generate",
            headers={"X-API-Key": "test-secret-key"},
            json={"prompt": "Test unexpected error"}
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal inference error"
    assert main.REQUESTS_FAILED._value.get() == failed_before + 1
    assert (
        main.FAILED_REQUESTS_BY_REASON
        .labels(reason="internal_error")
        ._value.get()
        == internal_before + 1
    )
    assert main.active_inferences == 0
    assert main.ACTIVE_INFERENCES._value.get() == active_before
