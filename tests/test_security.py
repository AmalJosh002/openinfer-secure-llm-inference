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


def test_oversized_stream_without_content_length_returns_413():
    async def run_test():
        downstream_called = False
        sent_messages = []
        chunks = [
            {
                "type": "http.request",
                "body": b"x" * (main.MAX_REQUEST_BODY_BYTES + 1),
                "more_body": False
            }
        ]

        async def receive():
            return chunks.pop(0)

        async def send(message):
            sent_messages.append(message)

        async def downstream(scope, receive, send):
            nonlocal downstream_called
            downstream_called = True

        middleware = main.RequestSizeLimitMiddleware(
            downstream,
            max_body_size=main.MAX_REQUEST_BODY_BYTES
        )

        scope = {
            "type": "http",
            "method": "POST",
            "headers": [],
            "path": "/v1/generate"
        }

        await middleware(scope, receive, send)

        assert downstream_called is False
        assert sent_messages[0]["status"] == 413
        assert b"Request body too large" in sent_messages[1]["body"]

    asyncio.run(run_test())


def test_streamed_body_exceeding_limit_across_chunks_returns_413():
    async def run_test():
        downstream_called = False
        sent_messages = []
        chunks = [
            {
                "type": "http.request",
                "body": b"a" * 10000,
                "more_body": True
            },
            {
                "type": "http.request",
                "body": b"b" * 7000,
                "more_body": False
            }
        ]

        async def receive():
            return chunks.pop(0)

        async def send(message):
            sent_messages.append(message)

        async def downstream(scope, receive, send):
            nonlocal downstream_called
            downstream_called = True

        middleware = main.RequestSizeLimitMiddleware(
            downstream,
            max_body_size=main.MAX_REQUEST_BODY_BYTES
        )

        scope = {
            "type": "http",
            "method": "POST",
            "headers": [],
            "path": "/v1/generate"
        }

        await middleware(scope, receive, send)

        assert downstream_called is False
        assert sent_messages[0]["status"] == 413

    asyncio.run(run_test())


def test_request_body_at_exact_size_limit_reaches_application():
    async def run_test():
        downstream_called = False
        sent_messages = []
        chunks = [{
            "type": "http.request",
            "body": b"x" * main.MAX_REQUEST_BODY_BYTES,
            "more_body": False
        }]

        async def receive():
            return chunks.pop(0)

        async def send(message):
            sent_messages.append(message)

        async def downstream(scope, receive, send):
            nonlocal downstream_called
            downstream_called = True
            replayed = await receive()
            assert len(replayed["body"]) == main.MAX_REQUEST_BODY_BYTES

        middleware = main.RequestSizeLimitMiddleware(
            downstream,
            max_body_size=main.MAX_REQUEST_BODY_BYTES
        )

        scope = {
            "type": "http",
            "method": "POST",
            "headers": [],
            "path": "/v1/generate"
        }

        await middleware(scope, receive, send)

        assert downstream_called is True

    asyncio.run(run_test())


def test_empty_api_key_returns_401(client):
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": ""},
        json={"prompt": "Hello"}
    )

    assert response.status_code == 401


def test_duplicate_api_key_headers_are_rejected(client, monkeypatch):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/v1/generate",
        headers=[
            ("X-API-Key", "test-secret-key"),
            ("X-API-Key", "wrong-key")
        ],
        json={"prompt": "Hello"}
    )

    assert response.status_code == 401


def test_failed_authentication_does_not_consume_rate_limit(
    client,
    monkeypatch
):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    for _ in range(5):
        response = client.post(
            "/v1/generate",
            headers={"X-API-Key": "wrong-key"},
            json={"prompt": "Hello"}
        )
        assert response.status_code == 401

    for _ in range(5):
        response = client.post(
            "/v1/generate",
            headers={"X-API-Key": "test-secret-key"},
            json={"prompt": "Hello"}
        )
        assert response.status_code == 200



def test_missing_server_api_key_fails_closed(client, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", None)

    inference_response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "Hello"}
    )

    metrics_response = client.get(
        "/metrics",
        headers={"X-API-Key": "test-secret-key"}
    )

    assert inference_response.status_code == 503
    assert metrics_response.status_code == 503
    assert inference_response.json()["detail"] == (
        "API authentication is not configured"
    )
    assert metrics_response.json()["detail"] == (
        "API authentication is not configured"
    )


def test_forwarded_ip_headers_cannot_bypass_rate_limit(
    client,
    monkeypatch
):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    for index in range(5):
        response = client.post(
            "/v1/generate",
            headers={
                "X-API-Key": "test-secret-key",
                "X-Forwarded-For": f"198.51.100.{index + 1}",
                "X-Real-IP": f"203.0.113.{index + 1}"
            },
            json={"prompt": "Hello"}
        )

        assert response.status_code == 200

    response = client.post(
        "/v1/generate",
        headers={
            "X-API-Key": "test-secret-key",
            "X-Forwarded-For": "192.0.2.100",
            "X-Real-IP": "192.0.2.200"
        },
        json={"prompt": "Hello"}
    )

    assert response.status_code == 429
    assert "Retry-After" in response.headers


def test_sensitive_api_key_and_prompt_are_not_logged(
    client,
    monkeypatch,
    tmp_path
):
    from logging.handlers import RotatingFileHandler

    secret = "unique-test-api-secret-928374"
    prompt = "unique-sensitive-prompt-192837"

    test_log = tmp_path / "security-test.log"
    handler = RotatingFileHandler(test_log, encoding="utf-8")
    handler.setFormatter(
        main.logging.Formatter("%(levelname)s | %(message)s")
    )

    monkeypatch.setattr(main, "API_KEY", secret)
    monkeypatch.setattr(main.logger, "handlers", [handler])
    monkeypatch.setattr(main.logger, "propagate", False)

    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    try:
        response = client.post(
            "/v1/generate",
            headers={"X-API-Key": secret},
            json={"prompt": prompt}
        )

        assert response.status_code == 200

        handler.flush()
        logged_content = test_log.read_text()

        assert secret not in logged_content
        assert prompt not in logged_content

    finally:
        handler.close()


def test_connection_failure_does_not_log_sensitive_data(
    client,
    monkeypatch,
    tmp_path
):
    import httpx
    from logging.handlers import RotatingFileHandler

    secret = "failure-test-secret-827364"
    prompt = "failure-test-private-prompt-928374"
    exception_marker = "internal-connection-detail-736281"

    test_log = tmp_path / "failure-security-test.log"
    handler = RotatingFileHandler(test_log, encoding="utf-8")
    handler.setFormatter(
        main.logging.Formatter("%(levelname)s | %(message)s")
    )

    monkeypatch.setattr(main, "API_KEY", secret)
    monkeypatch.setattr(main.logger, "handlers", [handler])
    monkeypatch.setattr(main.logger, "propagate", False)

    class FailingAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            raise httpx.ConnectError(exception_marker)

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        FailingAsyncClient
    )

    try:
        response = client.post(
            "/v1/generate",
            headers={"X-API-Key": secret},
            json={"prompt": prompt}
        )

        assert response.status_code == 503

        handler.flush()
        logged_content = test_log.read_text()

        assert "ollama_connection_error" in logged_content
        assert secret not in logged_content
        assert prompt not in logged_content
        assert exception_marker not in logged_content

    finally:
        handler.close()


def test_rate_limiter_removes_expired_client_entries(
    client,
    monkeypatch
):
    from collections import deque
    from starlette.requests import Request

    monkeypatch.setattr(main.time, "monotonic", lambda: 200.0)

    main.request_history.clear()
    main.request_history["192.0.2.10"] = deque([100.0, 110.0])
    main.request_history["192.0.2.20"] = deque([190.0])

    # Trigger periodic cleanup on this request.
    monkeypatch.setattr(main, "rate_limit_checks", 99)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/generate",
        "headers": [],
        "client": ("192.0.2.30", 12345),
        "server": ("127.0.0.1", 8000),
        "scheme": "http",
    }

    request = Request(scope)

    asyncio.run(main.enforce_rate_limit(request))

    assert "192.0.2.10" not in main.request_history
    assert "192.0.2.20" in main.request_history
    assert "192.0.2.30" in main.request_history


def test_rate_limiter_enforces_client_tracking_capacity(monkeypatch):
    from collections import deque
    from fastapi import HTTPException
    from starlette.requests import Request

    monkeypatch.setattr(main, "MAX_TRACKED_CLIENTS", 2)
    monkeypatch.setattr(main.time, "monotonic", lambda: 200.0)

    main.request_history.clear()
    main.request_history["192.0.2.10"] = deque([190.0])
    main.request_history["192.0.2.20"] = deque([190.0])
    monkeypatch.setattr(main, "rate_limit_checks", 1)

    def make_request(client_ip):
        return Request({
            "type": "http",
            "method": "POST",
            "path": "/v1/generate",
            "headers": [],
            "client": (client_ip, 12345),
            "server": ("127.0.0.1", 8000),
            "scheme": "http"
        })

    async def run_test():
        # Existing client remains allowed.
        await main.enforce_rate_limit(
            make_request("192.0.2.10")
        )

        # A new client cannot exceed the tracking capacity.
        with pytest.raises(HTTPException) as exc_info:
            await main.enforce_rate_limit(
                make_request("192.0.2.30")
            )

        assert exc_info.value.status_code == 503
        assert exc_info.value.headers["Retry-After"] == "5"

    asyncio.run(run_test())

    assert len(main.request_history) == 2
    assert "192.0.2.30" not in main.request_history


def test_rate_limiter_admits_new_client_after_expired_entry_cleanup(
    monkeypatch
):
    from collections import deque
    from starlette.requests import Request

    monkeypatch.setattr(main, "MAX_TRACKED_CLIENTS", 2)
    monkeypatch.setattr(main.time, "monotonic", lambda: 200.0)

    main.request_history.clear()
    main.request_history["192.0.2.10"] = deque([100.0])
    main.request_history["192.0.2.20"] = deque([190.0])

    # The next check triggers cleanup.
    monkeypatch.setattr(main, "rate_limit_checks", 99)

    request = Request({
        "type": "http",
        "method": "POST",
        "path": "/v1/generate",
        "headers": [],
        "client": ("192.0.2.30", 12345),
        "server": ("127.0.0.1", 8000),
        "scheme": "http"
    })

    asyncio.run(main.enforce_rate_limit(request))

    assert "192.0.2.10" not in main.request_history
    assert "192.0.2.20" in main.request_history
    assert "192.0.2.30" in main.request_history
    assert len(main.request_history) == 2


def test_oversized_request_includes_security_headers(client):
    response = client.post(
        "/v1/generate",
        content=b"x" * (main.MAX_REQUEST_BODY_BYTES + 1),
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 413
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    assert "content-security-policy" in response.headers


def test_authentication_failure_includes_security_headers(client):
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "incorrect-key"},
        json={"prompt": "Hello"}
    )

    assert response.status_code == 401
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    assert "permissions-policy" in response.headers


def test_unsupported_content_type_returns_422(client, monkeypatch):
    def unexpected_client(*args, **kwargs):
        raise AssertionError(
            "Ollama must not be called for an unsupported content type"
        )

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        unexpected_client
    )

    response = client.post(
        "/v1/generate",
        headers={
            "X-API-Key": "test-secret-key",
            "Content-Type": "text/plain"
        },
        content="This is not JSON"
    )

    assert response.status_code == 422


def test_empty_request_body_returns_422(client, monkeypatch):
    def unexpected_client(*args, **kwargs):
        raise AssertionError(
            "Ollama must not be called for an empty request body"
        )

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        unexpected_client
    )

    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        content=b""
    )

    assert response.status_code == 422


def test_truncated_json_returns_422(client, monkeypatch):
    def unexpected_client(*args, **kwargs):
        raise AssertionError(
            "Ollama must not be called for truncated JSON"
        )

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        unexpected_client
    )

    response = client.post(
        "/v1/generate",
        headers={
            "X-API-Key": "test-secret-key",
            "Content-Type": "application/json"
        },
        content=b'{"prompt": "Hello"'
    )

    assert response.status_code == 422


def test_unexpected_json_fields_are_rejected(client, monkeypatch):
    def unexpected_client(*args, **kwargs):
        raise AssertionError(
            "Ollama must not be called for unexpected JSON fields"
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
            "prompt": "Hello",
            "admin": True
        }
    )

    assert response.status_code == 422


def test_generate_endpoint_rejects_get_method(client):
    response = client.get(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"}
    )

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE"])
def test_generate_endpoint_rejects_unsupported_methods(client, method):
    response = client.request(
        method,
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"},
        json={"prompt": "Hello"}
    )

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"


def test_generate_endpoint_rejects_head_method(client):
    response = client.head(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"}
    )

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"



def test_generate_endpoint_rejects_options_method(client):
    response = client.options(
        "/v1/generate",
        headers={"X-API-Key": "test-secret-key"}
    )

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"

def test_duplicate_content_length_headers_return_400():
    async def run_test():
        downstream_called = False
        sent_messages = []

        async def receive():
            return {
                "type": "http.request",
                "body": b"",
                "more_body": False
            }

        async def send(message):
            sent_messages.append(message)

        async def downstream(scope, receive, send):
            nonlocal downstream_called
            downstream_called = True

        middleware = main.RequestSizeLimitMiddleware(
            downstream,
            max_body_size=main.MAX_REQUEST_BODY_BYTES
        )

        scope = {
            "type": "http",
            "method": "POST",
            "headers": [
                (b"content-length", b"1"),
                (b"content-length", b"1")
            ],
            "path": "/v1/generate"
        }

        await middleware(scope, receive, send)

        assert downstream_called is False
        assert sent_messages[0]["status"] == 400
        assert b"Duplicate Content-Length" in sent_messages[1]["body"]

    asyncio.run(run_test())
