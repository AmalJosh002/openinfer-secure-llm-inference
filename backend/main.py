import os
import secrets
import time
import logging
from threading import Lock

from pathlib import Path
from collections import defaultdict, deque
from logging.handlers import RotatingFileHandler

import httpx
import psutil

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from backend.monitoring.metrics import (
    REQUESTS_TOTAL,
    REQUESTS_SUCCESS,
    REQUESTS_FAILED,
    INFERENCE_LATENCY,
    TOKENS_GENERATED,
    TOKENS_PER_SECOND,
    CPU_USAGE,
    RAM_USAGE,
    FAILED_REQUESTS_BY_REASON,
    ACTIVE_INFERENCES,
    INFERENCE_CAPACITY
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENINFER_API_KEY")
OLLAMA_URL = "http://127.0.0.1:11434"

RATE_LIMIT = 5
RATE_WINDOW = 60
MAX_TRACKED_CLIENTS = 1024
MAX_REQUEST_BODY_BYTES = 16 * 1024
MAX_CONCURRENT_INFERENCES = max(
    1, int(os.getenv("OPENINFER_MAX_CONCURRENT_INFERENCES", "1"))
)
ALLOWED_MODELS = {
    model.strip()
    for model in os.getenv(
        "OPENINFER_ALLOWED_MODELS",
        "qwen2.5:0.5b"
    ).split(",")
    if model.strip()
}
request_history = defaultdict(deque)
request_history_lock = Lock()
rate_limit_checks = 0
INFERENCE_CAPACITY.set(MAX_CONCURRENT_INFERENCES)
active_inferences = 0
inference_lock = Lock()

# --------------------------------------------------
# Security logging
# --------------------------------------------------

LOG_FILE = BASE_DIR / "backend" / "monitoring" / "openinfer.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("openinfer")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    handler.setFormatter(formatter)
    logger.addHandler(handler)

logger.propagate = False

# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="OpenInfer",
    description="Secure Local LLM Inference Platform",
    version="0.6.0"
)


# --------------------------------------------------
# HTTP request-body size protection
# --------------------------------------------------

class RequestSizeLimitMiddleware:
    def __init__(self, app, max_body_size: int):
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {
            "POST", "PUT", "PATCH"
        }:
            await self.app(scope, receive, send)
            return

        content_lengths = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]

        if len(content_lengths) > 1:
            await self.reject_request(
                send, status_code=400,
                detail="Duplicate Content-Length header"
            )
            return

        if content_lengths:
            try:
                content_length = int(content_lengths[0])
            except ValueError:
                await self.reject_request(
                    send, status_code=400,
                    detail="Invalid Content-Length header"
                )
                return

            if content_length < 0:
                await self.reject_request(
                    send, status_code=400,
                    detail="Invalid Content-Length header"
                )
                return

            if content_length > self.max_body_size:
                await self.reject_request(send)
                return

        body = bytearray()

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                continue

            chunk = message.get("body", b"")

            if len(body) + len(chunk) > self.max_body_size:
                await self.reject_request(send)
                return

            body.extend(chunk)

            if not message.get("more_body", False):
                break

        replayed = False

        async def replay_receive():
            nonlocal replayed

            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False
                }

            return await receive()

        await self.app(scope, replay_receive, send)

    async def reject_request(
        self, send, status_code=413, detail="Request body too large"
    ):
        payload = (
            '{"detail":"' + detail + '"}'
        ).encode()

        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode())
            ]
        })

        await send({
            "type": "http.response.body",
            "body": payload
        })


app.add_middleware(
    RequestSizeLimitMiddleware,
    max_body_size=MAX_REQUEST_BODY_BYTES
)


# --------------------------------------------------
# HTTP security headers
# --------------------------------------------------

class SecurityHeadersMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))

                security_headers = {
                    b"x-content-type-options": b"nosniff",
                    b"x-frame-options": b"DENY",
                    b"referrer-policy": b"no-referrer",
                    b"cache-control": b"no-store",
                    b"permissions-policy": (
                        b"camera=(), microphone=(), geolocation=()"
                    )
                }

                # Avoid breaking Swagger UI and OpenAPI documentation.
                path = scope.get("path", "")
                if path not in {
                    "/docs", "/redoc", "/openapi.json"
                }:
                    security_headers[b"content-security-policy"] = (
                        b"default-src 'none'; "
                        b"frame-ancestors 'none'; "
                        b"base-uri 'none'"
                    )

                existing = {
                    key.lower() for key, _ in headers
                }

                for key, value in security_headers.items():
                    if key not in existing:
                        headers.append((key, value))

                message["headers"] = headers

            await send(message)

        await self.app(scope, receive, send_with_security_headers)


app.add_middleware(SecurityHeadersMiddleware)

# --------------------------------------------------
# Request validation
# --------------------------------------------------

class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=4000)
    model: str = Field(
        default="qwen2.5:0.5b",
        min_length=1,
        max_length=100
    )


class InvalidOllamaResponse(Exception):
    pass


def validate_ollama_response(result):
    if not isinstance(result, dict):
        raise InvalidOllamaResponse

    if not isinstance(result.get("model"), str) or not result["model"]:
        raise InvalidOllamaResponse

    if not isinstance(result.get("response"), str):
        raise InvalidOllamaResponse

    if not isinstance(result.get("done"), bool):
        raise InvalidOllamaResponse

    for field in ("eval_count", "eval_duration"):
        value = result.get(field, 0)

        if type(value) is not int or value < 0:
            raise InvalidOllamaResponse

    return result

# --------------------------------------------------
# API key authentication
# --------------------------------------------------

async def verify_api_key(request: Request):
    client_ip = request.client.host if request.client else "unknown"

    if not API_KEY:
        logger.error("authentication_unavailable")
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured"
        )

    api_key_values = request.headers.getlist("x-api-key")

    if len(api_key_values) != 1 or not api_key_values[0]:
        logger.warning(
            "authentication_failed client_ip=%s",
            client_ip
        )
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )

    api_key = api_key_values[0]

    if not secrets.compare_digest(api_key, API_KEY):
        logger.warning(
            "authentication_failed client_ip=%s",
            client_ip
        )
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )

# --------------------------------------------------
# IP-based rate limiting
# --------------------------------------------------

async def enforce_rate_limit(request: Request):
    global rate_limit_checks

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()

    with request_history_lock:
        rate_limit_checks += 1

        # Periodically remove clients whose rate-limit windows expired.
        if rate_limit_checks % 100 == 0:
            expired_clients = [
                ip
                for ip, timestamps in request_history.items()
                if not timestamps or now - timestamps[-1] >= RATE_WINDOW
            ]

            for ip in expired_clients:
                request_history.pop(ip, None)

        history = request_history.get(client_ip)

        if history is None:
            if len(request_history) >= MAX_TRACKED_CLIENTS:
                logger.warning("rate_limit_capacity_reached")
                raise HTTPException(
                    status_code=503,
                    detail="Rate-limit capacity reached; try again shortly",
                    headers={"Retry-After": "5"}
                )

            history = request_history[client_ip] = deque()

        while history and now - history[0] >= RATE_WINDOW:
            history.popleft()

        if len(history) >= RATE_LIMIT:
            retry_after = max(
                1,
                int(RATE_WINDOW - (now - history[0]))
            )

            logger.warning(
                "rate_limit_exceeded client_ip=%s",
                client_ip
            )

            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Try again later.",
                headers={"Retry-After": str(retry_after)}
            )

        history.append(now)


# Root endpoint
# --------------------------------------------------

@app.get("/")
async def root():
    return {
        "name": "OpenInfer",
        "status": "running",
        "version": "0.6.0"
    }

# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(
                f"{OLLAMA_URL}/api/tags"
            )
            response.raise_for_status()

        return {
            "status": "healthy",
            "ollama": "connected"
        }

    except httpx.HTTPError:
        logger.error("ollama_health_check_failed")
        raise HTTPException(
            status_code=503,
            detail="Ollama is unavailable"
        )

# --------------------------------------------------
# Prometheus metrics endpoint
# --------------------------------------------------

@app.get(
    "/metrics",
    dependencies=[Depends(verify_api_key)]
)
async def metrics():
    CPU_USAGE.set(psutil.cpu_percent(interval=None))
    RAM_USAGE.set(psutil.virtual_memory().percent)

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

# --------------------------------------------------
# LLM inference endpoint
# --------------------------------------------------

@app.post(
    "/v1/generate",
    dependencies=[
        Depends(verify_api_key),
        Depends(enforce_rate_limit)
    ]
)
async def generate(request: Request, payload: GenerateRequest):
    if payload.model not in ALLOWED_MODELS:
        logger.warning(
            "model_not_allowed client_ip=%s",
            request.client.host if request.client else "unknown"
        )
        raise HTTPException(
            status_code=400,
            detail="Requested model is not allowed"
        )
    global active_inferences

    REQUESTS_TOTAL.inc()

    with inference_lock:
        if active_inferences >= MAX_CONCURRENT_INFERENCES:
            REQUESTS_FAILED.inc()
            FAILED_REQUESTS_BY_REASON.labels(
                reason="concurrency_limit"
            ).inc()
            logger.warning(
                "inference_rejected reason=concurrency_limit"
            )
            raise HTTPException(
                status_code=503,
                detail="Inference capacity reached; try again shortly",
                headers={"Retry-After": "5"}
            )

        active_inferences += 1
        ACTIVE_INFERENCES.inc()

    start_time = time.perf_counter()
    client_ip = request.client.host if request.client else "unknown"

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": payload.model,
                    "prompt": payload.prompt,
                    "stream": False
                }
            )

            response.raise_for_status()

            try:
                result = response.json()
            except (ValueError, TypeError) as exc:
                raise InvalidOllamaResponse from exc

            result = validate_ollama_response(result)

        latency = time.perf_counter() - start_time

        token_count = result.get("eval_count", 0)
        eval_duration = result.get("eval_duration", 0)

        # Ollama reports evaluation duration in nanoseconds.
        tokens_per_second = (
            token_count / (eval_duration / 1_000_000_000)
            if eval_duration > 0
            else 0
        )

        REQUESTS_SUCCESS.inc()
        TOKENS_GENERATED.inc(token_count)
        TOKENS_PER_SECOND.set(tokens_per_second)

        CPU_USAGE.set(psutil.cpu_percent(interval=None))
        RAM_USAGE.set(psutil.virtual_memory().percent)

        logger.info(
            "inference_success client_ip=%s model=%s latency_seconds=%.3f",
            client_ip,
            payload.model,
            latency
        )

        return {
            "model": result["model"],
            "response": result["response"],
            "done": result["done"],
            "metrics": {
                "latency_seconds": round(latency, 3),
                "tokens_generated": token_count,
                "tokens_per_second": round(tokens_per_second, 2)
            }
        }

    except InvalidOllamaResponse:
        REQUESTS_FAILED.inc()
        FAILED_REQUESTS_BY_REASON.labels(reason="invalid_response").inc()

        logger.error(
            "ollama_invalid_response client_ip=%s model=%s",
            client_ip,
            payload.model
        )

        raise HTTPException(
            status_code=502,
            detail="Ollama returned an invalid response"
        )

    except httpx.HTTPStatusError:
        REQUESTS_FAILED.inc()
        FAILED_REQUESTS_BY_REASON.labels(reason="http_error").inc()

        logger.error(
            "ollama_http_error client_ip=%s model=%s",
            client_ip,
            payload.model
        )

        raise HTTPException(
            status_code=502,
            detail="Ollama returned an error"
        )

    except httpx.TimeoutException:
        REQUESTS_FAILED.inc()
        FAILED_REQUESTS_BY_REASON.labels(reason="timeout").inc()

        logger.error(
            "ollama_timeout client_ip=%s model=%s",
            client_ip,
            payload.model
        )

        raise HTTPException(
            status_code=504,
            detail="Ollama inference timed out"
        )

    except httpx.RequestError:
        REQUESTS_FAILED.inc()
        FAILED_REQUESTS_BY_REASON.labels(reason="connection_error").inc()

        logger.error(
            "ollama_connection_error client_ip=%s",
            client_ip
        )

        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama"
        )

    except Exception:
        REQUESTS_FAILED.inc()
        FAILED_REQUESTS_BY_REASON.labels(reason="internal_error").inc()

        logger.error(
            "inference_internal_error client_ip=%s",
            client_ip
        )

        raise HTTPException(
            status_code=500,
            detail="Internal inference error"
        )

    finally:
        with inference_lock:
            active_inferences -= 1
            ACTIVE_INFERENCES.dec()

        INFERENCE_LATENCY.observe(
            time.perf_counter() - start_time
        )

