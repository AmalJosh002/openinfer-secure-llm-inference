
import os
import secrets
import time
import logging
from pathlib import Path
from collections import defaultdict, deque
from logging.handlers import RotatingFileHandler

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, Header, Request
from pydantic import BaseModel, Field

# Configuration
BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENINFER_API_KEY")
OLLAMA_URL = "http://127.0.0.1:11434"

RATE_LIMIT = 5
RATE_WINDOW = 60

request_history = defaultdict(deque)

# Security logging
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

app = FastAPI(
    title="OpenInfer",
    description="Secure Local LLM Inference Platform",
    version="0.5.0"
)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    model: str = "qwen2.5:0.5b"


# API key authentication
async def verify_api_key(
    request: Request,
    api_key: str | None = Header(default=None, alias="X-API-Key")
):
    client_ip = request.client.host if request.client else "unknown"

    if not API_KEY:
        logger.error("authentication_unavailable")
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured"
        )

    if not api_key or not secrets.compare_digest(api_key, API_KEY):
        logger.warning(
            "authentication_failed client_ip=%s",
            client_ip
        )
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )


# IP-based rate limiting
async def enforce_rate_limit(request: Request):
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()

    history = request_history[client_ip]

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


@app.get("/")
async def root():
    return {
        "name": "OpenInfer",
        "status": "running",
        "version": "0.5.0"
    }


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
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


@app.post(
    "/v1/generate",
    dependencies=[
        Depends(verify_api_key),
        Depends(enforce_rate_limit)
    ]
)
async def generate(request: Request, payload: GenerateRequest):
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
            result = response.json()

        latency = time.perf_counter() - start_time

        logger.info(
            "inference_success client_ip=%s model=%s latency_seconds=%.3f",
            client_ip,
            payload.model,
            latency
        )

        return {
            "model": result["model"],
            "response": result["response"],
            "done": result["done"]
        }

    except httpx.HTTPStatusError:
        logger.error(
            "ollama_http_error client_ip=%s model=%s",
            client_ip,
            payload.model
        )
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an error"
        )

    except httpx.RequestError:
        logger.error(
            "ollama_connection_error client_ip=%s",
            client_ip
        )
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama"
        )
