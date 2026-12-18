# OpenInfer — Secure Local LLM Inference Platform

OpenInfer is a locally hosted LLM inference platform built with FastAPI and Ollama. It provides a secure API gateway for running language models locally, with API key authentication, request rate limiting, security logging, and automated tests.

The project explores the engineering and security challenges involved in deploying and operating local LLM inference services.

## Features

- **Local LLM inference:** Uses Ollama to run quantized language models locally.
- **REST API:** FastAPI-based inference endpoint.
- **API authentication:** API key verification using the `X-API-Key` request header.
- **Rate limiting:** Limits clients to 5 inference requests per 60-second window.
- **Input validation:** Validates prompts and enforces a maximum prompt length of 4,000 characters.
- **Security logging:** Records authentication failures, rate-limit events, and inference activity.
- **Health monitoring:** Checks connectivity with the Ollama inference service.
- **Automated testing:** Pytest-based tests for authentication, validation, inference, and rate limiting.

## Architecture

```text
                 Client
                   |
                   v
          FastAPI API Gateway
                   |
          +--------+--------+
          |        |        |
          v        v        v
       API Key  Rate Limit  Input
       Auth     Control     Validation
          |        |        |
          +--------+--------+
                   |
                   v
             Ollama API
                   |
                   v
             Local LLM
                   |
                   v
            Generated Output
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| API framework | FastAPI |
| Model serving | Ollama |
| Language model | Qwen 2.5 0.5B |
| HTTP client | HTTPX |
| Authentication | API key |
| Rate limiting | Custom sliding-window limiter |
| Logging | Python logging |
| Testing | Pytest |
| API documentation | Swagger UI |

## Project Structure

```text
openinfer/
├── backend/
│   ├── main.py
│   └── monitoring/
├── tests/
│   └── test_security.py
├── docs/
├── benchmarks/
│   └── results/
├── dashboard/
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.12+
- Ollama
- Git

### 1. Clone the repository

```bash
git clone https://github.com/AmalJosh002/openinfer-secure-llm-inference.git
cd openinfer-secure-llm-inference
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file in the project root:

```env
OPENINFER_API_KEY=your-secret-api-key
```

Generate a secure key rather than using the example value:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 5. Start Ollama

Ensure Ollama is running and the model is available:

```bash
ollama pull qwen2.5:0.5b
```

### 6. Start the API server

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 7. Open API documentation

Visit:

http://127.0.0.1:8000/docs

## API Usage

### Health check

```http
GET /health
```

Checks whether the Ollama service is reachable.

### Generate text

```http
POST /v1/generate
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/v1/generate \
-H "Content-Type: application/json" \
-H "X-API-Key: YOUR_API_KEY" \
-d '{
  "prompt": "Explain API security in simple terms.",
  "model": "qwen2.5:0.5b"
}'
```

## Security Testing

The initial automated test suite covers:

| Test | Expected result |
|---|---|
| Missing API key | HTTP 401 |
| Invalid API key | HTTP 401 |
| Empty prompt | HTTP 422 |
| Valid authenticated request | HTTP 200 |
| Sixth request within rate window | HTTP 429 |

Run tests:

```bash
python -m pytest -v
```

**Initial test result:** 5 tests passed.

## Security Considerations

- API keys are stored in an environment file rather than hardcoded in the application.
- API key comparisons use constant-time comparison.
- Authentication failures are logged without recording the API key.
- Request limits help reduce excessive inference requests.
- The API server binds to localhost by default.

**Current limitations:** Rate-limit state is held in application memory and is not shared across multiple workers or server instances. The current implementation is intended for local development and experimentation, not production deployment.

## Roadmap

- [ ] Token-based usage tracking
- [ ] Inference latency and throughput metrics
- [ ] CPU and memory monitoring
- [ ] Interactive monitoring dashboard
- [ ] Load testing and benchmarking
- [ ] Streaming inference
- [ ] Improved model access controls
- [ ] Containerized deployment
- [ ] Production-grade authentication and distributed rate limiting

## Author

**Amal Josh**

GitHub: https://github.com/AmalJosh002

---

*OpenInfer is an educational engineering project exploring secure LLM inference, API development, model serving, and AI infrastructure security.*
