# OpenInfer — Secure Local LLM Inference Platform

OpenInfer is a locally hosted LLM inference platform built with **FastAPI, Ollama and Python**. It provides a security-focused API gateway for local language model inference, with authentication, request controls, model allowlisting, monitoring, performance benchmarking and automated tests.

The project explores the engineering and security challenges involved in operating local LLM inference services.

## Features

### Secure API Gateway
- FastAPI-based REST API for local LLM inference.
- API-key authentication through the `X-API-Key` header.
- Constant-time API-key comparison using `secrets.compare_digest`.
- IP-based sliding-window rate limiting: 5 requests per 60 seconds.
- Request body size limit of 16 KB.
- Prompt validation with a maximum length of 4,000 characters.
- Configurable model allowlisting.
- Configurable concurrent inference capacity.
- Security response headers and structured error handling.

### Local LLM Inference
- Ollama-based local model serving.
- Default model: `qwen2.5:0.5b`.
- No external inference API required.
- Inference latency, token count and generation speed tracking.

### Monitoring and Observability
- Prometheus-compatible metrics.
- Authenticated `/metrics` endpoint.
- CPU and RAM utilization monitoring.
- Active inference and capacity tracking.
- Categorized inference failure metrics.
- Rotating application log files.

### Interactive Dashboard
- Streamlit-based monitoring dashboard.
- Automatic refresh every 5 seconds.
- Request success and failure statistics.
- Average inference latency and token generation speed.
- CPU and RAM utilization.
- Inference capacity visualization.
- Historical performance charts.
- Categorized failure visualization.

### Performance Testing
- Locust-based API load testing.
- Single-user baseline and two-user load-test results.
- Custom benchmark script with a warm-up request and three measured requests.
- CSV export of latency, token generation and system resource measurements.

### Automated Testing
- Pytest-based backend security and resilience tests.
- Authentication, validation and rate-limit tests.
- Request-size and concurrency tests.
- Ollama error-handling tests.
- Dashboard metrics-parser tests.

## Architecture

```text
                 Client
                   |
                   v
          FastAPI API Gateway
                   |
        +----------+-----------+
        |          |           |
        v          v           v
    API Key    Rate Limit   Input and
    Auth       Control      Size Validation
        |          |           |
        +----------+-----------+
                   |
                   v
             Model Allowlist
                   |
                   v
          Concurrency Control
                   |
                   v
              Ollama API
                   |
                   v
            Local LLM Model
                   |
                   v
            Generated Output


       Observability and Monitoring
                   |
          +--------+---------+
          |                  |
          v                  v
    Prometheus Metrics   Rotating Logs
          |
          v
    Streamlit Dashboard
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12+ |
| API framework | FastAPI |
| ASGI server | Uvicorn |
| Model serving | Ollama |
| Language model | Qwen 2.5 0.5B |
| HTTP client | HTTPX |
| Authentication | API key |
| Rate limiting | Custom sliding-window limiter |
| Validation | Pydantic |
| Monitoring | Prometheus client |
| System metrics | psutil |
| Dashboard | Streamlit |
| Data visualization | Pandas and Streamlit charts |
| Load testing | Locust |
| Testing | Pytest |
| Configuration | python-dotenv |

## Project Structure

```text
openinfer/
├── backend/
│   ├── main.py
│   └── monitoring/
│       ├── metrics.py
│       └── openinfer.log
├── benchmarks/
│   ├── benchmark.py
│   └── results/
├── dashboard/
│   ├── app.py
│   └── metrics_parser.py
├── docs/
│   ├── benchmark-report.md
│   └── security-architecture.md
├── tests/
│   ├── test_security.py
│   └── test_dashboard.py
├── locustfile.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12 or later
- Ollama
- Git

### 1. Clone the repository

```bash
git clone https://github.com/AmalJosh002/openinfer-secure-llm-inference.git
cd openinfer-secure-llm-inference
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
OPENINFER_API_KEY=your-generated-secret-key
OPENINFER_ALLOWED_MODELS=qwen2.5:0.5b
OPENINFER_MAX_CONCURRENT_INFERENCES=1
```

Generate a secure API key:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Replace the example API key with the generated value. Keep `.env` private and never commit it to Git.

The model allowlist and concurrency settings are configurable. The defaults are `qwen2.5:0.5b` and one concurrent inference.

### 5. Download the local model

Ensure Ollama is running, then execute:

```bash
ollama pull qwen2.5:0.5b
```

### 6. Start the API server

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The API is now available at:

`http://127.0.0.1:8000`

### 7. Open API documentation

FastAPI Swagger UI:

`http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Purpose | Authentication |
|---|---|---|---|
| GET | `/` | Service information | No |
| GET | `/health` | Ollama connectivity check | No |
| GET | `/metrics` | Prometheus monitoring metrics | API key |
| POST | `/v1/generate` | Generate model output | API key |

### Generate text

Endpoint:

`POST /v1/generate`

Example:

```bash
curl -X POST http://127.0.0.1:8000/v1/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{
    "prompt": "Explain API security in simple terms.",
    "model": "qwen2.5:0.5b"
  }'
```

Replace `YOUR_API_KEY` with the value configured in `.env`.

### Health check

```bash
curl http://127.0.0.1:8000/health
```

Checks whether the local Ollama service is reachable.

### Prometheus metrics

```bash
curl http://127.0.0.1:8000/metrics \
  -H "X-API-Key: YOUR_API_KEY"
```

The metrics endpoint exposes request, inference and system resource measurements.

## Monitoring Dashboard

Start the dashboard in a separate terminal with the virtual environment activated:

```bash
streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open:

`http://127.0.0.1:8501`

The dashboard reads authenticated metrics from the local FastAPI service and refreshes every five seconds.

Keep the API server running while using the dashboard.

## Performance Benchmarking

### Custom benchmark

With the API server and Ollama running:

```bash
python benchmarks/benchmark.py
```

The script:
1. Performs one warm-up inference request.
2. Executes three measured inference requests.
3. Records latency, generated tokens, generation speed and system resource measurements.
4. Exports results to:

`benchmarks/results/openinfer_benchmark.csv`

### Locust load testing

Start the Locust interface:

```bash
locust -f locustfile.py
```

Open:

`http://localhost:8089`

The Locust user sends authenticated requests to `/v1/generate`, with a configured wait time between 10 and 15 seconds.

### Preliminary benchmark results

The recorded preliminary tests used a local Linux Mint machine with an AMD Ryzen 3 3250U, 8 GB RAM and Qwen 2.5 0.5B.

| Metric | One user | Two users |
|---|---:|---:|
| Total requests | 2 | 6 |
| Failed requests | 0 | 1 |
| Failure rate | 0% | 16.67% |
| Average response time | 8,262 ms | 4,156 ms |
| Test duration | 45 seconds | 45 seconds |

The two-user test recorded an HTTP 429 rate-limit response.

These are preliminary development measurements with a small sample size. They should not be interpreted as maximum throughput, production capacity or a controlled scalability comparison.

See the full [Benchmark Report](docs/benchmark-report.md) for methodology, results and limitations.

## Automated Testing

Run the test suite:

```bash
python -m pytest -v
```

The latest recorded test run completed with:

**38 passed, 1 warning.**

Test coverage includes:
- API authentication.
- Input validation.
- Rate limiting.
- Request body size protection.
- Security response headers.
- Model access restrictions.
- Ollama response validation and error handling.
- Inference concurrency control.
- Failure metrics and resource cleanup.
- Dashboard Prometheus metrics parsing.

## Security Architecture

The gateway implements several security controls:

| Security control | Implementation |
|---|---|
| Authentication | API key in request header |
| Credential comparison | Constant-time comparison |
| Request limiting | IP-based sliding window |
| Input validation | Pydantic |
| Request size protection | 16 KB body limit |
| Model access | Configurable allowlist |
| Resource control | Configurable inference concurrency |
| Monitoring protection | Authenticated metrics endpoint |
| Security logging | Rotating log handler |
| HTTP security | Security response headers |

See [Security Architecture](docs/security-architecture.md) for the threat model, controls and known limitations.

## Limitations

OpenInfer is currently a local development and experimentation project, not a production-ready deployment.

Important limitations include:

- Rate limiting allows 5 requests per 60-second window per client IP.
- The rate limiter tracks a maximum of 1,024 client IPs per process.
- Clients exceeding their individual request limit receive HTTP 429.
- When tracking capacity is exhausted, new clients receive HTTP 503 until capacity becomes available.
- Rate-limit state is stored in application memory and is not shared across multiple workers or instances.
- API-key authentication is not a replacement for full identity and access management.
- Local HTTP is not encrypted for remote deployments.
- The current benchmark sample sizes are small.
- Performance depends on the local machine, model and available resources.
- No distributed or multi-machine load testing has been performed.
- Prompt injection and broader LLM-specific threat scenarios require further testing.

The API and Ollama are configured for localhost access by default. Do not expose the service publicly without additional security and deployment controls.

## Roadmap

- [x] Local LLM inference through Ollama
- [x] FastAPI inference gateway
- [x] API-key authentication
- [x] IP-based rate limiting
- [x] Input validation and request-size protection
- [x] Model allowlisting
- [x] Inference concurrency control
- [x] Security logging and response headers
- [x] Prometheus metrics
- [x] CPU and RAM monitoring
- [x] Streamlit observability dashboard
- [x] Locust load testing
- [x] Custom inference benchmarking
- [x] Automated security and dashboard tests
- [ ] Streaming inference
- [ ] JWT-based authentication and role-based access control
- [ ] Distributed rate limiting
- [ ] Prompt injection security testing
- [ ] Containerized deployment
- [ ] Production deployment hardening

## Author

**Amal Josh**

- GitHub: [AmalJosh002](https://github.com/AmalJosh002)
- Project: [OpenInfer — Secure Local LLM Inference](https://github.com/AmalJosh002/openinfer-secure-llm-inference)

---

*OpenInfer is an educational engineering project exploring secure LLM inference, API development, model serving, observability and AI infrastructure security.*
