# OpenInfer — LLM Inference Performance Benchmark Report

**Project:** OpenInfer — Secure LLM Inference Platform  
**Model:** Qwen 2.5 0.5B  
**Inference Engine:** Ollama  
**API Framework:** FastAPI  
**Load Testing Tool:** Locust 2.48.0  
**Test Environment:** Local Linux Mint machine  
**Test Date:** 18 December 2026

---

## 1. Objective

The objective of this benchmark is to evaluate the performance and behaviour of the OpenInfer inference API under different levels of concurrent client activity.

The tests examine:

- API response latency.
- Request throughput.
- Successful and failed requests.
- Rate-limiting behaviour.
- API stability under concurrent requests.

All tests were performed against the locally hosted inference server.

## 2. Test Environment

| Component | Configuration |
|---|---|
| Operating system | Linux Mint 22.3 |
| CPU | AMD Ryzen 3 3250U |
| CPU configuration | 2 cores / 4 threads |
| RAM | 8 GB physical RAM |
| Programming language | Python 3.12.3 |
| API framework | FastAPI |
| ASGI server | Uvicorn |
| Inference engine | Ollama |
| Model | Qwen 2.5 0.5B |
| Load testing | Locust 2.48.0 |
| Monitoring | Prometheus client and Streamlit |

## 3. Benchmark Methodology

Two preliminary load tests were conducted.

### Test A — Baseline

- Concurrent users: 1
- User spawn rate: 0.1 users/second
- Test duration: 45 seconds
- Target endpoint: `POST /v1/generate`
- Warm-up requests: 1

### Test B — Two-user load test

- Concurrent users: 2
- User spawn rate: 0.2 users/second
- Test duration: 45 seconds
- Target endpoint: `POST /v1/generate`
- Warm-up requests: 1

The API uses API-key authentication and rate limiting. The two-user test was intended to examine how the API behaves when multiple clients submit inference requests.

## 4. Results

### 4.1 Baseline — One user

| Metric | Result |
|---|---:|
| Total requests | 2 |
| Failed requests | 0 |
| Failure rate | 0% |
| Average response time | 8,262 ms |
| Test duration | 45 seconds |

The baseline test completed without request failures.

### 4.2 Two-user load test

| Metric | Result |
|---|---:|
| Total requests | 6 |
| Failed requests | 1 |
| Failure rate | 16.67% |
| Average response time | 4,156 ms |
| Test duration | 45 seconds |

One request received an HTTP 429 response because the API rate limit was exceeded.

This demonstrates that the rate-limiting mechanism can reject requests when the configured request threshold is reached.

## 5. Rate-Limiting Analysis

During the two-user test, Locust recorded the following response:

`HTTP 429 — Rate limit exceeded. Try again later.`

This is expected behaviour when a client exceeds the configured request limit.

Rate limiting provides an additional protection layer against excessive API usage and helps prevent uncontrolled inference workloads from consuming system resources.

However, the test does not establish the maximum sustainable throughput of the inference platform.

## 6. Monitoring and Observability

OpenInfer exposes Prometheus-compatible metrics through:

`GET /metrics`

The implemented metrics include:

- Total inference requests.
- Successful inference requests.
- Failed inference requests.
- Inference latency.
- Total generated tokens.
- Token generation speed.
- CPU utilization.
- RAM utilization.

A Streamlit dashboard displays the collected metrics and provides historical performance visualizations.

## 7. Interpretation

The preliminary tests demonstrate that:

1. The local inference API successfully processes authenticated generation requests.
2. The inference service can be monitored through Prometheus-compatible metrics.
3. Locust can simulate concurrent API clients and capture performance statistics.
4. The configured rate limiter rejects requests that exceed its threshold.
5. The platform records request latency, token generation and system resource utilization.

The two-user test produced one rate-limited request. This indicates that the configured request limit is active, rather than demonstrating an inference-engine failure.

## 8. Limitations

These results should be interpreted as preliminary development benchmarks.

Important limitations include:

- The rate limiter is configured for 5 requests per 60-second window per client IP.
- The rate limiter has a maximum tracking capacity of 1,024 client IPs per process.
- New clients can receive HTTP 503 when tracking capacity is exhausted.
- Rate-limit state is held in process memory and is not shared across multiple workers or instances.
- The tests used a small number of requests.
- The inference engine ran locally on a CPU.
- The machine has limited RAM and processing capacity.
- The results are specific to the selected model and hardware.
- No distributed or multi-machine load testing was performed.
- The tests do not establish production-level availability or scalability.

Larger test samples and controlled repeated experiments are required before drawing reliable capacity conclusions.

## 9. Future Improvements

Planned improvements include:

- Conducting longer-duration load tests.
- Testing additional concurrency levels.
- Evaluating different rate-limit
