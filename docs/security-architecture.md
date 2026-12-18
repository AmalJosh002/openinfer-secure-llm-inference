# OpenInfer Security Architecture

## 1. Overview

OpenInfer is a locally hosted LLM inference platform
with a security-focused API gateway.

The gateway controls access to the inference service,
validates requests, restricts model usage and exposes
authenticated monitoring metrics.

## 2. Security Controls

### API Key Authentication
- Uses an API key supplied through an environment variable.
- Uses constant-time comparison with secrets.compare_digest.
- Rejects missing or invalid credentials.
- Returns HTTP 503 if authentication is not configured.

### Model Allowlisting
- Only explicitly approved models can be requested.
- The default permitted model is qwen2.5:0.5b.
- Unapproved model requests are rejected.

### Rate Limiting
- Limits clients to five requests per 60-second window.
- Uses client IP addresses for rate-limit tracking.
- Returns HTTP 429 when the limit is exceeded.

### Input Validation
- Prompts must contain at least one character.
- Prompt length is limited to 4,000 characters.
- Model names have length restrictions.

### Monitoring Protection
- The Prometheus metrics endpoint requires API-key authentication.
- CPU, RAM, request and inference metrics are collected.

### Security Logging
- Security events are logged.
- Logs use rotating file storage.
- API keys and prompt contents should not be written to logs.

## 3. Threat Model

| Threat | Mitigation |
|---|---|
| Unauthorized API access | API-key authentication |
| Excessive API requests | IP-based rate limiting |
| Malicious model selection | Model allowlisting |
| Oversized input | Request validation |
| Unauthorized metrics access | Metrics authentication |
| Resource exhaustion | Request limits and monitoring |

## 4. Known Limitations

- Rate-limit state is stored in memory.
- IP-based rate limiting is not suitable for
  distributed deployments without additional controls.
- API keys are not a replacement for user identity management.
- Local HTTP is not encrypted for remote deployments.
- The current implementation is intended for local testing,
  not unrestricted production exposure.

## 5. Future Security Improvements

- JWT-based authentication and role-based access control.
- Distributed rate limiting.
- TLS termination.
- Audit logging improvements.
- Prompt injection security testing.
- Container isolation and deployment hardening.
