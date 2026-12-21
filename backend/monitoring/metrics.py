from prometheus_client import Counter, Histogram, Gauge

# Total inference requests
REQUESTS_TOTAL = Counter(
    "openinfer_requests_total",
    "Total number of inference requests"
)

# Successful inference requests
REQUESTS_SUCCESS = Counter(
    "openinfer_requests_success_total",
    "Total successful inference requests"
)

# Failed inference requests
REQUESTS_FAILED = Counter(
    "openinfer_requests_failed_total",
    "Total failed inference requests"
)

# Inference latency
INFERENCE_LATENCY = Histogram(
    "openinfer_inference_latency_seconds",
    "Time taken to complete inference"
)

# Generated tokens
TOKENS_GENERATED = Counter(
    "openinfer_tokens_generated_total",
    "Total number of generated tokens"
)

# Generation speed
TOKENS_PER_SECOND = Gauge(
    "openinfer_tokens_per_second",
    "Latest inference generation speed"
)

# System CPU usage
CPU_USAGE = Gauge(
    "openinfer_cpu_usage_percent",
    "System CPU utilization percentage"
)

# System RAM usage
RAM_USAGE = Gauge(
    "openinfer_ram_usage_percent",
    "System RAM utilization percentage"
)


# Failed inference requests grouped by failure category
FAILED_REQUESTS_BY_REASON = Counter(
    "openinfer_failed_requests_by_reason_total",
    "Failed inference requests grouped by failure category",
    ["reason"]
)


# Currently active inference requests
ACTIVE_INFERENCES = Gauge(
    "openinfer_active_inferences",
    "Number of currently active inference requests"
)

# Configured maximum concurrent inference requests
INFERENCE_CAPACITY = Gauge(
    "openinfer_inference_capacity",
    "Maximum allowed concurrent inference requests"
)
