from dashboard.metrics_parser import parse_metrics


def test_parse_ordinary_prometheus_metrics():
    exposition = """
# HELP openinfer_active_inferences Number of active requests
# TYPE openinfer_active_inferences gauge
openinfer_active_inferences 1
# HELP openinfer_inference_capacity Maximum capacity
# TYPE openinfer_inference_capacity gauge
openinfer_inference_capacity 3
"""

    values, failures = parse_metrics(exposition)

    assert values["openinfer_active_inferences"] == 1
    assert values["openinfer_inference_capacity"] == 3
    assert failures == {}


def test_parse_failure_categories():
    exposition = """
# HELP openinfer_failed_requests_by_reason_total Failed requests
# TYPE openinfer_failed_requests_by_reason_total counter
openinfer_failed_requests_by_reason_total{reason="timeout"} 2
openinfer_failed_requests_by_reason_total{reason="connection_error"} 1
openinfer_failed_requests_by_reason_total{reason="http_error"} 3
"""

    values, failures = parse_metrics(exposition)

    assert failures == {
        "timeout": 2,
        "connection_error": 1,
        "http_error": 3
    }


def test_missing_failure_categories_return_empty_dictionary():
    exposition = """
# HELP openinfer_active_inferences Active requests
# TYPE openinfer_active_inferences gauge
openinfer_active_inferences 0
"""

    values, failures = parse_metrics(exposition)

    assert values["openinfer_active_inferences"] == 0
    assert failures == {}


def test_unknown_failure_reason_is_preserved():
    exposition = """
# HELP openinfer_failed_requests_by_reason_total Failed requests
# TYPE openinfer_failed_requests_by_reason_total counter
openinfer_failed_requests_by_reason_total{reason="unexpected"} 1
"""

    values, failures = parse_metrics(exposition)

    assert failures["unexpected"] == 1
