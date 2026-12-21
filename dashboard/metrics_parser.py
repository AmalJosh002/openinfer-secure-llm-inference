from prometheus_client.parser import text_string_to_metric_families


def parse_metrics(metrics_text):
    values = {}
    failure_reasons = {}

    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name == "openinfer_failed_requests_by_reason_total":
                reason = sample.labels.get("reason", "unknown")
                failure_reasons[reason] = sample.value
            else:
                values[sample.name] = sample.value

    return values, failure_reasons
