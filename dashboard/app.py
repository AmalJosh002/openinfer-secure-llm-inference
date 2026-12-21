import time
import os
from pathlib import Path
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st
from dashboard.metrics_parser import parse_metrics

API_METRICS_URL = "http://127.0.0.1:8000/metrics"

BASE_DIR = Path(__file__).resolve().parents[1]
from dotenv import load_dotenv

load_dotenv(BASE_DIR / ".env")
API_KEY = os.getenv("OPENINFER_API_KEY", "")
HISTORY_LIMIT = 120

st.set_page_config(
    page_title="OpenInfer | Observability",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ OpenInfer")
st.subheader("LLM Inference Observability")
st.caption("Local inference monitoring and performance analytics")

# Keep history in the current browser session.
if "history" not in st.session_state:
    st.session_state.history = []


def fetch_metrics():
    if not API_KEY:
        raise RuntimeError("Dashboard API key is not configured")

    response = httpx.get(
        API_METRICS_URL,
        headers={"X-API-Key": API_KEY},
        timeout=5
    )
    response.raise_for_status()

    return parse_metrics(response.text)


@st.fragment(run_every="5s")
def monitoring_dashboard():

    try:
        metrics, failure_reasons = fetch_metrics()

        requests_total = metrics.get("openinfer_requests_total", 0)
        requests_success = metrics.get(
            "openinfer_requests_success_total", 0
        )
        requests_failed = metrics.get(
            "openinfer_requests_failed_total", 0
        )

        tokens_generated = metrics.get(
            "openinfer_tokens_generated_total", 0
        )
        tokens_per_second = metrics.get(
            "openinfer_tokens_per_second", 0
        )

        cpu_usage = metrics.get("openinfer_cpu_usage_percent", 0)
        ram_usage = metrics.get("openinfer_ram_usage_percent", 0)

        active_inferences = metrics.get(
            "openinfer_active_inferences", 0
        )
        inference_capacity = metrics.get(
            "openinfer_inference_capacity", 1
        )

        latency_sum = metrics.get(
            "openinfer_inference_latency_seconds_sum", 0
        )
        latency_count = metrics.get(
            "openinfer_inference_latency_seconds_count", 0
        )

        average_latency = (
            latency_sum / latency_count
            if latency_count > 0 else 0
        )

        # Save a historical sample.
        sample = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "CPU (%)": cpu_usage,
            "RAM (%)": ram_usage,
            "Average latency (s)": average_latency,
            "Tokens/second": tokens_per_second,
            "Requests": requests_total,
            "Successful": requests_success,
            "Failed": requests_failed
        }

        st.session_state.history.append(sample)

        if len(st.session_state.history) > HISTORY_LIMIT:
            st.session_state.history = (
                st.session_state.history[-HISTORY_LIMIT:]
            )

        st.success("Connected to OpenInfer API")

        # Top-level KPIs
        st.markdown("### API Request Statistics")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total requests", f"{requests_total:.0f}")
        c2.metric("Successful", f"{requests_success:.0f}")
        c3.metric("Failed", f"{requests_failed:.0f}")

        st.divider()

        st.markdown("### Inference Performance")

        c1, c2, c3 = st.columns(3)
        c1.metric("Average latency", f"{average_latency:.3f} s")
        c2.metric("Tokens generated", f"{tokens_generated:.0f}")
        c3.metric("Generation speed", f"{tokens_per_second:.2f} t/s")

        st.divider()

        # Inference capacity
        st.markdown("### Inference Capacity")

        capacity_col1, capacity_col2 = st.columns(2)
        capacity_col1.metric(
            "Active inferences",
            f"{active_inferences:.0f}"
        )
        capacity_col2.metric(
            "Maximum concurrent inferences",
            f"{inference_capacity:.0f}"
        )

        capacity_ratio = (
            active_inferences / inference_capacity
            if inference_capacity > 0 else 0
        )
        st.progress(min(max(capacity_ratio, 0), 1))

        # Failure categories
        st.divider()
        st.markdown("### Failed Requests by Category")

        expected_reasons = [
            "timeout",
            "connection_error",
            "http_error",
            "invalid_response",
            "concurrency_limit",
            "internal_error"
        ]

        failure_data = {
            reason: failure_reasons.get(reason, 0)
            for reason in expected_reasons
        }

        failure_df = pd.DataFrame(
            {
                "Failed requests": failure_data
            }
        )

        st.bar_chart(failure_df)

        st.caption(
            f"Total categorized failures: {sum(failure_data.values()):.0f}"
        )

        # System resource charts
        st.markdown("### System Resource Utilization")

        c1, c2 = st.columns(2)

        with c1:
            st.metric("CPU usage", f"{cpu_usage:.1f}%")
            st.progress(min(max(cpu_usage / 100, 0), 1))

        with c2:
            st.metric("RAM usage", f"{ram_usage:.1f}%")
            st.progress(min(max(ram_usage / 100, 0), 1))

        # Historical charts
        history_df = pd.DataFrame(st.session_state.history)

        st.divider()
        st.markdown("### Historical Performance")

        st.caption(
            "Charts show samples collected since this dashboard session started."
        )

        st.markdown("#### CPU and RAM usage")
        st.line_chart(
            history_df.set_index("time")[["CPU (%)", "RAM (%)"]]
        )

        st.markdown("#### Inference latency")
        st.line_chart(
            history_df.set_index("time")[["Average latency (s)"]]
        )

        st.markdown("#### Token generation speed")
        st.line_chart(
            history_df.set_index("time")[["Tokens/second"]]
        )

        st.markdown("#### API request trends")
        st.line_chart(
            history_df.set_index("time")[
                ["Requests", "Successful", "Failed"]
            ]
        )

        st.caption(
            f"Last updated: {datetime.now().strftime('%H:%M:%S')} | "
            f"Refresh interval: 5 seconds | "
            f"History samples: {len(history_df)}"
        )

    except httpx.RequestError:
        st.error(
            "Cannot connect to OpenInfer. "
            "Check that the FastAPI server is running."
        )
        st.code(
            "uvicorn backend.main:app --host 127.0.0.1 --port 8000"
        )

    except Exception as error:
        st.error(f"Dashboard error: {error}")


monitoring_dashboard()
