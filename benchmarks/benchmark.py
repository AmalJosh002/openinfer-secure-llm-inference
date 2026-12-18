
import os
import csv
import time
from pathlib import Path
from datetime import datetime

import httpx
import psutil
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENINFER_API_KEY")
API_URL = "http://127.0.0.1:8000/v1/generate"
MODEL = "qwen2.5:0.5b"

PROMPT = (
    "Explain the importance of cybersecurity in modern cloud "
    "infrastructure in approximately 100 words."
)

TOTAL_RUNS = 3

if not API_KEY:
    raise RuntimeError("OPENINFER_API_KEY is missing from .env")

headers = {"X-API-Key": API_KEY}

results = []

print("\nOpenInfer Performance Benchmark")
print("=" * 45)
print(f"Model: {MODEL}")
print(f"Measured requests: {TOTAL_RUNS}")
print("Warm-up requests: 1")
print("=" * 45)

with httpx.Client(timeout=180) as client:

    # Warm-up request (excluded from results)
    print("\nRunning warm-up request...")

    warmup = client.post(
        API_URL,
        headers=headers,
        json={"prompt": PROMPT, "model": MODEL}
    )

    warmup.raise_for_status()
    print("Warm-up completed.")

    # Measured requests
    for run in range(1, TOTAL_RUNS + 1):

        print(f"\nRunning benchmark {run}/{TOTAL_RUNS}...")

        start = time.perf_counter()

        response = client.post(
            API_URL,
            headers=headers,
            json={"prompt": PROMPT, "model": MODEL}
        )

        elapsed = time.perf_counter() - start

        response.raise_for_status()
        data = response.json()

        metrics = data.get("metrics", {})

        tokens = metrics.get("tokens_generated", 0)
        latency = metrics.get("latency_seconds", elapsed)
        speed = metrics.get("tokens_per_second", 0)

        result = {
            "run": run,
            "timestamp": datetime.now().isoformat(
                timespec="seconds"
            ),
            "model": data.get("model", MODEL),
            "http_status": response.status_code,
            "latency_seconds": latency,
            "client_elapsed_seconds": round(elapsed, 3),
            "tokens_generated": tokens,
            "tokens_per_second": speed,
            "cpu_usage_after_percent": psutil.cpu_percent(
                interval=0.2
            ),
            "ram_usage_percent": psutil.virtual_memory().percent
        }

        results.append(result)

        print(
            f"Status: {response.status_code} | "
            f"Latency: {latency:.3f}s | "
            f"Tokens: {tokens} | "
            f"Speed: {speed:.2f} tokens/s"
        )

# Export results
output_dir = BASE_DIR / "benchmarks" / "results"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "openinfer_benchmark.csv"

with output_file.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

# Summary
average_latency = sum(
    r["latency_seconds"] for r in results
) / len(results)

average_speed = sum(
    r["tokens_per_second"] for r in results
) / len(results)

print("\n" + "=" * 45)
print("BENCHMARK SUMMARY")
print("=" * 45)
print(f"Successful requests: {len(results)}/{TOTAL_RUNS}")
print(f"Average latency: {average_latency:.3f}s")
print(f"Average generation speed: {average_speed:.2f} tokens/s")
print(f"\nResults saved to: {output_file}")
