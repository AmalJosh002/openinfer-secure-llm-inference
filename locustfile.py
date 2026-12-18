import os
from pathlib import Path

from dotenv import load_dotenv
from locust import HttpUser, task, between

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENINFER_API_KEY")

if not API_KEY:
    raise RuntimeError("OPENINFER_API_KEY not found in .env")


class OpenInferUser(HttpUser):

    host = "http://127.0.0.1:8000"

    # Wait 10–15 seconds between requests
    wait_time = between(10, 15)

    @task
    def generate_inference(self):

        with self.client.post(
            "/v1/generate",
            headers={"X-API-Key": API_KEY},
            json={
                "model": "qwen2.5:0.5b",
                "prompt": "Explain the importance of API security in two sentences."
            },
            timeout=120,
            catch_response=True
        ) as response:

            if response.status_code == 200:
                try:
                    result = response.json()

                    if result.get("done"):
                        response.success()
                    else:
                        response.failure("Inference did not complete")

                except ValueError:
                    response.failure("Invalid JSON response")

            else:
                response.failure(
                    f"HTTP {response.status_code}: {response.text[:150]}"
                )
