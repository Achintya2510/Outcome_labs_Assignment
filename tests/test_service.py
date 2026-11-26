import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.models import JobState


SCHEMA = {
    "name": "test",
    "fields": {
        "property_name": {
            "name": "Property Name",
            "description": "Name printed in the document",
        }
    },
}


def fake_extractor(job, _settings, update_stage):
    update_stage("VERIFYING")
    return (
        {
            "entries": [
                {
                    "property_name": {
                        "value": "Example Property",
                        "citation": "[CSV row 2] A2=Example Property",
                        "confidence": 1.0,
                        "source_locations": ["CSV row 2"],
                    }
                }
            ],
            "metadata": {
                "model_calls": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0,
                "latency_ms": 1,
            },
        },
        False,
    )


class ServiceContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.environment = patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://gateway.invalid/v1",
                "LLM_API_KEY": "test-key",
                "DATA_DIR": self.temporary_directory.name,
                "MAX_WORKERS": "2",
            },
        )
        self.environment.start()
        get_settings.cache_clear()
        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()
        app.state.manager.extractor = fake_extractor

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        get_settings.cache_clear()
        self.environment.stop()
        self.temporary_directory.cleanup()

    def test_health_and_async_job_lifecycle(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        started = time.monotonic()
        response = self.client.post(
            "/jobs",
            files={"file": ("example.csv", b"name\nExample Property\n", "text/csv")},
            data={"schema": json.dumps(SCHEMA)},
            headers={"X-Organization-Id": "tenant-a"},
        )
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["job_id"]

        final = None
        for _ in range(50):
            polled = self.client.get(
                f"/jobs/{job_id}", headers={"X-Organization-Id": "tenant-a"}
            )
            if polled.json()["status"] in {"SUCCESS", "PARTIAL", "FAILED"}:
                final = polled.json()
                break
            time.sleep(0.02)
        self.assertIsNotNone(final)
        self.assertEqual(final["status"], "SUCCESS")
        self.assertEqual(final["result"]["entries"][0]["property_name"]["value"], "Example Property")

        hidden = self.client.get(
            f"/jobs/{job_id}", headers={"X-Organization-Id": "tenant-b"}
        )
        self.assertEqual(hidden.status_code, 404)
        self.assertEqual(hidden.json()["code"], "JOB_NOT_FOUND")

        changed = app.state.manager.store.transition(job_id, JobState.FAILED)
        self.assertFalse(changed)

    def test_rejects_invalid_inputs(self):
        bad_file = self.client.post(
            "/jobs",
            files={"file": ("example.txt", b"hello", "text/plain")},
            data={"schema": json.dumps(SCHEMA)},
        )
        self.assertEqual(bad_file.status_code, 400)
        self.assertEqual(bad_file.json()["code"], "UNSUPPORTED_FILE_TYPE")

        bad_schema = self.client.post(
            "/jobs",
            files={"file": ("example.csv", b"x\ny", "text/csv")},
            data={"schema": "not-json"},
        )
        self.assertEqual(bad_schema.status_code, 400)
        self.assertEqual(bad_schema.json()["code"], "INVALID_SCHEMA")


if __name__ == "__main__":
    unittest.main()
