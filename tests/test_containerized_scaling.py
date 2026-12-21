"""Exercise the shared scaler with simulated Cloud API and replica responses."""

import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import requests


def scaling_config():
    targets = ["public", "triage", "containerized", "public_v7"]
    return {
        "database_identifier_list": targets,
        "database_to_clickhouse_service_map": {target: target for target in targets},
        "clickhouse_service_to_id_map": {target: "service-" + target for target in targets},
        "clickhouse_service_to_small_replica_count_map": dict.fromkeys(targets, 2),
        "clickhouse_service_to_large_replica_count_map": dict.fromkeys(targets, 2),
        "clickhouse_service_to_small_replica_memory_gb_map": dict.fromkeys(targets, 32),
        "clickhouse_service_to_large_replica_memory_gb_map": dict.fromkeys(targets, 48),
        "clickhouse_service_to_max_memory_query_url": dict.fromkeys(targets, "https://example.invalid/replicas"),
        "conf_map": {"api_key_id": "test-key", "api_key_secret": "test-secret",
                     "organization_id": "test-org", "clickhouse_cloud_api_base_url": "https://example.invalid"},
    }


def replicas(*hosts, memory_gb=48):
    rows = [{"host": host, "value": str(memory_gb * 1024 ** 3)} for host in hosts]
    return Mock(ok=True, json=Mock(return_value={"data": rows}))


class ScalingTests(unittest.TestCase):
    def setUp(self):
        self.config = scaling_config()
        self.scaler = runpy.run_path(str(Path(__file__).resolve().parents[1] / "import-scripts/scale_clickhouse_service.py"))

    def test_partial_or_unstable_replicas_delay_import_readiness(self):
        # GIVEN incomplete responses, a connection error, and a replaced replica
        responses = [replicas("a"), replicas(), replicas("a", "a"),
                     replicas("a", "b", memory_gb=32), requests.ConnectionError(),
                     replicas("a", "b"), replicas("a", "c"), replicas("a", "c"), replicas("a", "c")]
        args = SimpleNamespace(database="public", large=True, small=False, max_wait_seconds=900)

        # WHEN scaling waits for readiness
        with patch("requests.patch"), patch("requests.get", side_effect=responses) as query, patch("time.sleep"):
            self.scaler["scale_service"](self.config, args)

        # THEN readiness requires three polls of the same complete replica set
        self.assertEqual(query.call_count, len(responses))

    def test_retiring_host_resets_readiness_even_after_two_successful_polls(self):
        # GIVEN both new replicas answer before a caller reports a retiring host's failure
        for large, size in [(True, 48), (False, 32)]:
            with self.subTest(large=large):
                memory = replicas("a", "b", memory_gb=size)
                args = SimpleNamespace(database="public", large=large, small=not large, max_wait_seconds=900)
                check = Mock(side_effect=[True, True, False, True, True, True])

                # WHEN the caller verifies each complete memory reading
                with patch("requests.patch") as resize, patch("requests.get", return_value=memory), patch("time.sleep"):
                    self.scaler["scale_service"](self.config, args, check_cluster=check)

                # THEN it waits for three fresh successes without repeating the resize
                self.assertEqual(check.call_count, 6)
                resize.assert_called_once()

    def test_incomplete_memory_response_never_counts_as_ready(self):
        # GIVEN two rows followed by a ClickHouse error in the saved memory query
        response = replicas("a", "b")
        response.json.return_value["exception"] = "Connection refused"
        args = SimpleNamespace(database="public")

        # WHEN the scaler checks capacity
        with patch("requests.get", return_value=response):
            rows = self.scaler["replica_memory"](self.config, args, timeout=5)

        # THEN neither partial result can satisfy a poll
        self.assertEqual(rows, [])

    def test_readiness_deadline_fails_even_when_cloud_accepted_scaling(self):
        # GIVEN Cloud accepts resizing but a replica never becomes ready
        now = [0]
        args = SimpleNamespace(database="public", large=True, small=False, max_wait_seconds=20)
        with patch("requests.patch") as update, patch("requests.get", return_value=replicas("a")), \
                patch("time.monotonic", side_effect=lambda: now[0]), \
                patch("time.sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)):
            # WHEN / THEN the scaler fails instead of starting an import
            with self.assertRaisesRegex(RuntimeError, "not ready within 20s"):
                self.scaler["scale_service"](self.config, args)
        update.assert_called_once()


if __name__ == "__main__":
    unittest.main()
