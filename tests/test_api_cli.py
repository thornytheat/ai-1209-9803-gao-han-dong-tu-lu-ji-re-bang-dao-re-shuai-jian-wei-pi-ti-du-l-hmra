"""Tests for HTTP API routing, localhost smoke endpoint, and CLI subcommands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from urllib.request import urlopen

from permafrost_rod.cli import main as cli_main
from permafrost_rod.http_api import SubgradeRouter, create_http_server
from permafrost_rod.pipeline import PermafrostSubgradePipeline


def _sample_payload() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "sample_data" / "kunlun_section_k12.json").read_text(encoding="utf-8"))


class TestApiAndCli(unittest.TestCase):
    def test_router_healthz_routes_and_status(self) -> None:
        pipeline = PermafrostSubgradePipeline(":memory:")
        try:
            router = SubgradeRouter(pipeline)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_epoch"], 1)

            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/subgrade/ingest", paths)
            self.assertIn("/api/v1/subgrade/rollback", paths)
            self.assertIn("/api/v1/subgrade/retract", paths)

            code, status = router.dispatch("GET", "/api/v1/subgrade/status")
            self.assertEqual(code, 200)
            self.assertEqual(status["committed_windows"], 0)
        finally:
            pipeline.close()

    def test_router_ingest_idempotency_retract_and_rollback_lifecycle(self) -> None:
        pipeline = PermafrostSubgradePipeline(":memory:")
        try:
            router = SubgradeRouter(pipeline)
            payload = _sample_payload()
            body = json.dumps(payload).encode("utf-8")

            code, res1 = router.dispatch("POST", "/api/v1/subgrade/ingest", body)
            self.assertEqual(code, 200)
            self.assertFalse(res1["idempotent_replay"])
            self.assertEqual(res1["calibration_epoch"], 2)
            self.assertEqual(res1["rejected_future_count"], 1)
            self.assertEqual(res1["masked_probe_count"], 1)

            # Re-submitting identical window_id is idempotent
            code_dup, res_dup = router.dispatch("POST", "/api/v1/subgrade/ingest", body)
            self.assertEqual(code_dup, 200)
            self.assertTrue(res_dup["idempotent_replay"])

            # Retract committed window
            ret_body = json.dumps({"window_id": payload["window_id"], "reason": "probe_drift"}).encode("utf-8")
            code_ret, res_ret = router.dispatch("POST", "/api/v1/subgrade/retract", ret_body)
            self.assertEqual(code_ret, 200)
            self.assertEqual(res_ret["new_epoch"], 3)

            # Rollback to epoch 1
            rb_body = json.dumps({"target_epoch": 1, "reason": "reset"}).encode("utf-8")
            code_rb, res_rb = router.dispatch("POST", "/api/v1/subgrade/rollback", rb_body)
            self.assertEqual(code_rb, 200)
            self.assertEqual(res_rb["new_epoch"], 4)
        finally:
            pipeline.close()

    def test_router_error_codes_for_bad_request_conflict_and_not_found(self) -> None:
        pipeline = PermafrostSubgradePipeline(":memory:")
        try:
            router = SubgradeRouter(pipeline)
            code, _ = router.dispatch("POST", "/api/v1/subgrade/ingest", b"not-json")
            self.assertEqual(code, 400)

            payload = _sample_payload()
            payload["expected_epoch"] = 99
            code, _ = router.dispatch("POST", "/api/v1/subgrade/ingest", json.dumps(payload).encode("utf-8"))
            self.assertEqual(code, 409)

            code, _ = router.dispatch("POST", "/api/v1/subgrade/rollback", json.dumps({"target_epoch": 77}).encode("utf-8"))
            self.assertEqual(code, 404)

            code, _ = router.dispatch("GET", "/nonexistent")
            self.assertEqual(code, 404)
        finally:
            pipeline.close()

    def test_ephemeral_localhost_http_server_healthz_smoke(self) -> None:
        pipeline = PermafrostSubgradePipeline(":memory:")
        server = create_http_server(pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "permafrost_rod")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()

    def test_cli_demo_subcommand_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertGreaterEqual(data["windows_processed"], 1)

    def test_cli_bench_and_fault_replay_subcommands(self) -> None:
        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(rc_bench, 0)
        bench_data = json.loads(buf_bench.getvalue())
        self.assertGreater(bench_data["throughput_items_per_s"], 0.0)
        self.assertGreaterEqual(bench_data["peak_memory_kb"], 0.0)

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay", "--items", "24"])
        self.assertEqual(rc_fault, 0)
        fault_data = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_data["all_passed"])

    def test_router_ingests_k48_sample_and_quarantines_thaw_section(self) -> None:
        root = Path(__file__).resolve().parents[1]
        k48 = json.loads((root / "sample_data" / "kunlun_section_k48.json").read_text(encoding="utf-8"))
        pipeline = PermafrostSubgradePipeline(":memory:")
        try:
            router = SubgradeRouter(pipeline)
            code, res = router.dispatch("POST", "/api/v1/subgrade/ingest", json.dumps(k48).encode("utf-8"))
            self.assertEqual(code, 200)
            self.assertIn("K48-THAW", res["arbiter_summary"]["quarantined_sections"])
            self.assertEqual(res["masked_padding_count"], 1)
        finally:
            pipeline.close()

