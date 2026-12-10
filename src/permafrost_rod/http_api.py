"""Pure-stdlib ThreadingHTTPServer API and direct-dispatch router for permafrost_rod."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .borehole_frames.contracts import FrameValidationError
from .cond_grad_sched.contracts import CalibrationEpochMismatchError
from .pipeline import PermafrostSubgradePipeline
from .subgrade_ckpt_db.contracts import (
    IdempotencyConflictError,
    OptimisticConcurrencyError,
    WindowNotFoundError,
)

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active calibration epoch"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API endpoints"},
    {"method": "POST", "path": "/api/v1/subgrade/ingest", "summary": "Submit thermistor window readings"},
    {"method": "GET", "path": "/api/v1/subgrade/status", "summary": "Query calibration and ledger status"},
    {"method": "POST", "path": "/api/v1/subgrade/retract", "summary": "Retract late borehole window"},
    {"method": "POST", "path": "/api/v1/subgrade/rollback", "summary": "Rollback parameters with epoch fence"},
)


class SubgradeRouter:
    """Stateless HTTP route dispatcher delegating domain work to PermafrostSubgradePipeline."""

    def __init__(self, pipeline: PermafrostSubgradePipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method + path + raw JSON body into (status_code, payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                active = self._pipeline.store.get_active_calibration()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "permafrost_rod",
                    "active_epoch": active.calibration_epoch,
                    "conductance_coeff": round(active.conductance_coeff, 10),
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

            if verb == "GET" and path == "/api/v1/subgrade/status":
                return HTTPStatus.OK, self._pipeline.get_status()

            if verb == "POST" and path == "/api/v1/subgrade/ingest":
                payload = self._decode_json(body_bytes)
                result = self._pipeline.ingest_payload_dict(payload)
                return HTTPStatus.OK, result

            if verb == "POST" and path == "/api/v1/subgrade/retract":
                payload = self._decode_json(body_bytes)
                window_id = str(payload.get("window_id", "")).strip()
                if not window_id:
                    return HTTPStatus.BAD_REQUEST, {"error": "Missing non-empty 'window_id'"}
                reason = str(payload.get("reason", "late_borehole_fault"))
                return HTTPStatus.OK, self._pipeline.retract_window(window_id, reason=reason)

            if verb == "POST" and path == "/api/v1/subgrade/rollback":
                payload = self._decode_json(body_bytes)
                if "target_epoch" not in payload:
                    return HTTPStatus.BAD_REQUEST, {"error": "Missing required 'target_epoch'"}
                target_epoch = int(payload["target_epoch"])
                reason = str(payload.get("reason", "operator_rollback"))
                return HTTPStatus.OK, self._pipeline.rollback_to_epoch(target_epoch, reason=reason)

            return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}

        except (FrameValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except (
            OptimisticConcurrencyError,
            IdempotencyConflictError,
            CalibrationEpochMismatchError,
        ) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except WindowNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except Exception as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Internal error: {exc}"}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("Request body must not be empty")
        data = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data


def create_http_server(
    pipeline: PermafrostSubgradePipeline,
    host: str = "0.0.0.0",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the provided pipeline and router."""
    router = SubgradeRouter(pipeline)

    class SubgradeHTTPHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), SubgradeHTTPHandler)
    server.daemon_threads = True
    return server
