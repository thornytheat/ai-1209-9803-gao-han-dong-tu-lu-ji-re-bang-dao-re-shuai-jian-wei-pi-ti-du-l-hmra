"""Command-line interface for permafrost_rod (demo, bench, fault-replay, serve)."""

from __future__ import annotations

import argparse
import json
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from .http_api import create_http_server
from .pipeline import PermafrostSubgradePipeline, dataclass_to_jsonable
from .tundra_replay.service import TundraReplayVerifier, generate_synthetic_array


def _default_sample_paths() -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "sample_data" / "kunlun_section_k12.json",
        root / "sample_data" / "kunlun_section_k48.json",
    ]
    return [p for p in candidates if p.is_file()]


def run_demo(sample_path: str | None = None) -> dict[str, Any]:
    """Run an end-to-end demonstration ingesting sample thermistor windows."""
    pipeline = PermafrostSubgradePipeline(":memory:")
    try:
        paths = [Path(sample_path)] if sample_path else _default_sample_paths()
        results: list[dict[str, Any]] = []
        if paths:
            for idx, p in enumerate(paths):
                payload = pipeline.load_sample_payload(p)
                payload["micro_batch_size"] = 3 if idx == 0 else 2
                results.append(pipeline.ingest_payload_dict(payload))
        else:
            synthetic = generate_synthetic_array(36, include_thaw_outlier=True)
            results.append(
                pipeline.ingest_window(
                    window_id="synthetic-kunlun-demo",
                    raw_readings=synthetic,
                    cutoff_ts=1737158400.0,
                    season_day=42,
                    micro_batch_size=4,
                )
            )
        return {
            "command": "demo",
            "windows_processed": len(results),
            "window_results": results,
            "ledger_status": pipeline.get_status(),
        }
    finally:
        pipeline.close()


def run_bench(items: int = 360, batches: int = 6) -> dict[str, Any]:
    """Measure throughput, p95 latency, and tracemalloc peak memory."""
    if items <= 0 or batches <= 0:
        raise ValueError("--items and --batches must be positive integers")

    dataset = generate_synthetic_array(items, seed=9803)
    micro_batch_size = max(1, items // max(batches, 1))
    latencies_ms: list[float] = []

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    pipeline = PermafrostSubgradePipeline(":memory:")
    try:
        total_start = time.perf_counter_ns()
        for b_idx in range(batches):
            t0 = time.perf_counter_ns()
            pipeline.ingest_window(
                window_id=f"bench-w{b_idx + 1:03d}",
                raw_readings=dataset,
                cutoff_ts=1737158400.0,
                season_day=30 + b_idx,
                micro_batch_size=micro_batch_size,
            )
            latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        total_sec = max((time.perf_counter_ns() - total_start) / 1_000_000_000.0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        pipeline.close()
        if not was_tracing:
            tracemalloc.stop()

    ordered_lat = sorted(latencies_ms)
    p95_idx = min(len(ordered_lat) - 1, max(0, int(len(ordered_lat) * 0.95 + 0.9999) - 1))
    total_items = items * batches
    return {
        "command": "bench",
        "items": items,
        "batches": batches,
        "total_items_processed": total_items,
        "throughput_items_per_s": round(total_items / total_sec, 2),
        "p95_ms": round(ordered_lat[p95_idx], 3),
        "mean_ms": round(sum(ordered_lat) / len(ordered_lat), 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fault_replay(items: int = 48) -> dict[str, Any]:
    """Execute 6-mode parity matrix, fault replay, and linear-memory probe."""
    verifier = TundraReplayVerifier()
    dataset = generate_synthetic_array(max(18, items), seed=9803, include_thaw_outlier=True)
    parity = verifier.run_parity_suite(dataset)
    faults = verifier.run_fault_replay(dataset)
    memory = verifier.probe_linear_memory(scales=(120, 360, 720))
    return {
        "command": "fault-replay",
        "parity_suite": dataclass_to_jsonable(parity),
        "fault_replay": dataclass_to_jsonable(faults),
        "memory_probe": dataclass_to_jsonable(memory),
        "all_passed": bool(parity.all_invariant and faults.all_fault_guards_passed and memory.linear_bounded),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="permafrost_rod",
        description="Permafrost embankment thermosyphon conductance-decay evaluation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run sample thermistor window evaluation")
    p_demo.add_argument("--sample", default=None, help="Optional JSON sample payload path")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=360, help="Readings per batch window")
    p_bench.add_argument("--batches", type=int, default=6, help="Number of sequential windows")

    p_fault = sub.add_parser("fault-replay", help="Run parity matrix and fault injection replay")
    p_fault.add_argument("--items", type=int, default=48, help="Synthetic borehole readings count")

    p_serve = sub.add_parser("serve", help="Run pure-stdlib HTTP diagnostic and ingestion API")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("PERMAFROST_DB_PATH", ":memory:"),
        help="SQLite database path (default: :memory: or PERMAFROST_DB_PATH)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        print(json.dumps(run_demo(sample_path=args.sample), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(items=args.items, batches=args.batches), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        report = run_fault_replay(items=args.items)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["all_passed"] else 1
    if args.command == "serve":
        pipeline = PermafrostSubgradePipeline(db_path=args.db)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
