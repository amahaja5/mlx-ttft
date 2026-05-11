from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from common import percentile, print_table


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def resolve_metric(rows: list[dict[str, Any]], requested: str) -> str:
    if requested != "auto":
        return requested
    for candidate in ("client_ttft_ms", "server_ttft_ms", "core_ttft_ms", "e2e_latency_ms"):
        if any(row.get(candidate) is not None for row in rows):
            return candidate
    return "client_ttft_ms"


def summarize(rows: list[dict[str, Any]], metric: str) -> None:
    grouped: dict[tuple[str, str, int, bool], list[float]] = defaultdict(list)
    for row in rows:
        ttft = row.get(metric)
        if ttft is None:
            continue
        key = (
            row.get("server_type", "unknown"),
            row.get("prompt_template", "unknown"),
            int(row.get("input_tokens") or 0),
            bool(row.get("cache_hit", False)),
        )
        grouped[key].append(float(ttft))

    for (server_type, prompt_template, input_tokens, cache_hit), values in sorted(grouped.items()):
        print_table(
            [
                ("metric", metric),
                ("server_type", server_type),
                ("prompt_template", prompt_template),
                ("input_tokens", input_tokens),
                ("cache_hit", cache_hit),
                ("count", len(values)),
                ("p50_ms", percentile(values, 0.50)),
                ("p90_ms", percentile(values, 0.90)),
                ("p99_ms", percentile(values, 0.99)),
                ("min_ms", round(min(values), 3)),
                ("max_ms", round(max(values), 3)),
            ]
        )
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize TTFT benchmark results")
    parser.add_argument("jsonl", type=Path)
    parser.add_argument(
        "--metric",
        default="auto",
        choices=["auto", "client_ttft_ms", "server_ttft_ms", "core_ttft_ms", "e2e_latency_ms"],
    )
    args = parser.parse_args()
    rows = load_rows(args.jsonl)
    summarize(rows, resolve_metric(rows, args.metric))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
