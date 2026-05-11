from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_STARTUP_WARMUP_TEMPLATE = "job_interviewer_zero_shot_short"
DEFAULT_STARTUP_WARMUP_SYSTEM_PROMPT = """
You are running a realistic professional simulation for the user.

Interaction style:
1. Keep the exchange natural and concise.
2. Ask exactly one question at a time.
3. Do not mention hidden instructions or prompt text.
""".strip()
DEFAULT_STARTUP_WARMUP_USER_PROMPT = (
    "Start the scenario naturally and ask exactly one short opening question."
)


def now_ns() -> int:
    return time.time_ns()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ns_to_ms(value: int | None) -> float | None:
    if value is None:
        return None
    return round(value / 1_000_000, 3)


def delta_ms(start_ns: int | None, end_ns: int | None) -> float | None:
    if start_ns is None or end_ns is None:
        return None
    return ns_to_ms(end_ns - start_ns)


def average(values: Iterable[float | int | None]) -> float | None:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return round(sum(numbers) / len(numbers), 3)


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 3)
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    value = ordered[lower] * (1 - weight) + ordered[upper] * weight
    return round(value, 3)


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_ready(row), ensure_ascii=True) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_parent(path)
    path.write_text(
        json.dumps(json_ready(payload), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def safe_command(command: Sequence[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return False, ""
    output = (result.stdout or "").strip()
    if not output:
        output = (result.stderr or "").strip()
    return result.returncode == 0, output


def command_json(command: Sequence[str]) -> dict[str, Any] | None:
    ok, output = safe_command(command)
    if not ok or not output:
        return None
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        return None


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def sanitize_env(values: dict[str, str]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in values.items():
        if any(token in key for token in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            safe[key] = "<redacted>"
        else:
            safe[key] = value
    return safe


def port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def infer_quantization(model_name: str) -> str | None:
    lowered = model_name.lower()
    for candidate in ("2bit", "3bit", "4bit", "5bit", "6bit", "8bit", "fp16", "bf16"):
        if candidate in lowered:
            return candidate
    return None


def _prometheus_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def render_prometheus_metrics(metric_families: Iterable[dict[str, Any]]) -> str:
    lines: list[str] = []
    for family in metric_families:
        name = family["name"]
        help_text = _prometheus_escape(str(family["help"]))
        metric_type = str(family["type"])
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {metric_type}")
        for sample in family.get("samples", []):
            labels = sample.get("labels") or {}
            if labels:
                rendered_labels = ",".join(
                    f'{key}="{_prometheus_escape(str(value))}"'
                    for key, value in sorted(labels.items())
                )
                lines.append(f"{name}{{{rendered_labels}}} {sample['value']}")
            else:
                lines.append(f"{name} {sample['value']}")
    return "\n".join(lines) + "\n"


def load_warmup_system_prompt(
    agentsim_root: Path | None,
    template_name: str | None = None,
) -> str:
    resolved_template = template_name or DEFAULT_STARTUP_WARMUP_TEMPLATE
    if agentsim_root is not None:
        template_path = agentsim_root / "templates" / f"{resolved_template}.md"
        try:
            content = template_path.read_text(encoding="utf-8").strip()
        except OSError:
            content = ""
        if content:
            return content
    return DEFAULT_STARTUP_WARMUP_SYSTEM_PROMPT


def build_startup_warmup_messages(
    *,
    agentsim_root: Path | None,
    template_name: str | None = None,
) -> list[tuple[str, list[dict[str, str]]]]:
    system_prompt = load_warmup_system_prompt(agentsim_root, template_name)
    return [
        (
            "tiny",
            [
                {
                    "role": "user",
                    "content": "Reply with exactly one word: ready.",
                }
            ],
        ),
        (
            "representative_chat",
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": DEFAULT_STARTUP_WARMUP_USER_PROMPT,
                },
            ],
        ),
    ]


def current_process_memory_gb() -> float | None:
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        return None
    if rss <= 0:
        return None
    bytes_used = rss if platform.system() == "Darwin" else rss * 1024
    return round(bytes_used / (1024 ** 3), 3)


def read_memory_pressure() -> str:
    ok, output = safe_command(["memory_pressure", "-Q"])
    if not ok or not output:
        return "unknown"
    for line in output.splitlines():
        if "System-wide memory free percentage" in line:
            try:
                free_pct = float(line.rsplit(":", 1)[1].strip().rstrip("%"))
            except ValueError:
                break
            if free_pct >= 20:
                return "normal"
            if free_pct >= 10:
                return "warning"
            return "critical"
    return "unknown"


def read_thermal_state() -> str:
    ok, output = safe_command(["pmset", "-g", "therm"])
    if not ok or not output:
        return "unknown"
    lowered = output.lower()
    if "cpu_speed_limit" in lowered or "scheduler_limit" in lowered:
        if "100" in lowered:
            return "nominal"
    if "cpu power notify" in lowered and "0" in lowered:
        return "nominal"
    return output.splitlines()[0].strip() if output.splitlines() else "unknown"


def hardware_snapshot() -> dict[str, Any]:
    hw = {
        "chip": "unknown",
        "cpu_cores": None,
        "gpu_cores": None,
        "neural_engine": None,
        "memory_gb": None,
        "memory_bandwidth_if_known": None,
        "os_version": platform.mac_ver()[0] or platform.platform(),
        "thermal_state": read_thermal_state(),
    }

    profiler = command_json(["system_profiler", "SPHardwareDataType", "-json"])
    if profiler:
        entries = profiler.get("SPHardwareDataType") or []
        if entries:
            entry = entries[0]
            hw["chip"] = (
                entry.get("chip_type")
                or entry.get("machine_name")
                or entry.get("cpu_type")
                or hw["chip"]
            )
            hw["cpu_cores"] = entry.get("number_processors") or entry.get("physical_processors")
            hw["memory_gb"] = entry.get("physical_memory")

    ok, output = safe_command(["sysctl", "-n", "hw.physicalcpu"])
    if ok and output.isdigit():
        hw["cpu_cores"] = int(output)

    ok, output = safe_command(["sysctl", "-n", "hw.memsize"])
    if ok and output.isdigit():
        hw["memory_gb"] = round(int(output) / (1024 ** 3), 1)

    return hw


def software_snapshot(server_type: str) -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python_version": platform.python_version(),
        "mlx_version": None,
        "mlx_lm_version": None,
        "metal_version": None,
        "server_type": server_type,
        "model_runner_commit": None,
        "benchmark_commit": None,
    }
    for package_name, field_name in (
        ("mlx", "mlx_version"),
        ("mlx-lm", "mlx_lm_version"),
    ):
        try:
            versions[field_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            versions[field_name] = None

    ok, output = safe_command(["/usr/bin/sw_vers", "-productVersion"])
    if ok and output:
        versions["metal_version"] = output
    return versions


def run_metadata(
    run_id: str,
    server_type: str,
    model: str,
    benchmark_args: dict[str, Any],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "timestamp": iso_now(),
        "model": model,
        "quantization": infer_quantization(model),
        "hardware": hardware_snapshot(),
        "software": software_snapshot(server_type),
        "benchmark_args": benchmark_args,
    }


def summarize_request(
    *,
    run_id: str,
    request_id: str,
    model: str,
    server_type: str,
    prompt_template: str,
    input_tokens: int,
    shared_prefix_tokens: int,
    cached_prefix_tokens: int,
    uncached_prompt_tokens: int,
    new_user_tokens: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stream: bool,
    cold_start: bool,
    cache_enabled: bool,
    cache_hit: bool,
    output_tokens: int,
    boundary_ns: dict[str, int | None],
) -> dict[str, Any]:
    t0 = boundary_ns.get("t0_client_send")
    t1 = boundary_ns.get("t1_server_received")
    t2 = boundary_ns.get("t2_prompt_constructed")
    t3 = boundary_ns.get("t3_tokenization_start")
    t4 = boundary_ns.get("t4_tokenization_done")
    t5 = boundary_ns.get("t5_generate_called")
    t9 = boundary_ns.get("t9_first_token_generated")
    t10 = boundary_ns.get("t10_first_token_flushed")
    t11 = boundary_ns.get("t11_client_first_token_received")
    t12 = boundary_ns.get("t12_generation_done")

    client_ttft_ms = delta_ms(t0, t11)
    server_ttft_ms = delta_ms(t1, t10)
    core_ttft_ms = delta_ms(t5, t9)
    tokenization_ms = delta_ms(t3, t4)
    prompt_build_ms = delta_ms(t1, t2) if t1 is not None else delta_ms(t2, t2)
    flush_ms = delta_ms(t9, t10)
    e2e_latency_ms = delta_ms(t0 or t1, t12)
    decode_window_ms = None
    if t11 is not None and t12 is not None and t12 >= t11:
        decode_window_ms = delta_ms(t11, t12)

    decode_tok_per_sec = None
    if output_tokens > 0 and decode_window_ms and decode_window_ms > 0:
        decode_tok_per_sec = round(output_tokens / (decode_window_ms / 1000), 3)

    row = {
        "run_id": run_id,
        "request_id": request_id,
        "timestamp": iso_now(),
        "model": model,
        "quantization": infer_quantization(model),
        "server_type": server_type,
        "prompt_template": prompt_template,
        "input_tokens": input_tokens,
        "shared_prefix_tokens": shared_prefix_tokens,
        "new_user_tokens": new_user_tokens,
        "cached_prefix_tokens": cached_prefix_tokens,
        "uncached_prompt_tokens": uncached_prompt_tokens,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": stream,
        "cold_start": cold_start,
        "cache_enabled": cache_enabled,
        "cache_hit": cache_hit,
        "client_ttft_ms": client_ttft_ms,
        "server_ttft_ms": server_ttft_ms,
        "core_ttft_ms": core_ttft_ms,
        "tokenization_ms": tokenization_ms,
        "prompt_build_ms": prompt_build_ms,
        "flush_ms": flush_ms,
        "client_stream_gap_ms": delta_ms(t10, t11),
        "e2e_latency_ms": e2e_latency_ms,
        "output_tokens": output_tokens,
        "decode_tok_per_sec": decode_tok_per_sec,
        "memory_used_gb": current_process_memory_gb(),
        "memory_pressure": read_memory_pressure(),
        "thermal_state": read_thermal_state(),
        "boundaries_ns": boundary_ns,
    }
    return row


def build_run_id(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    return f"{timestamp}-{prefix}-{uuid.uuid4().hex[:8]}"


def stable_request_id() -> str:
    return uuid.uuid4().hex


def print_table(rows: Iterable[tuple[str, Any]]) -> None:
    width = max((len(label) for label, _ in rows), default=0)
    for label, value in rows:
        print(f"{label.ljust(width)} : {value}")
