from __future__ import annotations

import asyncio
import copy
import json
import logging
import subprocess
import sys
import time
import warnings
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from common import (
    append_jsonl,
    average,
    build_startup_warmup_messages,
    current_process_memory_gb,
    delta_ms,
    DEFAULT_STARTUP_WARMUP_TEMPLATE,
    infer_quantization,
    iso_now,
    now_ns,
    percentile,
    port_open,
    read_memory_pressure,
    read_thermal_state,
    render_prometheus_metrics,
)


LOGGER = logging.getLogger("mlx_tftt_server")
DEFAULT_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
DEFAULT_PROXY_LOG_PATH = Path(__file__).resolve().parent / "results" / "production_proxy.jsonl"
HOP_BY_HOP_HEADERS = {
    "connection",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

_MLX_DEVICE_INFO_COMPAT_INSTALLED = False


def install_mlx_device_info_compat() -> None:
    """Route older mlx_lm device metadata calls to the current MLX API."""
    global _MLX_DEVICE_INFO_COMPAT_INSTALLED
    if _MLX_DEVICE_INFO_COMPAT_INSTALLED:
        return

    warnings.filterwarnings(
        "ignore",
        message=(
            r"mx\.metal\.device_info is deprecated and will be removed in a "
            r"future version\. Use mx\.device_info instead\."
        ),
    )

    try:
        import mlx.core as mx
    except Exception:
        _MLX_DEVICE_INFO_COMPAT_INSTALLED = True
        return

    device_info = getattr(mx, "device_info", None)
    metal = getattr(mx, "metal", None)
    if device_info is not None and metal is not None:
        try:
            metal.device_info = device_info
        except (AttributeError, TypeError):
            pass

    _MLX_DEVICE_INFO_COMPAT_INSTALLED = True


def normalize_text(value: str) -> str:
    return " ".join(value.split())


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def request_headers_for_upstream(request: Request) -> dict[str, str]:
    return {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }


def response_headers_for_downstream(headers: httpx.Headers) -> dict[str, str]:
    forwarded: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in HOP_BY_HOP_HEADERS:
            continue
        forwarded[key] = value
    return forwarded


class BaseServerRuntime:
    app_title = "MLX TTFT Server"
    benchmark_recent_enabled = True

    def __init__(
        self,
        *,
        model_name: str,
        log_path: Path | None,
        recent_limit: int = 250,
    ) -> None:
        self.model_name = model_name
        self.log_path = log_path
        self.records: dict[str, dict[str, Any]] = {}
        self.recent_request_ids: deque[str] = deque(maxlen=recent_limit)

    async def startup(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def health_payload(self) -> dict[str, Any]:
        return {"status": "ok", "model": self.model_name}

    def models_payload(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_name,
                    "object": "model",
                    "owned_by": "mlx-tftt",
                }
            ],
        }

    def metrics_payload(self) -> str:
        raise NotImplementedError

    def register_routes(self, app: FastAPI) -> None:
        raise NotImplementedError

    def store_record(self, request_id: str, record: dict[str, Any]) -> None:
        self.records[request_id] = record
        self.recent_request_ids.append(request_id)
        if self.log_path is not None:
            append_jsonl(self.log_path, record)

    def recent_records(self, limit: int) -> list[dict[str, Any]]:
        request_ids = list(self.recent_request_ids)[-limit:]
        return [self.records[request_id] for request_id in reversed(request_ids)]

    def record_for_request(self, request_id: str) -> dict[str, Any] | None:
        return self.records.get(request_id)


class DirectRuntime(BaseServerRuntime):
    app_title = "TTFT Optimization Server"

    def __init__(
        self,
        *,
        model_name: str,
        trust_remote_code: bool,
        log_path: Path | None,
        agentsim_root: Path,
        startup_warmup_enabled: bool,
        startup_warmup_template: str,
        startup_warmup_max_tokens: int,
    ) -> None:
        super().__init__(model_name=model_name, log_path=log_path)
        self.trust_remote_code = trust_remote_code
        self.agentsim_root = agentsim_root
        self.startup_warmup_enabled = startup_warmup_enabled
        self.startup_warmup_template = startup_warmup_template
        self.startup_warmup_max_tokens = startup_warmup_max_tokens
        self.model = None
        self.tokenizer = None
        self.session_caches: dict[str, dict[str, Any]] = {}
        self.startup_warmup_status = "pending" if startup_warmup_enabled else "disabled"
        self.startup_warmup_error: str | None = None

    def load(self) -> tuple[Any, Any]:
        if self.model is None or self.tokenizer is None:
            install_mlx_device_info_compat()
            from mlx_lm import load

            tokenizer_config: dict[str, Any] = {}
            if self.trust_remote_code:
                tokenizer_config["trust_remote_code"] = True

            self.model, self.tokenizer = load(
                self.model_name,
                tokenizer_config=tokenizer_config or None,
            )
        return self.model, self.tokenizer

    def make_prompt_cache(self) -> Any:
        install_mlx_device_info_compat()
        from mlx_lm.models.cache import make_prompt_cache

        model, _ = self.load()
        return make_prompt_cache(model)

    def tokenize_messages(
        self, messages: list[dict[str, Any]], add_generation_prompt: bool
    ) -> list[int]:
        _, tokenizer = self.load()
        return list(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
        )

    def prefill_session(
        self, session_id: str, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        install_mlx_device_info_compat()
        from mlx_lm import stream_generate

        model, _ = self.load()
        prompt_tokens = self.tokenize_messages(messages, add_generation_prompt=False)
        prompt_cache = self.make_prompt_cache()
        for _ in stream_generate(
            model=model,
            tokenizer=self.tokenizer,
            prompt=prompt_tokens,
            max_tokens=0,
            prompt_cache=prompt_cache,
        ):
            pass
        self.session_caches[session_id] = {
            "model": self.model_name,
            "prompt_cache": prompt_cache,
            "shared_prefix_tokens": prompt_tokens,
            "updated_at": iso_now(),
        }
        return {
            "session_id": session_id,
            "shared_prefix_tokens": len(prompt_tokens),
            "updated_at": self.session_caches[session_id]["updated_at"],
        }

    def run_startup_warmups(self) -> None:
        if not self.startup_warmup_enabled:
            self.startup_warmup_status = "disabled"
            return

        install_mlx_device_info_compat()
        from mlx_lm import stream_generate

        self.startup_warmup_status = "running"
        self.startup_warmup_error = None
        model, _ = self.load()
        try:
            for label, messages in build_startup_warmup_messages(
                agentsim_root=self.agentsim_root,
                template_name=self.startup_warmup_template,
            ):
                prompt_tokens = self.tokenize_messages(messages, add_generation_prompt=True)
                logging.info(
                    "Running startup warmup '%s' with %s prompt tokens",
                    label,
                    len(prompt_tokens),
                )
                for _ in stream_generate(
                    model=model,
                    tokenizer=self.tokenizer,
                    prompt=prompt_tokens,
                    max_tokens=self.startup_warmup_max_tokens,
                ):
                    pass
            self.startup_warmup_status = "ready"
        except Exception as exc:
            self.startup_warmup_status = "error"
            self.startup_warmup_error = f"{type(exc).__name__}: {exc}"
            logging.exception("Startup warmup failed")

    async def startup(self) -> None:
        await asyncio.to_thread(self.run_startup_warmups)

    async def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": self.model_name,
            "startup_warmup_status": self.startup_warmup_status,
            "startup_warmup_error": self.startup_warmup_error,
        }

    def metrics_payload(self) -> str:
        recent = self.recent_records(20)
        latest = recent[0] if recent else None
        completed_requests = len(self.records)
        cache_hits = sum(1 for record in self.records.values() if record.get("cache_hit"))
        labels = {
            "model": self.model_name,
            "quantization": infer_quantization(self.model_name) or "unknown",
            "server_type": "direct_python_api",
        }
        payload = render_prometheus_metrics(
            [
                {
                    "name": "mlx_tftt_up",
                    "help": "Service health for the TTFT optimization server.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": 1}],
                },
                {
                    "name": "mlx_tftt_startup_warmup_ready",
                    "help": "Whether startup warmup finished successfully before serving traffic.",
                    "type": "gauge",
                    "samples": [
                        {
                            "labels": labels,
                            "value": 1 if self.startup_warmup_status == "ready" else 0,
                        }
                    ],
                },
                {
                    "name": "mlx_tftt_completed_requests_total",
                    "help": "Completed chat completion requests recorded by the server.",
                    "type": "counter",
                    "samples": [{"labels": labels, "value": completed_requests}],
                },
                {
                    "name": "mlx_tftt_cache_hits_total",
                    "help": "Completed requests that reused a cached shared prompt prefix.",
                    "type": "counter",
                    "samples": [{"labels": labels, "value": cache_hits}],
                },
                {
                    "name": "mlx_tftt_memory_used_gb",
                    "help": "Resident memory used by the current server process in gigabytes.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": current_process_memory_gb() or 0}],
                },
                {
                    "name": "mlx_tftt_last_server_ttft_ms",
                    "help": "Server-observed TTFT in milliseconds for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("server_ttft_ms") or 0}],
                },
                {
                    "name": "mlx_tftt_last_core_ttft_ms",
                    "help": "Core inference TTFT in milliseconds for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("core_ttft_ms") or 0}],
                },
                {
                    "name": "mlx_tftt_last_e2e_latency_ms",
                    "help": "End-to-end server latency in milliseconds for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("e2e_latency_ms") or 0}],
                },
                {
                    "name": "mlx_tftt_last_input_tokens",
                    "help": "Prompt tokens for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("input_tokens") or 0}],
                },
                {
                    "name": "mlx_tftt_last_output_tokens",
                    "help": "Completion tokens for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("output_tokens") or 0}],
                },
                {
                    "name": "mlx_tftt_recent_server_ttft_ms_avg",
                    "help": "Average server TTFT in milliseconds across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("server_ttft_ms") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_core_ttft_ms_avg",
                    "help": "Average core inference TTFT in milliseconds across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("core_ttft_ms") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_e2e_latency_ms_avg",
                    "help": "Average end-to-end server latency in milliseconds across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("e2e_latency_ms") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_input_tokens_avg",
                    "help": "Average prompt tokens across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("input_tokens") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_output_tokens_avg",
                    "help": "Average completion tokens across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("output_tokens") for record in recent) or 0}],
                },
            ]
        )
        return payload

    def register_routes(self, app: FastAPI) -> None:
        runtime = self

        @app.post("/v1/prefill")
        async def prefill(request: Request) -> dict[str, Any]:
            try:
                body = await request.json()
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

            session_id = body.get("session_id")
            messages = body.get("messages")
            if not session_id or not isinstance(session_id, str):
                raise HTTPException(status_code=400, detail="session_id is required")
            if not messages or not isinstance(messages, list):
                raise HTTPException(
                    status_code=400, detail="messages must be a non-empty list"
                )

            try:
                return runtime.prefill_session(session_id, messages)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            try:
                body = await request.json()
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

            messages = body.get("messages")
            if not messages or not isinstance(messages, list):
                raise HTTPException(
                    status_code=400, detail="messages must be a non-empty list"
                )

            stream = bool(body.get("stream", False))
            stream_options = body.get("stream_options") or {}
            max_tokens = int(body.get("max_tokens", 128))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            session_id = body.get("session_id")
            request_id = f"chatcmpl-{body.get('request_id') or now_ns()}"
            created = int(time.time())

            install_mlx_device_info_compat()
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler

            boundary_ns: dict[str, int | None] = {
                "t1_server_received": now_ns(),
                "t2_prompt_constructed": None,
                "t3_tokenization_start": None,
                "t4_tokenization_done": None,
                "t5_generate_called": None,
                "t6_prefill_start": None,
                "t7_prefill_done": None,
                "t8_first_decode_start": None,
                "t9_first_token_generated": None,
                "t10_first_token_flushed": None,
                "t12_generation_done": None,
            }

            boundary_ns["t2_prompt_constructed"] = now_ns()
            boundary_ns["t3_tokenization_start"] = now_ns()
            full_prompt_tokens = runtime.tokenize_messages(
                messages, add_generation_prompt=True
            )
            boundary_ns["t4_tokenization_done"] = now_ns()

            cache_hit = False
            shared_prefix_tokens: list[int] = []
            uncached_tokens = full_prompt_tokens
            prompt_cache = runtime.make_prompt_cache()

            if session_id and session_id in runtime.session_caches:
                session = runtime.session_caches[session_id]
                candidate_prefix = session.get("shared_prefix_tokens") or []
                if full_prompt_tokens[: len(candidate_prefix)] == candidate_prefix:
                    cache_hit = True
                    shared_prefix_tokens = list(candidate_prefix)
                    uncached_tokens = full_prompt_tokens[len(candidate_prefix) :]
                    prompt_cache = copy.deepcopy(session["prompt_cache"])

            def progress_callback(processed: int, total: int) -> None:
                current = now_ns()
                if processed > 0 and boundary_ns["t6_prefill_start"] is None:
                    boundary_ns["t6_prefill_start"] = current
                if processed >= total:
                    boundary_ns["t7_prefill_done"] = current

            sampler = make_sampler(temperature, top_p)
            boundary_ns["t5_generate_called"] = now_ns()
            token_stream = stream_generate(
                model=runtime.model,
                tokenizer=runtime.tokenizer,
                prompt=uncached_tokens,
                max_tokens=max_tokens,
                sampler=sampler,
                prompt_cache=prompt_cache,
                prompt_progress_callback=progress_callback,
            )

            output_text_parts: list[str] = []
            output_tokens = 0
            finish_reason = "stop"

            def finalize_record() -> None:
                record = {
                    "request_id": request_id,
                    "timestamp": iso_now(),
                    "model": runtime.model_name,
                    "stream": stream,
                    "cache_hit": cache_hit,
                    "session_id": session_id,
                    "shared_prefix_tokens": len(shared_prefix_tokens),
                    "uncached_prompt_tokens": len(uncached_tokens),
                    "input_tokens": len(full_prompt_tokens),
                    "output_tokens": output_tokens,
                    "boundary_ns": boundary_ns,
                    "server_ttft_ms": delta_ms(
                        boundary_ns["t1_server_received"],
                        boundary_ns["t10_first_token_flushed"],
                    ),
                    "core_ttft_ms": delta_ms(
                        boundary_ns["t5_generate_called"],
                        boundary_ns["t9_first_token_generated"],
                    ),
                    "tokenization_ms": delta_ms(
                        boundary_ns["t3_tokenization_start"],
                        boundary_ns["t4_tokenization_done"],
                    ),
                    "prompt_build_ms": delta_ms(
                        boundary_ns["t1_server_received"],
                        boundary_ns["t2_prompt_constructed"],
                    ),
                    "flush_ms": delta_ms(
                        boundary_ns["t9_first_token_generated"],
                        boundary_ns["t10_first_token_flushed"],
                    ),
                    "e2e_latency_ms": delta_ms(
                        boundary_ns["t1_server_received"],
                        boundary_ns["t12_generation_done"],
                    ),
                }
                runtime.store_record(request_id, record)

            if stream:

                def event_stream():
                    nonlocal output_tokens, finish_reason
                    try:
                        for generation in token_stream:
                            current = now_ns()
                            if boundary_ns["t8_first_decode_start"] is None:
                                boundary_ns["t8_first_decode_start"] = current
                            if boundary_ns["t9_first_token_generated"] is None:
                                boundary_ns["t9_first_token_generated"] = current

                            output_tokens += 1
                            output_text_parts.append(generation.text)
                            finish_reason = generation.finish_reason or finish_reason

                            payload = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": runtime.model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": generation.text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            if boundary_ns["t10_first_token_flushed"] is None:
                                boundary_ns["t10_first_token_flushed"] = now_ns()
                            yield f"data: {json.dumps(payload)}\n\n"

                        final_payload = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": runtime.model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(final_payload)}\n\n"
                        if stream_options.get("include_usage"):
                            usage_payload = {
                                "id": request_id,
                                "object": "chat.completion",
                                "created": created,
                                "model": runtime.model_name,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": len(full_prompt_tokens),
                                    "completion_tokens": output_tokens,
                                    "total_tokens": len(full_prompt_tokens) + output_tokens,
                                },
                            }
                            yield f"data: {json.dumps(usage_payload)}\n\n"
                        yield "data: [DONE]\n\n"
                    finally:
                        boundary_ns["t12_generation_done"] = now_ns()
                        if boundary_ns["t10_first_token_flushed"] is None:
                            boundary_ns["t10_first_token_flushed"] = boundary_ns[
                                "t12_generation_done"
                            ]
                        finalize_record()

                headers = {"x-request-id": request_id}
                return StreamingResponse(
                    event_stream(), media_type="text/event-stream", headers=headers
                )

            try:
                for generation in token_stream:
                    current = now_ns()
                    if boundary_ns["t8_first_decode_start"] is None:
                        boundary_ns["t8_first_decode_start"] = current
                    if boundary_ns["t9_first_token_generated"] is None:
                        boundary_ns["t9_first_token_generated"] = current
                        boundary_ns["t10_first_token_flushed"] = current
                    output_tokens += 1
                    output_text_parts.append(generation.text)
                    finish_reason = generation.finish_reason or finish_reason
            finally:
                boundary_ns["t12_generation_done"] = now_ns()
                if boundary_ns["t10_first_token_flushed"] is None:
                    boundary_ns["t10_first_token_flushed"] = boundary_ns[
                        "t12_generation_done"
                    ]
                finalize_record()

            response = {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": runtime.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "".join(output_text_parts),
                        },
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": len(full_prompt_tokens),
                    "completion_tokens": output_tokens,
                    "total_tokens": len(full_prompt_tokens) + output_tokens,
                },
            }
            headers = {"x-request-id": request_id}
            return JSONResponse(response, headers=headers)


class ProxyRuntime(BaseServerRuntime):
    app_title = "Measured MLX Server Proxy"
    rolling_summary_window = 20

    def __init__(
        self,
        *,
        model_name: str,
        upstream_base_url: str,
        log_path: Path | None,
        launch_upstream: bool,
        upstream_host: str,
        upstream_port: int,
        ready_timeout_seconds: float,
        trust_remote_code: bool,
        upstream_extra_args: list[str],
        agentsim_root: Path,
        startup_warmup_enabled: bool,
        startup_warmup_template: str,
        startup_warmup_max_tokens: int,
    ) -> None:
        super().__init__(model_name=model_name, log_path=log_path)
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.launch_upstream = launch_upstream
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.ready_timeout_seconds = ready_timeout_seconds
        self.trust_remote_code = trust_remote_code
        self.upstream_extra_args = upstream_extra_args
        self.agentsim_root = agentsim_root
        self.startup_warmup_enabled = startup_warmup_enabled
        self.startup_warmup_template = startup_warmup_template
        self.startup_warmup_max_tokens = startup_warmup_max_tokens
        self.template_lookup = self._load_template_lookup()
        self.http: httpx.AsyncClient | None = None
        self.upstream_process: subprocess.Popen[str] | None = None
        self.request_count = 0
        self.startup_warmup_status = "pending" if startup_warmup_enabled else "disabled"
        self.startup_warmup_error: str | None = None

    def upstream_process_running(self) -> bool | None:
        if self.upstream_process is None:
            return None
        return self.upstream_process.poll() is None

    def upstream_exit_code(self) -> int | None:
        if self.upstream_process is None:
            return None
        return self.upstream_process.poll()

    def _load_template_lookup(self) -> dict[str, str]:
        templates_dir = self.agentsim_root / "templates"
        lookup: dict[str, str] = {}
        if not templates_dir.exists():
            return lookup
        for template_path in sorted(templates_dir.glob("*.md")):
            try:
                content = template_path.read_text(encoding="utf-8")
            except OSError:
                continue
            lookup[normalize_text(content)] = template_path.stem
        return lookup

    def infer_prompt_template(self, messages: list[dict[str, Any]]) -> str:
        for message in messages:
            if message.get("role") != "system":
                continue
            content = message_content_to_text(message.get("content"))
            if not content:
                continue
            template_name = self.template_lookup.get(normalize_text(content))
            if template_name:
                return template_name
        return "unknown"

    async def startup(self) -> None:
        timeout = httpx.Timeout(connect=30.0, read=None, write=30.0, pool=30.0)
        self.http = httpx.AsyncClient(timeout=timeout)
        if self.launch_upstream:
            command = [
                sys.executable,
                "-m",
                "mlx_lm.server",
                "--model",
                self.model_name,
                "--host",
                self.upstream_host,
                "--port",
                str(self.upstream_port),
            ]
            if self.trust_remote_code:
                command.append("--trust-remote-code")
            command.extend(self.upstream_extra_args)
            LOGGER.info("Starting upstream mlx_lm.server: %s", " ".join(command))
            self.upstream_process = subprocess.Popen(command)
        await self.wait_for_upstream()
        await self.run_startup_warmups()

    async def shutdown(self) -> None:
        if self.http is not None:
            await self.http.aclose()
            self.http = None
        if self.upstream_process is not None:
            LOGGER.info("Stopping upstream mlx_lm.server (pid=%s)", self.upstream_process.pid)
            self.upstream_process.terminate()
            with suppress(subprocess.TimeoutExpired):
                self.upstream_process.wait(timeout=10)
            if self.upstream_process.poll() is None:
                self.upstream_process.kill()
            self.upstream_process = None

    async def wait_for_upstream(self) -> None:
        probe_timeout = httpx.Timeout(connect=2.0, read=2.0, write=2.0, pool=2.0)
        deadline = asyncio.get_event_loop().time() + self.ready_timeout_seconds
        while asyncio.get_event_loop().time() < deadline:
            if self.upstream_process is not None and self.upstream_process.poll() is not None:
                raise RuntimeError(
                    "Upstream mlx_lm.server exited before becoming ready "
                    f"(exit_code={self.upstream_process.poll()})"
                )
            if not port_open(self.upstream_host, self.upstream_port):
                await asyncio.sleep(0.25)
                continue
            if self.http is None:
                return
            try:
                response = await self.http.get(
                    f"{self.upstream_base_url}/models",
                    timeout=probe_timeout,
                )
            except httpx.HTTPError:
                await asyncio.sleep(0.25)
                continue
            if response.status_code < 500:
                return
            await asyncio.sleep(0.25)
        raise RuntimeError(
            f"Timed out waiting for upstream mlx_lm.server at "
            f"{self.upstream_host}:{self.upstream_port}"
        )

    async def run_startup_warmups(self) -> None:
        if not self.startup_warmup_enabled:
            self.startup_warmup_status = "disabled"
            return
        if self.http is None:
            self.startup_warmup_status = "error"
            self.startup_warmup_error = "Proxy HTTP client is not ready"
            return

        warmup_timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=30.0)
        self.startup_warmup_status = "running"
        self.startup_warmup_error = None
        try:
            for label, messages in build_startup_warmup_messages(
                agentsim_root=self.agentsim_root,
                template_name=self.startup_warmup_template,
            ):
                LOGGER.info("Running upstream startup warmup '%s'", label)
                response = await self.http.post(
                    f"{self.upstream_base_url}/chat/completions",
                    json={
                        "model": self.model_name,
                        "messages": messages,
                        "stream": False,
                        "max_tokens": self.startup_warmup_max_tokens,
                        "temperature": 0.0,
                    },
                    timeout=warmup_timeout,
                )
                response.raise_for_status()
            self.startup_warmup_status = "ready"
            self.request_count = max(self.request_count, 1)
        except Exception as exc:
            self.startup_warmup_status = "error"
            self.startup_warmup_error = f"{type(exc).__name__}: {exc}"
            LOGGER.exception("Upstream startup warmup failed")

    def next_request_id(self) -> str:
        return f"chatcmpl-proxy-{now_ns()}"

    def next_cold_start_flag(self) -> bool:
        cold_start = self.request_count == 0
        self.request_count += 1
        return cold_start

    async def health_payload(self) -> dict[str, Any]:
        upstream_reachable = False
        if self.http is not None:
            try:
                probe_timeout = httpx.Timeout(connect=2.0, read=2.0, write=2.0, pool=2.0)
                response = await self.http.get(
                    f"{self.upstream_base_url}/models",
                    timeout=probe_timeout,
                )
                upstream_reachable = response.status_code < 500
            except httpx.HTTPError:
                upstream_reachable = False
        return {
            "status": "ok",
            "proxy": True,
            "model": self.model_name,
            "upstream_base_url": self.upstream_base_url,
            "upstream_process_running": self.upstream_process_running(),
            "upstream_exit_code": self.upstream_exit_code(),
            "upstream_reachable": upstream_reachable,
            "startup_warmup_status": self.startup_warmup_status,
            "startup_warmup_error": self.startup_warmup_error,
        }

    def metrics_payload(self) -> str:
        recent = self.recent_records(20)
        latest = recent[0] if recent else None
        labels = {
            "model": self.model_name,
            "quantization": infer_quantization(self.model_name) or "unknown",
            "server_type": "mlx_lm.server_proxy",
        }
        payload = render_prometheus_metrics(
            [
                {
                    "name": "mlx_tftt_up",
                    "help": "Service health for the measured MLX proxy.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": 1}],
                },
                {
                    "name": "mlx_tftt_startup_warmup_ready",
                    "help": "Whether the upstream startup warmup finished successfully before serving traffic.",
                    "type": "gauge",
                    "samples": [
                        {
                            "labels": labels,
                            "value": 1 if self.startup_warmup_status == "ready" else 0,
                        }
                    ],
                },
                {
                    "name": "mlx_tftt_completed_requests_total",
                    "help": "Completed proxied chat completion requests recorded by the proxy.",
                    "type": "counter",
                    "samples": [{"labels": labels, "value": len(self.records)}],
                },
                {
                    "name": "mlx_tftt_upstream_process_running",
                    "help": "Whether the managed upstream mlx_lm.server process is still running.",
                    "type": "gauge",
                    "samples": [
                        {
                            "labels": labels,
                            "value": 1 if self.upstream_process_running() is not False else 0,
                        }
                    ],
                },
                {
                    "name": "mlx_tftt_memory_used_gb",
                    "help": "Resident memory used by the measured proxy process in gigabytes.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": current_process_memory_gb() or 0}],
                },
                {
                    "name": "mlx_tftt_last_server_ttft_ms",
                    "help": "Proxy-observed server TTFT in milliseconds for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("server_ttft_ms") or 0}],
                },
                {
                    "name": "mlx_tftt_last_core_ttft_ms",
                    "help": "Estimated upstream core TTFT in milliseconds for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("core_ttft_ms") or 0}],
                },
                {
                    "name": "mlx_tftt_last_e2e_latency_ms",
                    "help": "Proxy-observed end-to-end latency in milliseconds for the most recent completed request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("e2e_latency_ms") or 0}],
                },
                {
                    "name": "mlx_tftt_last_input_tokens",
                    "help": "Prompt tokens for the most recent completed proxied request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("input_tokens") or 0}],
                },
                {
                    "name": "mlx_tftt_last_output_tokens",
                    "help": "Completion tokens for the most recent completed proxied request.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": (latest or {}).get("output_tokens") or 0}],
                },
                {
                    "name": "mlx_tftt_recent_server_ttft_ms_avg",
                    "help": "Average proxy-observed server TTFT in milliseconds across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("server_ttft_ms") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_core_ttft_ms_avg",
                    "help": "Average estimated upstream core TTFT in milliseconds across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("core_ttft_ms") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_e2e_latency_ms_avg",
                    "help": "Average proxy-observed end-to-end latency in milliseconds across the 20 most recent completed requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("e2e_latency_ms") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_input_tokens_avg",
                    "help": "Average prompt tokens across the 20 most recent completed proxied requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("input_tokens") for record in recent) or 0}],
                },
                {
                    "name": "mlx_tftt_recent_output_tokens_avg",
                    "help": "Average completion tokens across the 20 most recent completed proxied requests.",
                    "type": "gauge",
                    "samples": [{"labels": labels, "value": average(record.get("output_tokens") for record in recent) or 0}],
                },
            ]
        )
        return payload

    def build_record(
        self,
        *,
        request_id: str,
        upstream_request_id: str | None,
        client_stream: bool,
        prompt_template: str,
        prompt_tokens: int | None,
        output_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
        boundary_ns: dict[str, int | None],
        status_code: int,
        usage_supported: bool,
        cold_start: bool,
    ) -> dict[str, Any]:
        return {
            "run_id": "production-measured-proxy",
            "request_id": request_id,
            "upstream_request_id": upstream_request_id,
            "timestamp": iso_now(),
            "model": self.model_name,
            "quantization": infer_quantization(self.model_name),
            "server_type": "mlx_lm.server_proxy",
            "prompt_template": prompt_template,
            "input_tokens": prompt_tokens,
            "shared_prefix_tokens": None,
            "new_user_tokens": None,
            "cached_prefix_tokens": None,
            "uncached_prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": client_stream,
            "cold_start": cold_start,
            "cache_enabled": False,
            "cache_hit": False,
            "client_ttft_ms": None,
            "server_ttft_ms": delta_ms(boundary_ns.get("t1_server_received"), boundary_ns.get("t10_first_token_flushed")),
            "core_ttft_ms": delta_ms(boundary_ns.get("t5_generate_called"), boundary_ns.get("t9_first_token_generated")),
            "core_ttft_is_estimate": True,
            "tokenization_ms": None,
            "prompt_build_ms": delta_ms(boundary_ns.get("t1_server_received"), boundary_ns.get("t2_prompt_constructed")),
            "flush_ms": delta_ms(boundary_ns.get("t9_first_token_generated"), boundary_ns.get("t10_first_token_flushed")),
            "client_stream_gap_ms": None,
            "e2e_latency_ms": delta_ms(boundary_ns.get("t1_server_received"), boundary_ns.get("t12_generation_done")),
            "output_tokens": output_tokens,
            "decode_tok_per_sec": None,
            "memory_used_gb": current_process_memory_gb(),
            "memory_pressure": read_memory_pressure(),
            "thermal_state": read_thermal_state(),
            "http_status": status_code,
            "measurement_mode": "proxy_wrapper",
            "usage_supported": usage_supported,
            "upstream_base_url": self.upstream_base_url,
            "boundaries_ns": boundary_ns,
        }

    def store_record(self, request_id: str, record: dict[str, Any]) -> None:
        recent_with_current = [*self.records.values(), record][-self.rolling_summary_window :]

        server_ttft_values = [
            float(value)
            for value in (row.get("server_ttft_ms") for row in recent_with_current)
            if value is not None
        ]
        record["rolling_window_size"] = len(recent_with_current)
        record["rolling_server_ttft_p50_ms"] = percentile(server_ttft_values, 0.50)
        record["rolling_server_ttft_p90_ms"] = percentile(server_ttft_values, 0.90)
        super().store_record(request_id, record)

    def register_routes(self, app: FastAPI) -> None:
        runtime = self

        @app.post("/v1/prefill")
        async def prefill_unsupported() -> dict[str, Any]:
            return {
                "supported": False,
                "detail": "Prompt prefill is only available in `run_server.py --backend direct`.",
            }

        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            if runtime.http is None:
                raise HTTPException(status_code=503, detail="Proxy HTTP client is not ready")

            try:
                client_body = await request.json()
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

            messages = client_body.get("messages")
            if not messages or not isinstance(messages, list):
                raise HTTPException(status_code=400, detail="messages must be a non-empty list")

            client_stream = bool(client_body.get("stream", False))
            client_stream_options = dict(client_body.get("stream_options") or {})
            prompt_template = runtime.infer_prompt_template(messages)
            proxy_request_id = runtime.next_request_id()
            cold_start = runtime.next_cold_start_flag()
            boundary_ns: dict[str, int | None] = {
                "t1_server_received": now_ns(),
                "t2_prompt_constructed": None,
                "t3_tokenization_start": None,
                "t4_tokenization_done": None,
                "t5_generate_called": None,
                "t6_prefill_start": None,
                "t7_prefill_done": None,
                "t8_first_decode_start": None,
                "t9_first_token_generated": None,
                "t10_first_token_flushed": None,
                "t12_generation_done": None,
            }
            boundary_ns["t2_prompt_constructed"] = now_ns()

            upstream_body = dict(client_body)
            upstream_body["stream"] = True
            upstream_stream_options = dict(client_stream_options)
            upstream_stream_options["include_usage"] = True
            upstream_body["stream_options"] = upstream_stream_options

            headers = request_headers_for_upstream(request)
            upstream_url = f"{runtime.upstream_base_url}/chat/completions"

            prompt_tokens: int | None = None
            output_tokens: int | None = None
            usage_supported = False
            upstream_request_id: str | None = None
            status_code = 200
            completion_parts: list[str] = []
            finish_reason = "stop"

            boundary_ns["t5_generate_called"] = now_ns()

            upstream_request = runtime.http.build_request(
                "POST",
                upstream_url,
                json=upstream_body,
                params=request.query_params,
                headers=headers,
            )
            try:
                upstream_response = await runtime.http.send(upstream_request, stream=True)
            except httpx.ConnectError as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "upstream_unavailable",
                        "message": "Measured proxy could not connect to mlx_lm.server",
                        "upstream_base_url": runtime.upstream_base_url,
                        "upstream_process_running": runtime.upstream_process_running(),
                        "upstream_exit_code": runtime.upstream_exit_code(),
                    },
                ) from exc
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "upstream_http_error",
                        "message": str(exc),
                        "upstream_base_url": runtime.upstream_base_url,
                        "upstream_process_running": runtime.upstream_process_running(),
                        "upstream_exit_code": runtime.upstream_exit_code(),
                    },
                ) from exc
            status_code = upstream_response.status_code
            upstream_request_id = upstream_response.headers.get("x-request-id")

            if upstream_response.status_code >= 400:
                try:
                    error_body = await upstream_response.aread()
                    response_headers = response_headers_for_downstream(upstream_response.headers)
                    return Response(
                        content=error_body,
                        status_code=upstream_response.status_code,
                        headers=response_headers,
                        media_type=upstream_response.headers.get("content-type"),
                    )
                finally:
                    await upstream_response.aclose()

            async def upstream_events() -> list[dict[str, Any]]:
                nonlocal prompt_tokens, output_tokens, usage_supported, upstream_request_id, finish_reason
                events: list[dict[str, Any]] = []
                async for line in upstream_response.aiter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    events.append(chunk)
                    upstream_request_id = upstream_request_id or chunk.get("id") or upstream_response.headers.get("x-request-id")
                    usage = chunk.get("usage") or {}
                    if usage:
                        usage_supported = True
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            output_tokens = int(usage["completion_tokens"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    if content:
                        current = now_ns()
                        if boundary_ns["t8_first_decode_start"] is None:
                            boundary_ns["t8_first_decode_start"] = current
                        if boundary_ns["t9_first_token_generated"] is None:
                            boundary_ns["t9_first_token_generated"] = current
                        completion_parts.append(content)
                return events

            if client_stream:
                async def event_stream():
                    nonlocal prompt_tokens, output_tokens, usage_supported, upstream_request_id, finish_reason
                    emitted_content_tokens = 0
                    try:
                        async for line in upstream_response.aiter_lines():
                            if not line or line.startswith(":"):
                                continue
                            if not line.startswith("data: "):
                                continue
                            payload = line[6:]
                            if payload == "[DONE]":
                                yield "data: [DONE]\n\n"
                                break

                            chunk = json.loads(payload)
                            upstream_request_id = upstream_request_id or chunk.get("id") or upstream_response.headers.get("x-request-id")
                            usage = chunk.get("usage") or {}
                            if usage:
                                usage_supported = True
                                if usage.get("prompt_tokens") is not None:
                                    prompt_tokens = int(usage["prompt_tokens"])
                                if usage.get("completion_tokens") is not None:
                                    output_tokens = int(usage["completion_tokens"])
                                if client_stream_options.get("include_usage"):
                                    yield f"data: {json.dumps(chunk)}\n\n"
                                continue

                            choices = chunk.get("choices") or []
                            if choices:
                                choice = choices[0]
                                finish_reason = choice.get("finish_reason") or finish_reason
                                delta = choice.get("delta") or {}
                                content = delta.get("content") or ""
                                if content:
                                    current = now_ns()
                                    if boundary_ns["t8_first_decode_start"] is None:
                                        boundary_ns["t8_first_decode_start"] = current
                                    if boundary_ns["t9_first_token_generated"] is None:
                                        boundary_ns["t9_first_token_generated"] = current
                                    completion_parts.append(content)
                                    emitted_content_tokens += 1
                                    if boundary_ns["t10_first_token_flushed"] is None:
                                        boundary_ns["t10_first_token_flushed"] = now_ns()
                            yield f"data: {json.dumps(chunk)}\n\n"
                    finally:
                        boundary_ns["t12_generation_done"] = now_ns()
                        if boundary_ns["t10_first_token_flushed"] is None:
                            boundary_ns["t10_first_token_flushed"] = (
                                boundary_ns["t9_first_token_generated"] or boundary_ns["t12_generation_done"]
                            )
                        if output_tokens is None:
                            output_tokens = emitted_content_tokens
                        record = runtime.build_record(
                            request_id=proxy_request_id,
                            upstream_request_id=upstream_request_id,
                            client_stream=True,
                            prompt_template=prompt_template,
                            prompt_tokens=prompt_tokens,
                            output_tokens=output_tokens,
                            temperature=client_body.get("temperature"),
                            top_p=client_body.get("top_p"),
                            max_tokens=client_body.get("max_tokens"),
                            boundary_ns=boundary_ns,
                            status_code=status_code,
                            usage_supported=usage_supported,
                            cold_start=cold_start,
                        )
                        runtime.store_record(proxy_request_id, record)
                        await upstream_response.aclose()

                response_headers = {
                    "x-request-id": proxy_request_id,
                }
                if upstream_request_id:
                    response_headers["x-upstream-request-id"] = upstream_request_id
                return StreamingResponse(
                    event_stream(),
                    media_type="text/event-stream",
                    headers=response_headers,
                )

            try:
                events = await upstream_events()
                boundary_ns["t12_generation_done"] = now_ns()
                if boundary_ns["t10_first_token_flushed"] is None:
                    boundary_ns["t10_first_token_flushed"] = (
                        boundary_ns["t9_first_token_generated"] or boundary_ns["t12_generation_done"]
                    )
                if output_tokens is None:
                    output_tokens = sum(
                        1
                        for chunk in events
                        for choice in (chunk.get("choices") or [])
                        if (choice.get("delta") or {}).get("content")
                    )

                response_payload = {
                    "id": proxy_request_id,
                    "object": "chat.completion",
                    "created": int(now_ns() / 1_000_000_000),
                    "model": client_body.get("model", runtime.model_name),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "".join(completion_parts),
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                }
                if prompt_tokens is not None and output_tokens is not None:
                    response_payload["usage"] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": output_tokens,
                        "total_tokens": prompt_tokens + output_tokens,
                    }

                response_headers = {"x-request-id": proxy_request_id}
                if upstream_request_id:
                    response_headers["x-upstream-request-id"] = upstream_request_id

                record = runtime.build_record(
                    request_id=proxy_request_id,
                    upstream_request_id=upstream_request_id,
                    client_stream=False,
                    prompt_template=prompt_template,
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    temperature=client_body.get("temperature"),
                    top_p=client_body.get("top_p"),
                    max_tokens=client_body.get("max_tokens"),
                    boundary_ns=boundary_ns,
                    status_code=status_code,
                    usage_supported=usage_supported,
                    cold_start=cold_start,
                )
                runtime.store_record(proxy_request_id, record)
                return JSONResponse(response_payload, headers=response_headers)
            finally:
                await upstream_response.aclose()

        @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
        async def proxy_other(path: str, request: Request):
            if runtime.http is None:
                raise HTTPException(status_code=503, detail="Proxy HTTP client is not ready")
            upstream_url = f"{runtime.upstream_base_url}/{path}"
            body = await request.body()
            try:
                response = await runtime.http.request(
                    request.method,
                    upstream_url,
                    params=request.query_params,
                    content=body,
                    headers=request_headers_for_upstream(request),
                )
            except httpx.ConnectError as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "upstream_unavailable",
                        "message": "Measured proxy could not connect to mlx_lm.server",
                        "upstream_base_url": runtime.upstream_base_url,
                        "upstream_process_running": runtime.upstream_process_running(),
                        "upstream_exit_code": runtime.upstream_exit_code(),
                    },
                ) from exc
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "upstream_http_error",
                        "message": str(exc),
                        "upstream_base_url": runtime.upstream_base_url,
                        "upstream_process_running": runtime.upstream_process_running(),
                        "upstream_exit_code": runtime.upstream_exit_code(),
                    },
                ) from exc
            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=response_headers_for_downstream(response.headers),
                media_type=response.headers.get("content-type"),
            )


def create_app(runtime: BaseServerRuntime) -> FastAPI:
    app = FastAPI(title=runtime.app_title)

    @app.on_event("startup")
    async def on_startup() -> None:
        await runtime.startup()

    @app.on_event("shutdown")
    async def on_shutdown() -> None:
        await runtime.shutdown()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return await runtime.health_payload()

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return runtime.models_payload()

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(
            content=runtime.metrics_payload(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/v1/benchmark/recent")
    async def benchmark_recent(limit: int = 20) -> dict[str, Any]:
        safe_limit = max(1, min(limit, 200))
        return {"records": runtime.recent_records(safe_limit)}

    @app.get("/v1/benchmark/{request_id}")
    async def benchmark_record(request_id: str) -> dict[str, Any]:
        record = runtime.record_for_request(request_id)
        if record is None:
            raise HTTPException(status_code=404, detail="request_id not found")
        return record

    runtime.register_routes(app)
    return app
