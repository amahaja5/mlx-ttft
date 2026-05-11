from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from common import (
    append_jsonl,
    build_run_id,
    now_ns,
    percentile,
    print_table,
    run_metadata,
    stable_request_id,
    summarize_request,
    write_json,
)
from workloads import (
    AVAILABLE_SYSTEM_PROMPT_TEMPLATES,
    DEFAULT_SYSTEM_PROMPT_TEMPLATE,
    build_messages_for_target,
    make_plan,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_AGENTSIM_ROOT = SCRIPT_DIR.parent / "agentsim"


def parse_prompt_lengths(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def output_paths(output_arg: Path | None, run_id: str) -> tuple[Path, Path]:
    if output_arg is None:
        output_arg = SCRIPT_DIR / "results" / f"{run_id}.jsonl"
    meta_path = output_arg.with_suffix(".meta.json")
    return output_arg, meta_path


def print_summary(rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, int, bool], list[float]] = defaultdict(list)
    for row in rows:
        ttft = row.get("client_ttft_ms")
        if ttft is None:
            continue
        grouped[(row["server_type"], row["input_tokens"], row["cache_hit"])].append(ttft)

    print("\nSummary")
    for (server_type, input_tokens, cache_hit), values in sorted(grouped.items()):
        summary_rows = [
            ("server_type", server_type),
            ("input_tokens", input_tokens),
            ("cache_hit", cache_hit),
            ("count", len(values)),
            ("p50_ttft_ms", percentile(values, 0.50)),
            ("p90_ttft_ms", percentile(values, 0.90)),
            ("p99_ttft_ms", percentile(values, 0.99)),
        ]
        print_table(summary_rows)
        print()


def count_user_tokens(tokenizer: Any, text: str) -> int:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return len(list(encoded))


def run_direct(args: argparse.Namespace) -> int:
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    prompt_lengths = parse_prompt_lengths(args.prompt_lengths)
    run_id = args.run_id or build_run_id("mlx-direct-ttft")
    output_path, meta_path = output_paths(args.output, run_id)
    write_json(
        meta_path,
        run_metadata(
            run_id=run_id,
            server_type="direct_python_api",
            model=args.model,
            benchmark_args=vars(args),
        ),
    )

    rows: list[dict[str, Any]] = []

    def load_model():
        tokenizer_config: dict[str, Any] = {}
        if args.trust_remote_code:
            tokenizer_config["trust_remote_code"] = True
        return load(
            args.model,
            tokenizer_config=tokenizer_config or None,
        )

    model = tokenizer = None
    if args.load_mode == "persistent":
        model, tokenizer = load_model()

    measurement_index = 0
    for prompt_length in prompt_lengths:
        for run_index in range(args.runs):
            if args.load_mode == "reload-per-request":
                model, tokenizer = load_model()

            plan = make_plan(
                args.workload,
                args.agentsim_root,
                args.system_prompt_template,
            )
            boundary_ns: dict[str, int | None] = {
                "t0_client_send": now_ns(),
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
                "t11_client_first_token_received": None,
                "t12_generation_done": None,
            }

            boundary_ns["t2_prompt_constructed"] = now_ns()
            boundary_ns["t3_tokenization_start"] = now_ns()
            messages, shared_prefix_tokens, uncached_tokens, _ = build_messages_for_target(
                tokenizer,
                plan,
                prompt_length,
            )
            full_prompt_tokens = list(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            boundary_ns["t4_tokenization_done"] = now_ns()

            latest_user_tokens = count_user_tokens(tokenizer, plan.latest_user_message)
            cached_prefix_tokens = 0
            cache_hit = False
            prompt_cache = None
            prompt_tokens = full_prompt_tokens

            if args.cache_mode == "prefix-hit" and shared_prefix_tokens:
                prompt_cache = make_prompt_cache(model, args.max_kv_size)
                for _ in stream_generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=shared_prefix_tokens,
                    max_tokens=0,
                    prompt_cache=prompt_cache,
                ):
                    pass
                prompt_tokens = uncached_tokens
                cached_prefix_tokens = len(shared_prefix_tokens)
                cache_hit = True

            def progress_callback(processed: int, total: int) -> None:
                current = now_ns()
                if processed > 0 and boundary_ns["t6_prefill_start"] is None:
                    boundary_ns["t6_prefill_start"] = current
                if processed >= total:
                    boundary_ns["t7_prefill_done"] = current

            sampler = make_sampler(args.temperature, args.top_p)
            boundary_ns["t5_generate_called"] = now_ns()
            output_tokens = 0
            for generation in stream_generate(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt_tokens,
                max_tokens=plan.max_tokens,
                sampler=sampler,
                prompt_cache=prompt_cache,
                max_kv_size=args.max_kv_size,
                prompt_progress_callback=progress_callback,
            ):
                current = now_ns()
                if boundary_ns["t8_first_decode_start"] is None:
                    boundary_ns["t8_first_decode_start"] = current
                if boundary_ns["t9_first_token_generated"] is None:
                    boundary_ns["t9_first_token_generated"] = current
                    boundary_ns["t10_first_token_flushed"] = current
                    boundary_ns["t11_client_first_token_received"] = current
                output_tokens += 1

            boundary_ns["t12_generation_done"] = now_ns()
            if boundary_ns["t11_client_first_token_received"] is None:
                boundary_ns["t11_client_first_token_received"] = boundary_ns["t12_generation_done"]
            if boundary_ns["t10_first_token_flushed"] is None:
                boundary_ns["t10_first_token_flushed"] = boundary_ns["t11_client_first_token_received"]

            row = summarize_request(
                run_id=run_id,
                request_id=stable_request_id(),
                model=args.model,
                server_type="direct_python_api",
                prompt_template=plan.prompt_template,
                input_tokens=len(full_prompt_tokens),
                shared_prefix_tokens=len(shared_prefix_tokens),
                cached_prefix_tokens=cached_prefix_tokens,
                uncached_prompt_tokens=len(uncached_tokens),
                new_user_tokens=latest_user_tokens,
                max_tokens=plan.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                stream=True,
                cold_start=args.load_mode == "reload-per-request" or measurement_index == 0,
                cache_enabled=args.cache_mode != "off",
                cache_hit=cache_hit,
                output_tokens=output_tokens,
                boundary_ns=boundary_ns,
            )
            append_jsonl(output_path, row)
            rows.append(row)
            measurement_index += 1

    print(f"Wrote {len(rows)} records to {output_path}")
    print_summary(rows)
    return 0


async def fetch_server_record(client: httpx.AsyncClient, base_url: str, request_id: str) -> dict[str, Any] | None:
    record_timeout = httpx.Timeout(connect=5.0, read=5.0, write=5.0, pool=5.0)
    for _ in range(6):
        try:
            response = await client.get(f"{base_url}/v1/benchmark/{request_id}", timeout=record_timeout)
        except httpx.HTTPError:
            await asyncio.sleep(0.1)
            continue
        if response.status_code == 200:
            return response.json()
        await asyncio.sleep(0.1)
    return None


async def prefill_if_supported(
    client: httpx.AsyncClient,
    base_url: str,
    session_id: str,
    messages: list[dict[str, Any]],
) -> bool:
    prefill_timeout = httpx.Timeout(connect=10.0, read=30.0, write=30.0, pool=10.0)
    try:
        response = await client.post(
            f"{base_url}/v1/prefill",
            json={"session_id": session_id, "messages": messages},
            timeout=prefill_timeout,
        )
    except httpx.HTTPError:
        return False
    return response.status_code == 200


async def one_http_request(
    *,
    client: httpx.AsyncClient,
    tokenizer: Any,
    args: argparse.Namespace,
    run_id: str,
    prompt_length: int,
    index: int,
) -> dict[str, Any]:
    plan = make_plan(
        args.workload,
        args.agentsim_root,
        args.system_prompt_template,
    )
    messages, shared_prefix_tokens, uncached_tokens, _ = build_messages_for_target(
        tokenizer,
        plan,
        prompt_length,
    )
    full_prompt_tokens = list(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    latest_user_tokens = count_user_tokens(tokenizer, plan.latest_user_message)

    request_id = stable_request_id()
    session_id = f"{run_id}-{prompt_length}-{index}"
    prefill_ok = False
    if args.cache_mode == "prefix-hit" and shared_prefix_tokens:
        prefill_ok = await prefill_if_supported(
            client,
            args.base_url,
            session_id,
            messages[:-1],
        )

    boundary_ns: dict[str, int | None] = {
        "t0_client_send": now_ns(),
        "t1_server_received": None,
        "t2_prompt_constructed": None,
        "t3_tokenization_start": None,
        "t4_tokenization_done": None,
        "t5_generate_called": None,
        "t6_prefill_start": None,
        "t7_prefill_done": None,
        "t8_first_decode_start": None,
        "t9_first_token_generated": None,
        "t10_first_token_flushed": None,
        "t11_client_first_token_received": None,
        "t12_generation_done": None,
    }

    payload = {
        "request_id": request_id,
        "model": args.model,
        "messages": messages,
        "max_tokens": plan.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "stream": args.stream,
        "stream_options": {"include_usage": True},
    }
    if prefill_ok:
        payload["session_id"] = session_id

    output_tokens = 0
    server_request_id = None
    if args.stream:
        async with client.stream("POST", f"{args.base_url}/v1/chat/completions", json=payload) as response:
            response.raise_for_status()
            server_request_id = response.headers.get("x-request-id")
            async for line in response.aiter_lines():
                if not line or line.startswith(":") or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                server_request_id = server_request_id or chunk.get("id")
                usage = chunk.get("usage") or {}
                if usage.get("completion_tokens") is not None:
                    output_tokens = int(usage["completion_tokens"])
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") or ""
                    if content:
                        output_tokens += 1
                        if boundary_ns["t11_client_first_token_received"] is None:
                            boundary_ns["t11_client_first_token_received"] = now_ns()
    else:
        response = await client.post(f"{args.base_url}/v1/chat/completions", json=payload)
        response.raise_for_status()
        chunk = response.json()
        server_request_id = response.headers.get("x-request-id") or chunk.get("id")
        output_tokens = ((chunk.get("usage") or {}).get("completion_tokens")) or 0
        boundary_ns["t11_client_first_token_received"] = now_ns()

    boundary_ns["t12_generation_done"] = now_ns()
    if boundary_ns["t11_client_first_token_received"] is None:
        boundary_ns["t11_client_first_token_received"] = boundary_ns["t12_generation_done"]

    server_record = None
    if server_request_id:
        server_record = await fetch_server_record(client, args.base_url, server_request_id)
        if server_record and server_record.get("boundary_ns"):
            boundary_ns.update(server_record["boundary_ns"])

    cache_hit = False
    cached_prefix_tokens = 0
    if server_record is not None:
        cache_hit = bool(server_record.get("cache_hit"))
        cached_prefix_tokens = int(server_record.get("shared_prefix_tokens") or 0)
        output_tokens = int(server_record.get("output_tokens") or output_tokens)
    elif prefill_ok:
        cache_hit = True
        cached_prefix_tokens = len(shared_prefix_tokens)

    return summarize_request(
        run_id=run_id,
        request_id=server_request_id or request_id,
        model=args.model,
        server_type=args.server_label,
        prompt_template=plan.prompt_template,
        input_tokens=len(full_prompt_tokens),
        shared_prefix_tokens=len(shared_prefix_tokens),
        cached_prefix_tokens=cached_prefix_tokens,
        uncached_prompt_tokens=len(uncached_tokens),
        new_user_tokens=latest_user_tokens,
        max_tokens=plan.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stream=args.stream,
        cold_start=index == 0,
        cache_enabled=args.cache_mode != "off",
        cache_hit=cache_hit,
        output_tokens=output_tokens,
        boundary_ns=boundary_ns,
    )


async def run_http_async(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    prompt_lengths = parse_prompt_lengths(args.prompt_lengths)
    run_id = args.run_id or build_run_id("mlx-http-ttft")
    output_path, meta_path = output_paths(args.output, run_id)
    write_json(
        meta_path,
        run_metadata(
            run_id=run_id,
            server_type=args.server_label,
            model=args.model,
            benchmark_args=vars(args),
        ),
    )

    tokenizer_source = args.tokenizer_source or args.model
    tokenizer_kwargs: dict[str, Any] = {}
    if args.trust_remote_code:
        tokenizer_kwargs["trust_remote_code"] = True
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_kwargs)

    read_timeout = args.read_timeout_seconds
    if read_timeout is None and args.stream:
        read_timeout = None
    elif read_timeout is None:
        read_timeout = args.timeout_seconds

    timeout = httpx.Timeout(
        connect=args.timeout_seconds,
        read=read_timeout,
        write=args.timeout_seconds,
        pool=args.timeout_seconds,
    )
    limits = httpx.Limits(max_connections=max(args.concurrency, 4), max_keepalive_connections=max(args.concurrency, 4))
    rows: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for prompt_length in prompt_lengths:
            semaphore = asyncio.Semaphore(args.concurrency)

            async def runner(index: int) -> dict[str, Any]:
                async with semaphore:
                    return await one_http_request(
                        client=client,
                        tokenizer=tokenizer,
                        args=args,
                        run_id=run_id,
                        prompt_length=prompt_length,
                        index=index,
                    )

            batch = await asyncio.gather(*(runner(i) for i in range(args.runs)))
            for row in batch:
                append_jsonl(output_path, row)
                rows.append(row)

    print(f"Wrote {len(rows)} records to {output_path}")
    print_summary(rows)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MLX TTFT benchmark harness")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(target: argparse.ArgumentParser) -> None:
        target.add_argument("--model", required=True, help="Local MLX model path or HF repo")
        target.add_argument("--workload", choices=["synthetic", "real_chat", "long_context"], default="real_chat")
        target.add_argument("--prompt-lengths", default="128,512,2048,4096")
        target.add_argument("--runs", type=int, default=5)
        target.add_argument("--output", type=Path, default=None)
        target.add_argument("--run-id", default=None)
        target.add_argument("--temperature", type=float, default=0.0)
        target.add_argument("--top-p", type=float, default=1.0)
        target.add_argument("--cache-mode", choices=["off", "prefix-hit"], default="off")
        target.add_argument("--agentsim-root", type=Path, default=DEFAULT_AGENTSIM_ROOT)
        target.add_argument(
            "--system-prompt-template",
            choices=AVAILABLE_SYSTEM_PROMPT_TEMPLATES,
            default=DEFAULT_SYSTEM_PROMPT_TEMPLATE,
        )

    direct = subparsers.add_parser("direct", help="Benchmark the direct MLX Python path")
    add_common_flags(direct)
    direct.add_argument("--trust-remote-code", action="store_true")
    direct.add_argument("--load-mode", choices=["persistent", "reload-per-request"], default="persistent")
    direct.add_argument("--max-kv-size", type=int, default=None)

    http = subparsers.add_parser("http", help="Benchmark an HTTP server path")
    add_common_flags(http)
    http.add_argument("--base-url", required=True, help="Server base URL, for example http://127.0.0.1:8080")
    http.add_argument("--tokenizer-source", default=None, help="Tokenizer path or repo for prompt sizing")
    http.add_argument("--trust-remote-code", action="store_true")
    http.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    http.add_argument("--concurrency", type=int, default=1)
    http.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="Connect/write/pool timeout in seconds for benchmark HTTP calls",
    )
    http.add_argument(
        "--read-timeout-seconds",
        type=float,
        default=None,
        help="Streaming read timeout in seconds. Defaults to disabled for --stream and to --timeout-seconds otherwise.",
    )
    http.add_argument("--server-label", default="mlx_lm.server")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.agentsim_root = args.agentsim_root.resolve()

    if args.command == "direct":
        return run_direct(args)
    if args.command == "http":
        return asyncio.run(run_http_async(args))
    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
