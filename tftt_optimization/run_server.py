from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Sequence

from common import DEFAULT_STARTUP_WARMUP_TEMPLATE
from server_unified import (
    create_app,
    DEFAULT_MODEL,
    DEFAULT_PROXY_LOG_PATH,
    DirectRuntime,
    ProxyRuntime,
)


PROXY_ONLY_FLAGS = {
    "--upstream-host",
    "--upstream-port",
    "--ready-timeout-seconds",
    "--launch-upstream",
    "--no-launch-upstream",
    "--upstream-extra-arg",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified MLX TTFT server supporting direct MLX and measured proxy backends",
    )
    parser.add_argument(
        "--backend",
        choices=("direct", "proxy"),
        default="direct",
        help="Serving backend mode (default: direct)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Local MLX model path or HF repo (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help=(
            "JSONL log output path. Defaults to no log file in direct mode and "
            f"{DEFAULT_PROXY_LOG_PATH} in proxy mode."
        ),
    )
    parser.add_argument(
        "--agentsim-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "agentsim",
    )
    parser.add_argument(
        "--startup-warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run two startup warmup requests before the server reports ready",
    )
    parser.add_argument(
        "--startup-warmup-template",
        default=DEFAULT_STARTUP_WARMUP_TEMPLATE,
        help=(
            "System prompt template used for the representative startup warmup "
            f"(default: {DEFAULT_STARTUP_WARMUP_TEMPLATE})"
        ),
    )
    parser.add_argument(
        "--startup-warmup-max-tokens",
        type=int,
        default=1,
        help="How many output tokens to request during each startup warmup pass",
    )
    parser.add_argument("--upstream-host", default="127.0.0.1")
    parser.add_argument("--upstream-port", default=8081, type=int)
    parser.add_argument("--ready-timeout-seconds", default=60.0, type=float)
    parser.add_argument(
        "--launch-upstream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Launch mlx_lm.server as a subprocess behind the proxy",
    )
    parser.add_argument(
        "--upstream-extra-arg",
        action="append",
        default=[],
        help="Extra raw argument to pass through to mlx_lm.server; repeat as needed",
    )
    return parser


def _proxy_flags_explicit(argv: Sequence[str]) -> list[str]:
    explicit: list[str] = []
    for arg in argv:
        if arg in PROXY_ONLY_FLAGS:
            explicit.append(arg)
            continue
        if any(arg.startswith(f"{flag}=") for flag in PROXY_ONLY_FLAGS):
            explicit.append(arg.split("=", 1)[0])
    return explicit


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser()
    args = parser.parse_args(raw_args)
    explicit_proxy_flags = _proxy_flags_explicit(raw_args)
    if args.backend == "direct" and explicit_proxy_flags:
        parser.error(
            "proxy-only arguments are only valid with `--backend proxy`: "
            + ", ".join(sorted(set(explicit_proxy_flags)))
        )
    if args.backend == "proxy" and args.log_path is None:
        args.log_path = DEFAULT_PROXY_LOG_PATH
    return args


def build_runtime(args: argparse.Namespace):
    common_kwargs = {
        "model_name": args.model,
        "log_path": args.log_path,
        "agentsim_root": args.agentsim_root.resolve(),
        "startup_warmup_enabled": args.startup_warmup,
        "startup_warmup_template": args.startup_warmup_template,
        "startup_warmup_max_tokens": args.startup_warmup_max_tokens,
    }
    if args.backend == "direct":
        return DirectRuntime(
            trust_remote_code=args.trust_remote_code,
            **common_kwargs,
        )
    return ProxyRuntime(
        upstream_base_url=f"http://{args.upstream_host}:{args.upstream_port}/v1",
        launch_upstream=args.launch_upstream,
        upstream_host=args.upstream_host,
        upstream_port=args.upstream_port,
        ready_timeout_seconds=args.ready_timeout_seconds,
        trust_remote_code=args.trust_remote_code,
        upstream_extra_args=list(args.upstream_extra_arg),
        **common_kwargs,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    runtime = build_runtime(args)
    app = create_app(runtime)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())


if __name__ == "__main__":
    main()
