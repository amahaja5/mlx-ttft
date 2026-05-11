from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from workloads import (
    AVAILABLE_SYSTEM_PROMPT_TEMPLATES,
    DEFAULT_SYSTEM_PROMPT_TEMPLATE,
    build_messages_for_target,
    make_plan,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
AIPERF_ROOT = REPO_ROOT / "aiperf"
DEFAULT_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
DEFAULT_AIPERF_COMMAND = f"uv run --directory {AIPERF_ROOT} aiperf"


def parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True))
        handle.write("\n")


def safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def set_flag(command: list[str], flag: str, value: str) -> None:
    while flag in command:
        index = command.index(flag)
        del command[index : index + 2]
    command.extend([flag, value])


def dataset_row(messages: list[dict[str, Any]], output_length: int, session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "messages": messages,
        "output_length": output_length,
    }


@dataclass
class CommandSpec:
    name: str
    description: str
    dataset_path: Path
    artifact_dir: Path
    command: list[str]
    metadata: dict[str, Any]


class HarnessBuilder:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.agentsim_root = args.agentsim_root.resolve()
        self.output_root = args.output_root.resolve()
        self.dataset_root = (self.output_root / "datasets").resolve()
        self.script_path = (self.output_root / "run_aiperf_suite.sh").resolve()
        self.manifest_path = (self.output_root / "manifest.json").resolve()

        tokenizer_kwargs: dict[str, Any] = {}
        if args.tokenizer_trust_remote_code:
            tokenizer_kwargs["trust_remote_code"] = True
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, **tokenizer_kwargs)

    def build_messages_cell(
        self,
        *,
        template_name: str,
        workload: str,
        target_tokens: int,
    ) -> tuple[list[dict[str, Any]], int, int]:
        plan = make_plan(workload, self.agentsim_root, template_name)
        messages, _, _, _ = build_messages_for_target(self.tokenizer, plan, target_tokens)
        actual_tokens = len(
            list(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
        )
        return messages, actual_tokens, plan.max_tokens

    def write_repeated_dataset(
        self,
        *,
        dataset_name: str,
        messages: list[dict[str, Any]],
        output_length: int,
        count: int,
    ) -> Path:
        dataset_path = self.dataset_root / f"{safe_slug(dataset_name)}.jsonl"
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        if dataset_path.exists():
            dataset_path.unlink()
        for index in range(count):
            append_jsonl(
                dataset_path,
                dataset_row(
                    messages,
                    output_length=output_length,
                    session_id=f"{safe_slug(dataset_name)}-{index:04d}",
                ),
            )
        return dataset_path

    def write_sequence_dataset(
        self,
        *,
        dataset_name: str,
        entries: list[tuple[list[dict[str, Any]], int]],
    ) -> Path:
        dataset_path = self.dataset_root / f"{safe_slug(dataset_name)}.jsonl"
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        if dataset_path.exists():
            dataset_path.unlink()
        for index, (messages, output_length) in enumerate(entries):
            append_jsonl(
                dataset_path,
                dataset_row(
                    messages,
                    output_length=output_length,
                    session_id=f"{safe_slug(dataset_name)}-{index:04d}",
                ),
            )
        return dataset_path

    def base_aiperf_command(self, *, dataset_path: Path, artifact_dir: Path, request_count: int) -> list[str]:
        command = shlex.split(self.args.aiperf_command)
        command.extend(
            [
                "profile",
                "--model",
                self.args.model,
                "--tokenizer",
                self.args.tokenizer,
                "--endpoint-type",
                "chat",
                "--streaming",
                "--url",
                self.args.server_url,
                "--input-file",
                str(dataset_path),
                "--custom-dataset-type",
                "mooncake_trace",
                "--use-legacy-max-tokens",
                "--ui",
                self.args.ui,
                "--output-artifact-dir",
                str(artifact_dir),
                "--profile-export-prefix",
                "profile_export_aiperf",
                "--export-level",
                self.args.export_level,
                "--request-count",
                str(request_count),
                "--concurrency",
                str(self.args.concurrency),
                "--request-timeout-seconds",
                str(self.args.request_timeout_seconds),
            ]
        )
        if self.args.prefill_concurrency is not None:
            command.extend(["--prefill-concurrency", str(self.args.prefill_concurrency)])
        if self.args.warmup_request_count is not None:
            command.extend(["--warmup-request-count", str(self.args.warmup_request_count)])
        if self.args.warmup_concurrency is not None:
            command.extend(["--warmup-concurrency", str(self.args.warmup_concurrency)])
        if self.args.warmup_prefill_concurrency is not None:
            command.extend(["--warmup-prefill-concurrency", str(self.args.warmup_prefill_concurrency)])
        if self.args.wait_for_model_timeout > 0:
            command.extend(
                [
                    "--wait-for-model-timeout",
                    str(self.args.wait_for_model_timeout),
                    "--wait-for-model-mode",
                    self.args.wait_for_model_mode,
                ]
            )
        if self.args.use_server_token_count:
            command.append("--use-server-token-count")
        if self.args.export_http_trace:
            command.append("--export-http-trace")
        if self.args.show_trace_timing:
            command.append("--show-trace-timing")
        return command

    def build_specs(self) -> list[CommandSpec]:
        specs: list[CommandSpec] = []
        suites = set(parse_csv_strings(self.args.suites))

        if "all" in suites or "prefill_slope" in suites:
            template = self.args.primary_template
            for target_tokens in parse_csv_ints(self.args.prompt_lengths):
                messages, actual_tokens, output_length = self.build_messages_cell(
                    template_name=template,
                    workload=self.args.workload,
                    target_tokens=target_tokens,
                )
                dataset_name = f"prefill_slope__{template}__target_{target_tokens}__actual_{actual_tokens}"
                dataset_path = self.write_repeated_dataset(
                    dataset_name=dataset_name,
                    messages=messages,
                    output_length=output_length,
                    count=self.args.requests_per_cell,
                )
                artifact_dir = self.output_root / "artifacts" / dataset_name
                command = self.base_aiperf_command(
                    dataset_path=dataset_path,
                    artifact_dir=artifact_dir,
                    request_count=self.args.requests_per_cell,
                )
                specs.append(
                    CommandSpec(
                        name=dataset_name,
                        description="Measure TTFT slope as total prompt length increases with a fixed template.",
                        dataset_path=dataset_path,
                        artifact_dir=artifact_dir,
                        command=command,
                        metadata={
                            "suite": "prefill_slope",
                            "template": template,
                            "target_tokens": target_tokens,
                            "actual_tokens": actual_tokens,
                        },
                    )
                )

        if "all" in suites or "template_prefix" in suites:
            for template in parse_csv_strings(self.args.template_matrix):
                for target_tokens in parse_csv_ints(self.args.template_prompt_lengths):
                    messages, actual_tokens, output_length = self.build_messages_cell(
                        template_name=template,
                        workload=self.args.workload,
                        target_tokens=target_tokens,
                    )
                    dataset_name = f"template_prefix__{template}__target_{target_tokens}__actual_{actual_tokens}"
                    dataset_path = self.write_repeated_dataset(
                        dataset_name=dataset_name,
                        messages=messages,
                        output_length=output_length,
                        count=self.args.requests_per_cell,
                    )
                    artifact_dir = self.output_root / "artifacts" / dataset_name
                    command = self.base_aiperf_command(
                        dataset_path=dataset_path,
                        artifact_dir=artifact_dir,
                        request_count=self.args.requests_per_cell,
                    )
                    specs.append(
                        CommandSpec(
                            name=dataset_name,
                            description="Hold nominal length constant and vary static system prompt / few-shot prefix size.",
                            dataset_path=dataset_path,
                            artifact_dir=artifact_dir,
                            command=command,
                            metadata={
                                "suite": "template_prefix",
                                "template": template,
                                "target_tokens": target_tokens,
                                "actual_tokens": actual_tokens,
                            },
                        )
                    )

        if "all" in suites or "shape_mixture" in suites:
            entries: list[tuple[list[dict[str, Any]], int]] = []
            actual_sequence: list[int] = []
            for target_tokens in parse_csv_ints(self.args.shape_mixture_sequence):
                messages, actual_tokens, output_length = self.build_messages_cell(
                    template_name=self.args.primary_template,
                    workload=self.args.workload,
                    target_tokens=target_tokens,
                )
                actual_sequence.append(actual_tokens)
                entries.append((messages, output_length))
            dataset_name = (
                "shape_mixture__"
                f"{self.args.primary_template}__"
                + "_".join(str(value) for value in parse_csv_ints(self.args.shape_mixture_sequence))
            )
            dataset_path = self.write_sequence_dataset(dataset_name=dataset_name, entries=entries)
            artifact_dir = self.output_root / "artifacts" / dataset_name
            command = self.base_aiperf_command(
                dataset_path=dataset_path,
                artifact_dir=artifact_dir,
                request_count=len(entries),
            )
            specs.append(
                CommandSpec(
                    name=dataset_name,
                    description="Alternate prompt shapes to reveal dynamic-shape recompilation or allocator churn.",
                    dataset_path=dataset_path,
                    artifact_dir=artifact_dir,
                    command=command,
                    metadata={
                        "suite": "shape_mixture",
                        "template": self.args.primary_template,
                        "target_sequence": parse_csv_ints(self.args.shape_mixture_sequence),
                        "actual_sequence": actual_sequence,
                    },
                )
            )

        if "all" in suites or "prefill_queue" in suites:
            queue_template = self.args.primary_template
            messages, actual_tokens, output_length = self.build_messages_cell(
                template_name=queue_template,
                workload=self.args.workload,
                target_tokens=self.args.queue_prompt_length,
            )
            dataset_name = (
                f"prefill_queue__{queue_template}__target_{self.args.queue_prompt_length}__actual_{actual_tokens}"
            )
            dataset_path = self.write_repeated_dataset(
                dataset_name=dataset_name,
                messages=messages,
                output_length=output_length,
                count=self.args.queue_request_count,
            )
            for prefill in parse_csv_ints(self.args.prefill_concurrency_values):
                artifact_dir = self.output_root / "artifacts" / f"{dataset_name}__prefill_{prefill}"
                command = self.base_aiperf_command(
                    dataset_path=dataset_path,
                    artifact_dir=artifact_dir,
                    request_count=self.args.queue_request_count,
                )
                set_flag(command, "--prefill-concurrency", str(prefill))
                set_flag(command, "--concurrency", self.args.concurrency_values)
                command.extend(["--parameter-sweep-mode", "independent"])
                specs.append(
                    CommandSpec(
                        name=f"{dataset_name}__prefill_{prefill}",
                        description="Sweep session concurrency under a fixed long prompt while capping simultaneous prefills.",
                        dataset_path=dataset_path,
                        artifact_dir=artifact_dir,
                        command=command,
                        metadata={
                            "suite": "prefill_queue",
                            "template": queue_template,
                            "target_tokens": self.args.queue_prompt_length,
                            "actual_tokens": actual_tokens,
                            "prefill_concurrency": prefill,
                            "concurrency_sweep": parse_csv_ints(self.args.concurrency_values),
                        },
                    )
                )

        if "all" in suites or "warmup_sensitivity" in suites:
            warm_template = self.args.primary_template
            messages, actual_tokens, output_length = self.build_messages_cell(
                template_name=warm_template,
                workload=self.args.workload,
                target_tokens=self.args.warmup_prompt_length,
            )
            dataset_name = (
                f"warmup_sensitivity__{warm_template}__target_{self.args.warmup_prompt_length}__actual_{actual_tokens}"
            )
            dataset_path = self.write_repeated_dataset(
                dataset_name=dataset_name,
                messages=messages,
                output_length=output_length,
                count=self.args.warmup_profile_request_count,
            )
            for warmup_count in parse_csv_ints(self.args.warmup_values):
                artifact_dir = self.output_root / "artifacts" / f"{dataset_name}__warmup_{warmup_count}"
                command = self.base_aiperf_command(
                    dataset_path=dataset_path,
                    artifact_dir=artifact_dir,
                    request_count=self.args.warmup_profile_request_count,
                )
                if warmup_count > 0:
                    command.extend(["--warmup-request-count", str(warmup_count)])
                specs.append(
                    CommandSpec(
                        name=f"{dataset_name}__warmup_{warmup_count}",
                        description="Vary warmup size to distinguish cold-path effects from steady-state TTFT.",
                        dataset_path=dataset_path,
                        artifact_dir=artifact_dir,
                        command=command,
                        metadata={
                            "suite": "warmup_sensitivity",
                            "template": warm_template,
                            "target_tokens": self.args.warmup_prompt_length,
                            "actual_tokens": actual_tokens,
                            "warmup_request_count": warmup_count,
                        },
                    )
                )

        return specs

    def write_outputs(self, specs: list[CommandSpec]) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "model": self.args.model,
            "tokenizer": self.args.tokenizer,
            "server_url": self.args.server_url,
            "workload": self.args.workload,
            "specs": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "dataset_path": str(spec.dataset_path),
                    "artifact_dir": str(spec.artifact_dir),
                    "command": spec.command,
                    "shell_command": shlex.join(spec.command),
                    "metadata": spec.metadata,
                }
                for spec in specs
            ],
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            f"cd {shlex.quote(str(REPO_ROOT))}",
            "",
        ]
        for spec in specs:
            lines.append(f"echo '=== {spec.name} ==='")
            lines.append(shlex.join(spec.command))
            lines.append("")
        self.script_path.write_text("\n".join(lines), encoding="utf-8")
        self.script_path.chmod(0o755)

    def reset_generated_output(self) -> None:
        for path in (
            self.dataset_root,
            self.output_root / "artifacts",
        ):
            if path.exists():
                shutil.rmtree(path)

        for path in (
            self.manifest_path,
            self.script_path,
        ):
            if path.exists():
                path.unlink()

    def execute(self, specs: list[CommandSpec]) -> None:
        for spec in specs:
            print(f"\n=== {spec.name} ===")
            print(spec.description)
            print(shlex.join(spec.command))
            subprocess.run(spec.command, check=True, cwd=REPO_ROOT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and optionally run AIPerf TTFT/ITL experiments against the local MLX server",
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer-trust-remote-code", action="store_true")
    parser.add_argument("--workload", choices=["synthetic", "real_chat", "long_context"], default="real_chat")
    parser.add_argument("--agentsim-root", type=Path, default=REPO_ROOT / "agentsim")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "aiperf_runs")
    parser.add_argument("--aiperf-command", default=DEFAULT_AIPERF_COMMAND)
    parser.add_argument("--ui", choices=["simple", "none", "dashboard"], default="simple")
    parser.add_argument("--export-level", choices=["summary", "records", "raw"], default="records")
    parser.add_argument("--request-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--wait-for-model-timeout", type=float, default=120.0)
    parser.add_argument("--wait-for-model-mode", choices=["inference", "models", "both"], default="both")
    parser.add_argument("--use-server-token-count", action="store_true")
    parser.add_argument("--export-http-trace", action="store_true")
    parser.add_argument("--show-trace-timing", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--suites", default="all")

    parser.add_argument(
        "--primary-template",
        choices=AVAILABLE_SYSTEM_PROMPT_TEMPLATES,
        default=DEFAULT_SYSTEM_PROMPT_TEMPLATE,
    )
    parser.add_argument(
        "--template-matrix",
        default=",".join(AVAILABLE_SYSTEM_PROMPT_TEMPLATES),
        help="Comma-separated list of system prompt templates for static-prefix experiments",
    )
    parser.add_argument("--prompt-lengths", default="128,512,2048,4096")
    parser.add_argument("--template-prompt-lengths", default="2048,4096")
    parser.add_argument("--shape-mixture-sequence", default="512,2048,512,4096,512,2048,512,4096")
    parser.add_argument("--requests-per-cell", type=int, default=30)

    parser.add_argument("--queue-prompt-length", type=int, default=4096)
    parser.add_argument("--queue-request-count", type=int, default=40)
    parser.add_argument("--concurrency-values", default="1,2,4,8")
    parser.add_argument("--prefill-concurrency-values", default="1,2")

    parser.add_argument("--warmup-prompt-length", type=int, default=4096)
    parser.add_argument("--warmup-profile-request-count", type=int, default=30)
    parser.add_argument("--warmup-values", default="0,1,10,50")

    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--prefill-concurrency", type=int, default=None)
    parser.add_argument("--warmup-request-count", type=int, default=None)
    parser.add_argument("--warmup-concurrency", type=int, default=None)
    parser.add_argument("--warmup-prefill-concurrency", type=int, default=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    builder = HarnessBuilder(args)
    builder.reset_generated_output()
    specs = builder.build_specs()
    builder.write_outputs(specs)

    print(f"Wrote {len(specs)} experiment specs to {builder.manifest_path}")
    print(f"Wrote runnable shell script to {builder.script_path}")
    print(f"Generated datasets under {builder.dataset_root}")
    print(f"Server URL for this session: {args.server_url}")

    if args.execute:
        builder.execute(specs)
    else:
        for spec in specs:
            print()
            print(spec.name)
            print(spec.description)
            print(f"dataset: {spec.dataset_path}")
            print(f"artifacts: {spec.artifact_dir}")
            print(shlex.join(spec.command))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
