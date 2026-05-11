# MLX TTFT Experimentation Guide

This folder is the latency-engineering harness for the repo. Use it to answer:

`Where is first-token latency coming from on this machine, for this prompt shape, through this serving path?`

The harness is intentionally separate from `agentsim` so we can measure MLX with
minimal app noise.

## What This Measures

Primary target:

- warm time-to-first-token (TTFT) for local MLX inference

Secondary targets:

- prompt prefill cost
- tokenization cost
- shared-prefix cache wins
- server/runtime overhead
- flush and client-stream gap
- concurrency collapse

Core metrics:

- `client_ttft_ms`
  - first token received by the client minus request send time
- `server_ttft_ms`
  - first token flushed by the server minus request receive time
- `core_ttft_ms`
  - first token generated minus `generate()` call time

## What The Harness Uses From `agentsim`

The realistic chat workloads reuse the same prompt-template family defined in:

- [templates/](/Users/amahajan/src/mlx-tftt/agentsim/templates)
- [client.py](/Users/amahajan/src/mlx-tftt/agentsim/src/scenario_agent/client.py)

The benchmark does not depend on Streamlit or the rest of the app runtime.

The default scenario is a `job interviewer`, which is useful because it lets us
measure realistic chat behavior with a reusable app-like prompt shape.

## Files

- [check_setup.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/check_setup.py)
  - prints env values, package versions, and local port status
- [run_bench.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_bench.py)
  - main benchmark runner for direct MLX and HTTP server paths
- [run_server.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_server.py)
  - canonical MLX server entrypoint with `--backend direct|proxy`
- [run_measured_mlx_server.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_measured_mlx_server.py)
  - compatibility wrapper that delegates to `run_server.py --backend proxy`
- [summarize.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/summarize.py)
  - prints P50/P90/P99 summaries from JSONL output
- [workloads.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/workloads.py)
  - synthetic and realistic prompt builders

## Before You Run Anything

From repo root:

```bash
cd /Users/amahajan/src/mlx-tftt
uv sync
uv run python tftt_optimization/check_setup.py
```

Expected defaults from `agentsim/.env`:

- `OPENAI_BASE_URL=http://localhost:8080/v1`
- `OPENAI_API_KEY=dummy`
- `MODEL_NAME=openai:mlx-community/Llama-3.2-3B-Instruct-4bit`
- `SYSTEM_PROMPT_TEMPLATE=job_interviewer_zero_shot_short`

Built-in system prompt variants:

- `job_interviewer_zero_shot_short`
- `job_interviewer_zero_shot_long`
- `job_interviewer_few_shot_short`
- `job_interviewer_few_shot_long`

## Recommended Experimental Order

1. Sanity check the environment.
2. Measure the direct MLX path.
3. Measure `mlx_lm.server`.
4. Measure the custom instrumented server.
5. Measure the production proxy mode.
6. Add cache-hit experiments.
7. Add concurrency only after single-request TTFT is understood.

That order keeps the optimization surface clean.

## Prompt Template Experiments

Your original hypothesis was right to focus on long system prompts. The benchmark
now exposes that directly with `--system-prompt-template`.

Use it to compare:

- zero-shot vs few-shot
- short system prompts vs long system prompts
- the same workload under the same prompt length but different static prefix size

Recommended first sweep:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_bench.py direct \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --workload real_chat \
  --system-prompt-template job_interviewer_zero_shot_short \
  --prompt-lengths 512,2048,4096 \
  --runs 30
```

Then repeat with:

- `job_interviewer_zero_shot_long`
- `job_interviewer_few_shot_short`
- `job_interviewer_few_shot_long`

## 1. Direct MLX Baseline

Start with `4k` as the default ceiling for the 3B 4-bit model. Long few-shot
templates can push actual prompt size much higher than the nominal target once
chat formatting and static context are included. Treat `8k+` as an explicit
memory-stress pass, not the default baseline.

Use this first. It removes HTTP and most app overhead.

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_bench.py direct \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --workload real_chat \
  --system-prompt-template job_interviewer_zero_shot_short \
  --prompt-lengths 128,512,2048,4096 \
  --runs 30 \
  --cache-mode off
```

Then repeat with repeated-prefix reuse:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_bench.py direct \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --workload real_chat \
  --system-prompt-template job_interviewer_zero_shot_short \
  --prompt-lengths 128,512,2048,4096 \
  --runs 30 \
  --cache-mode prefix-hit
```

Use this path to estimate:

- prefill slope
- cache-hit savings
- tokenization share
- warm-vs-cold differences

## 2. Standard MLX Server Path

Start the server in another terminal:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python -m mlx_lm.server \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --host 127.0.0.1 \
  --port 8080
```

Then benchmark the OpenAI-compatible HTTP path:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_bench.py http \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --tokenizer-source mlx-community/Llama-3.2-3B-Instruct-4bit \
  --base-url http://127.0.0.1:8080 \
  --workload real_chat \
  --system-prompt-template job_interviewer_zero_shot_short \
  --prompt-lengths 128,512,2048,4096 \
  --runs 30 \
  --stream
```

This tells you what the user will feel from a thin server path.

## 3. Production Measured Proxy Mode

Use this when you want the real app to talk to a local server that also records
TTFT-compatible production logs.

Start the canonical server in proxy mode:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_server.py \
  --backend proxy \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --host 127.0.0.1 \
  --port 8080 \
  --upstream-host 127.0.0.1 \
  --upstream-port 8081 \
  --log-path /Users/amahajan/src/mlx-tftt/tftt_optimization/results/production_proxy.jsonl
```

Compatibility alias:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_measured_mlx_server.py
```

Then benchmark the same public endpoint the app will use:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_bench.py http \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --tokenizer-source mlx-community/Llama-3.2-3B-Instruct-4bit \
  --base-url http://127.0.0.1:8080 \
  --server-label mlx_lm.server_proxy \
  --workload real_chat \
  --system-prompt-template job_interviewer_zero_shot_short \
  --prompt-lengths 128,512,2048,4096 \
  --runs 30 \
  --stream
```

What proxy mode gives you:

- one public OpenAI-compatible endpoint for the app
- a raw `mlx_lm.server` subprocess behind it
- request-level TTFT records in JSONL
- live inspection endpoints:
  - `/health`
  - `/v1/benchmark/recent`
  - `/v1/benchmark/<request_id>`

Important caveat:

- this wrapper can measure first token arrival from the upstream MLX server
  even for non-streaming client requests
- it cannot see true internal MLX prefill boundaries from inside
  `mlx_lm.server`, so `core_ttft_ms` is a proxy-side estimate on this path
- for exact MLX-internal timings, keep using the direct path or the custom
  instrumented server

## 4. Instrumented HTTP Path

Start the canonical server in direct mode:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_server.py \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --host 127.0.0.1 \
  --port 8090 \
  --log-path /Users/amahajan/src/mlx-tftt/tftt_optimization/results/custom_server.jsonl
```

Then benchmark it:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_bench.py http \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --tokenizer-source mlx-community/Llama-3.2-3B-Instruct-4bit \
  --base-url http://127.0.0.1:8090 \
  --server-label custom_fastapi_wrapper \
  --workload real_chat \
  --system-prompt-template job_interviewer_few_shot_long \
  --prompt-lengths 128,512,2048,4096 \
  --runs 30 \
  --cache-mode prefix-hit \
  --stream
```

Use this path to separate:

- model time
- flush time
- client stream gap

## Workloads

- `synthetic`
  - clean latency curve, low semantic noise, still using the selected system prompt template
- `real_chat`
  - realistic job-interviewer prompt shape
- `long_context`
  - stress prefill, memory, and cache reuse

## First Good Benchmark Matrix

Start here before doing anything larger:

- model: `3B 4bit`
- path: `direct`, `mlx_lm.server`, `mlx_lm.server_proxy`, `custom_fastapi_wrapper`
- system prompts: `zero-shot short`, `zero-shot long`, `few-shot short`, `few-shot long`
- prompt lengths: `128`, `512`, `2048`, `4096`
- cache: `off`, `prefix-hit`
- concurrency: `1`
- runs per cell: `30`

Stretch lengths:

- only add `8192` after the baseline matrix is stable
- reserve `16k+` for dedicated memory-pressure tests on machines with clear headroom

Then expand to concurrency:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_bench.py http \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --tokenizer-source mlx-community/Llama-3.2-3B-Instruct-4bit \
  --base-url http://127.0.0.1:8090 \
  --server-label custom_fastapi_wrapper \
  --workload synthetic \
  --system-prompt-template job_interviewer_zero_shot_short \
  --prompt-lengths 2048 \
  --runs 32 \
  --concurrency 8 \
  --stream
```

## Result Files

Each request emits one JSON line in:

- `/Users/amahajan/src/mlx-tftt/tftt_optimization/results/*.jsonl`

Each run also emits a matching metadata file:

- `*.meta.json`

Summarize a run with:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/summarize.py \
  /Users/amahajan/src/mlx-tftt/tftt_optimization/results/<run>.jsonl
```

## AIPerf Experiments

For client-visible TTFT and ITL under realistic request scheduling, use the
AIPerf harness in
[run_aiperf_experiments.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_aiperf_experiments.py).

It generates exact-message JSONL datasets from the same prompt templates used by
the local harness, then writes a runnable shell script plus a manifest of AIPerf
commands. Each generation refreshes the output root so the manifest, datasets,
and shell script represent exactly one benchmark session.

Generate the experiment suite:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_aiperf_experiments.py \
  --server-url http://127.0.0.1:8080 \
  --workload real_chat \
  --output-root /Users/amahajan/src/mlx-tftt/tftt_optimization/aiperf_runs
```

Generate the comparison suite for the raw upstream MLX server:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_aiperf_experiments.py \
  --server-url http://127.0.0.1:8081 \
  --workload real_chat \
  --output-root /Users/amahajan/src/mlx-tftt/tftt_optimization/aiperf_runs
```

That writes:

- datasets: `/Users/amahajan/src/mlx-tftt/tftt_optimization/aiperf_runs/datasets`
- manifest: `/Users/amahajan/src/mlx-tftt/tftt_optimization/aiperf_runs/manifest.json`
- runnable suite: `/Users/amahajan/src/mlx-tftt/tftt_optimization/aiperf_runs/run_aiperf_suite.sh`

Endpoint notes:

- [run_server.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_server.py)
  exposes both `/v1/models` and `/metrics` in both `direct` and `proxy` modes,
  so AIPerf readiness and server-metric collection work without extra flags
- [run_measured_mlx_server.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_measured_mlx_server.py)
  remains a compatibility alias for `run_server.py --backend proxy`
- raw `mlx_lm.server` does not expose a Prometheus `/metrics` endpoint by
  default, so when you point AIPerf directly at `http://127.0.0.1:8081`, either
  ignore the probe warning or add `--no-server-metrics`

Run the generated suite:

```bash
cd /Users/amahajan/src/mlx-tftt
bash /Users/amahajan/src/mlx-tftt/tftt_optimization/aiperf_runs/run_aiperf_suite.sh
```

Useful suites:

- `prefill_slope`
  - fixed template, varying prompt lengths
- `template_prefix`
  - fixed nominal length, varying short/long and zero-shot/few-shot templates
- `shape_mixture`
  - alternating prompt sizes to expose dynamic-shape compile or allocator churn
- `prefill_queue`
  - concurrency sweep with explicit `--prefill-concurrency`
- `warmup_sensitivity`
  - same prompt, different warmup sizes

Example: only generate the warmup and queueing experiments:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_aiperf_experiments.py \
  --server-url http://127.0.0.1:8080 \
  --suites prefill_queue,warmup_sensitivity \
  --queue-prompt-length 4096 \
  --concurrency-values 1,2,4,8 \
  --prefill-concurrency-values 1,2
```

Important notes:

- the harness uses AIPerf's `mooncake_trace` dataset type with literal
  OpenAI-compatible `messages`, so long system prompts and few-shot prefixes are
  replayed exactly
- rerunning the generator refreshes `datasets/`, `artifacts/`, `manifest.json`,
  and `run_aiperf_suite.sh` under the selected output root
- commands include `--use-legacy-max-tokens` because `mlx_lm.server` expects
  `max_tokens`
- AIPerf is excellent for client-visible TTFT, ITL, warmup, queueing, and
  prompt-shape experiments
- AIPerf does not directly exercise this repo's custom `/v1/prefill` cache API,
  so prefix-cache-hit experiments should still use
  [run_bench.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_bench.py) or
  [run_server.py](/Users/amahajan/src/mlx-tftt/tftt_optimization/run_server.py)

## How To Read The Results

If TTFT rises roughly linearly with prompt tokens:

- optimize prompt length
- shorten or compress the system prompt
- use fewer examples when few-shot is not paying for itself
- summarize chat state
- prune retrieval context
- reuse shared prefixes

If TTFT is high even for short prompts:

- inspect server overhead
- keep the model warm
- reduce client and flush overhead

If cache-hit TTFT drops sharply:

- redesign prompt layout around stable prefixes

If client TTFT is much worse than server TTFT:

- fix streaming transport before touching MLX internals

If the measured proxy and the raw server are close, but the full app still feels
slower:

- the overhead is in app orchestration, response handling, TTS, or frontend work

If P99 explodes under concurrency:

- add admission control
- cap concurrent generations
- prefer predictable low-latency service over peak throughput

## Practical Rule

Do not start by asking whether MLX is fast.

Start by asking:

`Is the bottleneck prompt prefill, model execution, server plumbing, or client delivery?`

That is the optimization question that actually changes engineering decisions.
