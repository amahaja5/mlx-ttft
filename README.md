# mlx-tftt

This repository is now the top-level `uv` project for:

- `/Users/amahajan/src/mlx-tftt/agentsim`
- `/Users/amahajan/src/mlx-tftt/tftt_optimization`

## Layout

- `agentsim/`
  - a local scenario-simulation app, prompt templates, Streamlit UI, API, and supporting scripts
- `tftt_optimization/`
  - the MLX local-inference TTFT benchmark harness
- `pyproject.toml`
  - shared Python dependencies managed from the repo root
- `uv.lock`
  - shared lockfile managed from the repo root

## Readmes

- [Latency Engineering Guide](/Users/amahajan/src/mlx-tftt/tftt_optimization/README.md)
  - benchmark design, prompt-template sweeps, AIPerf workflow, and TTFT experiment workflow
- [Run The MLX Server](/Users/amahajan/src/mlx-tftt/agentsim/README_MLX_SERVER.md)
  - start the OpenAI-compatible local model server first
- [Run Streamlit](/Users/amahajan/src/mlx-tftt/agentsim/README_STREAMLIT.md)
  - start the direct local-chat app after the model server is up

## Scenario Ideas

The default scenario is a local `job interviewer`, but the same app pattern also
works well for:

- customer-support escalation rehearsal
- sales-call practice
- onboarding manager simulation
- language conversation tutor
- technical design reviewer
- analyst or PM interview prep

## Current UX Notes

- The `agentsim` FastAPI + web chat path now streams assistant text incrementally from
  `POST /api/send/stream`.
- Backend TTS still waits for the full assistant turn, so you get text-first streaming
  now and can add audio streaming later if you want lower time-to-first-audio.
- The Streamlit path now also renders assistant text incrementally, but it remains
  text-only.

## Typical commands

Sync dependencies from the repo root:

```bash
cd /Users/amahajan/src/mlx-tftt
uv sync
```

Run the `agentsim` API with `agentsim` as the working directory:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run --directory agentsim python -m uvicorn src.api:app --host 127.0.0.1 --port 8001
```

Run the canonical MLX server in measured proxy mode so the app endpoint stays
on `:8080` and production TTFT traffic is logged:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_server.py \
  --backend proxy \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --host 127.0.0.1 \
  --port 8080 \
  --upstream-host 127.0.0.1 \
  --upstream-port 8081
```

The older compatibility alias still works:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_measured_mlx_server.py
```

Run the TTFT setup check:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/check_setup.py
```

Generate the AIPerf experiment suite for the local MLX server:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_aiperf_experiments.py \
  --server-url http://127.0.0.1:8080
```

Generate the comparison suite against the raw upstream MLX server:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/run_aiperf_experiments.py \
  --server-url http://127.0.0.1:8081
```

The two local FastAPI entrypoints now expose `/v1/models` and `/metrics` for
AIPerf. If you benchmark raw `mlx_lm.server` directly on `:8081`, it does not
publish Prometheus metrics by default, so use `--no-server-metrics` if you want
to suppress that probe.
