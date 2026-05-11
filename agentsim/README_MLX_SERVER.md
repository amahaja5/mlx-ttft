# Run The MLX Server

Use this guide when you want to bring up the local model server before starting
Streamlit.

This app talks directly to an OpenAI-compatible model endpoint.

For production-style runs where you also want TTFT logs, use the unified
server entrypoint in proxy mode instead of launching raw `mlx_lm.server`
directly.

## What The App Expects

From [`.env`](/Users/amahajan/src/mlx-tftt/agentsim/.env):

- `OPENAI_BASE_URL=http://localhost:8080/v1`
- `OPENAI_API_KEY=dummy`
- `MODEL_NAME=openai:mlx-community/Llama-3.2-3B-Instruct-4bit`
- `SYSTEM_PROMPT_TEMPLATE=job_interviewer_zero_shot_short`

That means the simplest compatible backend is `mlx_lm.server` on port `8080`.

## Recommended: Canonical Proxy Mode

This command starts a local proxy on `127.0.0.1:8080`, launches the raw
`mlx_lm.server` behind it on `127.0.0.1:8081`, and records TTFT-compatible
request logs to JSONL.

From repo root:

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

Keep this terminal open.

What you get:

- the same OpenAI-compatible endpoint the app already expects at `:8080`
- a raw MLX server hidden behind the proxy at `:8081`
- request-level records at:
  - `/Users/amahajan/src/mlx-tftt/tftt_optimization/results/production_proxy.jsonl`
- live inspection endpoints:
  - `GET /health`
  - `GET /v1/benchmark/recent`
  - `GET /v1/benchmark/<request_id>`

Quick checks:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/benchmark/recent
```

This is the best path if you want the app and the TTFT instrumentation to use
the same serving surface.

## Alternative: Raw MLX Server

Use this only when you want the thinnest possible server path and do not need
production request logs.

## One-Time Setup

From repo root:

```bash
cd /Users/amahajan/src/mlx-tftt
uv sync
```

If your model is already available locally, substitute the local path in the
commands below.

## Start The Server

Open a terminal and run:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python -m mlx_lm.server \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --host 127.0.0.1 \
  --port 8080
```

Keep this terminal open.

## Quick Health Check

In a second terminal:

```bash
curl http://127.0.0.1:8080/v1/models
```

You should see a JSON response listing the model.

Optional chat-completions smoke test:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mlx-community/Llama-3.2-3B-Instruct-4bit",
    "messages": [
      {"role": "system", "content": "You are concise."},
      {"role": "user", "content": "Say hello in one sentence."}
    ],
    "max_tokens": 32
  }'
```

## Common Variations

Use a local model path:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python -m mlx_lm.server \
  --model /absolute/path/to/your/mlx-model \
  --host 127.0.0.1 \
  --port 8080
```

Use a different port:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python -m mlx_lm.server \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --host 127.0.0.1 \
  --port 8090
```

If you do this, update `OPENAI_BASE_URL` in `agentsim/.env`.

## Before Starting Streamlit

Confirm all three are true:

- the MLX server terminal is still running
- `curl http://127.0.0.1:8080/v1/models` succeeds
- `agentsim/.env` points at the same host and port

If you used proxy mode, `OPENAI_BASE_URL` does not need to change.
The server keeps the public app endpoint on `:8080`.

Then start Streamlit using:

- [README_STREAMLIT.md](/Users/amahajan/src/mlx-tftt/agentsim/README_STREAMLIT.md)

## Troubleshooting

If Streamlit says it cannot connect:

- the MLX server is not running
- the port in `.env` does not match the port you launched
- the model name in `.env` does not match the model name served by MLX

If the server starts but requests fail:

- the model path or HF repo is wrong
- the model is not in MLX format
- MLX is trying to download a gated or missing model
