# Run Streamlit

Use this guide after the MLX server is already running.

Start the model server first:

- [README_MLX_SERVER.md](/Users/amahajan/src/mlx-tftt/agentsim/README_MLX_SERVER.md)

If you want production TTFT logs, start the canonical server in proxy mode from
that guide and leave `OPENAI_BASE_URL=http://localhost:8080/v1` exactly as it
is.

The Streamlit app talks directly to the local model endpoint through
[DirectChatClient](/Users/amahajan/src/mlx-tftt/agentsim/src/scenario_agent/client.py).
It does not require FastAPI or the web frontend.

The Streamlit path now renders assistant text incrementally for both the opening
greeting and normal chat turns. Backend TTS is not part of this path, so text
streams first and there is no audio wait.

The current default scenario is a local `job interviewer`, driven by prompt
templates in [templates/](/Users/amahajan/src/mlx-tftt/agentsim/templates).

## Start Streamlit

From repo root:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run --directory agentsim streamlit run src/streamlit_app.py
```

Streamlit will print a local URL, typically:

- `http://localhost:8501`

Open that in your browser.

## What Should Happen

1. The page loads.
2. Click `Start Session`.
3. The app generates a first-turn interviewer greeting from the local model.
4. You can continue the conversation directly against the MLX server.

## What Streamlit Uses

The app reads:

- [`.env`](/Users/amahajan/src/mlx-tftt/agentsim/.env)
- [streamlit_app.py](/Users/amahajan/src/mlx-tftt/agentsim/src/streamlit_app.py)
- [client.py](/Users/amahajan/src/mlx-tftt/agentsim/src/scenario_agent/client.py)
- the prompt templates in [templates/](/Users/amahajan/src/mlx-tftt/agentsim/templates)

## Recommended Local Settings

For the simplest local path:

- keep `OPENAI_BASE_URL=http://localhost:8080/v1`
- keep `OPENAI_API_KEY=dummy`
- keep `MODEL_NAME` aligned with the model served by MLX
- set `SYSTEM_PROMPT_TEMPLATE` to the scenario you want to run

Useful built-in prompt templates:

- `job_interviewer_zero_shot_short`
- `job_interviewer_zero_shot_long`
- `job_interviewer_few_shot_short`
- `job_interviewer_few_shot_long`

Streamlit itself does not use backend TTS, so `TTS_ENGINE` does not affect this
text chat path.

If you are running through proxy mode, you can inspect live server-side
timing records with:

```bash
curl http://127.0.0.1:8080/v1/benchmark/recent
```

And summarize the accumulated log file with:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/summarize.py \
  /Users/amahajan/src/mlx-tftt/tftt_optimization/results/production_proxy.jsonl
```

## Quick Preflight Check

From another terminal:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run python tftt_optimization/check_setup.py
```

Useful signals:

- `mlx_server_8080_up : True`
- `agentsim_api_8001_up : False` is fine for Streamlit

## Troubleshooting

If `Start Session` hangs or returns a connection error:

- the MLX server is not running
- the served port does not match `OPENAI_BASE_URL`
- the model name in `.env` does not match the served model

If the first response is slow:

- that is usually model warmup or prompt prefill, not a Streamlit bug
- use the TTFT harness in [tftt_optimization/README.md](/Users/amahajan/src/mlx-tftt/tftt_optimization/README.md) to measure it directly

If you want the web API instead of Streamlit:

```bash
cd /Users/amahajan/src/mlx-tftt
uv run --directory agentsim python -m uvicorn src.api:app --host 127.0.0.1 --port 8001
```
