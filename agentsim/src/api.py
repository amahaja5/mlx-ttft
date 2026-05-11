import sys
from pathlib import Path

# Ensure local `src` package directory is on sys.path for direct module runs.
sys.path.insert(0, str(Path(__file__).parent.resolve()))

import asyncio
import json
import os
from contextlib import suppress
from typing import Any, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from scenario_agent.client import DirectChatClient, SCENARIO_LABEL
from scenario_agent.paths import ENV_PATH

load_dotenv(ENV_PATH, override=False)

TTS_ENABLED = os.getenv("TTS_ENABLED", "true").lower() in ("true", "1", "yes")

app = FastAPI(title="AgentSim API")

@app.get("/health")
async def health():
    return {"status": "ok"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartRequest(BaseModel):
    session_goals: List[str] | None = None
    wait_for_greeting: bool = False


class StartResponse(BaseModel):
    greeting: str | None
    session_ids: dict[str, str] | None
    model_name: str | None = None
    system_prompt_template: str | None = None
    scenario_label: str | None = None
    audio: str | None = None
    sample_rate: int | None = None
    startup_state: str | None = None
    prefill_state: str | None = None
    prefill_detail: str | None = None
    startup_error: str | None = None


class MessageIn(BaseModel):
    message: str


class MessageOut(BaseModel):
    output: str | None
    run_id: str | None
    model_name: str | None = None
    routed_server: str | None
    audio: str | None = None
    sample_rate: int | None = None


# Globals (simple singleton for dev/demo)
_client: DirectChatClient | None = None
_agent = None
_message_history: list = []
_startup_task: asyncio.Task[Any] | None = None
_startup_result: dict[str, Any] | None = None
_startup_error: str | None = None
_prefill_result: dict[str, Any] | None = None
_startup_lock = asyncio.Lock()


async def _ensure_client():
    global _client, _agent
    if _client is None:
        _client = DirectChatClient()
        _agent = await _client.setup_agent_with_system_prompt()
    return _client, _agent


def _startup_state() -> str:
    if _startup_result is not None:
        return "ready"
    if _startup_error is not None:
        return "error"
    if _startup_task is not None and not _startup_task.done():
        return "starting"
    return "idle"


def _reset_startup_state() -> None:
    global _startup_result, _startup_error, _prefill_result
    _startup_result = None
    _startup_error = None
    _prefill_result = None


def _build_start_payload(client: DirectChatClient) -> dict[str, Any]:
    payload = {
        "greeting": None,
        "session_ids": client.get_all_session_ids(),
        "model_name": client.display_model_name,
        "system_prompt_template": client.system_prompt_template,
        "scenario_label": SCENARIO_LABEL,
        "audio": None,
        "sample_rate": None,
        "startup_state": _startup_state(),
        "prefill_state": (_prefill_result or {}).get("status"),
        "prefill_detail": (_prefill_result or {}).get("detail"),
        "startup_error": _startup_error,
    }
    if _startup_result is not None:
        payload.update(_startup_result)
        payload["startup_state"] = "ready"
    return payload


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


async def _run_startup_sequence(client: DirectChatClient, agent: Any) -> None:
    global _message_history, _startup_task, _startup_result, _startup_error, _prefill_result
    try:
        _prefill_result = {"status": "starting"}
        _prefill_result = await client.prefill_session_prefix()

        greeting_template = client.build_opening_prompt()
        result = await client.run_agent_with_error_handling(
            agent,
            greeting_template,
            message_history=[],
            suppress_logs=True,
        )
        greeting = result.get("output")
        _message_history = result.get("messages", [])

        audio, sample_rate = None, None
        if TTS_ENABLED and greeting:
            from tts import synthesize

            audio, sample_rate = await synthesize(greeting)

        _startup_result = {
            "greeting": greeting,
            "audio": audio,
            "sample_rate": sample_rate,
            "model_name": result.get("model_name") or client.display_model_name,
        }
        _startup_error = None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _startup_result = None
        _startup_error = f"{type(exc).__name__}: {exc}"
    finally:
        _startup_task = None


@app.post("/start", response_model=StartResponse)
async def start(req: StartRequest = None):
    global _startup_task
    try:
        req = req or StartRequest()
        client, agent = await _ensure_client()
        async with _startup_lock:
            if _startup_error is not None:
                _reset_startup_state()
            if _startup_result is None and (_startup_task is None or _startup_task.done()):
                _startup_task = asyncio.create_task(_run_startup_sequence(client, agent))
            startup_task = _startup_task

        if req.wait_for_greeting and startup_task is not None:
            await startup_task

        return _build_start_payload(client)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/start/status", response_model=StartResponse)
async def start_status():
    if _client is None:
        return {
            "greeting": None,
            "session_ids": None,
            "model_name": None,
            "system_prompt_template": None,
            "scenario_label": None,
            "audio": None,
            "sample_rate": None,
            "startup_state": "idle",
            "prefill_state": None,
            "prefill_detail": None,
            "startup_error": None,
        }
    return _build_start_payload(_client)


@app.post("/send", response_model=MessageOut)
async def send(msg: MessageIn):
    global _message_history
    try:
        if _startup_task is not None and not _startup_task.done():
            await _startup_task
        if _startup_error is not None:
            raise HTTPException(status_code=503, detail=_startup_error)

        client, agent = await _ensure_client()
        result = await client.run_agent_with_error_handling(
            agent,
            msg.message,
            message_history=_message_history,
            suppress_logs=True
        )

        if "messages" in result:
            _message_history = result["messages"]

        output = result.get("output")
        audio, sample_rate = None, None
        if TTS_ENABLED and output:
            from tts import synthesize
            audio, sample_rate = await synthesize(output)

        return {
            "output": output,
            "run_id": result.get("run_id"),
            "model_name": result.get("model_name"),
            "routed_server": result.get("model_name"),
            "audio": audio,
            "sample_rate": sample_rate,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/send/stream")
async def send_stream(msg: MessageIn):
    async def event_stream():
        global _message_history
        try:
            if _startup_task is not None and not _startup_task.done():
                await _startup_task
            if _startup_error is not None:
                yield _sse_event("error", {"error": _startup_error})
                return

            client, agent = await _ensure_client()
            yield _sse_event(
                "start",
                {
                    "model_name": client.display_model_name,
                    "session_ids": client.get_all_session_ids(),
                },
            )

            async for event in client.stream_agent_with_error_handling(
                agent,
                msg.message,
                message_history=_message_history,
                suppress_logs=True,
            ):
                event_type = event.get("type")
                if event_type == "delta":
                    yield _sse_event(
                        "delta",
                        {
                            "text": event.get("text", ""),
                            "model_name": client.display_model_name,
                        },
                    )
                    continue

                if event_type == "error":
                    yield _sse_event(
                        "error",
                        {
                            "error": event.get("output", "Unknown streaming error"),
                            "model_name": event.get("model_name"),
                        },
                    )
                    return

                if event_type != "complete":
                    continue

                _message_history = event.get("messages", _message_history)
                output = event.get("output")
                audio, sample_rate = None, None
                tts_error = None
                if TTS_ENABLED and output:
                    try:
                        from tts import synthesize

                        audio, sample_rate = await synthesize(output)
                    except Exception as exc:
                        tts_error = f"{type(exc).__name__}: {exc}"

                yield _sse_event(
                    "done",
                    {
                        "output": output,
                        "run_id": event.get("run_id"),
                        "model_name": event.get("model_name"),
                        "routed_server": event.get("model_name"),
                        "audio": audio,
                        "sample_rate": sample_rate,
                        "tts_error": tts_error,
                    },
                )
                return

            yield _sse_event("error", {"error": "Streaming finished without a final result."})
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception as exc:
            yield _sse_event("error", {"error": f"{type(exc).__name__}: {exc}"})

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


@app.get("/sessions")
async def sessions():
    if _client is None:
        return {"sessions": {}}
    return {"sessions": _client.get_all_session_ids()}


@app.post("/end")
async def end():
    global _client, _agent, _message_history, _startup_task
    task = _startup_task
    _startup_task = None
    if task is not None and not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    if _client is None:
        _reset_startup_state()
        return {"ok": True}
    await _client.close()
    _client = None
    _agent = None
    _message_history = []
    _reset_startup_state()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
