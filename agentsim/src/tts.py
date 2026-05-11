import asyncio
import base64
import io
import logging
import os
import re
from pathlib import Path

import numpy as np
from scenario_agent.paths import MODELS_DIR

logger = logging.getLogger(__name__)

TTS_ENGINE = os.getenv("TTS_ENGINE", "elevenlabs").lower()

# ── Shared utilities ─────────────────────────────────────────────────────


def _strip_markdown(md: str) -> str:
    """Remove markdown formatting so TTS reads clean prose."""
    s = re.sub(r"^#{1,6}\s+", "", md, flags=re.MULTILINE)
    s = re.sub(r"(\*{1,3}|_{1,3})(.+?)\1", r"\2", s)
    s = re.sub(r"~~(.+?)~~", r"\1", s)
    s = re.sub(r"`{1,3}[^`]*`{1,3}", "", s)
    s = re.sub(r"^\s*[-*+]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*\d+\.\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"^>\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^---+$", "", s, flags=re.MULTILINE)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _encode_wav(samples: np.ndarray, sample_rate: int) -> str:
    """Encode float32 samples as a base64 WAV string."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ── ElevenLabs engine (cloud API) ────────────────────────────────────────

_eleven_client = None
_eleven_lock = asyncio.Lock()

_ELEVEN_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
_ELEVEN_MODEL_ID = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")
_ELEVEN_SAMPLE_RATE = 24_000


async def _ensure_eleven_client():
    global _eleven_client
    if _eleven_client is not None:
        return _eleven_client

    async with _eleven_lock:
        if _eleven_client is not None:
            return _eleven_client

        from elevenlabs.client import ElevenLabs

        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            raise ValueError(
                "ELEVENLABS_API_KEY is required when TTS_ENGINE=elevenlabs"
            )

        _eleven_client = ElevenLabs(api_key=api_key)
        logger.info("[tts] ElevenLabs client ready (model=%s)", _ELEVEN_MODEL_ID)
        return _eleven_client


def _eleven_synthesize_sync(
    client, text: str, voice_id: str, model_id: str
) -> bytes:
    """Blocking call — run inside asyncio.to_thread."""
    audio_iter = client.text_to_speech.convert(
        voice_id=voice_id,
        text=text,
        model_id=model_id,
        output_format=f"pcm_{_ELEVEN_SAMPLE_RATE}",
    )
    return b"".join(audio_iter)


async def _synthesize_elevenlabs(
    text: str, voice: str | None, speed: float
) -> tuple[str | None, int | None]:
    voice_id = voice or _ELEVEN_VOICE_ID
    client = await _ensure_eleven_client()
    clean_text = _strip_markdown(text)

    pcm_bytes = await asyncio.to_thread(
        _eleven_synthesize_sync, client, clean_text, voice_id, _ELEVEN_MODEL_ID
    )

    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    audio_b64 = await asyncio.to_thread(_encode_wav, samples, _ELEVEN_SAMPLE_RATE)
    return audio_b64, _ELEVEN_SAMPLE_RATE


# ── Kokoro engine (local ONNX) ──────────────────────────────────────────

_kokoro = None
_kokoro_lock = asyncio.Lock()

_LOCAL_MODELS_DIR = MODELS_DIR / "kokoro"
_KOKORO_RELEASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)

_KOKORO_MODEL_FILENAME = os.getenv("KOKORO_MODEL_FILE", "kokoro-v1.0.fp16.onnx")
_KOKORO_VOICES_FILENAME = "voices-v1.0.bin"
_KOKORO_VOICE = os.getenv("KOKORO_VOICE", "am_michael")


def _download_file(url: str, dest: Path) -> None:
    """Download a file with progress logging."""
    import urllib.request

    logger.info("[tts] Downloading %s …", url.rsplit("/", 1)[-1])
    urllib.request.urlretrieve(url, str(dest))


def _get_kokoro_model_paths() -> tuple[str, str]:
    """Return paths to kokoro model files, downloading from GitHub releases if needed."""
    local_model = _LOCAL_MODELS_DIR / _KOKORO_MODEL_FILENAME
    local_voices = _LOCAL_MODELS_DIR / _KOKORO_VOICES_FILENAME

    min_model_size = 1_000_000

    if (
        local_model.exists()
        and local_voices.exists()
        and local_model.stat().st_size > min_model_size
    ):
        logger.info("[tts] Using local Kokoro files from %s", _LOCAL_MODELS_DIR)
        return str(local_model), str(local_voices)

    logger.info("[tts] Downloading Kokoro files from GitHub releases…")
    _LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not local_model.exists() or local_model.stat().st_size < min_model_size:
        _download_file(
            f"{_KOKORO_RELEASE}/{_KOKORO_MODEL_FILENAME}", local_model
        )
    if not local_voices.exists() or local_voices.stat().st_size < min_model_size:
        _download_file(
            f"{_KOKORO_RELEASE}/{_KOKORO_VOICES_FILENAME}", local_voices
        )
    return str(local_model), str(local_voices)


async def _ensure_kokoro_loaded():
    global _kokoro
    if _kokoro is not None:
        return _kokoro

    async with _kokoro_lock:
        if _kokoro is not None:
            return _kokoro

        from kokoro_onnx import Kokoro

        logger.info("[tts] Downloading / locating Kokoro model files…")
        model_path, voices_path = await asyncio.to_thread(_get_kokoro_model_paths)
        logger.info("[tts] Loading Kokoro model…")
        _kokoro = Kokoro(model_path, voices_path)
        logger.info("[tts] Kokoro ready")
        return _kokoro


async def _synthesize_kokoro(
    text: str, voice: str | None, speed: float
) -> tuple[str | None, int | None]:
    voice = voice or _KOKORO_VOICE
    kokoro = await _ensure_kokoro_loaded()
    clean_text = _strip_markdown(text)

    samples, sample_rate = await asyncio.to_thread(
        kokoro.create, clean_text, voice=voice, speed=speed, lang="en-us"
    )

    audio_b64 = await asyncio.to_thread(_encode_wav, samples, sample_rate)
    return audio_b64, sample_rate


# ── Public API ───────────────────────────────────────────────────────────


async def synthesize(
    text: str,
    voice: str | None = None,
    speed: float = 1.0,
) -> tuple[str | None, int | None]:
    """Synthesize speech and return (base64_wav, sample_rate) or (None, None) on error."""
    try:
        if TTS_ENGINE == "kokoro":
            return await _synthesize_kokoro(text, voice, speed)
        return await _synthesize_elevenlabs(text, voice, speed)
    except Exception as e:
        logger.error("[tts] Synthesis failed (%s): %s", TTS_ENGINE, e)
        return None, None
