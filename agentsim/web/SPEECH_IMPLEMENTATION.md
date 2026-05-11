# Speech-to-Text & Text-to-Speech: Design & Development

## 1. Overview

The web client includes a fully integrated speech-to-text (STT) and text-to-speech (TTS) system that enables hands-free voice conversations with the local scenario agent. The system is designed around four core principles:

1. **Privacy-first** -- All STT inference runs locally in the browser via WASM; no audio ever leaves the device.
2. **Non-blocking** -- Model loading and inference execute in dedicated threads (Web Workers for STT, `asyncio.to_thread` for backend TTS) so neither the UI nor the API event loop blocks.
3. **Hands-free** -- Speech is captured automatically via neural VAD, and agent responses are spoken aloud. STT is automatically muted during TTS playback to prevent feedback loops.
4. **Dual TTS modes** -- TTS can run on the server (default) or entirely in the browser (via `kokoro-js` Web Worker), controlled by a single environment variable. The backend supports two engines: **ElevenLabs** (cloud API, default) for highest quality, or **Kokoro** (local ONNX) for offline/privacy-first deployments.

### Technology Stack

| Layer | Technology |
|---|---|
| STT Model | [Whisper base](https://huggingface.co/onnx-community/whisper-base) (ONNX, ~75 MB quantized) |
| Voice Activity Detection | [Silero VAD v5](https://huggingface.co/onnx-community/silero-vad) (ONNX, ~2 MB) via `onnxruntime-web` |
| TTS Engine (backend, default) | [ElevenLabs](https://elevenlabs.io/) cloud API via `elevenlabs` Python SDK -- highest quality, requires API key |
| TTS Engine (backend, local) | [Kokoro-82M-v1.0](https://github.com/thewh1teagle/kokoro-onnx) (ONNX, fp16 ~169 MB) via `kokoro-onnx` Python -- offline, no API key |
| TTS Model (frontend) | [Kokoro-82M-v1.0](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) (ONNX, q8 ~87 MB) via `kokoro-js` |
| STT Runtime | [Transformers.js v4](https://huggingface.co/docs/transformers.js) -- HuggingFace's ONNX Runtime Web wrapper |
| Backend TTS Runtime | [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) -- Python ONNX Runtime wrapper |
| Frontend TTS Runtime | [kokoro-js](https://github.com/nichetransformer/kokoro-js) -- JavaScript ONNX Runtime wrapper in Web Worker |
| Audio capture | AudioWorklet (`pcmProcessor.js`) on the browser audio rendering thread |
| Audio playback | Web Audio API (`AudioContext`, `AudioBufferSourceNode`) with gapless scheduling |
| Markdown rendering | [react-markdown](https://github.com/remarkjs/react-markdown) for rich agent message display |
| Backend framework | [FastAPI](https://fastapi.tiangolo.com/) with Pydantic response models |
| Build tool | Vite 5 with `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` headers for multi-threaded WASM |

### TTS Mode Comparison

| | Backend: ElevenLabs (default) | Backend: Kokoro | Frontend: Kokoro |
|---|---|---|---|
| `VITE_TTS_MODE` | `backend` | `backend` | `frontend` |
| `TTS_ENGINE` | `elevenlabs` | `kokoro` | n/a |
| Where synthesis runs | ElevenLabs cloud API | FastAPI server (local ONNX) | Browser Web Worker (`kokoro-js`) |
| Model location | Cloud (no local files) | `models/kokoro/` on server | HuggingFace Hub (browser-cached) |
| Quality | Highest (neural, multi-speaker) | High (Kokoro fp16) | Good (Kokoro q8) |
| API key required | Yes (`ELEVENLABS_API_KEY`) | No | No |
| Audio delivery | Base64 WAV in JSON response | Base64 WAV in JSON response | `postMessage` Float32Array chunks |
| First-load cost | 0 MB (cloud API) | 0 MB (model pre-downloaded) | ~87 MB browser download |
| Latency profile | Network round-trip to ElevenLabs | Network round-trip + local synthesis | WASM cold-start + client synthesis |
| Privacy | Text sent to ElevenLabs servers | Fully local | Fully local |
| Markdown stripping | Server-side `_strip_markdown()` | Server-side `_strip_markdown()` | Client-side `stripMarkdown()` |

---

## 2. High-Level Architecture

```mermaid
graph LR
    subgraph audio_thread ["Browser - Audio Thread"]
        MIC["Microphone<br/>getUserMedia"]
        WL["AudioWorkletNode<br/>pcm-processor"]
    end

    subgraph main_thread ["Browser - Main Thread"]
        HOOK["useAutoSpeech<br/>React hook"]
        APP["App.jsx<br/>sendMessage / TTS routing"]
        AUDIO_OUT["AudioContext<br/>playback"]
    end

    subgraph stt_worker ["Browser - STT Worker"]
        VAD["Silero VAD<br/>ONNX Runtime"]
        PIPE["Whisper pipeline<br/>Transformers.js"]
    end

    subgraph tts_frontend ["Browser - TTS Worker (frontend mode only)"]
        KOKORO_FE["Kokoro TTS<br/>kokoro-js"]
    end

    subgraph backend ["FastAPI Backend"]
        API["api.py<br/>/start, /send"]
        TTS_BE["tts.py<br/>kokoro-onnx"]
    end

    subgraph static_assets ["Static Assets"]
        WMODEL["web/public/models/<br/>whisper-base ONNX"]
        VMODEL["web/public/models/<br/>silero-vad ONNX"]
    end

    subgraph server_models ["Server Models"]
        KMODEL_BE["models/kokoro/<br/>kokoro-v1.0.fp16.onnx"]
    end

    MIC -->|MediaStream| WL
    WL -->|"Float32Array batches<br/>via port"| HOOK
    HOOK -->|"postMessage<br/>audio frames"| VAD
    VAD -->|probabilities| HOOK
    HOOK -->|"postMessage<br/>complete utterance"| PIPE
    VAD -->|loads| VMODEL
    PIPE -->|loads| WMODEL
    PIPE -->|transcribed text| HOOK
    HOOK -->|onTranscript| APP
    APP -->|"POST /api/send/stream"| API
    API -->|"SSE text deltas + final { output, audio, sample_rate }"| APP
    API -->|synthesize| TTS_BE
    TTS_BE -->|loads| KMODEL_BE
    APP -->|"backend: decode WAV"| AUDIO_OUT
    APP -->|"frontend: postMessage"| KOKORO_FE
    KOKORO_FE -->|"audio-chunk"| APP
    APP -->|schedule| AUDIO_OUT
```

### Thread Design

| Thread | Component | Responsibility |
|---|---|---|
| **Audio rendering** | `pcmProcessor.js` (AudioWorklet) | Captures mono PCM in 4096-sample batches (~85 ms at 48 kHz), posts to main thread |
| **Main** | `useAutoSpeech` hook + `App.jsx` | Orchestrates AudioWorklet / Worker messaging, manages pre-buffer and speech accumulation, routes TTS to backend or frontend, schedules audio playback, renders markdown UI |
| **STT Worker** | `whisperWorker.js` | Runs Silero VAD frame-by-frame, runs Whisper transcription on complete utterances |
| **TTS Worker** (frontend mode only) | `ttsWorker.js` | Runs Kokoro TTS synthesis, sends audio chunks back to the main thread |
| **Backend** | `api.py` + `tts.py` | Runs Kokoro TTS synthesis server-side via `kokoro-onnx`, returns base64 WAV in API responses |

---

## 3. Component Diagram

```mermaid
graph TD
    subgraph web_src ["web/src"]
        A["App.jsx"]
        B["useAutoSpeech.js"]
        C["whisperWorker.js"]
        T["ttsWorker.js"]
    end

    subgraph web_public ["web/public"]
        P["pcmProcessor.js"]
        MW["models/onnx-community/whisper-base/"]
        MV["models/silero-vad/model.onnx"]
    end

    subgraph web_root ["web"]
        D_WEB[".env (VITE_TTS_MODE, etc.)"]
        E["vite.config.js"]
    end

    subgraph backend_src ["src"]
        API["api.py"]
        TTS["tts.py"]
    end

    subgraph project_root ["project root"]
        D_BE[".env (TTS_ENGINE, TTS_ENABLED, ELEVENLABS_*, KOKORO_*)"]
        F["scripts/download-model.sh"]
        MK["models/kokoro/ (when TTS_ENGINE=kokoro)"]
    end

    A -->|imports| B
    B -->|new Worker| C
    A -->|"new Worker (frontend mode)"| T
    B -->|audioWorklet.addModule| P
    C -->|"@huggingface/transformers"| HF["Transformers.js"]
    C -->|onnxruntime-web| ORT["ONNX Runtime"]
    T -->|kokoro-js| KJ["Kokoro TTS"]
    C -->|loads| MW
    C -->|loads| MV
    T -->|fetches from Hub| HUB["HuggingFace Hub"]
    A -->|"POST /api/*"| API
    API -->|imports| TTS
    TTS -->|"TTS_ENGINE=elevenlabs"| EL["ElevenLabs Cloud API"]
    TTS -->|"TTS_ENGINE=kokoro"| KO["kokoro-onnx (local)"]
    KO -->|loads| MK
    B -->|reads| D_WEB
    C -->|reads| D_WEB
    T -->|reads| D_WEB
    API -->|reads| D_BE
    TTS -->|reads| D_BE
    F -->|downloads to| MW
    F -->|downloads to| MV
    F -->|"downloads to (kokoro only)"| MK
    E -->|"COOP + COEP headers, proxy"| A
```

### File Responsibilities

| File | Role |
|---|---|
| `web/src/App.jsx` | Main React component. Consumes `useAutoSpeech`, wires `onTranscript` to `sendMessage`, routes TTS to backend or frontend based on `VITE_TTS_MODE`, manages `AudioContext` lifecycle, renders markdown agent messages via `react-markdown`, and renders mic/speaker toggle UI |
| `web/src/useAutoSpeech.js` | React hook -- manages STT worker lifecycle, AudioWorklet, neural VAD speech-boundary logic with hysteresis, and pre-buffering |
| `web/src/whisperWorker.js` | Web Worker -- loads Silero VAD (ONNX Runtime) + Whisper (Transformers.js), handles `vad`, `transcribe`, and `reset-vad` messages |
| `web/src/ttsWorker.js` | Web Worker (frontend mode only) -- loads Kokoro TTS (`kokoro-js`), handles `load`, `synthesize`, and `stop` messages, sends audio chunks |
| `web/public/pcmProcessor.js` | AudioWorklet processor -- batches render-quanta into ~85 ms Float32Array frames, posts via `port` |
| `web/.env` | Frontend env: `VITE_TTS_MODE`, `VITE_WHISPER_MODEL_ID`, `VITE_WHISPER_DTYPE`, `VITE_VAD_MODEL_URL`, `VITE_TTS_MODEL_ID`, `VITE_TTS_DTYPE` |
| `web/vite.config.js` | `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: credentialless` for `SharedArrayBuffer` (multi-threaded WASM), API proxy config |
| `src/api.py` | FastAPI backend. Reads `TTS_ENABLED` from `.env`. Adds `audio` and `sample_rate` fields to `StartResponse` and `MessageOut`. Delegates to `tts.synthesize()` when TTS is enabled |
| `src/tts.py` | Backend TTS dispatcher. Routes to ElevenLabs (cloud API) or Kokoro (local ONNX) based on `TTS_ENGINE`. Each engine is a lazy-loaded singleton. Strips markdown before synthesis. Returns base64-encoded WAV |
| `.env` (project root) | Backend env: `TTS_ENGINE`, `TTS_ENABLED`, `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL_ID`, `KOKORO_VOICE`, `KOKORO_MODEL_FILE` |
| `scripts/download-model.sh` (project root) | Downloads Whisper ONNX weights + Silero VAD to `web/public/models/`. When `TTS_ENGINE=kokoro`, also downloads Kokoro model + voices to `models/kokoro/` |

---

## 4. Lifecycle & State Machine

### STT States

```mermaid
stateDiagram-v2
    [*] --> idle: Page loads
    idle --> loading: Worker sends load
    loading --> ready: Worker reports ready (Whisper + VAD loaded)
    loading --> error: Model load fails

    ready --> listening: enabled=true (session connected + mic granted + TTS not playing)
    listening --> ready: enabled=false (session ends, mic toggled off, or TTS starts)

    listening --> transcribing: 2s silence, flush audio
    transcribing --> listening: Worker returns result
    transcribing --> error: Transcription fails

    error --> [*]: Terminal (logged to console)
```

### TTS States (Backend Mode)

```mermaid
stateDiagram-v2
    [*] --> ready: Page loads (ttsReady = true immediately)

    ready --> playing: API response contains audio field
    playing --> ready: AudioBufferSourceNode.onended fires
    playing --> ready: stopTts() called (user interrupts)
```

In backend mode, `ttsReady` is `true` from the start since synthesis happens server-side. The frontend only needs to decode and play the received audio. The current text path now streams partial assistant text first and receives backend audio on the final event.

### TTS States (Frontend Mode)

```mermaid
stateDiagram-v2
    [*] --> loading: Page loads, worker created
    loading --> ready: Kokoro model loaded + warmup done
    loading --> error: Load fails

    ready --> playing: speakText(text) called
    playing --> ready: All audio chunks finished
    playing --> ready: stopTts() called (user interrupts)

    state playing {
        [*] --> synthesizing: Text chunked, first chunk sent
        synthesizing --> scheduling: audio-chunk received
        scheduling --> synthesizing: More chunks remain
        synthesizing --> done: audio-done received
        done --> [*]: Playback timer fires
    }
```

### STT/TTS Interlock

STT is automatically disabled while TTS is playing to prevent the microphone from capturing the speaker output:

```javascript
enabled: connected && speechEnabled && !ttsPlaying
```

When TTS playback completes, a 300 ms buffer is added before `ttsPlaying` is set to `false`, allowing the audio output to fully decay before re-enabling the microphone. This interlock works identically in both TTS modes.

---

## 5. Detailed Data Flow

### 5.1 Initialization Sequence

```mermaid
sequenceDiagram
    participant App as App.jsx
    participant Hook as useAutoSpeech
    participant STTWorker as whisperWorker
    participant TJS as Transformers.js
    participant ORT as ONNX Runtime
    participant WModel as Whisper Model
    participant VModel as Silero VAD Model
    participant TTSWorker as ttsWorker (frontend mode)

    Note over App: Page loads
    App->>Hook: useAutoSpeech({ enabled: false })
    Hook->>STTWorker: new Worker('whisperWorker.js', { type: 'module' })
    Hook->>STTWorker: postMessage({ type: 'load', modelId, dtype, vadModelUrl })

    alt VITE_TTS_MODE = 'frontend'
        App->>TTSWorker: new Worker('ttsWorker.js', { type: 'module' })
        App->>TTSWorker: postMessage({ type: 'load', modelId, dtype })
    else VITE_TTS_MODE = 'backend'
        Note over App: ttsReady = true immediately, no worker created
    end

    STTWorker->>TJS: pipeline('automatic-speech-recognition', modelId)
    TJS->>WModel: Fetch config, tokenizer, ONNX weights (local)
    TJS-->>STTWorker: Whisper pipeline ready

    STTWorker->>ORT: InferenceSession.create(vadModelUrl)
    ORT->>VModel: Fetch silero-vad/model.onnx (local)
    ORT-->>STTWorker: VAD session ready
    STTWorker-->>Hook: postMessage({ type: 'status', status: 'ready' })
```

### 5.2 Speech Capture, VAD & Transcription Flow (STT)

```mermaid
sequenceDiagram
    participant User
    participant Mic as getUserMedia
    participant WL as AudioWorklet (audio thread)
    participant Hook as useAutoSpeech (main thread)
    participant Worker as whisperWorker (worker thread)
    participant App as App.jsx
    participant API as Backend

    Note over Hook: enabled becomes true (session started, TTS not playing)
    Hook->>Mic: getUserMedia({ audio })
    Mic-->>WL: MediaStream to AudioWorkletNode

    User->>Mic: Speaks
    WL->>Hook: port.postMessage({ audio, sampleRate })
    Hook->>Hook: Add to pre-buffer (ring buffer, 5 chunks)
    Hook->>Worker: postMessage({ type: 'vad', audio, sampleRate })

    Worker->>Worker: Resample to 16 kHz, run Silero VAD (512-sample frames)
    Worker-->>Hook: { type: 'vad', probabilities: [0.92, 0.87] }
    Note over Hook: peak > 0.5 = speech onset!
    Hook->>Hook: Move pre-buffer to chunks, start accumulating

    User->>Mic: Stops speaking
    WL->>Hook: audio frames continue
    Hook->>Worker: { type: 'vad', audio }
    Worker-->>Hook: { type: 'vad', probabilities: [0.05] }
    Note over Hook: peak < 0.35 = start 2 s silence timer

    Note over Hook: 2 seconds of silence
    Hook->>Worker: { type: 'transcribe', audio, sampleRate }
    Hook->>Worker: { type: 'reset-vad' }
    Worker-->>Hook: { type: 'result', text: 'Hello, I feel...' }
    Hook->>App: onTranscript('Hello, I feel...')
    App->>API: POST /api/send/stream { message: 'Hello, I feel...' }
```

### 5.3 Text-to-Speech Flow (Backend Mode -- Default)

The backend TTS dispatcher in `tts.py` routes to the configured engine based on `TTS_ENGINE`:

#### ElevenLabs (default, `TTS_ENGINE=elevenlabs`)

```mermaid
sequenceDiagram
    participant App as App.jsx
    participant API as FastAPI (/send/stream)
    participant TTS as tts.py
    participant EL as ElevenLabs API
    participant AudioCtx as AudioContext

    App->>API: POST /api/send/stream { message: "..." }
    API-->>App: SSE text deltas
    API->>API: Run LLM agent, finalize output text
    API->>TTS: synthesize(output)
    TTS->>TTS: _strip_markdown(output)
    TTS->>EL: text_to_speech.convert(text, voice_id, model_id, pcm_24000)
    EL-->>TTS: Iterator[bytes] (PCM 16-bit @ 24 kHz)
    TTS->>TTS: PCM -> float32 -> _encode_wav() -> base64 WAV
    TTS-->>API: (audio_b64, 24000)
    API-->>App: SSE done { output, audio, sample_rate, ... }

    App->>App: playBackendAudio(data.audio, data.sample_rate)
    App->>App: setTtsPlaying(true)
    App->>AudioCtx: decodeAudioData(wavBytes)
    AudioCtx-->>App: AudioBuffer
    App->>AudioCtx: createBufferSource, connect, start()
    Note over AudioCtx: Audio plays through speakers
    AudioCtx-->>App: source.onended
    App->>App: setTtsPlaying(false) after 300 ms
```

#### Kokoro (`TTS_ENGINE=kokoro`)

```mermaid
sequenceDiagram
    participant App as App.jsx
    participant API as FastAPI (/send/stream)
    participant TTS as tts.py
    participant Kokoro as kokoro-onnx
    participant AudioCtx as AudioContext

    App->>API: POST /api/send/stream { message: "..." }
    API-->>App: SSE text deltas
    API->>API: Run LLM agent, finalize output text
    API->>TTS: synthesize(output)
    TTS->>TTS: _strip_markdown(output)
    TTS->>Kokoro: kokoro.create(clean_text, voice, speed, lang)
    Kokoro-->>TTS: (samples: ndarray, sample_rate: int)
    TTS->>TTS: _encode_wav(samples, sample_rate) -> base64 WAV string
    TTS-->>API: (audio_b64, sample_rate)
    API-->>App: SSE done { output, audio, sample_rate, ... }

    App->>App: playBackendAudio(data.audio, data.sample_rate)
    App->>App: setTtsPlaying(true)
    App->>AudioCtx: decodeAudioData(wavBytes)
    AudioCtx-->>App: AudioBuffer
    App->>AudioCtx: createBufferSource, connect, start()
    Note over AudioCtx: Audio plays through speakers
    AudioCtx-->>App: source.onended
    App->>App: setTtsPlaying(false) after 300 ms
```

### 5.4 Text-to-Speech Flow (Frontend Mode)

```mermaid
sequenceDiagram
    participant App as App.jsx
    participant TTSWorker as ttsWorker (worker thread)
    participant AudioCtx as AudioContext (main thread)

    App->>App: Agent response received
    App->>App: speakText(stripMarkdown(agentText))
    App->>App: setTtsPlaying(true), ensureTtsCtx()
    App->>TTSWorker: postMessage({ type: 'synthesize', text })

    TTSWorker->>TTSWorker: chunkText(text) -> [chunk1, chunk2, ...]

    loop For each text chunk
        TTSWorker->>TTSWorker: tts.generate(chunk, { voice })
        TTSWorker-->>App: { type: 'audio-chunk', audio, sampleRate, index, total }
        App->>App: drainTtsQueue()
        App->>AudioCtx: Schedule AudioBufferSourceNode at ttsNextTime
        Note over AudioCtx: Gapless: startAt = max(currentTime, prevEndTime)
    end

    TTSWorker-->>App: { type: 'audio-done' }
    App->>App: Schedule setTtsPlaying(false) after last chunk finishes
    Note over App: STT re-enables after 300 ms buffer
```

---

## 6. Backend TTS Service (`src/tts.py`)

### Architecture

The backend TTS service is an engine dispatcher invoked by `api.py` when `TTS_ENABLED=true`. The `TTS_ENGINE` environment variable selects between two engines:

```mermaid
graph TD
    API["api.py<br/>POST /start, /send"] -->|"await synthesize(text)"| SYN["synthesize()"]
    SYN -->|"TTS_ENGINE?"| DECIDE{elevenlabs / kokoro}

    DECIDE -->|elevenlabs| EL_INIT["_ensure_eleven_client()<br/>asyncio.Lock"]
    EL_INIT -->|"ElevenLabs(api_key)"| EL_CLIENT["ElevenLabs SDK client"]
    EL_CLIENT -->|"text_to_speech.convert()"| EL_API["ElevenLabs Cloud API"]
    EL_API -->|"PCM bytes @ 24 kHz"| EL_ENC["float32 → _encode_wav()"]

    DECIDE -->|kokoro| KK_INIT["_ensure_kokoro_loaded()<br/>asyncio.Lock"]
    KK_INIT -->|"_get_kokoro_model_paths()"| PATHS["Local files or auto-download"]
    PATHS -->|"Kokoro(model, voices)"| KOKORO["kokoro-onnx instance"]
    KOKORO -->|"kokoro.create()"| KK_ENC["samples → _encode_wav()"]

    SYN -->|"_strip_markdown(text)"| CLEAN["Clean text"]
    CLEAN --> DECIDE

    EL_ENC -->|"(audio_b64, sample_rate)"| API
    KK_ENC -->|"(audio_b64, sample_rate)"| API
```

### Key Design Decisions

**Engine abstraction:** Both engines expose the same `async synthesize(text, voice?, speed?) -> (base64_wav, sample_rate)` interface. `api.py` is engine-agnostic -- it simply calls `synthesize(text)` and the dispatcher routes based on `TTS_ENGINE`.

**Lazy loading with double-checked lock:** Both engines use a lazy singleton behind an `asyncio.Lock`. The ElevenLabs client is instantiated once (validating the API key); the Kokoro model (~169 MB for fp16) is loaded from disk on first use. Subsequent calls skip the lock via a fast `is not None` check.

**Thread offloading:** ElevenLabs API calls, Kokoro `kokoro.create()`, and WAV encoding all run in `asyncio.to_thread()` to avoid blocking the FastAPI event loop.

**Auto-download with validation (Kokoro only):** `_get_kokoro_model_paths()` checks for local files in `models/kokoro/` and validates their size (must be >1 MB to guard against corrupt/partial downloads). If missing or invalid, it downloads from [GitHub releases](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0).

**ElevenLabs PCM output:** The SDK requests `pcm_24000` format (16-bit signed PCM at 24 kHz), which is converted to float32 and encoded as WAV -- identical output format to Kokoro, so the frontend `playBackendAudio()` function works without changes.

**Markdown stripping:** `_strip_markdown()` removes headings, bold/italic markers, strikethrough, code blocks, list prefixes, links, images, blockquotes, and horizontal rules before synthesis. This prevents the TTS voice from pronouncing formatting characters. Shared by both engines.

### API Response Models

Both `/start` and `/send` endpoints include optional `audio` and `sample_rate` fields:

```python
class StartResponse(BaseModel):
    greeting: str | None
    session_ids: dict[str, str] | None
    audio: str | None = None        # base64-encoded WAV
    sample_rate: int | None = None   # e.g. 24000

class MessageOut(BaseModel):
    output: str | None
    run_id: str | None
    routed_server: str | None
    audio: str | None = None
    sample_rate: int | None = None
```

When `TTS_ENABLED=false` or synthesis fails, both fields are `None` and the frontend falls back silently (no audio playback).

### ElevenLabs Model Variants

| `ELEVENLABS_MODEL_ID` | Description | Languages | Latency |
|---|---|---|---|
| `eleven_multilingual_v2` (default) | Highest quality, multilingual | 29 | Moderate |
| `eleven_v3` | Dramatic delivery, newest | 70+ | Moderate |
| `eleven_turbo_v2_5` | Low latency, good quality | 32 | Low |
| `eleven_flash_v2_5` | Fastest, lowest cost | 32 | Lowest |

### Backend Kokoro Model Variants

| `KOKORO_MODEL_FILE` | File | Size | Quality |
|---|---|---|---|
| `kokoro-v1.0.fp16.onnx` (default) | fp16 | ~169 MB | High |
| `kokoro-v1.0.int8.onnx` | int8 | ~88 MB | Good |
| `kokoro-v1.0.onnx` | fp32 | ~310 MB | Highest |

---

## 7. Frontend TTS Mode Routing (`App.jsx`)

### Mode Detection

```javascript
const TTS_MODE = import.meta.env.VITE_TTS_MODE || 'backend'
```

The mode is read at module scope (build-time constant via Vite). It controls three behaviors:

1. **Worker lifecycle:** The `ttsWorker.js` Web Worker is only created when `TTS_MODE === 'frontend'`. In backend mode, no TTS worker is instantiated, saving ~87 MB of browser downloads and significant memory.

2. **Ready state:** `ttsReady` initializes to `true` in backend mode (no model to load) or `false` in frontend mode (waits for worker's `status: 'ready'`).

3. **Audio routing:** After receiving an agent response, `App.jsx` branches:

```javascript
if (ttsEnabledRef.current && agentText) {
  if (TTS_MODE === 'backend' && data.audio) {
    playBackendAudio(data.audio, data.sample_rate)
  } else {
    speakText(agentText)
  }
}
```

### Backend Audio Playback (`playBackendAudio`)

Decodes a base64-encoded WAV string and plays it through the shared `AudioContext`:

1. Base64 decode to `Uint8Array`
2. `AudioContext.decodeAudioData()` parses the WAV header and PCM data
3. Creates an `AudioBufferSourceNode`, connects to destination, starts playback
4. `source.onended` removes the source from the scheduled list and sets `ttsPlaying = false` after 300 ms

### Frontend Audio Playback (`speakText` + `drainTtsQueue`)

Sends markdown-stripped text to the TTS worker for chunk-by-chunk synthesis. Audio chunks are queued and scheduled with sample-accurate timing for gapless playback (see Section 11).

### Markdown Stripping for TTS

Both modes strip markdown formatting before synthesis to prevent the voice from pronouncing characters like `*`, `#`, `` ` ``, etc.:

**Frontend (`App.jsx`):**
```javascript
function stripMarkdown(md) {
  return md
    .replace(/^#{1,6}\s+/gm, '')           // headings
    .replace(/(\*{1,3}|_{1,3})(.+?)\1/g, '$2')  // bold/italic
    .replace(/~~(.+?)~~/g, '$1')            // strikethrough
    .replace(/`{1,3}[^`]*`{1,3}/g, '')     // code
    .replace(/^\s*[-*+]\s+/gm, '')          // unordered lists
    .replace(/^\s*\d+\.\s+/gm, '')          // ordered lists
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1') // links (keep label)
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1') // images (keep alt)
    .replace(/^>\s+/gm, '')                 // blockquotes
    .replace(/^---+$/gm, '')                // horizontal rules
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}
```

**Backend (`tts.py`):** An identical `_strip_markdown()` function using Python `re.sub()`.

---

## 8. Markdown Rendering

Agent messages are rendered using `react-markdown`, which converts markdown syntax into styled HTML:

```jsx
import Markdown from 'react-markdown'

<div className="prose assistant-prose">
  <Markdown>{c.text}</Markdown>
</div>
```

Supported elements include paragraphs, bold, italic, headings (h1-h6), ordered and unordered lists, blockquotes, inline and block code, links, and horizontal rules. All elements are styled within the `.assistant-prose` CSS scope to maintain visual consistency with the chat UI.

---

## 9. AudioWorklet Design (`pcmProcessor.js`)

### Why AudioWorklet (not ScriptProcessorNode)?

`ScriptProcessorNode` is deprecated and runs on the main thread, causing potential audio glitches and UI jank. `AudioWorkletNode` runs on a dedicated **audio rendering thread**, providing:

- **Deterministic timing** -- processes every render quantum (128 samples) without main-thread interference
- **No GC pauses** -- the audio thread is not affected by JavaScript garbage collection
- **Lower latency** -- direct access to the audio rendering pipeline

### Processor Implementation

The processor accumulates 128-sample render quanta into 4096-sample batches (~85 ms at 48 kHz) to reduce `postMessage` overhead, then posts the batch to the main thread via the `MessagePort`:

```javascript
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunks = [];
    this._size = 0;
    this._batchLimit = 4096;
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch || ch.length === 0) return true;

    this._chunks.push(new Float32Array(ch));
    this._size += ch.length;

    if (this._size >= this._batchLimit) {
      const merged = new Float32Array(this._size);
      let off = 0;
      for (const c of this._chunks) { merged.set(c, off); off += c.length; }
      this.port.postMessage({ audio: merged, sampleRate }, [merged.buffer]);
      this._chunks = [];
      this._size = 0;
    }
    return true;
  }
}
```

The `sampleRate` global is provided by the AudioWorklet scope and reflects the `AudioContext` sample rate. The buffer is **transferred** (zero-copy) to the main thread via the transferable list `[merged.buffer]`.

### Audio Pipeline Topology

```mermaid
graph LR
    MIC[getUserMedia<br/>mono, echo cancel,<br/>noise suppress] --> SRC[MediaStreamSource]
    SRC --> WL[AudioWorkletNode<br/>pcm-processor<br/>batch: 4096 samples]
    WL --> GAIN[GainNode<br/>gain: 0]
    GAIN --> DEST[AudioContext.destination]

    WL -.->|port.postMessage<br/>Float32Array batches| MAIN[Main Thread]
```

The zero-gain `GainNode` keeps the worklet node connected to the audio graph (preventing garbage collection) while muting any output to prevent feedback.

---

## 10. Neural Voice Activity Detection (Silero VAD)

### Why Neural VAD?

The original energy-based RMS threshold (`rms > 0.015`) is simple but produces false positives from keyboard clicks, ambient noise, and breathing. Silero VAD is a lightweight LSTM neural network trained specifically for speech detection:

| Property | Energy-based (RMS) | Silero VAD v5 |
|---|---|---|
| Model size | 0 bytes (pure math) | ~2 MB ONNX |
| Accuracy | Low (noise-sensitive) | High (speech-specific) |
| Latency | ~0 ms | ~1 ms per 32 ms frame |
| False positive rate | High | Very low |

### Architecture

Silero VAD runs **inside the Whisper worker** using ONNX Runtime Web directly (the same WASM runtime that Transformers.js initialises). This avoids a second worker while keeping the main thread free.

### Model I/O

| Direction | Tensor | Shape | Type | Description |
|---|---|---|---|---|
| Input | `input` | `[1, 512]` | float32 | 512 audio samples at 16 kHz (32 ms frame) |
| Input | `state` | `[2, 1, 128]` | float32 | LSTM hidden state (zeroed on reset) |
| Input | `sr` | `[1]` | int64 | Sample rate (always 16000) |
| Output | `output` | `[1, 1]` | float32 | Speech probability 0.0 -- 1.0 |
| Output | `stateN` | `[2, 1, 128]` | float32 | Updated LSTM state |

### Graceful Fallback

If the Silero VAD model fails to load (e.g., model file not downloaded), the worker falls back to energy-based RMS detection:

```javascript
if (!vadSession) {
  let sum = 0;
  for (let i = 0; i < audio.length; i++) sum += audio[i] * audio[i];
  const rms = Math.sqrt(sum / audio.length);
  self.postMessage({ type: 'vad', probabilities: [rms > 0.015 ? 0.95 : 0.02] });
  return;
}
```

### Speech Boundary Detection with Hysteresis

The hook uses separate start/end thresholds to prevent state flickering:

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Speaking: peak probability > 0.50
    Speaking --> Speaking: peak > 0.35 (cancel silence timer)
    Speaking --> SilenceTimer: peak probability <= 0.35
    SilenceTimer --> Speaking: peak > 0.35 (cancel timer)
    SilenceTimer --> Flush: 2 s elapsed
    Flush --> Idle: Audio sent to Whisper (discard if under 500 ms)
```

| Constant | Value | Purpose |
|---|---|---|
| `SPEECH_START_PROB` | `0.50` | VAD probability above which speech onset is detected |
| `SPEECH_END_PROB` | `0.35` | VAD probability below which silence begins (hysteresis gap) |
| `SILENCE_DURATION_MS` | `2000` | Continuous silence before flushing the utterance |
| `MIN_SPEECH_MS` | `500` | Utterances shorter than this are discarded as noise |
| `PRE_BUFFER_COUNT` | `5` | Audio chunks (~425 ms) kept before speech onset for context |

---

## 11. STT Web Worker Protocol (`whisperWorker.js`)

The worker hosts both models in a single thread and exposes four message types:

### Main -> Worker

| Message | Fields | Purpose |
|---|---|---|
| `load` | `modelId`, `dtype`, `vadModelUrl` | Load Whisper pipeline and Silero VAD session |
| `vad` | `audio` (Float32Array), `sampleRate` | Run Silero VAD on an audio chunk, return probabilities |
| `transcribe` | `audio`, `sampleRate` | Run Whisper inference on a complete utterance |
| `reset-vad` | -- | Zero the LSTM hidden state after an utterance completes |

### Worker -> Main

| Message | Fields | Purpose |
|---|---|---|
| `status` | `status`: `'loading'` \| `'ready'` \| `'processing'` | Lifecycle events |
| `vad` | `probabilities` (number[]) | Per-frame speech probabilities for the chunk |
| `result` | `text` | Transcribed text for the completed utterance |
| `error` | `error` (string) | Error message |

### Resampling

Both VAD and Whisper expect 16 kHz mono audio. The browser's `AudioContext` typically runs at 44.1/48 kHz. A shared linear-interpolation resampler converts on-the-fly inside the worker.

### Why a Single Worker for Both Models?

Running VAD and Whisper in the same worker avoids:
- A second WASM runtime instance (~23 MB additional memory)
- Cross-worker coordination complexity
- Duplicate WASM path configuration

The ONNX Runtime asyncify WASM variant yields to the event loop during Whisper inference, allowing queued VAD messages to be processed at yield points. This introduces <=100 ms jitter in VAD timing during transcription -- well within the 2-second silence window.

### WASM Path Override

Transformers.js defaults `wasmPaths` to a jsdelivr CDN URL based on the installed `onnxruntime-web` version. When using a dev/pre-release ORT version (e.g., `1.25.0-dev.*`), that CDN URL doesn't exist, causing the WASM fetch to hang silently in production builds.

The fix: copy the WASM files from `node_modules/onnxruntime-web/dist/` to `public/wasm/` (automated via `postinstall` script) and override the paths before loading:

```javascript
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.wasmPaths = '/wasm/';
}
```

### Load Ordering

Whisper is loaded **first** because Transformers.js configures ONNX Runtime WASM paths during pipeline creation. Silero VAD is created afterward (same worker, separate `InferenceSession`; may complete after `ready`). The worker posts `status: 'ready'` as soon as the Whisper pipeline resolves, **before** Silero finishes loading. This avoids the composer staying on "Loading speech model..." indefinitely when a second ORT WASM init path stalls.

---

## 12. TTS Web Worker Protocol (`ttsWorker.js`)

The TTS worker hosts the Kokoro TTS model in a dedicated Web Worker, separate from the STT worker. It is **only instantiated when `VITE_TTS_MODE=frontend`**.

### Main -> Worker

| Message | Fields | Purpose |
|---|---|---|
| `load` | `modelId`, `dtype` | Load Kokoro TTS model from HuggingFace Hub |
| `synthesize` | `text`, `voice` (optional, default `'af_heart'`) | Synthesize speech from text (markdown-stripped), send audio chunks |
| `stop` | -- | Cancel current synthesis (increments job ID) |

### Worker -> Main

| Message | Fields | Purpose |
|---|---|---|
| `status` | `status`: `'loading'` \| `'ready'` | Lifecycle events |
| `audio-chunk` | `audio` (Float32Array), `sampleRate`, `index`, `total` | A synthesized audio chunk (transferred, zero-copy) |
| `audio-done` | -- | All chunks for the current utterance have been sent |
| `error` | `error` (string) | Error message |

### Text Chunking Strategy

Long text is split into sentence-boundary chunks of at least 200 characters (`MIN_CHUNK_CHARS`) to balance time-to-first-audio against inter-sentence gaps:

```javascript
const MIN_CHUNK_CHARS = 200;

function chunkText(text) {
  const raw = text.match(/[^.!?…]+[.!?…]+[\s"]*/g);
  if (!raw) return [text.trim()].filter(Boolean);
  const sentences = raw.map(s => s.trim()).filter(Boolean);
  const remainder = text.slice(raw.join('').length).trim();
  if (remainder) sentences.push(remainder);

  const chunks = [];
  let buf = '';
  for (const s of sentences) {
    buf = buf ? buf + ' ' + s : s;
    if (buf.length >= MIN_CHUNK_CHARS) { chunks.push(buf); buf = ''; }
  }
  if (buf) {
    if (chunks.length && buf.length < MIN_CHUNK_CHARS / 2) {
      chunks[chunks.length - 1] += ' ' + buf;
    } else {
      chunks.push(buf);
    }
  }
  return chunks;
}
```

**Why 200-character minimum?** Short sentences produce brief audio clips but take several seconds to synthesize on WASM. Batching to >=200 chars produces enough playback buffer to cover the synthesis latency of the next chunk, preventing inter-sentence gaps.

**Trailing fragment handling:** If the final fragment is less than half of `MIN_CHUNK_CHARS`, it's appended to the previous chunk instead of creating a very short standalone chunk.

### WASM Warmup

After loading the Kokoro model, a dummy synthesis call is made to JIT-compile WASM code paths, eliminating the cold-start penalty for the first real utterance:

```javascript
await tts.generate('.', { voice: 'af_heart' }); // warmup only
```

### Cancellation via Job ID

A monotonically increasing `currentJobId` is used for cooperative cancellation. When `stop` is received, the ID is incremented. Before and after each `tts.generate()` call, the worker checks whether the current job ID still matches; if not, it silently aborts.

---

## 13. Gapless TTS Audio Playback (Frontend Mode)

### Architecture

The main thread uses a **single persistent `AudioContext`** and **pre-schedules** audio chunks at sample-accurate times to achieve gapless playback:

```mermaid
graph LR
    subgraph MainThread ["Main Thread"]
        Q["ttsQueueRef<br/>(incoming chunks)"]
        DRAIN["drainTtsQueue()"]
        CTX["AudioContext<br/>(persistent)"]
    end

    Q -->|shift| DRAIN
    DRAIN -->|createBuffer + schedule| CTX
    CTX -->|"source.start(startAt)"| SPEAKER["Speaker"]
```

### How It Works

1. **`speakText(text)`** calls `ensureTtsCtx()` (creates or resumes the persistent `AudioContext`) and resets `ttsNextTimeRef` to `ctx.currentTime`
2. As `audio-chunk` messages arrive from the worker, they are pushed to `ttsQueueRef`
3. **`drainTtsQueue()`** is called after each chunk arrival -- it creates an `AudioBufferSourceNode` for every queued chunk and schedules it:
   ```javascript
   const startAt = Math.max(ctx.currentTime, ttsNextTimeRef.current);
   ttsNextTimeRef.current = startAt + buffer.duration;
   source.start(startAt);
   ```
4. Each chunk starts playing at the exact sample where the previous chunk ends -- no event loop gap, no context recreation
5. When `audio-done` arrives, a timer is set based on the remaining scheduled playback time plus a 300 ms buffer before setting `ttsPlaying = false`

### Persistent AudioContext

The `AudioContext` is created on the first user gesture (clicking "Start session") via `ensureTtsCtx()` and reused across all utterances. It is only closed when the session ends (`end()`) or the component unmounts. This avoids the ~50-100 ms gap per context creation that would occur if a new `AudioContext` were created for each utterance.

### Stopping Playback

`stopTts()` iterates through all scheduled `AudioBufferSourceNode`s and calls `stop()` on each, then clears the queue and resets state. In frontend mode, it also sends a `stop` message to the TTS worker to cancel in-progress synthesis.

---

## 14. React Hook Design (`useAutoSpeech`)

### Hook Signature

```javascript
const { speechStatus, error } = useAutoSpeech({
  onTranscript: (text: string) => void,
  enabled: boolean,
});
```

### Two-Phase Effect Architecture

**Effect 1 (Worker init)** runs once on mount with `deps: []`. It creates the worker, sends the `load` message, and sets up the message handler. Models begin loading immediately on page open.

**Effect 2 (Mic + AudioWorklet)** runs when `[workerReady, enabled]` changes. It only starts audio capture when both conditions are true. This ensures:
- Models are loaded before mic starts (no wasted audio)
- Mic only activates after a user gesture (clicking "Start session")
- Mic is torn down when TTS starts playing (`enabled` becomes `false`), preventing feedback loops

### Pre-Buffer Ring

A ring buffer of the most recent 5 audio chunks (~425 ms) is maintained while the user is not speaking. When VAD detects speech onset, the pre-buffer is prepended to the speech accumulator, ensuring the beginning of the utterance is not clipped.

### Callback Ref Pattern

```javascript
const callbackRef = useRef(onTranscript);
callbackRef.current = onTranscript;
```

The `onTranscript` callback is stored in a ref updated every render. The hook always invokes the latest closure -- avoiding stale state bugs.

---

## 15. App Integration

### STT Wiring

```javascript
const isSendingRef = useRef(false);
const activeConvRef = useRef(activeConv);
activeConvRef.current = activeConv;

const { speechStatus } = useAutoSpeech({
  onTranscript: (text) => {
    if (isSendingRef.current) {
      setInput(prev => (prev ? prev + ' ' + text : text));
    } else {
      sendMessage(text);
    }
  },
  enabled: connected && speechEnabled && !ttsPlaying,
});
```

**Concurrency guard:** `isSendingRef` is a ref (not just state) because the `onTranscript` callback is invoked asynchronously. If a transcription arrives while a request is in flight, the text is appended to the input field instead of dropped.

**Active conversation ref:** `activeConvRef` is used in `sendMessage` and `pushMessageToConversation` to prevent stale closure bugs.

### TTS Wiring

```javascript
const [ttsReady, setTtsReady] = useState(TTS_MODE === 'backend');
const [ttsPlaying, setTtsPlaying] = useState(false);
const ttsEnabledRef = useRef(ttsEnabled);
ttsEnabledRef.current = ttsEnabled;

// After receiving API response:
if (ttsEnabledRef.current && agentText) {
  if (TTS_MODE === 'backend' && data.audio) {
    playBackendAudio(data.audio, data.sample_rate)
  } else {
    speakText(agentText)
  }
}
```

`ttsEnabledRef` is used (instead of `ttsEnabled` state) so the async `sendMessage` callback always reads the current toggle state.

### UI Indicators

| State | Mic Button | Speaker Button | Status Bar |
|---|---|---|---|
| STT `idle` | Disabled | -- | -- |
| STT `loading` | Disabled | -- | "Loading speech model..." |
| STT `ready` | Enabled (mic off) | -- | -- |
| STT `listening` | Green pulsing mic | -- | -- |
| STT `transcribing` | Amber mic | -- | "Transcribing..." |
| STT `error` | Mic-off icon | -- | "Speech unavailable" |
| TTS playing | -- | Speaker icon (active) | -- |
| TTS disabled | -- | Speaker-off icon | -- |

---

## 16. Multi-Threaded WASM

### Headers

ONNX Runtime Web can use `SharedArrayBuffer` for multi-threaded WASM execution, which requires two HTTP headers:

```javascript
// vite.config.js
const crossOriginHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};
```

These are set on both the `server` and `preview` configurations. The `credentialless` policy (vs `require-corp`) allows cross-origin resources like Google Fonts without requiring `Cross-Origin-Resource-Policy` headers from those servers.

### External Resources

All external resource links in `index.html` include the `crossorigin` attribute for COEP compatibility:

```html
<link rel="preconnect" href="https://fonts.googleapis.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?..." rel="stylesheet" crossorigin />
```

---

## 17. Build & Deployment

### Environment Variables

**Frontend (`web/.env`):**

| Variable | Default | Purpose |
|---|---|---|
| `VITE_TTS_MODE` | `backend` | TTS mode: `backend` (audio from API) or `frontend` (browser Kokoro worker) |
| `VITE_WHISPER_MODEL_ID` | `onnx-community/whisper-tiny` | HuggingFace model ID for Whisper |
| `VITE_WHISPER_LOCAL_MODEL_PATH` | `/models/` | Path prefix for locally-served model files |
| `VITE_WHISPER_DTYPE` | `q8` | Quantization dtype for Whisper (`q8`, `fp16`, `fp32`) |
| `VITE_VAD_MODEL_URL` | `/models/silero-vad/model.onnx` | URL to the Silero VAD ONNX model |
| `VITE_TTS_MODEL_ID` | `onnx-community/Kokoro-82M-v1.0-ONNX` | HuggingFace model ID for Kokoro TTS (frontend mode only) |
| `VITE_TTS_DTYPE` | `q8` | Quantization dtype for Kokoro TTS (frontend mode only) |

**Backend (`.env` at project root):**

| Variable | Default | Purpose |
|---|---|---|
| `TTS_ENGINE` | `elevenlabs` | TTS engine: `elevenlabs` (cloud API) or `kokoro` (local ONNX) |
| `TTS_ENABLED` | `true` | Enable server-side TTS audio generation in API responses |
| `ELEVENLABS_API_KEY` | -- | ElevenLabs API key (required when `TTS_ENGINE=elevenlabs`) |
| `ELEVENLABS_VOICE_ID` | `JBFqnCBsd6RMkjVDRZzb` | ElevenLabs voice ID (see pre-made voices below) |
| `ELEVENLABS_MODEL_ID` | `eleven_multilingual_v2` | ElevenLabs model (see model variants in Section 6) |
| `KOKORO_VOICE` | `am_michael` | Kokoro voice preset (see Kokoro voice table below) |
| `KOKORO_MODEL_FILE` | `kokoro-v1.0.fp16.onnx` | Kokoro ONNX model filename (see variant table in Section 6) |

#### ElevenLabs Pre-made Voices

Find all voices at [elevenlabs.io/voice-library](https://elevenlabs.io/voice-library). Common pre-made voice IDs:

| Voice ID | Name | Gender | Style |
|---|---|---|---|
| `JBFqnCBsd6RMkjVDRZzb` (default) | George | Male | Warm, narrative |
| `pNInz6obpgDQGcFmaJgB` | Adam | Male | Deep |
| `TxGEqnHWrfWFTfGW9XjX` | Josh | Male | Warm, conversational |
| `ErXwobaYiN019PkySvjV` | Antoni | Male | Conversational |
| `21m00Tcm4TlvDq8ikWAM` | Rachel | Female | Calm |
| `EXAVITQu4vr4xnSDxMaL` | Sarah | Female | Soft |

You can also use any custom or cloned voice ID from your ElevenLabs account.

#### Available Kokoro Voices

All 53 voices from [Kokoro-82M VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md). Grade = overall quality estimate (A best, F worst).

| Language | Female voices | Male voices |
|---|---|---|
| American English | `af_heart` (A), `af_bella` (A-), `af_nicole` (B-), `af_aoede` (C+), `af_kore` (C+), `af_sarah` (C+), `af_alloy` (C), `af_nova` (C), `af_sky` (C-), `af_jessica` (D), `af_river` (D) | `am_fenrir` (C+), `am_michael` (C+), `am_puck` (C+), `am_echo` (D), `am_eric` (D), `am_liam` (D), `am_onyx` (D), `am_santa` (D-), `am_adam` (F+) |
| British English | `bf_emma` (B-), `bf_isabella` (C), `bf_alice` (D), `bf_lily` (D) | `bm_fable` (C), `bm_george` (C), `bm_daniel` (D), `bm_lewis` (D+) |
| Japanese | `jf_alpha`, `jf_gongitsune`, `jf_nezumi`, `jf_tebukuro` | `jm_kumo` |
| Mandarin Chinese | `zf_xiaobei`, `zf_xiaoni`, `zf_xiaoxiao`, `zf_xiaoyi` | `zm_yunjian`, `zm_yunxi`, `zm_yunxia`, `zm_yunyang` |
| Spanish | `ef_dora` | `em_alex`, `em_santa` |
| French | `ff_siwis` | -- |
| Hindi | `hf_alpha`, `hf_beta` | `hm_omega`, `hm_psi` |
| Italian | `if_sara` | `im_nicola` |
| Brazilian Portuguese | `pf_dora` | `pm_alex`, `pm_santa` |

### Model Download

The download script lives at the **project root** (`scripts/download-model.sh`) and downloads models based on the configured TTS engine:

```bash
# From the project root directory:

# Default settings from .env files
# ElevenLabs (default): downloads Whisper + VAD only (no TTS model needed)
# Kokoro: also downloads Kokoro ONNX model + voices
bash scripts/download-model.sh

# All Whisper variants (q8, fp16, fp32) + Silero VAD
bash scripts/download-model.sh --all

# Specific Whisper dtype
bash scripts/download-model.sh --dtype fp16
```

The script resolves all paths relative to itself, so it can be run from any working directory. It sources both `$PROJECT_DIR/.env` (for `TTS_ENGINE`, `KOKORO_MODEL_FILE`) and `$WEB_DIR/.env` (for `VITE_WHISPER_*`) to determine which models to download.

> **Note:** ElevenLabs is a cloud API and does not require any local model files. When `TTS_ENGINE=elevenlabs` (default), the TTS section of the download script is skipped.

### Local Model Directory Structure

```
# Browser models (STT + VAD)
web/public/models/
├── onnx-community/whisper-base/
│   ├── config.json
│   ├── generation_config.json
│   ├── preprocessor_config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── onnx/
│       ├── encoder_model_quantized.onnx      (q8)
│       ├── decoder_model_merged_quantized.onnx (q8)
│       ├── encoder_model_fp16.onnx            (fp16, optional)
│       ├── decoder_model_merged_fp16.onnx     (fp16, optional)
│       ├── encoder_model.onnx                 (fp32, optional)
│       └── decoder_model_merged.onnx          (fp32, optional)
└── silero-vad/
    └── model.onnx

# Backend TTS model (only when TTS_ENGINE=kokoro)
models/kokoro/
├── kokoro-v1.0.fp16.onnx  (~169 MB, default)
└── voices-v1.0.bin        (~27 MB)

# No local files needed when TTS_ENGINE=elevenlabs (cloud API)
```

### Kokoro Frontend TTS Download Budget

In frontend TTS mode, the Kokoro model is fetched from HuggingFace Hub on first load and cached in the browser's Cache Storage:

| Dtype | Model size | Vocab/config | Total |
|---|---|---|---|
| `q8` (default) | ~82 MB | ~5 MB | **~87 MB** |
| `q4` | ~47 MB | ~5 MB | **~52 MB** |
| `fp32` | ~326 MB | ~5 MB | **~331 MB** |

### Whisper Dtype Variants

| `VITE_WHISPER_DTYPE` | Encoder file | Decoder file | Approx. size |
|---|---|---|---|
| `q8` | `encoder_model_quantized.onnx` | `decoder_model_merged_quantized.onnx` | ~75 MB |
| `fp16` | `encoder_model_fp16.onnx` | `decoder_model_merged_fp16.onnx` | ~150 MB |
| `fp32` | `encoder_model.onnx` | `decoder_model_merged.onnx` | ~300 MB |

### Build Output

```
dist/
├── index.html
├── pcmProcessor.js                                (from public/, AudioWorklet)
├── assets/
│   ├── index-{hash}.js                            (~276 KB, main app + react-markdown)
│   ├── index-{hash}.css                           (~13 KB)
│   ├── whisperWorker-{hash}.js                    (~941 KB, Whisper + VAD + ORT)
│   ├── ttsWorker-{hash}.js                        (~2,219 KB, Kokoro TTS + kokoro-js)
│   ├── ort-wasm-simd-threaded.asyncify-{hash}.wasm (~22.8 MB, CPU inference)
│   └── ort-wasm-simd-threaded.jsep-{hash}.wasm    (~25 MB, WebGPU -- bundled but never loaded)
└── models/                                        (copied from public/)
```

> **Note:** The `ttsWorker` chunk is always bundled regardless of `VITE_TTS_MODE`. In backend mode, it is never fetched at runtime because the dynamic `new Worker()` import is gated behind the `TTS_MODE !== 'frontend'` check. The JSEP/WebGPU WASM blob is similarly bundled but never fetched since we use `device: 'wasm'`.

---

## 18. Security & Privacy Considerations

1. **No audio leaves the browser.** All STT transcription and VAD run locally via WASM. The only data sent to the backend is the transcribed text.
2. **Backend TTS audio is ephemeral.** Synthesized audio is generated on-demand, encoded as base64, returned in the JSON response, and not persisted on the server.
3. **ElevenLabs privacy note.** When `TTS_ENGINE=elevenlabs`, the agent's response text (after markdown stripping) is sent to ElevenLabs servers for synthesis. Use `TTS_ENGINE=kokoro` for fully offline TTS.
3. **Microphone access requires user gesture.** `getUserMedia` is gated behind `enabled`, which only becomes `true` after clicking "Start session."
4. **Audio is not persisted client-side.** PCM chunks are held in memory only during an active utterance and released after transcription. TTS audio buffers are released after playback.
5. **STT model weights are self-hosted.** No requests to HuggingFace Hub at runtime for STT when models are present locally.
6. **Frontend TTS model is browser-cached.** After the first fetch from HuggingFace Hub, the Kokoro model is cached in browser Cache Storage (frontend mode only).
7. **No audio feedback loops.** STT is automatically disabled during TTS playback via the `ttsPlaying` interlock.
8. **HTTPS required** for `getUserMedia` in production.
9. **Markdown stripped from TTS input.** Formatting characters are removed before synthesis to prevent unintended pronunciations (e.g., "asterisk") and to ensure clean, natural speech output.

---

## 19. Limitations & Future Work

| Limitation | Potential Improvement |
|---|---|
| English-only hardcoded (STT) | Make language configurable via `VITE_WHISPER_LANGUAGE` env variable |
| Voice configurable only via `.env` | Expose voice selection in the UI (ElevenLabs has 1000s of voices; Kokoro supports 53 across 9 languages) |
| No real-time partial feedback during speech | Add streaming partials once WebGPU inference makes Whisper fast enough (<500 ms per run) |
| Linear interpolation resampling | Add anti-aliasing low-pass filter before decimation for higher-quality resampling |
| Backend TTS adds latency to API response | Consider streaming audio separately via WebSocket or Server-Sent Events for real-time TTS delivery |
| ElevenLabs requires internet connectivity | Implement automatic fallback to Kokoro when ElevenLabs is unreachable |
| TTS chunking heuristic is character-based (frontend) | Use sentence-level prosody boundaries for more natural-sounding splits |
| Backend synthesizes entire response at once | Add sentence-level streaming to backend TTS to reduce time-to-first-audio |
