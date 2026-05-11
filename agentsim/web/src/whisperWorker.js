import { pipeline, env } from '@huggingface/transformers';
import { InferenceSession, Tensor as OrtTensor, env as ortEnv } from 'onnxruntime-web';

env.allowLocalModels = true;
env.localModelPath = import.meta.env.VITE_WHISPER_LOCAL_MODEL_PATH || '/models/';

// Our direct onnxruntime-web import is a separate module instance from
// the onnxruntime-web/webgpu that Transformers.js uses internally.
// Set wasmPaths here so our InferenceSession.create() (for VAD) also
// loads WASM from local files instead of the non-existent CDN URL.
if (ortEnv?.wasm) {
  ortEnv.wasm.wasmPaths = '/wasm/';
}

let transcriber = null;

let vadSession = null;
let vadState = null;
let vadSr = null;

const VAD_LOAD_TIMEOUT_MS = 90_000;

function withTimeout(promise, ms, label) {
  return Promise.race([
    promise,
    new Promise((_, reject) => {
      setTimeout(() => reject(new Error(`${label} timed out after ${ms / 1000}s`)), ms);
    }),
  ]);
}

async function loadVadModel(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`VAD fetch ${res.status}`);
  const buffer = new Uint8Array(await res.arrayBuffer());
  return InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'basic',
  });
}

function resetVadState() {
  vadState = new OrtTensor('float32', new Float32Array(2 * 1 * 128), [2, 1, 128]);
  vadSr = new OrtTensor('int64', BigInt64Array.from([16000n]), [1]);
}

function resample(buffer, fromRate, toRate) {
  if (fromRate === toRate) return buffer;
  const ratio = fromRate / toRate;
  const len = Math.round(buffer.length / ratio);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const idx = i * ratio;
    const lo = Math.floor(idx);
    const hi = Math.min(lo + 1, buffer.length - 1);
    const f = idx - lo;
    out[i] = buffer[lo] * (1 - f) + buffer[hi] * f;
  }
  return out;
}

self.onmessage = async ({ data }) => {

  if (data.type === 'load') {
    // Override CDN WASM paths — the dev ORT version isn't on jsdelivr.
    // Must happen after Transformers.js module init (which sets env.backends.onnx).
    if (env.backends?.onnx?.wasm) {
      env.backends.onnx.wasm.wasmPaths = '/wasm/';
    }

    self.postMessage({ type: 'status', status: 'loading' });
    try {
      const modelId = data.modelId || 'onnx-community/whisper-tiny';
      const dtype = data.dtype || 'q8';

      console.log('[worker] Starting pipeline load:', modelId, dtype);
      const t0 = performance.now();

      transcriber = await pipeline('automatic-speech-recognition', modelId, {
        dtype,
        device: 'wasm',
        session_options: { graphOptimizationLevel: 'basic' },
      });
      console.log('[worker] Whisper loaded in', ((performance.now() - t0) / 1000).toFixed(1), 's');

      // Unblock UI immediately — neural VAD can hang on a second ORT WASM init path.
      self.postMessage({ type: 'status', status: 'ready' });

      if (data.vadModelUrl) {
        (async () => {
          try {
            console.log('[worker] Loading VAD (background):', data.vadModelUrl);
            vadSession = await withTimeout(
              loadVadModel(data.vadModelUrl),
              VAD_LOAD_TIMEOUT_MS,
              'VAD',
            );
            resetVadState();
            console.log('[worker] Neural VAD ready');
          } catch (err) {
            console.warn('[worker] Neural VAD unavailable, using RMS:', err.message);
          }
        })();
      }
    } catch (err) {
      console.error('[worker] Load failed:', err);
      self.postMessage({ type: 'error', error: err.message });
    }
    return;
  }

  if (data.type === 'vad') {
    let audio = data.audio;
    if (data.sampleRate && data.sampleRate !== 16000) {
      audio = resample(audio, data.sampleRate, 16000);
    }

    if (!vadSession) {
      let sum = 0;
      for (let i = 0; i < audio.length; i++) sum += audio[i] * audio[i];
      const rms = Math.sqrt(sum / audio.length);
      self.postMessage({ type: 'vad', probabilities: [rms > 0.015 ? 0.95 : 0.02] });
      return;
    }

    const probs = [];
    for (let i = 0; i + 512 <= audio.length; i += 512) {
      const frame = audio.slice(i, i + 512);
      const input = new OrtTensor('float32', frame, [1, 512]);
      const feeds = { input, state: vadState, sr: vadSr };
      const results = await vadSession.run(feeds);
      vadState = results.stateN;
      probs.push(results.output.data[0]);
    }

    self.postMessage({ type: 'vad', probabilities: probs });
    return;
  }

  if (data.type === 'reset-vad') {
    if (vadSession) resetVadState();
    return;
  }

  if (data.type === 'transcribe') {
    if (!transcriber) {
      self.postMessage({ type: 'error', error: 'Whisper not loaded' });
      return;
    }

    self.postMessage({ type: 'status', status: 'processing' });

    try {
      let audio = data.audio;
      if (data.sampleRate && data.sampleRate !== 16000) {
        audio = resample(audio, data.sampleRate, 16000);
      }

      const result = await transcriber(audio, {
        language: 'english',
        task: 'transcribe',
      });

      self.postMessage({ type: 'result', text: result.text });
    } catch (err) {
      self.postMessage({ type: 'error', error: err.message });
    }
  }
};
