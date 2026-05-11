import { KokoroTTS } from 'kokoro-js';

let tts = null;
let currentJobId = 0;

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
    if (buf.length >= MIN_CHUNK_CHARS) {
      chunks.push(buf);
      buf = '';
    }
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

self.onmessage = async ({ data }) => {
  if (data.type === 'load') {
    self.postMessage({ type: 'status', status: 'loading' });
    try {
      const modelId = data.modelId || 'onnx-community/Kokoro-82M-v1.0-ONNX';
      console.log('[tts worker] Loading Kokoro:', modelId);
      const t0 = performance.now();

      tts = await KokoroTTS.from_pretrained(modelId, {
        dtype: data.dtype || 'q8',
        device: 'wasm',
      });

      console.log('[tts worker] Kokoro loaded in', ((performance.now() - t0) / 1000).toFixed(1), 's');

      // Warmup: run a tiny synthesis to JIT-compile WASM code paths.
      // The first real call will be significantly faster after this.
      try {
        await tts.generate('.', { voice: 'af_heart' });
        console.log('[tts worker] Warmup done');
      } catch (_) {}

      self.postMessage({ type: 'status', status: 'ready' });
    } catch (err) {
      console.error('[tts worker] Load failed:', err);
      self.postMessage({ type: 'error', error: err.message });
    }
    return;
  }

  if (data.type === 'synthesize') {
    if (!tts) {
      self.postMessage({ type: 'error', error: 'TTS not loaded' });
      return;
    }

    const jobId = ++currentJobId;
    const voice = data.voice || 'af_heart';
    const chunks = chunkText(data.text);

    try {
      for (let i = 0; i < chunks.length; i++) {
        if (currentJobId !== jobId) return;
        const audio = await tts.generate(chunks[i], { voice });
        if (currentJobId !== jobId) return;

        const copy = new Float32Array(audio.audio);
        self.postMessage(
          { type: 'audio-chunk', audio: copy, sampleRate: audio.sampling_rate, index: i, total: chunks.length },
          [copy.buffer],
        );
      }
      if (currentJobId === jobId) {
        self.postMessage({ type: 'audio-done' });
      }
    } catch (err) {
      if (currentJobId === jobId) {
        console.error('[tts worker] Synthesis failed:', err);
        self.postMessage({ type: 'error', error: err.message });
      }
    }
    return;
  }

  if (data.type === 'stop') {
    ++currentJobId;
    return;
  }
};
