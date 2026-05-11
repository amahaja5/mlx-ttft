import { useState, useEffect, useRef } from 'react';

const SPEECH_START_PROB = 0.5;
const SPEECH_END_PROB = 0.35;
const SILENCE_DURATION_MS = 2000;
const MIN_SPEECH_MS = 500;
const PRE_BUFFER_COUNT = 5; // ~425 ms of pre-speech audio at 48 kHz

export default function useAutoSpeech({ onTranscript, enabled = false }) {
  const [workerReady, setWorkerReady] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState(null);

  const workerRef = useRef(null);
  const workletNodeRef = useRef(null);
  const silencerRef = useRef(null);
  const streamRef = useRef(null);
  const audioCtxRef = useRef(null);

  const chunksRef = useRef([]);
  const preBufferRef = useRef([]);
  const nativeSrRef = useRef(44100);

  const isSpeakingRef = useRef(false);
  const silenceTimerRef = useRef(null);
  const speechStartRef = useRef(0);

  const callbackRef = useRef(onTranscript);
  callbackRef.current = onTranscript;

  function flushAudio() {
    isSpeakingRef.current = false;
    clearTimeout(silenceTimerRef.current);
    silenceTimerRef.current = null;

    const chunks = chunksRef.current;
    chunksRef.current = [];

    if (!chunks.length) return;
    if (Date.now() - speechStartRef.current < MIN_SPEECH_MS) return;

    const len = chunks.reduce((s, c) => s + c.length, 0);
    const audio = new Float32Array(len);
    let off = 0;
    for (const c of chunks) { audio.set(c, off); off += c.length; }

    workerRef.current?.postMessage(
      { type: 'transcribe', audio, sampleRate: nativeSrRef.current },
      [audio.buffer],
    );
    workerRef.current?.postMessage({ type: 'reset-vad' });
  }

  // --- Effect 1: worker init (runs once) --------------------------------

  useEffect(() => {
    const worker = new Worker(
      new URL('./whisperWorker.js', import.meta.url),
      { type: 'module' },
    );

    worker.onmessage = ({ data }) => {
      switch (data.type) {
        case 'status':
          if (data.status === 'loading') setModelLoading(true);
          if (data.status === 'ready') { setModelLoading(false); setWorkerReady(true); }
          if (data.status === 'processing') setTranscribing(true);
          break;

        case 'vad': {
          const probs = data.probabilities;
          if (!probs?.length) break;
          const peak = Math.max(...probs);

          if (peak > SPEECH_START_PROB && !isSpeakingRef.current) {
            isSpeakingRef.current = true;
            speechStartRef.current = Date.now();
            chunksRef.current = [...preBufferRef.current];
            preBufferRef.current = [];
          }

          if (isSpeakingRef.current) {
            if (peak > SPEECH_END_PROB) {
              clearTimeout(silenceTimerRef.current);
              silenceTimerRef.current = null;
            } else if (!silenceTimerRef.current) {
              silenceTimerRef.current = setTimeout(flushAudio, SILENCE_DURATION_MS);
            }
          }
          break;
        }

        case 'result':
          setTranscribing(false);
          if (data.text?.trim()) callbackRef.current(data.text.trim());
          break;

        case 'error':
          setTranscribing(false);
          setModelLoading(false);
          setError(data.error);
          console.error('[whisper worker]', data.error);
          break;
      }
    };

    const modelId = import.meta.env.VITE_WHISPER_MODEL_ID || 'onnx-community/whisper-tiny';
    const dtype = import.meta.env.VITE_WHISPER_DTYPE || 'q8';
    const vadUrl = import.meta.env.VITE_VAD_MODEL_URL || '/models/silero-vad/model.onnx';
    worker.postMessage({ type: 'load', modelId, dtype, vadModelUrl: vadUrl });
    workerRef.current = worker;

    return () => { worker.terminate(); workerRef.current = null; };
  }, []);

  // --- Effect 2: mic + AudioWorklet (when worker ready AND enabled) -----

  useEffect(() => {
    if (!workerReady || !enabled) return;

    let cancelled = false;

    async function start() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setError('Microphone not supported (requires HTTPS)');
        return;
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });

      if (cancelled) { stream.getTracks().forEach(t => t.stop()); return; }
      streamRef.current = stream;

      const ctx = new AudioContext();
      audioCtxRef.current = ctx;
      nativeSrRef.current = ctx.sampleRate;

      await ctx.audioWorklet.addModule('/pcmProcessor.js');
      const source = ctx.createMediaStreamSource(stream);
      const worklet = new AudioWorkletNode(ctx, 'pcm-processor');
      workletNodeRef.current = worklet;

      const silencer = ctx.createGain();
      silencer.gain.value = 0;
      silencerRef.current = silencer;
      source.connect(worklet);
      worklet.connect(silencer);
      silencer.connect(ctx.destination);

      worklet.port.onmessage = (e) => {
        if (cancelled) return;
        const { audio, sampleRate: sr } = e.data;

        if (!isSpeakingRef.current) {
          preBufferRef.current.push(new Float32Array(audio));
          if (preBufferRef.current.length > PRE_BUFFER_COUNT) preBufferRef.current.shift();
        } else {
          chunksRef.current.push(new Float32Array(audio));
        }

        workerRef.current?.postMessage({ type: 'vad', audio, sampleRate: sr });
      };

      setListening(true);
    }

    start().catch(err => { console.error('Mic error:', err); setError('Microphone access denied'); });

    return () => {
      cancelled = true;
      clearTimeout(silenceTimerRef.current);
      silenceTimerRef.current = null;
      workletNodeRef.current?.disconnect();
      silencerRef.current?.disconnect();
      audioCtxRef.current?.close().catch(() => {});
      streamRef.current?.getTracks().forEach(t => t.stop());
      streamRef.current = null;
      audioCtxRef.current = null;
      workletNodeRef.current = null;
      silencerRef.current = null;
      isSpeakingRef.current = false;
      chunksRef.current = [];
      preBufferRef.current = [];
      setListening(false);
    };
  }, [workerReady, enabled]);

  const speechStatus = error         ? 'error'
    : modelLoading  ? 'loading'
    : !workerReady  ? 'idle'
    : !enabled      ? 'ready'
    : transcribing  ? 'transcribing'
    : listening     ? 'listening'
    : 'ready';

  return { speechStatus, error };
}
