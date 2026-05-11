/**
 * AudioWorklet processor — accumulates mono PCM render-quanta
 * into larger batches and posts them to the main thread.
 *
 * Replaces the deprecated ScriptProcessorNode for raw PCM capture.
 * Runs on the audio rendering thread, keeping the main thread free.
 */
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunks = [];
    this._size = 0;
    this._batchLimit = 4096; // ~85 ms at 48 kHz
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch || ch.length === 0) return true;

    this._chunks.push(new Float32Array(ch));
    this._size += ch.length;

    if (this._size >= this._batchLimit) {
      const merged = new Float32Array(this._size);
      let off = 0;
      for (const c of this._chunks) {
        merged.set(c, off);
        off += c.length;
      }
      this.port.postMessage({ audio: merged, sampleRate }, [merged.buffer]);
      this._chunks = [];
      this._size = 0;
    }

    return true;
  }
}

registerProcessor('pcm-processor', PCMProcessor);
