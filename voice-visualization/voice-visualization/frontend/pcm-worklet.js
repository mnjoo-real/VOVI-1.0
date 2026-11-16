/* Audio thread sends mono PCM at the actual device rate; never changes its clock. */
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.enabled = true;
    this.buffer = new Float32Array(2048);
    this.used = 0;
    this.port.onmessage = ({data}) => {
      if (data === 'flush') {
        this.enabled = false;
        if (this.used) this.port.postMessage(this.buffer.slice(0, this.used));
        this.port.postMessage({flushed: true});
      }
    };
  }
  process(inputs) {
    const channels = inputs[0];
    if (!this.enabled || !channels?.length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      let value = 0;
      for (const channel of channels) value += channel[i] / channels.length;
      this.buffer[this.used++] = value;
      if (this.used === this.buffer.length) {
        this.port.postMessage(this.buffer, [this.buffer.buffer]);
        this.buffer = new Float32Array(2048);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor('vovi-pcm', PCMProcessor);
