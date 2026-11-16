"""Bounded local microphone capture; outputs 16 kHz float32 mono for STT."""
from __future__ import annotations

import asyncio
import logging
import queue

import numpy as np

from .protocol import SAMPLE_RATE

LOG = logging.getLogger("vovi.local_mic")


def sounddevice_module():
    try:
        import sounddevice
    except ImportError as exc:
        raise RuntimeError("Laptop input needs sounddevice: run .\\CPU\\vovi.cmd setup") from exc
    return sounddevice


def list_inputs():
    sd = sounddevice_module()
    devices = sd.query_devices()
    default_input = sd.default.device[0]
    for index, info in enumerate(devices):
        if info["max_input_channels"]:
            api = sd.query_hostapis(info["hostapi"])["name"]
            marker = "*" if index == default_input else " "
            print(f"{marker} {index}: {info['name']} [{api}], "
                  f"{info['max_input_channels']} input channels, "
                  f"default {info['default_samplerate']:g} Hz")
    print("* = Windows/PortAudio default input; select with --mic-device ID or name")


def select_input(device=None, samplerate=None):
    sd = sounddevice_module()
    try:
        info = sd.query_devices(device, kind="input")
        if info["max_input_channels"] < 1:
            raise ValueError("selected device has no input channels")
        rates = [samplerate] if samplerate else [SAMPLE_RATE, int(info["default_samplerate"])]
        for rate in dict.fromkeys(rates):
            for channels in (1, min(2, info["max_input_channels"])):
                try:
                    sd.check_input_settings(device=device, channels=channels,
                                            dtype="float32", samplerate=rate)
                    return {"device": device, "name": info["name"],
                            "samplerate": rate, "channels": channels}
                except (sd.PortAudioError, ValueError):
                    continue
        raise ValueError("no supported input format; try --mic-samplerate 48000")
    except Exception as exc:
        raise RuntimeError(f"Cannot use laptop microphone: {exc}. "
                           "Check --list-mics, --mic-device and Windows microphone permissions.") from exc


class LocalMicrophone:
    """One capture stream per authenticated ESP32 connection.

    PortAudio's callback only copies audio into a bounded thread-safe queue.
    Capture overflow stops the session instead of silently splicing lost audio.
    Channel 1 is used if a device requires stereo; no unrelated channels mixed.
    """
    def __init__(self, config):
        self.config = config
        self.blocks = queue.Queue(maxsize=50)  # roughly one second at 20 ms/block
        self.error = None
        self.closing = False

    def callback(self, indata, frames, timing, status):
        if self.closing or self.error is not None:
            return
        if status:
            self.error = f"Microphone capture failed: {status}"
            return
        try:
            self.blocks.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self.error = "Microphone capture queue overflow; stopping instead of dropping audio"

    def finished(self):
        if not self.closing and self.error is None:
            self.error = "Microphone stream stopped unexpectedly"

    def read_block(self):
        try:
            return self.blocks.get(timeout=.2)
        except queue.Empty:
            return None

    async def run(self, audio_queue: asyncio.Queue, chunk_size: int):
        sd = sounddevice_module()
        rate = self.config["samplerate"]
        resampler = None
        if rate != SAMPLE_RATE:
            try:
                import soxr
            except ImportError as exc:
                raise RuntimeError("Microphone resampling needs soxr: run .\\CPU\\vovi.cmd setup") from exc
            resampler = soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32", quality="HQ")
        pending = np.empty(0, np.float32)
        last_level_log = 0.0
        loop = asyncio.get_running_loop()
        stream = sd.InputStream(device=self.config["device"], samplerate=rate,
                                channels=self.config["channels"], dtype="float32",
                                blocksize=max(1, int(rate * .02)), latency=.1,
                                callback=self.callback, finished_callback=self.finished)
        try:
            stream.start()
            LOG.info("Laptop microphone active: %s (%g Hz -> %d Hz mono); "
                     "ESP32 microphones are direction-only",
                     self.config["name"], rate, SAMPLE_RATE)
            while True:
                block = await asyncio.to_thread(self.read_block)
                if self.error is not None:
                    raise RuntimeError(self.error)
                if block is None:
                    continue
                if resampler is not None:
                    block = resampler.resample_chunk(block)
                pending = np.concatenate((pending, block))
                while len(pending) >= chunk_size:
                    chunk = pending[:chunk_size].copy()
                    pending = pending[chunk_size:]
                    audio_queue.put_nowait(chunk)
                    if loop.time() - last_level_log >= 5:
                        rms = float(np.sqrt(np.mean(chunk * chunk)))
                        LOG.info("Laptop microphone RMS=%.4f", rms)
                        last_level_log = loop.time()
        finally:
            self.closing = True
            stream.close()
