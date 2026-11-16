"""Hardware-free ESP32-S3 simulator; sends four synthetic microphone channels.

It verifies authentication, packet framing, 4CH reception, OLED framing and
rendering. It does NOT establish microphone, STT, SER or physical OLED quality.
"""
from __future__ import annotations
import argparse
import asyncio
import math
import os
from pathlib import Path
import struct
import numpy as np
from .protocol import (AUTH, AUDIO_SAMPLES, DISPLAY, FRAME_BYTES, MAGIC, SAMPLE_RATE,
                       bitunpack_ssd1306, encode_audio)


async def receive_oled(reader: asyncio.StreamReader, dest: Path, updates: dict):
    try:
        while True:
            header = await reader.readexactly(DISPLAY.size)
            magic, kind, screen, rev, length = DISPLAY.unpack(header)
            if magic != MAGIC or kind != 1 or screen not in (0, 1) or length != FRAME_BYTES:
                raise ValueError('unexpected OLED packet')
            payload = await reader.readexactly(length)
            updates[screen] = (rev, payload)
            img = bitunpack_ssd1306(payload)
            img.resize((512, 256), resample=0).save(dest / f'simulated_oled{screen + 1}.png')
    except asyncio.IncompleteReadError:
        return


async def run(args):
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    reader, writer = await asyncio.open_connection(args.host, args.port)
    writer.write(AUTH.pack(MAGIC, args.token.encode('ascii').ljust(32, b'\0')))
    await writer.drain()
    ack = await reader.readexactly(4)
    if ack != b'OKAY':
        raise RuntimeError('authentication rejected by PC server')
    print('Simulator authenticated, sending synthetic 4-channel audio.')
    updates = {}
    recv_task = asyncio.create_task(receive_oled(reader, dest, updates))
    offset, sequences = [0, 0], [0, 0]
    frame_count = int(args.seconds * SAMPLE_RATE)
    phase = 0
    try:
        while phase < frame_count:
            n = min(AUDIO_SAMPLES, frame_count - phase)
            t = np.arange(phase, phase + n, dtype=np.float64) / SAMPLE_RATE
            # Test-only 210Hz + 330Hz synthetic waves, wearer-right (MIC1/2) physically louder.
            # Each I2S group has two independent channels.
            wave = np.sin(t * 2 * math.pi * 210) + .25 * np.sin(t * 2 * math.pi * 330)
            for group in (0, 1):
                levels = (.25, .17) if group == 0 else (.035, .025)
                pair = np.stack([wave * levels[0], wave * levels[1]], axis=1)
                stereo = np.clip(pair * 32768, -32768, 32767).astype(np.int16)
                writer.write(encode_audio(group, sequences[group], offset[group], stereo))
                offset[group] += n
                sequences[group] += 1
            await writer.drain()
            phase += n
            if not args.fast:
                await asyncio.sleep(n / SAMPLE_RATE)
        await asyncio.sleep(1.5)
        print(f'Received OLED screens: {sorted(updates)}; images saved in {dest}')
    finally:
        writer.close()
        await writer.wait_closed()
        await recv_task


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--token', default=os.environ.get('VOVI_TOKEN', ''))
    p.add_argument('--seconds', type=float, default=4.5)
    p.add_argument('--output', default='preview')
    p.add_argument('--fast', action='store_true', help='send faster than real time for protocol tests')
    args = p.parse_args()
    if not 0 < len(args.token.encode('ascii')) <= 32:
        p.error('supply ASCII --token of 1 to 32 bytes')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
