"""USB serial <-> TCP bridge: run the ESP32 over its USB cable instead of Wi-Fi.

Firmware built with CONFIG_VOVI_SERIAL_TRANSPORT=y speaks the normal VoVi byte stream (auth, energy/PCM
packets, OLED frames) on its USB serial port. This bridge connects that stream to the PC server on
127.0.0.1:8765 as if the ESP32 had connected over Wi-Fi, so 0_RUN, MIC record and the CPU server need no
change. Start 0_RUN first, then:

    .venv\\Scripts\\python.exe 0_RUN\\serial_bridge.py --port COM4

Why: at the venue 2.4 GHz was saturated (21 APs, other teams' routers on adjacent channels); TCP sends
from the ESP32 stalled for 10 s at RSSI -49 dBm and the session reset every ~11 s.
"""
from __future__ import annotations

import argparse
import logging
import socket
import threading
import time

import serial

MAGIC = b"VOV1"
AUTH_SIZE = 36
RESET = b"RSET" * 3  # 12 bytes = one bogus OLED header: the firmware ends its session and re-authenticates
LOG = logging.getLogger("vovi.bridge")


def looks_like_auth(frame: bytes) -> bool:
    token = frame[4:].rstrip(b"\0")
    return frame[:4] == MAGIC and 1 <= len(token) <= 32 and all(32 < b < 127 for b in token)


def wait_for_auth(port: serial.Serial) -> bytes:
    """Skip boot messages / stray bytes until a fresh auth frame.

    The firmware listens for the reply only ~1 s after each AUTH and flushes its input before the next
    one, so answering an AUTH that sat in the PC's receive buffer is lost: only an AUTH with nothing after
    it counts."""
    buffer = b""
    while True:
        buffer += port.read(64)
        while True:
            at = buffer.find(MAGIC)
            if at < 0:
                buffer = buffer[-3:]
                break
            buffer = buffer[at:]
            if len(buffer) < AUTH_SIZE:
                break
            if looks_like_auth(buffer[:AUTH_SIZE]) and len(buffer) == AUTH_SIZE and not port.in_waiting:
                return buffer
            buffer = buffer[1:]


def session(port: serial.Serial, host: str, tcp_port: int) -> None:
    auth = wait_for_auth(port)
    try:
        sock = socket.create_connection((host, tcp_port), timeout=5)
    except OSError as exc:
        LOG.warning("PC server %s:%d not reachable (%s); is 0_RUN running?", host, tcp_port, exc)
        time.sleep(1)
        return
    with sock:
        sock.sendall(auth)
        reply = b""
        while len(reply) < 4:
            chunk = sock.recv(4 - len(reply))
            if not chunk:
                LOG.warning("PC server closed during auth (another device session active?)")
                time.sleep(1)
                return
            reply += chunk
        port.write(reply)
        if reply not in (b"OKAY", b"OKEN"):
            LOG.warning("PC server rejected the device (%r)", reply)
            time.sleep(1)
            return
        # If the reply missed the device's window it sends AUTH again; that must not reach the server as audio.
        first, deadline = b"", time.monotonic() + 1.5
        while len(first) < AUTH_SIZE and time.monotonic() < deadline:
            first += port.read(AUTH_SIZE - len(first))
        if first.startswith(MAGIC) and looks_like_auth(first):
            LOG.warning("ESP32 missed the auth reply; retrying")
            return
        sock.sendall(first)
        LOG.info("ESP32 session open over USB (%s stream)", "energy" if reply == b"OKEN" else "PCM")
        sock.settimeout(None)
        done = threading.Event()

        def device_to_pc():
            try:
                while not done.is_set():
                    data = port.read(4096)
                    if data:
                        sock.sendall(data)
            except (OSError, serial.SerialException) as exc:
                LOG.warning("device -> PC stopped: %s", exc)
            done.set()

        def pc_to_device():
            try:
                while not done.is_set():
                    data = sock.recv(4096)
                    if not data:
                        break
                    port.write(data)
            except OSError as exc:
                LOG.warning("PC -> device stopped: %s", exc)
            done.set()

        threads = [threading.Thread(target=device_to_pc, daemon=True), threading.Thread(target=pc_to_device, daemon=True)]
        for thread in threads:
            thread.start()
        done.wait()
        LOG.info("session closed; asking the ESP32 to re-authenticate")
    port.write(RESET)
    time.sleep(0.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--tcp-port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    port = serial.Serial()
    port.port, port.baudrate, port.timeout = args.port, args.baud, 0.2
    port.dtr = port.rts = False  # do not hold the ESP32 in reset
    port.open()
    port.write(RESET)  # end any session left from a previous bridge run
    time.sleep(0.5)
    port.reset_input_buffer()
    LOG.info("bridge %s @ %d <-> %s:%d", args.port, args.baud, args.host, args.tcp_port)
    while True:
        try:
            session(port, args.host, args.tcp_port)
        except (OSError, serial.SerialException) as exc:
            LOG.warning("bridge error: %s; retrying", exc)
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
