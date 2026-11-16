"""Initial mono hardware transport contract; no LAN listener or device claims.

Receive/authenticate outside this module and call the bridge in a serialized
inference worker. Network receipt and ESP32 DMA must not block on inference.
"""
from dataclasses import dataclass
import struct
import numpy as np

RATE = 16000
HEADER = struct.Struct('<4sBBHIIQII')
MAGIC = b'VOVI'
VERSION = 1
MAX_PACKET_FRAMES = 1600


@dataclass(frozen=True)
class AudioPacket:
    session_id: int
    sequence: int
    first_sample: int
    pcm: bytes

    @property
    def frames(self):
        return len(self.pcm)//2

    def encode(self):
        for name,bits in (('session_id',32),('sequence',32),('first_sample',64)):
            value = getattr(self,name)
            if type(value) is not int or not 0 <= value < 2**bits:
                raise ValueError('Invalid '+name)
        if not isinstance(self.pcm,bytes) or len(self.pcm)%2 or not 1 <= self.frames <= MAX_PACKET_FRAMES:
            raise ValueError('Expected bounded nonempty mono PCM16 bytes')
        return HEADER.pack(MAGIC,VERSION,0,HEADER.size,self.session_id,self.sequence,
            self.first_sample,RATE,self.frames)+self.pcm

    @classmethod
    def decode(cls, data):
        if not isinstance(data,bytes) or not HEADER.size <= len(data) <= HEADER.size+2*MAX_PACKET_FRAMES:
            raise ValueError('Invalid audio packet size')
        magic,version,flags,size,session,sequence,first,rate,frames = HEADER.unpack_from(data)
        if (magic,version,flags,size,rate) != (MAGIC,VERSION,0,HEADER.size,RATE):
            raise ValueError('Unsupported hardware audio contract')
        if not 1 <= frames <= MAX_PACKET_FRAMES or len(data) != HEADER.size+2*frames:
            raise ValueError('PCM length does not match declared frames')
        return cls(session,sequence,first,data[HEADER.size:])


class DeviceLiveBridge:
    """Preserve device sample clock while assembling LiveSession's 0.5s input.

    Any packet error closes this bridge; reconnect requires a new session. A
    uint32 session ID disambiguates packets but is NOT an authentication token.
    """
    def __init__(self, session, session_id, *, chunk_seconds=.5):
        frames = round(chunk_seconds*RATE)
        if not .1 <= chunk_seconds <= 1 or abs(frames/RATE-chunk_seconds)>1e-9:
            raise ValueError('Invalid exact-sample analysis chunk')
        if type(session_id) is not int or not 0 <= session_id < 2**32:
            raise ValueError('Invalid session ID')
        self.session = session
        self.session_id = session_id
        self.chunk_frames = frames
        self.packet_sequence = self.first_sample = self.analysis_sequence = 0
        self.pending = np.empty(0,dtype=np.float32)
        self.closed = False

    def _feed(self, samples, final=False):
        result = self.session.feed(samples,self.analysis_sequence,final)
        self.analysis_sequence += 1
        return result

    def push(self, data):
        if self.closed:
            raise ValueError('Device bridge closed; start a new session')
        try:
            packet = AudioPacket.decode(data)
            if packet.session_id != self.session_id:
                raise ValueError('Stale or mismatched device session')
            if packet.sequence != self.packet_sequence or packet.first_sample != self.first_sample:
                raise ValueError('Missing, duplicate or reordered audio; start a new session')
            audio = np.frombuffer(packet.pcm,dtype='<i2').astype(np.float32)/32768.
            self.pending = np.concatenate((self.pending,audio))
            self.packet_sequence += 1
            self.first_sample += packet.frames
            responses = []
            while len(self.pending) >= self.chunk_frames:
                samples = self.pending[:self.chunk_frames].copy()
                self.pending = self.pending[self.chunk_frames:]
                responses.append(self._feed(samples))
            return responses
        except Exception:
            self.closed = True
            raise

    def finish(self):
        if self.closed:
            raise ValueError('Device bridge already closed')
        self.closed = True
        try:
            return self._feed(self.pending.copy(),True)
        finally:
            self.pending = np.empty(0,dtype=np.float32)
