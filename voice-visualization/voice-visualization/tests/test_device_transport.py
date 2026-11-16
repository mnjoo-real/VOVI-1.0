import struct
import unittest
from unittest.mock import patch
import numpy as np
from backend.device_transport import AudioPacket,DeviceLiveBridge,HEADER


class Recorder:
    def __init__(self): self.calls=[]
    def feed(self,audio,sequence,final=False):
        self.calls.append((audio.copy(),sequence,final))
        return dict(sequence=sequence,closed=final)


class DeviceTransportTests(unittest.TestCase):
    def test_existing_live_session_accepts_hardware_chunks_and_final_flush(self):
        from backend.live import LiveSession,LiveConfig
        from tests.test_live import FakeModels,track
        session=LiveSession(FakeModels(),LiveConfig())
        bridge=DeviceLiveBridge(session,9)
        audio=np.full(9000,4000,dtype='<i2')
        with patch('backend.live.live_pitch',track):
            for sequence,start in enumerate(range(0,len(audio),1500)):
                bridge.push(AudioPacket(9,sequence,start,audio[start:start+1500].tobytes()).encode())
            result=bridge.finish()
        self.assertTrue(result['closed'])
        self.assertTrue(result['events'][0]['final'])
        self.assertEqual(result['events'][0]['end'],9000/16000)
        self.assertEqual(session.sequence,2)

    def test_pcm_sign_scale_and_irregular_packets_preserve_exact_clock(self):
        samples=np.resize(np.array([-32768,-1,0,1,32767],dtype='<i2'),8413)
        recorder=Recorder(); bridge=DeviceLiveBridge(recorder,7)
        start=0; sequence=0
        while start<len(samples):
            end=min(start+613,len(samples))
            data=AudioPacket(7,sequence,start,samples[start:end].tobytes()).encode()
            bridge.push(data); start=end; sequence+=1
        bridge.finish()
        self.assertEqual([len(x[0]) for x in recorder.calls],[8000,413])
        self.assertEqual([(x[1],x[2]) for x in recorder.calls],[(0,False),(1,True)])
        np.testing.assert_array_equal(np.concatenate([x[0] for x in recorder.calls]),samples.astype(np.float32)/32768.)

    def test_gap_duplicate_and_stale_session_close_without_inventing_silence(self):
        for bad in (AudioPacket(7,1,2,b'\0\0'),AudioPacket(7,0,0,b'\0\0'),AudioPacket(8,1,1,b'\0\0')):
            recorder=Recorder(); bridge=DeviceLiveBridge(recorder,7)
            bridge.push(AudioPacket(7,0,0,b'\0\0').encode())
            with self.assertRaises(ValueError): bridge.push(bad.encode())
            self.assertTrue(bridge.closed)
            self.assertEqual(recorder.calls,[])
            with self.assertRaises(ValueError): bridge.finish()

    def test_packet_bounds_version_rate_and_payload_mismatch_rejected(self):
        good=AudioPacket(7,0,0,b'\0\0').encode()
        bad_version=bytearray(good); bad_version[4]=2
        bad_rate=bytearray(good); struct.pack_into('<I',bad_rate,24,48000)
        for bad in (good[:-1],good+b'\0',bytes(bad_version),bytes(bad_rate),b''):
            with self.assertRaises(ValueError): AudioPacket.decode(bad)
        for pcm in (b'',b'\0',b'\0'*3202):
            with self.assertRaises(ValueError): AudioPacket(7,0,0,pcm).encode()

    def test_empty_final_flush_has_no_added_samples_and_closes_once(self):
        recorder=Recorder(); bridge=DeviceLiveBridge(recorder,7)
        bridge.finish()
        self.assertEqual(len(recorder.calls[0][0]),0)
        self.assertTrue(recorder.calls[0][2])
        with self.assertRaises(ValueError): bridge.push(AudioPacket(7,0,0,b'\0\0').encode())


if __name__ == '__main__': unittest.main()
