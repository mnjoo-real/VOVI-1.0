import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from scripts import preprocess_video_replay as pipeline


class VideoPreprocessingTests(unittest.TestCase):
    def test_va_exports_real_regression_even_when_ser_uncertain(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            events = [dict(id='one', start=0, end=4, words=[dict(start=1, end=3)],
                emotion=dict(status='uncertain', scores={'happiness':.99},
                    raw_va=dict(valence=-.1, arousal=.4, dominance=.3, coordinate_space='raw'))),
                dict(id='two', start=5, end=6, words=[], emotion=dict(status='unavailable'))]
            pipeline.save_json(folder/'events.json', dict(events=events))
            pipeline.save_va_track(folder)
            saved = json.loads((folder/'va.json').read_text())
            rows = saved['observations']
            self.assertEqual(rows[0]['valence'], -.1, 'do not clip raw values or convert SER scores')
            self.assertEqual(rows[0]['arousal'], .4)
            self.assertEqual(rows[0]['start_seconds'], 1)
            self.assertEqual(rows[0]['emotion_status'], 'uncertain')
            self.assertEqual(rows[0]['status'], 'ok')
            self.assertIsNone(rows[1]['valence'])
            self.assertEqual(rows[1]['status'], 'unavailable')

    def test_rejects_partial_analysis_and_deduplicates_final_revisions(self):
        with self.assertRaises(ValueError):
            pipeline.finalized_events({'status':'FAILED'})
        first = dict(id='u1', final=True, text='old', start=0, words=[dict(start=1)])
        revised = dict(first, text='final')
        later = dict(id='u2', final=True, text='later', start=4, words=[dict(start=5)])
        partial = dict(first, id='partial', final=False)
        report = dict(status='PASS', results=[dict(response=dict(events=[later, first, partial, revised]))])
        self.assertEqual([e['text'] for e in pipeline.finalized_events(report)], ['final', 'later'])

    def test_full_save_resume_and_incomplete_file_detection_without_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'korean.mp4'
            source.write_bytes(b'synthetic input for orchestration testing only')
            output = root/'results'
            output.mkdir()
            event = dict(id='u1', final=True, text='fixture', start=0, end=2,
                         words=[dict(start=.5, end=1.5)])
            calls = []

            def fake_ffmpeg(*args):
                target = Path(args[-1])
                if target.suffix == '.wav':
                    with wave.open(str(target), 'wb') as wav:
                        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
                        wav.writeframes(b'\0\0'*32000)
                else:
                    target.write_bytes(b'fixture media')

            def fake_benchmark(command, **kwargs):
                calls.append(command)
                pipeline.save_json(Path(command[command.index('--output')+1]),
                    dict(status='PASS', results=[dict(response=dict(events=[event]))]))

            with patch.object(pipeline, 'ffmpeg', side_effect=fake_ffmpeg), \
                 patch.object(pipeline.subprocess, 'run', side_effect=fake_benchmark), \
                 patch.object(pipeline.subprocess, 'check_output', return_value=json.dumps(
                     dict(streams=[dict(codec_name='h264', pix_fmt='yuv420p')]))):
                item = pipeline.process_video(source, output, 'ko', 'signature')
                folder = (output/item['events']).parent
                complete = json.loads((folder/'complete.json').read_text())
                self.assertTrue(pipeline.completed(folder, complete['fingerprint']))
                self.assertEqual(len(calls), 1)
                pipeline.process_video(source, output, 'ko', 'signature')
                self.assertEqual(len(calls), 1, 'completed clip should skip GPU analysis')
                (folder/'video.mp4').unlink()
                self.assertFalse(pipeline.completed(folder, complete['fingerprint']))
                self.assertFalse(pipeline.completed(folder, 'different source or pipeline'))
                self.assertEqual(json.loads((folder/'events.json').read_text())['events'][0]['text'], 'fixture')


if __name__ == '__main__':
    unittest.main()
