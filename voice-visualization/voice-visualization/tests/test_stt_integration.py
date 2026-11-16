"""Optional real-model check. Set VOVI_STT_INTEGRATION_AUDIO explicitly to enable."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.asr import STTConfig
from backend.preprocess import preprocess_audio
from backend.schemas import Timeline

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("VOVI_STT_INTEGRATION_AUDIO"), "No real Korean audio provided; model integration is opt-in")
class RealSTTIntegrationTests(unittest.TestCase):
    def test_real_korean_audio_to_valid_word_timeline(self):
        config = STTConfig.load(ROOT / "config/stt.yaml")
        audio = Path(os.environ["VOVI_STT_INTEGRATION_AUDIO"]).resolve()
        with TemporaryDirectory(dir=ROOT) as directory:
            output = Path(directory) / "timeline.json"
            preprocess_audio(audio, output, config)
            timeline = Timeline.load(output)
        self.assertTrue(timeline.segments, "No speech detected")
        self.assertTrue(any("가" <= char <= "힣" for s in timeline.segments for char in s.text), "No Korean transcript found")
        self.assertEqual(timeline.metadata["language"], "ko")
        for segment in timeline.segments:
            self.assertTrue(segment.words)
            for word in segment.words:
                self.assertEqual(word.timing_source, "word", "Fallback requires review before claiming word timing passed")
                self.assertEqual(word.visual.color, "#FFFFFF")
                self.assertEqual(word.visual.font_weight, 500)
