import json
from pathlib import Path
import unittest
import wave
from backend.schemas import Timeline
SAMPLE=Path(__file__).resolve().parents[1]/"data/samples/sample_timeline.json"
class SchemaTests(unittest.TestCase):
    def setUp(self): self.data=json.loads(SAMPLE.read_text(encoding="utf-8"))
    def test_sample(self):
        timeline=Timeline.load(SAMPLE)
        self.assertEqual(len(timeline.segments),3)
        with wave.open(str(SAMPLE.parent/timeline.audio.src)) as audio:
            self.assertEqual(audio.getnframes()/audio.getframerate(),timeline.audio.duration)
    def test_invalid_timing(self):
        self.data["segments"][0]["words"][0]["end"]=0
        with self.assertRaisesRegex(ValueError,"end >= start"): Timeline.from_dict(self.data)
    def test_segment_timing(self):
        self.data["segments"][0]["end"]=0
        with self.assertRaises(ValueError): Timeline.from_dict(self.data)
    def test_bounds(self):
        self.data["segments"][0]["words"][0]["end"]=10
        with self.assertRaises(ValueError): Timeline.from_dict(self.data)
    def test_transcript(self):
        self.data["segments"][0]["text"]="different"
        with self.assertRaises(ValueError): Timeline.from_dict(self.data)
    def test_optional_units(self):
        del self.data["segments"][0]["words"][0]["units"]
        self.assertEqual(Timeline.from_dict(self.data).segments[0].words[0].units,[])
    def test_malformed(self):
        with self.assertRaisesRegex(ValueError,"Malformed timeline"): Timeline.from_dict({})
