import json
import unittest
import numpy as np

from Ahn import (AhnStyler, LiveConfig, OnlineStyles, estimate_pitch, live_spans, pitch_to_color,
                 to_style_tokens, volume_to_font_weight)
from Ahn.config import RATE
from Ahn.measure import PitchTrack


def flat_track(f0=160.0, seconds=10):
    t = np.arange(0.03, seconds, 0.01)
    return PitchTrack(t, np.full(len(t), f0), np.ones(len(t), dtype=bool))


def syl(text, start, end, status="aligned"):
    return dict(text=text, unit_type="hangul_syllable", start=start, end=end,
                alignment={"status": status})


class MappingTests(unittest.TestCase):
    def test_color_endpoints_interpolation_and_exceptions(self):
        self.assertEqual(pitch_to_color(100, 100, 150, 200), "#83BF9A")
        self.assertEqual(pitch_to_color(200, 100, 150, 200), "#D35634")
        self.assertEqual(pitch_to_color(150, 100, 150, 200), "#FFFFFF")
        self.assertEqual(pitch_to_color(125, 100, 150, 200), "#C1DFCC")  # halfway low->white
        self.assertEqual(pitch_to_color(500, 100, 150, 200), "#D35634")  # clamped
        self.assertEqual(pitch_to_color(None, 100, 150, 200), "#FFFFFF")
        self.assertEqual(pitch_to_color(120, 100, 100, 100), "#FFFFFF")  # min == max

    def test_weight_equal_width_bins_and_fallback(self):
        cases = [(0.0, 300), (0.249, 300), (0.25, 500), (0.499, 500), (0.5, 700),
                 (0.749, 700), (0.75, 900), (1.0, 900), (2.0, 900), (-1.0, 300)]
        for rms, weight in cases:
            self.assertEqual(volume_to_font_weight(rms, 0.0, 1.0), weight, rms)
        self.assertEqual(volume_to_font_weight(None, 0, 1), 500)
        self.assertEqual(volume_to_font_weight(.3, .5, .5), 500)


class StyleTests(unittest.TestCase):
    def warm_styles(self, n=20):
        """History with n constant 0.2 s / 0.1 rms / 150 Hz units and 0.1 s gaps."""
        styles = OnlineStyles(LiveConfig(warmup_units=n))
        for key, value in (("duration", .2), ("rms", .1), ("pitch", 150.), ("gap", .1)):
            styles.history[key].extend([value] * n)
        return styles

    def test_warmup_keeps_color_weight_but_no_markers(self):
        samples = np.full(RATE, .2, dtype="f4")
        words = [dict(text="가나", start=0., end=.6, gap_before=.5, units=[
            syl("가", 0., .2), syl("나", .2, .6)])]
        stats = OnlineStyles(LiveConfig(warmup_units=20)).map(words, samples, flat_track())
        self.assertTrue(stats["warmup"])
        word = words[0]
        self.assertFalse(word["pause"] or word["emphasis"])
        self.assertFalse(any(u["extension"] for u in word["display_units"]))
        self.assertEqual(word["display_units"][0]["font_weight"], 500)  # collapsed range

    def test_extension_strict_threshold_and_silence_floor(self):
        styles = self.warm_styles()
        samples = np.full(RATE, .2, dtype="f4")
        words = [dict(text="가나", start=0., end=.6, gap_before=0., units=[
            syl("가", 0., .2), syl("나", .2, .6)])]
        styles.map(words, samples, flat_track())
        flags = [u["extension"] for u in words[0]["display_units"]]
        self.assertEqual(flags, [False, True])  # .2 == p95 is not exceeded; .4 is
        quiet = np.full(RATE, .005, dtype="f4")
        words = [dict(text="가나", start=0., end=.6, gap_before=0., units=[
            syl("가", 0., .2), syl("나", .2, .6)])]
        self.warm_styles()
        styles.map(words, quiet, flat_track())
        self.assertFalse(words[0]["display_units"][1]["extension"])  # rms .005 <= .008

    def test_emphasis_needs_both_in_same_unit_and_marks_word_once(self):
        styles = self.warm_styles()
        loud = np.zeros(RATE, dtype="f4")
        loud[:3200] = .5   # 0 - 0.2 s loud
        loud[3200:6400] = .05  # 0.2 - 0.4 s quiet (below the .1 history)
        t = np.arange(0.03, 10, 0.01)
        f0 = np.where(t < 0.2, 100., 300.)  # high pitch only in the quiet syllable
        track = PitchTrack(t, f0, np.ones(len(t), dtype=bool))
        word = dict(text="가나", start=0., end=.4, gap_before=0., units=[
            syl("가", 0., .2), syl("나", .2, .4)])
        styles.map([word], loud, track)
        self.assertFalse(word["emphasis"])  # split across syllables
        word2 = dict(text="가나다", start=0., end=.6, gap_before=0., units=[
            syl("가", 0., .2), syl("나", .2, .4), syl("다", .4, .6)])
        both = np.full(RATE, .5, dtype="f4")
        self.warm_styles().map([word2], both, flat_track(300.))
        self.assertTrue(word2["emphasis"])
        spans = live_spans([word2])
        self.assertEqual(sum(s["text"] == "!" for s in spans), 1)

    def test_pause_and_session_clock_gap(self):
        config = LiveConfig(warmup_units=1)
        styler = AhnStyler(config)
        samples = np.full(RATE, .2, dtype="f4")
        a = [dict(text="가", start=0., end=.3, units=[])]
        b = [dict(text="나", start=0., end=.3, units=[])]
        styler.process_utterance(a, samples, origin=0.0, track=flat_track())
        styler.process_utterance(b, samples, origin=1.3, track=flat_track())
        self.assertAlmostEqual(b[0]["gap_before"], 1.0)  # gap continues across utterances
        c = [dict(text="다", start=0., end=.3, units=[])]
        styler.process_utterance(c, samples, origin=1.9, track=flat_track())
        self.assertAlmostEqual(c[0]["gap_before"], .3)
        self.assertFalse(c[0]["pause"])  # .3 < p90 of {1.0, .3}
        self.assertFalse(b[0]["pause"])  # gap equals its own p90: strict '>' is not a pause

    def test_alignment_failure_falls_back_to_whole_word(self):
        samples = np.full(RATE, .2, dtype="f4")
        for broken in (syl("나", .2, .6, "unaligned"), syl("나", .1, .6), syl("나", .2, .9)):
            word = dict(text="가나", start=0., end=.6, gap_before=0., units=[syl("가", 0., .2), broken])
            OnlineStyles().map([word], samples, flat_track())
            self.assertEqual(word["granularity"], "word_fallback")
            unit = word["display_units"][0]
            self.assertEqual(unit["text"], "가나")
            self.assertAlmostEqual(unit["duration"], .3)  # .6 s / 2 syllables

    def test_history_capped_and_json_safe(self):
        styles = OnlineStyles(LiveConfig(warmup_units=1, history_units=3))
        samples = np.full(RATE, .2, dtype="f4")
        words = [dict(text="가", start=i * .1, end=i * .1 + .05, gap_before=np.float64(.2), units=[])
                 for i in range(6)]
        stats = styles.map(words, samples, flat_track())
        self.assertLessEqual(max(stats["counts"].values()), 3)
        json.dumps({"words": words, "statistics": stats}, allow_nan=False, default=float)


class SpanTests(unittest.TestCase):
    def test_marker_order_and_paint_on(self):
        words = [
            dict(text="정말", start=0., end=.5, pause=False, emphasis=False, display_units=[
                dict(text="정", color="#FFFFFF", font_weight=500, extension=True),
                dict(text="말", color="#FFFFFF", font_weight=500)]),
            dict(text="좋아", start=1.0, end=1.4, pause=True, emphasis=True, display_units=[
                dict(text="좋", color="#D35634", font_weight=900),
                dict(text="아", color="#D35634", font_weight=900)])]
        text = "".join(s["text"] for s in live_spans(words))
        self.assertEqual(text, "정~말… 좋아!")
        self.assertEqual("".join(s["text"] for s in live_spans(words, elapsed=0.5)), "정~말")
        self.assertEqual(live_spans(words, "stt")[0]["font_weight"], 500)
        self.assertEqual(live_spans([], partial_text="안녕")[0]["color"], "#FFFFFF")

    def test_oled_tokens_put_pause_before_space(self):
        words = [dict(text="앞", start=0, end=.2, display_units=[dict(text="앞", font_weight=700, extension=True)]),
                 dict(text="뒤", start=1, end=1.2, pause=True, emphasis=True,
                      display_units=[dict(text="뒤", font_weight=900)])]
        tokens = to_style_tokens(words)
        self.assertEqual([t["text"] for t in tokens], ["앞", " ", "뒤"])
        self.assertTrue(tokens[0]["pause"] and tokens[0]["extension"])
        self.assertTrue(tokens[2]["emphasis"])


class PitchTests(unittest.TestCase):
    def test_tone_and_silence(self):
        tone = (np.sin(np.arange(RATE) * 2 * np.pi * 180 / RATE) * .2).astype("f4")
        track = estimate_pitch(tone)
        self.assertGreater(track.voiced.sum(), 80)
        self.assertAlmostEqual(float(np.median(track.f0_hz[track.voiced])), 180, delta=3)
        self.assertEqual(estimate_pitch(np.zeros(RATE, dtype="f4")).voiced.sum(), 0)


if __name__ == "__main__":
    unittest.main()
