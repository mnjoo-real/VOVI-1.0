import unittest

from Ahn.sensevoice import words_from_sensevoice

TOKENS = ['조', '금', '만', ' 생각을', ' 하면서', ' 살', '면', ' 훨씬', ' 편', '할', ' 거', '야', '.']
STAMPS = [0.84, 0.96, 1.14, 1.38, 2.04, 2.28, 2.46, 2.76, 3.12, 3.30, 3.48, 3.60, 4.56]


class WordsTests(unittest.TestCase):
    def test_grouping_and_provisional_ends(self):
        words = words_from_sensevoice(TOKENS, STAMPS, 4.608)
        self.assertEqual([w["text"] for w in words],
                         ["조금만", "생각을", "하면서", "살면", "훨씬", "편할", "거야."])
        self.assertAlmostEqual(words[0]["start"], 0.84)
        self.assertAlmostEqual(words[0]["end"], 1.34)   # 1.14 + 0.2, before next start 1.38
        self.assertAlmostEqual(words[1]["end"], 1.98)   # 1.38 + 0.2*3 syllables
        self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(words, words[1:])))
        self.assertLessEqual(words[-1]["end"], 4.608)
        self.assertTrue(all(w["units"] == [] for w in words))  # never claims syllable alignment

    def test_mismatched_lengths_and_empty(self):
        self.assertEqual(words_from_sensevoice(['가'], [], 1.0), [])
        self.assertEqual(words_from_sensevoice([], [], 1.0), [])


if __name__ == "__main__":
    unittest.main()
