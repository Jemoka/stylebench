import unittest
from stylebench.analysis.exposure_history import ExposureHistory


class ExposureTest(unittest.TestCase):
    def test_same_commit_is_counted_once_and_replay_is_ordered(self):
        hist = ExposureHistory()
        target, caller = ("a.c", "f"), ("b.c", "g")
        hist.advance(1, [target, caller, caller], [])
        hist.advance(2, [caller], [target, target])
        first = hist.describe(target, [caller, caller])
        self.assertEqual(first[:7], [1, 1, 1, 1, 1, 0., 0.])
        hist.advance(9, [target], [])
        self.assertEqual(first[:3], [1, 1, 1])
        with self.assertRaises(ValueError):
            hist.advance(9, [], [])
