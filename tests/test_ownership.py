import unittest

from stylebench.analysis.ownership import OwnershipHistory


class OwnershipHistoryTest(unittest.TestCase):
    def test_shared_commit_counts_once_across_callers_and_files(self):
        history = OwnershipHistory()
        target = ("file.c", "target")
        callers = [("file.c", "first"), ("other.c", "second")]
        self.assertEqual(history.describe(1, target, callers, "a"), [0.] * 19)
        history.advance(1, [target, *callers], "a")
        history.advance(2, [callers[0]], "b")
        values = history.describe(3, target, callers, "a")
        self.assertEqual((values[3], values[8], values[13]), (1., .5, .5))
        self.assertEqual(values[-4:], [.5, .5, 1., .5])
        with self.assertRaises(ValueError):
            history.describe(2, target, callers, "a")

    def test_authorship_features_are_invariant_to_renaming_people(self):
        site = ("f.c", "function")
        profiles = []
        for author, other in [("a", "b"), ("c", "d")]:
            history = OwnershipHistory(window=1)
            history.advance(1, [site], author)
            history.advance(2, [site], other)
            profiles.append(history.describe(3, site, [], author))
        self.assertEqual(profiles[0], profiles[1])
        self.assertEqual(profiles[0][3], 0.)
