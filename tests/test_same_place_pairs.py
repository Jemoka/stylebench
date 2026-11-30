import unittest

from stylebench.analysis.same_place_pairs import SamePlacePairs


class SamePlacePairsTest(unittest.TestCase):
    def test_excludes_censored_versions_before_pairing_and_keeps_only_strict_orders(self):
        rows = [dict(path="x.c", name="f", ticks=n, observed_change=event)
                for n, event in [(3, True), (4, False), (3, True), (3, False), (5, True)]]
        rows.extend([dict(rows[0], name="g"), dict(rows[0], path="y.c")])
        pairs = SamePlacePairs(rows)
        self.assertEqual(list(zip(pairs.winner, pairs.loser)), [(2, 0), (2, 1)])
        self.assertEqual(pairs.counts["exact_ties"], 1)
        self.assertEqual(pairs.counts["censored_excluded"], 2)
        self.assertEqual(pairs.counts["paired_regions"], 1)
