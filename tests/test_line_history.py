import unittest
from stylebench.analysis.line_history import LineHistory, age_summary


class LineHistoryTest(unittest.TestCase):
    def test_inherited_origins_and_next_edit(self):
        h = LineHistory()
        h.advance("f", 2, None, b"A\nB")
        h.advance("f", 5, b"A\nB", b"A\nC")
        out = h.advance("f", 9, b"A\nC", b"A\nD")
        self.assertEqual(h.snapshots["f"].origins, [None, (9,2)])
        self.assertEqual(out[6:9], [1.,0.,1.])
        self.assertEqual(out[9:16], age_summary([(5,1)],9,2))
        self.assertEqual(out[16:], age_summary([None],9,2))

    def test_break_and_insertion(self):
        h = LineHistory()
        h.advance("f",1,b"A",b"B")
        out = h.advance("f",3,b"X\nY",b"X\nZ\nY")
        self.assertFalse(out[0])
        self.assertEqual(h.snapshots["f"].origins,[None,(3,0),None])
        h.advance("f",4,None,b"B")
        self.assertEqual(h.snapshots["f"].origins,[None])
        with self.assertRaises(ValueError):
            h.advance("f",4,b"B",b"C")
