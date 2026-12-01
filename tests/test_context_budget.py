import unittest
from stylebench.analysis.context_budget import ContextBudget


class TestContextBudget(unittest.TestCase):
    def test_long_edit_preserves_the_callers_and_function(self):
        budget=ContextBudget(100,[-1])
        context=budget({"header":[1]*3,"removed":[2]*400,"added":[3]*100,"callers":[4]*60,"function":[5]*90})
        self.assertEqual(len(context),100)
        self.assertTrue(all(token in context for token in range(1,6)))
        self.assertEqual(budget({"header":[1,2],"added":[3]}),[1,2,3])
