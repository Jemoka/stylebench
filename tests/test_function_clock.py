import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from stylebench.analysis.clock_trace import CommitHistory, VersionTrace, replay
from stylebench.analysis.revision import RevisionVerifier
from stylebench.analysis.featurize import Featurizer
from stylebench.analysis.featurize.featurizers import CFunctionSource, DirectCallerCount, FileChurn
from stylebench.lsp.c import CUsageProvider
from stylebench.parse import parse
from stylebench.survival import survival


class FunctionClockTest(unittest.TestCase):
    def test_distinct_callers_ticks_and_endpoints(self):
        with TemporaryDirectory() as folder:
            repo = Path(folder).resolve()

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

            def commit(source):
                (repo / "example.c").write_bytes(b"/* legacy byte: \xe4 */\n" + source.encode())
                git("add", ".")
                git("commit", "-qm", "snapshot")
                return git("rev-parse", "HEAD")

            git("init", "-q")
            git("config", "user.email", "fixture@localhost")
            git("config", "user.name", "fixture")
            git("commit", "--allow-empty", "-qm", "base")
            source = """int target(void) {
    return 1;
}
int a(void) {
    return target() + target();
}
int b(void) {
    return target();
}
"""
            start = commit(source)
            caller_commits = []
            source = source.replace("return target()", "return 1 + target()")
            caller_commits.append(commit(source))
            source = source.replace("return 1 + target()", "return 2 + target()")
            caller_commits.append(commit(source))
            source = source.replace("return 2 + target()", "return 3 + target()")
            caller_commits.append(commit(source))
            end = commit(source.replace("return 1;", "return 4;"))
            self.assertEqual([hunk.code for group in parse(end, repo) for hunk in group], ["return 4;"])
            functions = [hunk.code for group in parse(end, repo, granularity="function") for hunk in group]
            self.assertEqual(functions, ["int target(void) {\n    return 4;\n}"])
            records = list(survival(None, start, end, repo, granularity="function"))
            original, revised = [r for r in records if r.hunk.code.startswith("int target")]
            self.assertEqual((original.start, original.number, original.end), (start, 3, end))
            self.assertEqual((revised.start, revised.number, revised.end), (end, 0, None))
            history = CommitHistory(repo, start, end)
            archived = dict(start=start, end=end, cutoff=end, byte=original.hunk.start_byte,
                            path=original.hunk.path, code=original.hunk.code)
            trace = VersionTrace(archived, repo, history)
            replay(repo, history, [trace])
            self.assertEqual(trace.ticks, caller_commits)
            verify = RevisionVerifier()
            self.assertTrue(verify(original.hunk, end))
            self.assertFalse(verify(original.hunk, git("rev-parse", end + "^")))
            removed = commit("int different(void) { return 7; }")
            self.assertFalse(verify(revised.hunk, removed))
            with CUsageProvider(repo) as provider:
                featurize = Featurizer(DirectCallerCount(provider), FileChurn(), CFunctionSource())
                data = featurize(original.hunk)
                self.assertEqual(featurize.batch([original.hunk]), [data])
                self.assertEqual(list(featurize.iter_batches(iter([original.hunk] * 3), 2)), [[data, data], [data]])
            self.assertEqual(data["callers"], 2)
            self.assertEqual(data["churn"], 0)
            self.assertEqual((data["source"]["lines"], data["source"]["complexity"]), (3, 1))
            with self.assertRaisesRegex(ValueError, "Feature names must be unique"):
                Featurizer(FileChurn(), FileChurn())
