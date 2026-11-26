import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from stylebench.backtest.features import entry_features
from stylebench.lsp.c import CUsageProvider
from stylebench.survival import survival


class FunctionClockTest(unittest.TestCase):
    def test_distinct_callers_ticks_and_endpoints(self):
        with TemporaryDirectory() as folder:
            repo = Path(folder).resolve()

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

            def commit(source):
                (repo / "example.c").write_text(source)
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
            source = source.replace("return target()", "return 1 + target()")
            commit(source)
            source = source.replace("return 1 + target()", "return 2 + target()")
            commit(source)
            source = source.replace("return 2 + target()", "return 3 + target()")
            commit(source)
            end = commit(source.replace("return 1;", "return 4;"))
            records = list(survival(None, start, end, repo, c_functions=True))
            original, revised = [r for r in records if r.hunk.code.startswith("int target")]
            self.assertEqual((original.start, original.number, original.end), (start, 3, end))
            self.assertEqual((revised.start, revised.number, revised.end), (end, 0, None))
            with CUsageProvider(repo) as provider:
                data = entry_features(original.hunk, provider)
            self.assertEqual((data["callers"], data["lines"], data["complexity"]), (2, 3, 1))
