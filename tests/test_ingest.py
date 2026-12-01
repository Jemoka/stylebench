import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from stylebench import RepositoryHistory, ingest


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo).decode().strip()


class IngestTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "project"
        self.repo.mkdir()
        git(self.repo, "init", "-q", "-b", "main")
        git(self.repo, "config", "user.email", "test@example.org")
        git(self.repo, "config", "user.name", "test")

    def commit(self, **files):
        for name, source in files.items():
            path = self.repo / name
            if source is None:
                path.unlink()
            else:
                path.write_text(source)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "step", "--allow-empty")
        return git(self.repo, "rev-parse", "HEAD")

    def test_archive_replay(self):
        api = "int target(void);\nint other(void);\n#define use target\n"
        impl = "int target(void){return 1;}\nint other(void){return 2;}\n"
        caller = '#include "api.h"\nint a(void){if (1) return use(); return 0;}\nint b(void){return target();}\n'
        first = self.commit(**{"api.h": api, "impl.c": impl, "main.c": caller})
        self.commit(**{"main.c": caller.replace("if (1)", "if (2)").replace("return target()", "return 1+target()")})
        self.commit(**{"api.h": api.replace("use target", "use other")})
        self.commit(**{"impl.c": "// shifted\n" + impl})
        self.commit(**{"impl.c": impl.replace("return 1", "return 3")})
        self.commit(**{"impl.c": impl})
        self.commit(**{"impl.c": impl.splitlines(keepends=True)[1]})
        self.commit()
        git(self.repo, "switch", "-qc", "side")
        side = self.commit(**{"side.txt": "side\n"})
        git(self.repo, "switch", "-q", "main")
        self.commit(**{"other.txt": "main\n"})
        git(self.repo, "merge", "-q", "--no-ff", "side", "-m", "merge")
        (self.repo / "main.c").write_text("dirty user checkout")
        rows = [r for batch in ingest([self.repo], 1, batch_size=2) for r in batch]
        self.assertEqual([r["commit"] for r in rows], git(self.repo, "rev-list", "--first-parent", "--reverse", "HEAD").splitlines())
        self.assertEqual(rows[-1]["parents"][1], side)
        self.assertEqual(rows[7]["events"], [])
        self.assertEqual((self.repo / "main.c").read_text(), "dirty user checkout")
        self.assertEqual(list(range(len(rows))), [r["seq"] for r in rows])
        self.assertEqual(rows, json.loads(json.dumps(rows)))
        starts = {e["source"]["name"]: e for e in rows[0]["events"] if e["op"] == "present_at_start"}
        self.assertEqual(set(starts), {"a", "b", "target", "other"})
        target = starts["target"]["lineage_id"]
        initial_calls = [e for e in rows[0]["events"] if e["op"] == "reference_add"]
        self.assertEqual([e["target_lineage"] for e in initial_calls], [target, target])
        source = starts["a"]["source"]
        blob = git(self.repo, "cat-file", "blob", source["blob"]).encode()
        self.assertIn(b"if (1) return use();", blob[slice(*source["bytes"])])
        self.assertEqual(starts["target"]["source"]["path"], "impl.c")
        old_callers = {e["enclosing_lineage"] for e in initial_calls}
        revised = [e for e in rows[1]["events"] if e["op"] == "revise"]
        self.assertEqual(old_callers, {e["lineage_id"] for e in revised})
        # Two one-line revised callers, four changed lines (two removed and two added).
        edits = [part for f in rows[1]["files"] for part in f["ranges"]]
        churn = sum(b - a + d - c for a, b, c, d in edits)
        lengths = [git(self.repo, "cat-file", "blob", e["source"]["blob"]).encode()[slice(*e["source"]["bytes"])]
                   for e in revised]
        self.assertEqual(sum(len(code.splitlines()) for code in lengths) / churn, 0.5)
        rebound = [e for e in rows[2]["events"] if e["op"] == "reference_add" and e["written_name"] == "use"]
        self.assertEqual([e["target_lineage"] for e in rebound], [starts["other"]["lineage_id"]])
        actions = [next(e for e in rows[n]["events"] if e.get("lineage_id") == target) for n in (3, 4, 5, 6)]
        self.assertEqual([e["op"] for e in actions], ["relocate", "revise", "revise", "delete"])
        h = starts["target"]["hunk_id"]
        self.assertEqual(actions[0]["hunk_id"], h)
        self.assertEqual(len({h, actions[1]["new_hunk_id"], actions[2]["new_hunk_id"]}), 3)
        self.assertEqual(actions[-1]["hunk_id"], actions[2]["new_hunk_id"])
        second = self.root / "other"
        git(self.root, "clone", "-q", str(self.repo), str(second))
        inputs = [RepositoryHistory.pin(self.repo, name="one", start=first),
                  RepositoryHistory.pin(second, name="two", start=rows[2]["commit"])]
        def collected(workers):
            result = {p.repo: [] for p in inputs}
            for batch in ingest(inputs, workers, batch_size=3):
                self.assertLessEqual(len(batch), 3)
                result[batch[0]["repo"]].extend(batch)
            return result
        one = collected(1)
        self.assertEqual(one, collected(2))
        self.assertEqual(one["two"][0]["commit"], rows[2]["commit"])
        self.assertTrue(one["two"][0]["baseline"])

    def test_ambiguous_match_and_unsupported_files(self):
        self.commit(**{"x.c": "int a(){return 1;}\nint b(){return 1;}\n"})
        self.commit(**{"x.c": "int x(){return 1;}\nint y(){return 1;}\n", "notes": "hi\n"})
        first, last = [r for batch in ingest([self.repo], 2) for r in batch]
        lost = [e for e in last["events"] if e["op"] == "tracking_lost"]
        self.assertEqual([len(e["candidates"]) for e in lost], [2, 2])
        self.assertIn("notes", [f["after"]["path"] for f in last["files"]])
        self.assertEqual(first["parents"], [])
        with self.assertRaises(ValueError):
            list(ingest([self.repo, self.repo], 2))

    def test_move_blob_anchors_and_indirect_call(self):
        self.commit(**{"old.c": "int f(int (*fn)(void)){return fn();}\n"})
        git(self.repo, "mv", "old.c", "new.c")
        self.commit()
        (self.repo / "image.bin").write_bytes(b"\0\xff")
        self.commit()
        rows = [r for batch in ingest([self.repo], 1) for r in batch]
        initial, call = rows[0]["events"]
        self.assertEqual((call["written_name"], call["resolution"]), ("fn", "unresolved"))
        moved, remove, add = rows[1]["events"]
        self.assertEqual((moved["op"], moved["hunk_id"], moved["source"]["path"]),
                         ("relocate", initial["hunk_id"], "new.c"))
        self.assertEqual([remove["source"]["path"], add["source"]["path"]], ["old.c", "new.c"])
        self.assertEqual(rows[2]["events"], [])
        self.assertIsNone(rows[2]["files"][0]["ranges"])
