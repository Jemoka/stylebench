"""Exercise the judge's normal CLI without an API call or study votes."""

import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch


class JudgeTest(unittest.TestCase):
    def test_cached_binary_forecast_and_heldout_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "blobs").mkdir()
            sides = []
            for body in (b"old\n", b"new\n"):
                oid = hashlib.sha1(b"blob 4\0" + body).hexdigest()
                (root / "blobs" / (oid + ".gz")).write_bytes(gzip.compress(body))
                sides.append(
                    dict(
                        blob=oid,
                        path="f.c",
                        symbol="f",
                        start_line=1,
                        end_line=1,
                        repository="repo",
                    )
                )
            pairs = [
                dict(key=f"v|repo|{split}|1|f", split=split, sides=sides)
                for split in ("dev", "test")
            ]
            config = dict(
                model="gpt-6.2-sol",
                reasoning_effort="high",
                question="Quality?",
                system="Judge",
                max_output_tokens=8192,
            )
            for field, name, content in (
                ("population", "population.jsonl", "\n".join(map(json.dumps, pairs))),
                (
                    "sample",
                    "human-sample.json",
                    json.dumps({"pair_keys": [row["key"] for row in pairs]}),
                ),
            ):
                (root / name).write_text(content)
                config[field + "_sha256"] = hashlib.sha256(content.encode()).hexdigest()
            (root / "judge.json").write_text(json.dumps(config))
            forecast_db, vote_db = root / "predictions.sqlite3", root / "votes.sqlite3"
            with contextlib.closing(sqlite3.connect(vote_db)) as db, db:
                db.execute("CREATE TABLE study_pairs(pair_key,split,left_id,right_id)")
                db.execute("CREATE TABLE judgments(left_id,right_id,reviewer,response)")
                for row in pairs:
                    split = row["split"]
                    db.execute(
                        "INSERT INTO study_pairs VALUES(?,?,?,?)",
                        (row["key"], split, split, "right"),
                    )
                    db.executemany(
                        "INSERT INTO judgments VALUES(?,?,?,?)",
                        [(split, "right", "u", "yes"), (split, "right", "v", "skip")],
                    )
            replies = []
            for value in ("invalid", '{"p_improved":0.8}', '{"p_improved":0.9}'):
                replies.append(
                    io.BytesIO(
                        json.dumps(
                            dict(
                                status="completed",
                                model="pinned",
                                reasoning={"effort": "high"},
                                id="id",
                                output=[
                                    dict(
                                        type="message",
                                        content=[dict(type="output_text", text=value)],
                                    )
                                ],
                            )
                        ).encode()
                    )
                )
            with (
                patch.dict(os.environ, OPENAI_API_KEY="fixture"),
                patch("urllib.request.urlopen", side_effect=replies) as send,
            ):
                for split in ("dev", "test", "dev"):
                    with (
                        patch.object(
                            sys,
                            "argv",
                            [
                                "judge",
                                "forecast",
                                "--config",
                                str(root),
                                "--source",
                                str(root),
                                "--split",
                                split,
                                "--forecasts",
                                str(forecast_db),
                            ],
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        runpy.run_module("stylebench.judge", run_name="__main__")
                self.assertEqual(send.call_count, 3)
                a, b, c = [
                    json.loads(call.args[0].data) for call in send.call_args_list
                ]
                self.assertEqual(a, b)
                self.assertEqual(c["reasoning"], {"effort": "high"})
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "judge",
                        "score",
                        "--config",
                        str(root),
                        "--split",
                        "test",
                        "--forecasts",
                        str(forecast_db),
                        "--votes",
                        str(vote_db),
                    ],
                ),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                runpy.run_module("stylebench.judge", run_name="__main__")
            result = json.loads(output.getvalue())
            self.assertEqual(result["votes"]["skip"], 1)
            self.assertEqual(result["constant_p_improved"], 0.75)
            self.assertAlmostEqual(result["judge_accuracy"], 1)
            self.assertGreater(result["gain_nats"], 0)
