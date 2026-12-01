"""Log the exact point at which past caller clocks can enter an entry feature."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import zlib

from stylebench.analysis.history.caller_clock import CallerClock


class CallerHistoryTest(unittest.TestCase):
    def test_current_edit_closes_before_caller_tick(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.sqlite"
            with sqlite3.connect(path) as db:
                db.execute("create table blobs (oid text primary key, data blob)")
                for oid, target, caller in [("a","t1","c1"),("b","t1","c2"),("c","t2","c3")]:
                    defs = [["target",0,30,target,1,[]],["caller",32,90,caller,1,["target"]]]
                    db.execute("insert into blobs values (?,?)",(oid,zlib.compress(json.dumps(defs).encode())))
            clock = CallerClock(path, trace_ticks=True)
            key = ("x.c", "target")
            clock.advance(1,[("x.c","a")],{},True)
            assert clock.active[key].ticks == 0
            clock.advance(2,[("x.c","b")],{},True)
            assert clock.active[key].ticks == 1
            self.assertEqual(clock.tick_callers[key], {("x.c", "caller")})
            features,ended=clock.advance(3,[("x.c","c")],{"x.c":{0:0}},True)
            self.assertEqual(dict(ended)[key].ticks,1)
            self.assertNotIn(key,clock.tick_callers)
            self.assertEqual(clock.active[key].ticks,0)
            self.assertEqual(features["x.c",0][10],1)
            self.assertEqual(clock.history[key].edits,[1,3])
            self.assertEqual(clock.history[key].calls,[1,2,3])
