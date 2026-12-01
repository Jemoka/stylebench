"""Index C definitions and written call names in immutable first-parent Git blobs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import zlib

from tree_sitter import Language, Parser, Query, QueryCursor
import tree_sitter_c


class BlobIndex:
    def __init__(self, repo):
        grammar = Language(tree_sitter_c.language())
        self.parser = Parser(grammar)
        self.definitions = Query(grammar, "(function_definition) @definition")
        self.calls = Query(grammar, "(call_expression function: (identifier) @call)")
        self.git = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __call__(self, oid):
        self.git.stdin.write(oid.encode() + b"\n")
        self.git.stdin.flush()
        header = self.git.stdout.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Cannot read blob {oid}")
        raw = self.git.stdout.read(int(header[2]))
        assert self.git.stdout.read(1) == b"\n"
        root = self.parser.parse(raw).root_node
        result = []
        for node in QueryCursor(self.definitions).captures(root).get("definition", []):
            decl = node.child_by_field_name("declarator")
            while decl is not None and decl.type != "identifier":
                decl = decl.child_by_field_name("declarator")
            if decl is None:
                continue
            body = node.child_by_field_name("body")
            if body is None:
                continue
            called = QueryCursor(self.calls).captures(body).get("call", [])
            signature = raw[node.start_byte:body.start_byte]
            digest = hashlib.blake2b(raw[node.start_byte:node.end_byte], digest_size=12).hexdigest()
            result.append([decl.text.decode(errors="replace"), node.start_byte, node.end_byte, digest,
                           int(bool(re.search(rb"\bstatic\b", signature))),
                           sorted({c.text.decode(errors="replace") for c in called})])
        result.sort(key=lambda r: r[1])
        return oid, zlib.compress(json.dumps(result, separators=(",", ":")).encode(), level=1)


@lru_cache(maxsize=1)
def reader(repo):
    return BlobIndex(repo)


def parse_blob(job):
    repo, oid = job
    return reader(repo)(oid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("changes", type=Path)
    p.add_argument("database", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    oids = set()
    for line in args.changes.open():
        if line.startswith(":"):
            header, path = line.rstrip("\n").split("\t", 1)
            if path.endswith((".c", ".h")):
                oids.update(header.split()[2:4])
    oids.discard("0" * 40)
    db = sqlite3.connect(args.database)
    db.execute("create table if not exists blobs (oid text primary key, data blob not null)")
    oids.difference_update(row[0] for row in db.execute("select oid from blobs"))
    jobs = [(str(args.repo), oid) for oid in sorted(oids)]
    print(f"Parsing {len(jobs)} Git blobs", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, record in enumerate(pool.map(parse_blob, jobs, chunksize=20), 1):
            db.execute("insert into blobs values (?, ?)", record)
            if i % 1000 == 0:
                db.commit()
                print(f"{i}/{len(jobs)}", flush=True)
    db.commit()
