"""Measure exposure to calls while code hunks survive unchanged."""

import os
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from itertools import chain, count
from operator import attrgetter
from pathlib import Path

from tqdm import tqdm as progress_bar

from stylebench.ast import Hunk, Scope, Survival
from stylebench.diff import Diff
from stylebench.lsp import get
from stylebench.parse import HunkGranularity, parse
from stylebench.utils import EXT_TO_LANGUAGE, resolve_revision


def survival(hunks: list[Hunk] | None, start_revision: str, end_revision: str,
             repo: os.PathLike | str | None = None, lang: str = "c", *, tqdm: bool = False,
             granularity: HunkGranularity = "syntax") -> Iterator[Survival]:
    """Count referring commits for each hunk in one first-parent history walk.

    Tracking begins at the first successful repin in the inclusive window.
    After that, a failed repin or a changed enclosing unit ends that lifetime.
    Neither the first sighting nor the death commit earns a tick.

    Args:
        hunks: Pinned callees to look for, or None to discover changed function
            and method hunks as each commit is visited.
        start_revision: First snapshot to inspect, even if some hunks are absent.
        end_revision: Last snapshot to inspect.
        repo: Source repository. Required when discovering hunks.
        lang: Language provider to use, either "c" or "python".
        tqdm: Display progress in commits processed.
        granularity: Use "function" to map changed lines to whole definitions
            when discovering versions or identifying changed callers. The
            default "syntax" uses the diff's enclosing syntax units.

    Yields:
        One record per observed hunk, at its death commit or at the end of
        the window with end=None. Ties within each group follow input order.
        Hunks absent throughout the window are omitted.

    Raises:
        ValueError: A hunk belongs to another repository or language, or the
            start is outside the end revision's first-parent history.
        subprocess.CalledProcessError: Git could not resolve or read a revision.
    """
    discover = hunks is None
    if discover and repo is None:
        raise ValueError("Supply repo to discover hunks in a history window")
    if hunks == []:
        return
    hunks = hunks or []
    repo = hunks[0].repo if repo is None else Path(repo).resolve()
    extensions = {ext for ext, grammar in EXT_TO_LANGUAGE.items() if grammar.name == lang.lower()}
    for hunk in hunks:
        if hunk.repo != repo:
            raise ValueError(f"Hunk belongs to {hunk.repo}, expected {repo}")
        if Path(hunk.path).suffix not in extensions:
            raise ValueError(f"{hunk.path} is not a {lang} source file")

    start = resolve_revision(repo, start_revision)
    end = resolve_revision(repo, end_revision)
    history = subprocess.check_output(
        ["git", "rev-list", "--first-parent", "--parents", "--reverse", f"{start}..{end}"],
        cwd=repo, text=True,
    ).splitlines()
    if start != end and (not history or history[0].split()[1:2] != [start]):
        raise ValueError("start_revision must be on the first-parent history of end_revision")

    span = attrgetter("path", "start_byte", "end_byte")
    tracking = dict(enumerate(hunks))
    indices = count(len(hunks))
    records: dict[int, Survival] = {}
    commits = [start, *(entry.split()[0] for entry in history)]
    parent = start
    with get(lang, repo) as provider, progress_bar(total=len(commits), unit="commit", disable=not tqdm) as progress:
        for commit in commits:
            # Share each revision comparison across both live and unseen hunks.
            diffs = {}
            surviving = {}
            ended = []
            for i, hunk in list(tracking.items()):
                if hunk.revision not in diffs:
                    diffs[hunk.revision] = Diff(repo, hunk.revision, commit)
                pin = diffs[hunk.revision].repin(hunk)
                if i in records:
                    if pin is None:
                        ended.append(i)
                    else:
                        surviving[i] = pin
                elif pin is not None:
                    records[i] = Survival(hunk=pin, repo=repo, start=commit)
                    tracking[i] = pin
            if surviving or discover:
                changed = {span(h): h for group in parse(commit, repo, granularity=granularity) for h in group
                           if Path(h.path).suffix in extensions}
            if surviving:
                before = (h for group in parse(parent, repo, base_revision=commit, granularity=granularity) for h in group)
                enclosing = defaultdict(list)
                for unit in chain(changed.values(), before):
                    enclosing[unit.revision, unit.path].append(unit)
                for i, pin in list(surviving.items()):
                    previous = tracking[i]
                    if (any(pin in unit for unit in enclosing.get((commit, pin.path), ()))
                            or any(previous in unit for unit in enclosing.get((parent, previous.path), ()))):
                        ended.append(i)
                        del surviving[i]
                    else:
                        tracking[i] = pin
                wanted = {span(pin) for pin in surviving.values() if pin.scope in (Scope.FUNCTION, Scope.METHOD)}
                called = set()
                for caller in changed.values():
                    if called == wanted:
                        break
                    called.update(wanted.intersection(map(span, provider.provide(caller))))
                for i, pin in surviving.items():
                    if span(pin) in called:
                        records[i].number += 1

            if discover:
                # A new version enters after this commit's calls have been counted.
                for hunk in changed.values():
                    if hunk.scope in (Scope.FUNCTION, Scope.METHOD):
                        i = next(indices)
                        tracking[i] = hunk
                        records[i] = Survival(hunk=hunk, repo=repo, start=commit)

            progress.update()
            for i in sorted(ended):
                record = records.pop(i)
                record.end = commit
                del tracking[i]
                yield record
            if not discover and not tracking:
                break
            parent = commit

    for i in sorted(records):
        yield records[i]
