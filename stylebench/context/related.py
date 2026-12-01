"""Follow changed calls and changed interfaces in the entry snapshot."""
import atexit
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path, PurePosixPath

from stylebench.context.source import ancestor, file_at, git, name_of, text
from stylebench.lsp.c import CUsageProvider


@lru_cache(maxsize=4)
def resolver(repo):
    provider = CUsageProvider(repo)
    atexit.register(provider.close)
    return provider


@lru_cache(maxsize=16)
def headers(repo, revision):
    return set(os.fsdecode(p) for p in git(repo, "ls-tree", "-rz", "--name-only", revision, "--")
               .split(b"\0") if p.endswith(b".h"))


def excerpts(hunk, file, fn, changed, interface, changed_names):
    """Return bounded excerpts, preferring uses of a modified interface."""
    if Path(hunk.path).suffix not in (".h", ".c"):
        return []
    name = name_of(fn)
    if not name:
        return []
    found = []
    declarator = fn.child_by_field_name("declarator")
    while declarator and declarator.type != "function_declarator":
        declarator = declarator.child_by_field_name("declarator")
    params = declarator.child_by_field_name("parameters") if declarator else None
    slots = [i for i,p in enumerate(params.named_children) if name_of(p) in changed_names] if params else []
    if interface or slots:
        arguments_seen = set()
        static = b"static" in fn.text[:fn.child_by_field_name("body").start_byte-fn.start_byte].split()
        paths = [hunk.path]
        if not static:
            matches = subprocess.run(["git","grep","--threads=1","-z","-l","-w","-F","-e",
                                      os.fsdecode(name),hunk.revision,"--","*.c","*.h"],
                                     cwd=hunk.repo, capture_output=True)
            if matches.returncode not in (0,1):
                matches.check_returncode()
            paths.extend(sorted({os.fsdecode(p.split(b":",1)[1]) for p in matches.stdout.split(b"\0") if p} - {hunk.path}))
        for path in paths[:10]:
            unit = file if path == hunk.path else file_at(hunk.repo,hunk.revision,path)
            for site in unit.calls:
                if site.text != name or (path == hunk.path and fn.start_byte <= site.start_byte < fn.end_byte):
                    continue
                caller = ancestor(site, {"function_definition"})
                if caller is None:
                    continue
                args = site.parent.child_by_field_name("arguments")
                values = tuple(args.named_children[i].text for i in slots if args and i<len(args.named_children))
                if values and values in arguments_seen:
                    continue
                # A file-local unique definition binds unshadowed bare direct calls.
                # Additional occurrences of its name in the caller can be declarations
                # or macros; resolve those and all external uses with clangd.
                lexical = (static and path==hunk.path and len(unit.definitions.get(name,[]))==1
                           and re.search(rb"#\s*define\s+"+re.escape(name)+rb"\b",unit.source) is None
                           and len(re.findall(rb"\b"+re.escape(name)+rb"\b",caller.text))
                           == sum(c.text==name and caller.start_byte<=c.start_byte<caller.end_byte for c in unit.calls))

                pin = hunk.model_copy(update=dict(path=path, start_byte=site.start_byte,
                                                 end_byte=site.end_byte, code=text(site.text)))
                if not lexical and not any((dest.path,dest.start_byte)==(hunk.path,fn.start_byte)
                           for dest in resolver(hunk.repo).provide(pin)):
                    continue
                arguments_seen.add(values)
                statement = ancestor(site, {"return_statement","expression_statement","declaration",
                                            "if_statement","while_statement","for_statement"}) or site.parent
                lines = unit.context_lines(site.start_point.row, caller)
                lines.update(range(statement.start_point.row,min(statement.end_point.row+1,statement.start_point.row+6)))
                found.append(path + " " + text(name_of(caller)) + "\n" +
                             "\n".join(text(unit.lines[i]) for i in sorted(lines)))
                if len(found) >= 2:
                    return found
    wanted = list(dict.fromkeys(site.text for site in file.calls if fn.start_byte <= site.start_byte < fn.end_byte
                                and any(i in changed for i in range(site.parent.start_point.row,site.parent.end_point.row+1))
                                and site.text != name))
    if not wanted:
        return found
    units = [(hunk.path,file)]
    for call in wanted:
        definitions = file.definitions.get(call,[])
        if len(definitions)==1:
            found.append(hunk.path+"\n"+text(definitions[0].text[:1600]))
            return found
    available = headers(hunk.repo,hunk.revision)
    for include in re.findall(rb'^\s*#\s*include\s*"([^"\n]+)"',file.source,re.M):
        relative = os.path.normpath(str(PurePosixPath(hunk.path).parent/os.fsdecode(include)))
        path = next((p for p in (relative,os.fsdecode(include)) if p in available),None)
        if path:
            units.append((path,file_at(hunk.repo,hunk.revision,path)))
    for path,unit in units:
        for call in wanted:
            pattern = rb'\b'+re.escape(call)+rb'\s*\('
            for match in re.finditer(pattern,unit.source):
                node = unit.root.named_descendant_for_byte_range(match.start(),match.start()+len(call))
                decl = ancestor(node,{"function_declarator"})
                owner = ancestor(decl,{"declaration","function_definition"}) if decl else None
                if owner and name_of(owner)==call:
                    found.append(path+"\n"+text(owner.text[:1600]))
                    return found
    return found
