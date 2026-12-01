"""Assemble deterministic, parent-aware source text from a pinned hunk."""
from difflib import SequenceMatcher
from pathlib import Path
import re

from stylebench.context import related
from stylebench.context.source import ancestor, file_at, name_of, source_at, text, transitions

# Record separator delimits sections; source bytes containing it remain printable.
SEPARATOR = "\x1e"


def section(label, lines):
    return label + "\n" + "\n".join(lines).replace(SEPARATOR, "\\x1e")


def digest(hunk, level):
    if type(level) is not int or level not in (0,1,2):
        raise ValueError("digest level must be 0, 1 or 2")
    file = file_at(hunk.repo,hunk.revision,hunk.path)
    if file.source[hunk.start_byte:hunk.end_byte] != hunk.code.encode(errors="surrogateescape"):
        raise ValueError("Hunk bytes do not match the pinned Git blob")
    node = file.root.named_descendant_for_byte_range(hunk.start_byte,hunk.end_byte)
    fn = ancestor(node, {"function_definition"})
    identity = [hunk.path]
    if fn is None:
        return SEPARATOR.join([section("path",identity),section("function",[text(file.source[hunk.start_byte:hunk.end_byte])])])
    scope = ancestor(fn.parent,{"class_definition","class_specifier"})
    if scope:
        identity.append(text(name_of(scope)))
    current = text(fn.text).split("\n")
    signature = text(file.source[fn.start_byte:fn.child_by_field_name("body").start_byte]).rstrip()
    path = section("path",identity)
    base = SEPARATOR.join([path,section("function",current)])
    if level == 0:
        return base
    change = transitions(hunk.repo,hunk.revision).get(hunk.path)
    if not change or change[1].strip(b"0")==b"":
        return base
    oldfile = source_at(hunk.repo,change[1],Path(change[0]).suffix)
    candidates = oldfile.definitions.get(name_of(fn),[])
    if scope:
        candidates = [c for c in candidates if (s:=ancestor(c.parent,{scope.type})) and name_of(s)==name_of(scope)]
    if len(candidates)!=1:
        return base
    old = candidates[0]
    previous = text(old.text).split("\n")
    removed, added = set(), set()
    for tag,i,j,k,l in SequenceMatcher(None,previous,current,autojunk=False).get_opcodes():
        if tag != "equal":
            removed.update(range(i,j))
            added.update(range(k,l))
    if not removed and not added:
        return base
    # Changed signature lines belong to the edit. Reserve other header lines
    # once, leaving the suffix of a one-line definition for the body.
    header = signature.split("\n")
    header_lines = {i for i in range(len(header)) if i not in added}
    sections = [path]
    if header_lines:
        sections.append(section("signature",[header[i] for i in sorted(header_lines)]))
    if removed:
        sections.append(section("before edit",[previous[i] for i in sorted(removed)]))
    if added:
        sections.append(section("after edit",[current[i] for i in sorted(added)]))
    shown = set(added)
    for label,unit,body,changed,lines in (("parent guard",oldfile,old,removed,previous),
                                          ("entry guard",file,fn,added,current)):
        start = body.start_point.row
        guards = {g-start for i in changed for g in unit.context_lines(start+i,body)} - changed
        if unit is file:
            guards -= header_lines
        if guards:
            sections.append(section(label,[lines[g] for g in sorted(guards)]))
            if unit is file:
                shown.update(guards)
    if level == 2:
        previous_sig = text(oldfile.source[old.start_byte:old.child_by_field_name("body").start_byte]).rstrip()
        old_tokens = re.findall(r"\w+|[^\w\s]", " ".join(previous[i] for i in sorted(removed)))
        new_tokens = re.findall(r"\w+|[^\w\s]", " ".join(current[i] for i in sorted(added)))
        changed_names = {token.encode() for tag,_,_,i,j in SequenceMatcher(None,old_tokens,new_tokens,autojunk=False).get_opcodes()
                         if tag!="equal" for token in new_tokens[i:j] if token.isidentifier()}
        extra = related.excerpts(hunk,file,fn,{fn.start_point.row+i for i in added},signature!=previous_sig,changed_names)
        if extra:
            sections.append(section("related",extra))
    remaining = []
    for i,line in enumerate(current):
        if i in shown:
            continue
        if i in header_lines:
            line = line[len(header[i]):]
            if not line.strip():
                continue
        remaining.append(line)
    sections.append(section("function",remaining))
    return SEPARATOR.join(sections)
