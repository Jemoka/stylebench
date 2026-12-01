"""Visit repository-local function definitions and calls in reverse sibling order."""
import ctypes
import os
from pathlib import Path

from clang.cindex import Cursor, CursorKind, File, c_object_p, conf


def iter_reference_cursors(unit, workspace):
    """Yield the cursors used by the call resolver, in the same order on either backend."""
    if _collect is not None:
        yield from _collect_native_cursors(unit, workspace)
        return
    pending = list(unit.cursor.get_children())
    while pending:
        cursor = pending.pop()
        source = cursor.location.file
        if source is None or not Path(source.name).is_relative_to(workspace):
            continue
        if cursor.kind == CursorKind.CALL_EXPR or (
            cursor.kind == CursorKind.FUNCTION_DECL and cursor.is_definition()
        ):
            yield cursor
        pending.extend(cursor.get_children())


_CheckFile = ctypes.CFUNCTYPE(ctypes.c_int, c_object_p)
_KeepCursor = ctypes.CFUNCTYPE(ctypes.c_int, Cursor)
_collect = None
_library_path = os.environ.get("STYLEBENCH_CLANG_CURSORS")
if _library_path:
    _collect = ctypes.CDLL(_library_path).collect_reference_cursors
    _collect.argtypes = [Cursor, _CheckFile, _KeepCursor] + [ctypes.c_void_p] * 4
    _collect.restype = ctypes.c_int


def _collect_native_cursors(unit, workspace):
    """Walk with the current libclang's own function pointers and keep its translation unit alive."""
    matches, errors = [], []

    @_CheckFile
    def check_file(pointer):
        try:
            return int(Path(File(pointer).name).is_relative_to(workspace))
        except BaseException as error:
            errors.append(error)
            return -1

    @_KeepCursor
    def keep_cursor(cursor):
        try:
            cursor._tu = unit
            matches.append(cursor)
            return 1
        except BaseException as error:
            errors.append(error)
            return 0

    status = _collect(unit.cursor, check_file, keep_cursor, conf.lib.clang_visitChildren,
                      conf.lib.clang_getCursorLocation, conf.lib.clang_getInstantiationLocation,
                      conf.lib.clang_isCursorDefinition)
    if errors:
        raise errors[0]
    if status:
        raise RuntimeError("Native Clang cursor traversal failed")
    return matches
