"""Independent constructors for the archive's wire-format IDs and source anchors."""
import hashlib
import json


def identity(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def anchor(file, start, end):
    return dict(path=file["path"], blob=file["oid"], bytes=[start, end], language="c")
