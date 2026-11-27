import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Self

from pylsp_jsonrpc.endpoint import Endpoint
from pylsp_jsonrpc.streams import JsonRpcStreamReader, JsonRpcStreamWriter
from tree_sitter import Language, Node, Parser, Query, QueryCursor

from stylebench.ast import Hunk
from stylebench.utils import resolve_revision


class UsageProvider(ABC):
    """Resolve outgoing references in a checkout of the hunk's revision."""

    language_id: str
    command: tuple[str, ...]
    grammar: Language
    calls: Query
    character_columns = False
    stub_suffixes = ()
    _options = {}
    _settings = None

    def __init__(self, path: os.PathLike | str, language: str | None = None):
        """Configure the provider for a local repository.

        Args:
            path: Source repository from which to create the private checkout.
            language: Optional language name to check against this provider.

        Raises:
            FileNotFoundError: The directory is missing or the server executable
                could not be found on PATH.
            NotADirectoryError: The supplied path is not a directory.
            ValueError: The requested language differs from the provider's.
        """
        self.path = Path(path).resolve(strict=True)
        if not self.path.is_dir():
            raise NotADirectoryError(self.path)
        if language is not None and language.lower() != self.language_id:
            raise ValueError(f"{type(self).__name__} supports {self.language_id}, got {language}")
        if shutil.which(self.command[0]) is None:
            raise FileNotFoundError(f"Install {self.command[0]} and put it on PATH to analyze {self.language_id}")
        self._parser = Parser(self.grammar)
        self._opened = None
        self._checkout = None
        self._workspace = self.path
        self._commit = None
        self._process = None
        self._endpoint = None

    def start(self, revision: str = "HEAD") -> None:
        """Start a server at the requested commit, reusing the private checkout.

        Repeated calls for the same commit reuse the running server. Switching
        commits starts a fresh server against the new snapshot.

        Args:
            revision: Git revision to check out. Defaults to HEAD.

        Raises:
            subprocess.CalledProcessError: Git could not resolve, clone, or
                check out the revision.
            TimeoutError: The language server timed out during initialization.
        """
        commit = self._commit if revision == self._commit else resolve_revision(self.path, revision)
        if self._process is not None:
            if self._commit == commit and self._process.poll() is None:
                return
            self._stop_server()
        if self._checkout is None:
            self._checkout = TemporaryDirectory(prefix="stylebench-")
            self._workspace = Path(self._checkout.name).resolve()
            try:
                subprocess.run(
                    ["git", "clone", "--quiet", "--local", "--shared", "--no-checkout",
                     str(self.path), str(self._workspace)], check=True,
                )
            except BaseException:
                self.close()
                raise
        subprocess.run(["git", "switch", "--quiet", "--detach", commit], cwd=self._workspace, check=True)
        self._commit = commit
        self._process = subprocess.Popen(
            self.command, cwd=self._workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        endpoint = Endpoint(
            dict.fromkeys(("textDocument/publishDiagnostics", "$/progress"), lambda params: None),
            JsonRpcStreamWriter(self._process.stdin).write,
        )
        reader = JsonRpcStreamReader(self._process.stdout)
        self._reader = Thread(target=reader.listen, args=(endpoint.consume,), daemon=True)
        self._reader.start()
        try:
            endpoint.request("initialize", {
                "processId": os.getpid(), "rootUri": self._workspace.as_uri(),
                "capabilities": {"general": {"positionEncodings": ["utf-8"]}},
                "initializationOptions": self._options,
            }).result(timeout=30)
            endpoint.notify("initialized", {})
            if settings := self._settings:
                endpoint.notify("workspace/didChangeConfiguration", {"settings": settings})
        except BaseException:
            self.close()
            endpoint.shutdown()
            raise
        self._endpoint = endpoint

    def _stop_server(self) -> None:
        if self._process is None:
            return
        try:
            if self._endpoint is not None and self._process.poll() is None:
                self._endpoint.request("shutdown").result(timeout=5)
                self._endpoint.notify("exit")
                self._process.wait(timeout=5)
        finally:
            if self._process.poll() is None:
                self._process.kill()
            self._process.wait()
            self._reader.join()
            self._process.stdout.close()
            self._process.stdin.close()
            if self._endpoint is not None:
                self._endpoint.shutdown()
            self._endpoint = None
            self._process = None

    def close(self) -> None:
        """Release the server and its temporary checkout.

        Raises:
            TimeoutError: The language server did not acknowledge shutdown in time.
            subprocess.TimeoutExpired: The server acknowledged shutdown but did
                not exit in time.
        """
        try:
            self._stop_server()
        finally:
            if self._checkout is not None:
                self._checkout.cleanup()
                self._checkout = None
                self._workspace = self.path
                self._commit = None

    def __enter__(self) -> Self:
        """Enter a managed session with lazy server startup.

        Returns:
            This provider, ready for calls to start or provide.
        """
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Close the session on leaving the context.

        Args:
            exc_type: Exception type raised inside the context, if any.
            exc: Exception instance raised inside the context, if any.
            traceback: Traceback for that exception, if any.
        """
        self.close()

    @abstractmethod
    def _callee_name(self, expression: Node) -> Node | None:
        """Select the name to look up in a call's function expression."""

    @abstractmethod
    def _function_body(self, name: Node) -> Node | None:
        """Return a definition only when the server points at its declared name."""

    def provide(self, hunk: Hunk, revision: str | None = None) -> list[Hunk]:
        """Return each resolved in-repository function body once, in call-site order.

        Args:
            hunk: Caller whose byte range contains the call sites to inspect.
            revision: Optional lookup revision. Defaults to the hunk's pin. An
                explicit revision requires the caller to survive repinning there.

        Returns:
            Callee hunks pinned to the lookup commit. An empty list means no
            call resolved to a qualifying body.

        Raises:
            ValueError: The hunk belongs to another repository, escapes the
                checkout, or cannot be matched to the source at this revision.
            subprocess.CalledProcessError: Git could not prepare the revision.
            TimeoutError: A language server request timed out.
        """
        if hunk.repo != self.path:
            raise ValueError(f"Hunk belongs to {hunk.repo}, provider belongs to {self.path}")
        self.start(hunk.revision if revision is None else revision)
        if self._commit != hunk.revision:
            pinned = hunk.repin(self._commit)
            if pinned is None:
                raise ValueError(f"Hunk no longer exists unchanged at {revision}:{hunk.path}")
            hunk = pinned
        path = (self._workspace / hunk.path).resolve()
        if not path.is_relative_to(self._workspace):
            raise ValueError(f"Hunk path is outside the checkout: {hunk.path}")
        source = path.read_bytes()
        if source[hunk.start_byte:hunk.end_byte] != hunk.code.encode(errors="surrogateescape"):
            raise ValueError(f"Hunk does not match the checked-out source at {hunk.path}:{hunk.start_byte}")

        document = {"uri": path.as_uri()}
        if self._opened != (self._endpoint, path, source):
            if self._opened and self._opened[0] is self._endpoint:
                self._endpoint.notify("textDocument/didClose", {"textDocument": {"uri": self._opened[1].as_uri()}})
            # Preserve clangd's UTF-8 byte columns when a historical comment contains legacy bytes.
            document_text = source.decode(errors="surrogateescape").encode(errors="replace").decode()
            self._endpoint.notify("textDocument/didOpen", {"textDocument": {
                **document, "languageId": self.language_id, "version": 1, "text": document_text,
            }})
            self._root = self._parser.parse(source).root_node
            self._opened = (self._endpoint, path, source)

        roots = {path: self._root}
        lines = {path: source.split(b"\n")} if self.character_columns else {}
        targets = {}
        cursor = QueryCursor(self.calls)
        cursor.set_byte_range(hunk.start_byte, hunk.end_byte)
        callees = cursor.captures(self._root).get("callee", [])
        for node in sorted(callees, key=lambda node: node.start_byte):
            node = self._callee_name(node)
            if node is None:
                continue
            if not (hunk.start_byte <= node.start_byte and node.end_byte <= hunk.end_byte):
                continue
            row, column = node.start_point
            if self.character_columns:
                column = len(lines[path][row][:column].decode(errors="surrogateescape"))
            locations = self._endpoint.request("textDocument/definition", {
                "textDocument": document, "position": {"line": row, "character": column},
            }).result(timeout=30)
            if isinstance(locations, dict):
                locations = [locations]
            for location in locations or []:
                if not location["uri"].startswith("file:"):
                    continue
                target = Path.from_uri(location["uri"]).resolve()
                if not target.is_relative_to(self._workspace) or target.suffix in self.stub_suffixes:
                    continue
                if target not in roots:
                    target_source = target.read_bytes()
                    roots[target] = self._parser.parse(target_source).root_node
                    if self.character_columns:
                        lines[target] = target_source.split(b"\n")
                start = location["range"]["start"]
                row, column = start["line"], start["character"]
                if self.character_columns:
                    column = len(lines[target][row].decode(errors="surrogateescape")[:column].encode(errors="surrogateescape"))
                point = (row, column)
                name = roots[target].named_descendant_for_point_range(point, point)
                if name is None or name.type != "identifier":
                    continue
                body = self._function_body(name)
                if body is not None:
                    key = (target, body.start_byte, body.end_byte)
                    if key not in targets:
                        targets[key] = Hunk.from_range(body, body.start_byte, body.end_byte,
                                                       str(target.relative_to(self._workspace)), self.path, self._commit)
        return list(targets.values())
