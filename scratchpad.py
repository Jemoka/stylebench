from stylebench.parse import parse
from stylebench.lsp import get

REPO = "./data/repos/FFmpeg/"
SRC_REVISION = "75ef6d14da"

parsed = parse(
    revision=SRC_REVISION,
    repo=REPO
)

with get("c", REPO) as provider:
    targets = provider.provide(parsed[0][1], revision="75ef6d14da")
usc
