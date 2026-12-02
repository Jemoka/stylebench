"""Print typography for illustrations in the 5.5-inch report text block."""

import os
from pathlib import Path
import matplotlib as mpl

from plot_style import FIGSIZE_SCALE, figsize

DATA = Path(__file__).resolve().parents[1] / "data"
PREDICTIONS = Path(os.environ.get("STYLEBENCH_PREDICTIONS", DATA))
OUT = Path(os.environ.get("STYLEBENCH_OUTPUT", DATA.parent / "results"))
OUT.mkdir(parents=True, exist_ok=True)
# Ship a serif font with Matplotlib so a clean laptop does not need a TeX installation.
mpl.rcParams.update(
    {"text.usetex": False, "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"}
)

TEXT_WIDTH_IN = 5.5
TEXT_PT = 10


def paper_size(height, width=TEXT_WIDTH_IN):
    """Return the physical dimensions used by the paper at final print width."""
    return figsize((width / FIGSIZE_SCALE, height / FIGSIZE_SCALE))
