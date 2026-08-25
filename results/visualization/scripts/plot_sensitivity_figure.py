from __future__ import annotations

import sys
from pathlib import Path


OCCN_ROOT = Path(__file__).resolve().parents[3]
PAPER_SCRIPT_DIR = OCCN_ROOT / "mypaper" / "experiment_assets" / "scripts"
sys.path.insert(0, str(PAPER_SCRIPT_DIR))

from plot_sensitivity_figure import main  # noqa: E402


if __name__ == "__main__":
    main()
