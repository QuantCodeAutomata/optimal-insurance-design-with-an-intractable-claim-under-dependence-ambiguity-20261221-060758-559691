"""Writing aggregate result tables and static figures into results/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table (rows are parameter settings, never dates) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False, float_format="%.8g")
    return path


def save_metrics(metrics: dict, name: str) -> Path:
    """Write a flat dictionary of aggregate metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, default=float))
    return path


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Write a static figure to results/<name>.png."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
