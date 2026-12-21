import json
import pandas as pd
from collections.abc import Iterator
from pathlib import Path

from vae.utils import history_to_df


def iter_runs(runs_dir: str | Path) -> Iterator[tuple[Path, dict]]:
    """Yield the dir and identifying info (run, model, beta, seed) of each trained run."""
    for config_path in sorted(Path(runs_dir).glob("*/seed*/config.json")):
        run_dir = config_path.parent
        cfg = json.loads(config_path.read_text())
        yield run_dir, {
            "run": run_dir.parent.name,
            "model": cfg["model"],
            "beta": cfg["model_kwargs"].get("beta", float("nan")), # Only for VAE, else NaN
            "seed": cfg["seed"]
        }


def load_histories(runs_dir: str | Path) -> pd.DataFrame:
    """Load the histories of all runs in long format, one row per run, epoch, split and loss component."""
    return pd.concat([
        history_to_df(json.loads((run_dir / "history.json").read_text())).assign(**info)
        for run_dir, info in iter_runs(runs_dir)
    ], ignore_index=True)


def load_metrics(runs_dir: str | Path) -> pd.DataFrame:
    """Load one row per run with its best epoch, val losses at that epoch and test metrics."""
    rows = []
    for run_dir, info in iter_runs(runs_dir):
        val = json.loads((run_dir / "history.json").read_text())["val"]
        metrics = json.loads((run_dir / "eval" / "metrics.json").read_text())
        best = val["loss"].index(min(val["loss"])) # First minimum, same epoch as the checkpoint
        rows.append({
            **info,
            "best_epoch": best + 1, # Epochs are 1-indexed
            **{f"val_{component}": values[best] for component, values in val.items()},
            **{f"test_{component}": value for component, value in metrics.pop("test").items()},
            **metrics
        })
    return pd.DataFrame(rows)
