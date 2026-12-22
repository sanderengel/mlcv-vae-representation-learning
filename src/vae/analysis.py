import pandas as pd
from collections.abc import Iterator
from pathlib import Path

from vae.utils import history_to_df, read_json


def iter_runs(runs_dir: str | Path) -> Iterator[tuple[Path, dict]]:
    """Yield the dir and identifying info (run, model, beta, seed) of each trained run."""
    for config_path in sorted(Path(runs_dir).glob("*/seed*/config.json")):
        run_dir = config_path.parent
        cfg = read_json(config_path)
        yield run_dir, {
            "run": run_dir.parent.name,
            "model": cfg["model"],
            "beta": cfg["model_kwargs"].get("beta", float("nan")), # Only for VAE, else NaN
            "seed": cfg["seed"]
        }


def load_histories(runs_dir: str | Path) -> pd.DataFrame:
    """Load the histories of all runs in long format, one row per run, epoch, split, and loss component."""
    return pd.concat([
        history_to_df(read_json(run_dir / "history.json")).assign(**info)
        for run_dir, info in iter_runs(runs_dir)
    ], ignore_index=True)


def load_metrics(runs_dir: str | Path) -> pd.DataFrame:
    """Load one row per run with its best epoch, val losses at that epoch and test metrics."""
    rows = []
    for run_dir, info in iter_runs(runs_dir):
        val = read_json(run_dir / "history.json")["val"]
        metrics = read_json(run_dir / "eval" / "metrics.json")
        best = val["loss"].index(min(val["loss"])) # First minimum, same epoch as the checkpoint
        rows.append({
            **info,
            "best_epoch": best + 1, # Epochs are 1-indexed
            **{f"val_{component}": values[best] for component, values in val.items()},
            **{f"test_{component}": value for component, value in metrics.pop("test").items()},
            **metrics
        })
    return pd.DataFrame(rows)


def run_order(df: pd.DataFrame) -> list[str]:
    """Return run names in plotting order: AE, VAEs (increasing beta), VQ-VAE."""
    return df.sort_values(["model", "beta"])["run"].unique().tolist()


def late_improvement(histories: pd.DataFrame, span: int = 10, window: int = 5) -> pd.DataFrame:
    """
    Relative drop in val loss over the last span epochs, per run and seed, in percent. 
    Compares mean val loss over window epochs ending span epochs before the last (36-40) with the last window (46-50).
    """
    val = histories[(histories["split"] == "val") & (histories["component"] == "loss")]
    last = val["epoch"].max()

    def window_mean(end: int) -> pd.Series:
        in_window = val["epoch"].between(end - window + 1, end)
        return val[in_window].groupby(["run", "seed"])["value"].mean()

    before, after = window_mean(last - span), window_mean(last)
    return ((before - after) / before * 100).rename("improvement_pct").reset_index()


def val_noise(histories: pd.DataFrame, component: str = "loss", skip: int = 10) -> pd.DataFrame:
    """Std of relative epoch-to-epoch changes of a val component per run and seed, in percent, after the first skip epochs."""
    val = histories[
        (histories["split"] == "val") & (histories["component"] == component) & (histories["epoch"] > skip)
    ].sort_values("epoch")
    by_seed = val.groupby(["run", "seed"])["value"]
    change = by_seed.diff() / by_seed.shift() * 100
    return change.groupby([val["run"], val["seed"]]).std().rename("noise_pct").reset_index()
