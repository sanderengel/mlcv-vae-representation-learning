import numpy as np
import pandas as pd
from collections.abc import Iterator
from pathlib import Path

from vae import config
from vae.experiment import load_run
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


def load_features(
    run_dir: str | Path,
    split: str,
    sample: bool = False,
    seed: int = config.SEED
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the cached latents of one run as features (N, D) with labels (N,), for the train or test split.
    VAE: mu, or z sampled from the posterior if sample is True. AE: z. VQ-VAE: flattened z_q.
    """
    with np.load(Path(run_dir) / "eval" / f"{split}_latents.npz") as f:
        latents = dict(f)
    labels = latents.pop("labels")

    if sample and "mu" not in latents:
        raise ValueError(f"Only VAE latents can be sampled, got {list(latents)} in '{run_dir}'")

    if "mu" in latents:
        X = latents["mu"]
        if sample:
            rng = np.random.default_rng([seed, ["train", "test"].index(split)]) # Separate noise per split
            X = X + np.exp(0.5 * latents["logvar"]) * rng.standard_normal(X.shape, dtype=X.dtype)
    elif "z" in latents:
        X = latents["z"]
    else:
        model, _, _ = load_run(run_dir)
        codebook = model.quantizer.codebook.weight.detach().numpy()
        X = codebook[latents["indices"]].reshape(len(labels), -1) # (N, 7, 7, D) -> (N, 7*7*D)

    return X, labels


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


def val_test_gap(metrics: pd.DataFrame) -> pd.DataFrame:
    """Test minus best-epoch val loss per run and seed, split into reconstruction and the remaining (regularization) terms."""
    return metrics[["run", "seed"]].assign(
        gap_loss=metrics["test_loss"] - metrics["val_loss"],
        gap_recon=metrics["test_recon"] - metrics["val_recon"]
    # beta * KL (VAE), VQ terms (VQ-VAE), 0 (AE)
    ).assign(gap_reg=lambda df: df["gap_loss"] - df["gap_recon"])


def selection_bias(histories: pd.DataFrame, metrics: pd.DataFrame, half_window: int = 2) -> pd.DataFrame:
    """Mean val loss over the epochs within half_window of the best epoch minus the best val loss, per run and seed."""
    val = histories[(histories["split"] == "val") & (histories["component"] == "loss")]
    val = val.merge(metrics[["run", "seed", "best_epoch"]], on=["run", "seed"])
    near = val[(val["epoch"] - val["best_epoch"]).abs() <= half_window]

    near_mean = near.groupby(["run", "seed"])["value"].mean()
    best = metrics.set_index(["run", "seed"])["val_loss"]
    return (near_mean - best).rename("selection_bias").reset_index()
