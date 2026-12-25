import torch
import numpy as np
import pandas as pd
from collections.abc import Iterator
from pathlib import Path

from vae.utils import history_to_df
from vae.io import read_json
from vae.experiment import load_run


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


def active_units(metrics: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
    """Count latent dimensions with a mean KL above threshold in nats, one row per VAE run."""
    vae = metrics[metrics["model"] == "vae"]
    return vae[["run", "model", "beta", "seed"]].assign(
        active_units=[sum(kl > threshold for kl in dims) for dims in vae["kl_per_dim"]]
    )


def latent_rate(metrics: pd.DataFrame, n_positions: int = 49) -> pd.DataFrame:
    """
    Upper bound on the information in the latent code per test image, in nats and bits, one row per run.
    VAE: KL. VQ-VAE: entropy of the code distribution times n_positions (7x7 grid). AE: NaN (no defined rate).
    """
    vq_nats = n_positions * np.log(metrics["perplexity"]) # Perplexity = exp(entropy in nats)
    rate_nats = metrics["test_kl"].fillna(vq_nats) # KL is NaN for all but the VAE
    return metrics[["run", "model", "beta", "seed"]].assign(
        rate_nats=rate_nats,
        rate_bits=rate_nats / np.log(2)
    )


@torch.no_grad()
def reconstruct_images(run_dirs: dict[str, Path], x: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Return images x (B, C, H, W) and their deterministic reconstructions 
    by each run as pixel values in [0, 1].
    """
    images = {"Original": x}
    for label, run_dir in run_dirs.items():
        model, _, _ = load_run(run_dir)
        images[label] = torch.sigmoid(model.reconstruct(x)) # Logits to pixel values
    return images
