import torch
import numpy as np
import pandas as pd
from pathlib import Path
from collections.abc import Sequence
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline, make_pipeline

from vae import config
from vae.utils import read_json
from vae.data import get_dataloaders
from vae.evaluate import collect
from vae.experiment import load_run
from vae.analysis import iter_runs

# Features to score per model type
FEATURES = {
    "ae": {"z": False},
    "vae": {"mu": False, "z": True},
    "vqvae": {"z_q (PCA-16)": False}
}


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


def load_pixels(data_dir: str | Path) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load raw pixels (N, 784) with labels (N,) for train and test, with rows matching the cached latents."""
    train_loader, _, test_loader, _ = get_dataloaders(
        data_dir=data_dir, seed=config.SPLIT_SEED, shuffle_train=False
    )

    def pixels(loader: torch.utils.data.DataLoader) -> tuple[np.ndarray, np.ndarray]:
        out = collect(lambda x: {"pixels": x.flatten(1)}, loader, torch.device("cpu"))
        return out["pixels"], out["labels"]

    return pixels(train_loader), pixels(test_loader)


def fit_lda(X: np.ndarray, y: np.ndarray, max_dim: int = config.LATENT_DIM) -> Pipeline:
    """Fit LDA on features X (N, D) with labels y (N,), after PCA to max_dim if D is larger."""
    steps = [LinearDiscriminantAnalysis()]
    if X.shape[1] > max_dim:
        steps.insert(0, PCA(max_dim, svd_solver="covariance_eigh")) # Exact (unlike the default for large D)
    return make_pipeline(*steps).fit(X, y)


def lda_scores(
    train: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray]
) -> dict[str, float | list[float]]:
    """Fit LDA on train (X, y) and return overall accuracy and accuracy per class (in label order) on test (X, y)."""
    lda = fit_lda(*train)
    X, y = test
    correct = lda.predict(X) == y
    return {
        "accuracy": float(correct.mean()),
        "class_accuracy": [float(correct[y == label].mean()) for label in np.unique(y)]
    }


def class_separability(runs_dir: str | Path) -> pd.DataFrame:
    """Score how well LDA separates the classes in each run's latent space, one row per run and feature type."""
    return pd.DataFrame([
        {
            **info,
            "features": name,
            **lda_scores(*(load_features(run_dir, split, sample=sample) for split in ("train", "test")))
        }
        for run_dir, info in iter_runs(runs_dir)
        for name, sample in FEATURES[info["model"]].items()
    ])


def active_dim_scores(runs_dir: str | Path, thresholds: Sequence[float] = (0.01,)) -> pd.DataFrame:
    """
    Score LDA on mu using only active (mean test KL > threshold) or only inactive dimensions.
    One row per VAE run, threshold and subset. Empty subsets are left out.
    """
    rows = []
    for run_dir, info in iter_runs(runs_dir):
        if info["model"] != "vae":
            continue
        kl = np.array(read_json(run_dir / "eval" / "metrics.json")["kl_per_dim"])
        (X_train, y_train), (X_test, y_test) = (load_features(run_dir, split) for split in ("train", "test"))
        for threshold in thresholds:
            active = kl > threshold
            for name, dims in [("mu (active)", active), ("mu (inactive)", ~active)]:
                if dims.any():
                    rows.append({
                        **info,
                        "features": name,
                        "threshold": threshold,
                        "n_dims": int(dims.sum()),
                        **lda_scores((X_train[:, dims], y_train), (X_test[:, dims], y_test))
                    })
    return pd.DataFrame(rows)


def lda_projection(
    run_dir: str | Path,
    sample: bool = False,
    n_points: int = 2000,
    seed: int = config.SEED
) -> pd.DataFrame:
    """Project n_points random test images onto th first two LDA directions, fitted on the full train set."""
    lda = fit_lda(*load_features(run_dir, "train", sample=sample))
    X, y = load_features(run_dir, "test", sample=sample)
    rows = np.random.default_rng(seed).choice(len(y), n_points, replace=False) # Same images for every run
    Z = lda.transform(X[rows])
    return pd.DataFrame({"ld1": Z[:, 0], "ld2": Z[:, 1], "label": y[rows]})
