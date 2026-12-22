import numpy as np
from pathlib import Path

from vae import config
from vae.experiment import load_run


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
