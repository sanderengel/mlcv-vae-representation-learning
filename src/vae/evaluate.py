import json
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure

from vae import config
from vae.experiment import load_run
from vae.loss import kl_per_dim
from vae.models.base import BaseAutoencoder
from vae.train import run_epoch
from vae.utils import set_seed
from vae.io import read_json


@torch.no_grad()
def collect(
    fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    loader: DataLoader,
    device: torch.device
) -> dict[str, np.ndarray]:
    """Apply fn to every batch of images and return its concatenated outputs and the labels, in loader order."""
    batches = defaultdict(list)
    for x, y in loader:
        out = {**fn(x.to(device)), "labels": y}
        for name, value in out.items():
            batches[name].append(value.cpu())
    return {name: torch.cat(values).numpy() for name, values in batches.items()}


def recon_metrics(model: BaseAutoencoder, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return MSE (mean over pixels) and SSIM per image for deterministic reconstructions."""
    x_hat = torch.sigmoid(model.reconstruct(x)) # Logits to pixel values in [0, 1]
    return {
        "mse": F.mse_loss(x_hat, x, reduction="none").mean(dim=(1, 2, 3)),
        "ssim": structural_similarity_index_measure(x_hat, x, data_range=1.0, reduction="none")
    }


def codebook_usage(indices: np.ndarray) -> dict[str, float]:
    """Return the number of distinct codes used and the perplexity of the code distribution."""
    counts = np.bincount(indices.ravel())
    p = counts[counts > 0] / counts.sum()
    return {"codes_used": len(p), "perplexity": float(np.exp(-np.sum(p * np.log(p))))}


def evaluate_run(
    run_dir: str | Path,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    seed: int = config.SEED,
    overwrite: bool = False,
    verbose: bool = True
) -> dict:
    """
    Evaluate one trained model, save latents and metrics, and return the metrics.
    Pass an unshuffled train_loader so that rows match across runs.
    """
    eval_dir = Path(run_dir) / "eval"
    metrics_path = eval_dir / "metrics.json"  # Written last so it marks a finished evaluation
    if metrics_path.exists() and not overwrite:
        if verbose:
            print(f"Skipping '{run_dir}': already evaluated.")
        return read_json(metrics_path)

    eval_dir.mkdir(exist_ok=True)
    metrics_path.unlink(missing_ok=True) # An interrupted overwrite shouldn't look finished

    model, _, _ = load_run(run_dir, device=device)

    train_latents = collect(model.latents, train_loader, device)
    test_latents = collect(model.latents, test_loader, device)
    test_recon = collect(lambda x: recon_metrics(model, x), test_loader, device)

    set_seed(seed) # The VAE test loss samples z
    metrics = {
        "test": run_epoch(model, test_loader, device), # No optimizer for eval
        "mse": float(test_recon["mse"].mean()),
        "ssim": float(test_recon["ssim"].mean())
    }
    
    if "logvar" in test_latents:
        mu, logvar = (torch.from_numpy(test_latents[name]) for name in ("mu", "logvar"))
        metrics["kl_per_dim"] = kl_per_dim(mu, logvar).tolist()
    if "indices" in test_latents:
        metrics.update(codebook_usage(test_latents["indices"]))

    np.savez_compressed(eval_dir / "train_latents.npz", **train_latents)
    np.savez_compressed(eval_dir / "test_latents.npz", **test_latents)
    np.savez_compressed(eval_dir / "test_recon.npz", **test_recon)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    if verbose:
        print(f"Saved evaluation to '{eval_dir}'")

    return metrics
