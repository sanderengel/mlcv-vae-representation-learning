# Representation Learning with VAEs

Exam Project, Machine Learning for Computer Vision, IT University of Copenhagen.

Sander Engel Thilo (saet@itu.dk)

How does the KL weight $\beta$ shape the latent space of a variational autoencoder?
We implement a convolutional autoencoder (AE), $\beta$-VAEs, and a VQ-VAE from scratch in PyTorch, and compare them on Fashion-MNIST.

The $\beta$-VAEs are trained with $\beta \in \lbrace\thinspace 0.125, 0.25, \dots, 8, 16 \thinspace\rbrace$ (powers of two).
Each of the 10 configurations is trained with 10 seeds, giving 100 runs in total.

## Results

We measure class structure as the test accuracy of linear discriminant analysis (LDA) on the latents.
As $\beta$ increases from 0.125 to 16, the mean accuracy falls from 0.77 to 0.56 for the sampled latent $\mathbf{z}$, but only to 0.71 for the posterior mean $\boldsymbol{\mu}$.
The number of active latent dimensions falls from 16 to about 4.

<img src="docs/figures/separability_vs_beta.png" width="450" alt="LDA test accuracy vs. β">

Lines show means over 10 seeds, and bands show the range from minimum to maximum.

Reconstruction also loses detail as $\beta$ increases:

<img src="docs/figures/reconstructions.png" width="800" alt="Test images and their reconstructions by each model">

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/sanderengel/mlcv-vae-representation-learning.git
cd mlcv-vae-representation-learning
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The editable install (`-e`) is needed for figures to be saved in the right place.
Fashion-MNIST is downloaded automatically on first use.

## Reproducing the results

Run from the repository root:

```bash
python scripts/train.py     # Train all 100 runs, saved to runs/
python scripts/evaluate.py  # Cache latents and test metrics for each run
```

Then run the notebooks in `notebooks/`, which save all figures to `plots/`:

1. `01_training.ipynb`: convergence, seed variability, and validation vs. test
2. `02_latent_space.ipynb`: class separability, LDA projections, and active units
3. `03_reconstruction.ipynb`: reconstruction quality, rate–distortion, and summary table

Both scripts skip finished runs.
Use `--overwrite` to redo them.
After retraining, also run `evaluate.py` with `--overwrite`, since it otherwise keeps the old results.

Run the tests with `pytest`.

## Structure

```
src/vae/
├── models/          # AE, VAE, VQ-VAE and shared encoder/decoder
├── config.py        # Hyperparameters and paths
├── data.py          # Data loading and splits
├── loss.py          # Loss terms
├── train.py         # Training loop
├── experiment.py    # Run and load experiments
├── evaluate.py      # Test metrics and cached latents
├── analysis.py      # Metrics across runs
├── separability.py  # LDA on the latents
├── plotting.py      # Figures
├── io.py            # Read and save files
└── utils.py         # Device, seeding and data helpers
scripts/             # Train and evaluate all runs
notebooks/           # Analysis and figures
tests/               # Unit tests
```

## Versions

Results were produced with Python 3.13.11, PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.10.0, TorchMetrics 1.9.0, Matplotlib 3.11.2 and seaborn 0.13.2.
