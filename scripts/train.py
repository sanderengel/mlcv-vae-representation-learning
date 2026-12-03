import argparse

from vae.experiment import run_experiment

BETAS = [float(2**p) for p in range(-3, 5)] # 0.125, 0.25, ..., 8.0, 16.0
SEEDS = [
    70766, 80463, 210393, 190897, 41101,
    241103, 301040, 190345, 250623, 80426
]

parser = argparse.ArgumentParser(description="Train all models.")
parser.add_argument("--overwrite", action="store_true", help="Overwrite existing runs")
args = parser.parse_args()

for seed in SEEDS:
    seed_str = f"Running experiments for seed {seed}"
    print("-" * len(seed_str))
    print(seed_str)
    print("-" * len(seed_str))
    for beta in BETAS:
        run_experiment("vae", run_name=f"vae_beta{beta}/seed{seed}", seed=seed, overwrite=args.overwrite, beta=beta)
    run_experiment("ae", run_name=f"ae/seed{seed}", seed=seed, overwrite=args.overwrite)
    run_experiment("vqvae", run_name=f"vqvae/seed{seed}", seed=seed, overwrite=args.overwrite)
