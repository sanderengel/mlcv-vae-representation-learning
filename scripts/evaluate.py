import argparse
from pathlib import Path

from vae import config
from vae.data import get_dataloaders
from vae.evaluate import evaluate_run
from vae.utils import get_device


parser = argparse.ArgumentParser(description="Evaluate trained models.")
parser.add_argument("run_dirs", nargs="*", type=Path, help="Runs to evaluate (default is all runs in runs/)")
parser.add_argument("--overwrite", action="store_true", help="Overwrite existing evaluations")
args = parser.parse_args()


run_dirs = args.run_dirs or sorted(Path("runs").glob("*/seed*"))
device = get_device(verbose=True)
train_loader, _, test_loader, _ = get_dataloaders(seed=config.SPLIT_SEED, shuffle_train=False)


for i, run_dir in enumerate(run_dirs, start=1):
    print(f"Evaluating run at '{run_dir}' ({i}/{len(run_dirs)})")
    evaluate_run(run_dir, train_loader, test_loader, device, overwrite=args.overwrite)
