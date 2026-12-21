import json
import random
import torch
import numpy as np
import pandas as pd
from pathlib import Path


def get_device(verbose: bool = False) -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if verbose:
        print(f"Selected device: {device}")
    return device


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def history_to_df(history: dict) -> pd.DataFrame:
    """Convert a training history to long format, one row per epoch, split and loss component."""
    return pd.DataFrame([
        {"epoch": epoch, "split": split, "component": component, "value": value}
        for split, components in history.items()
        for component, values in components.items()
        for epoch, value in enumerate(values, start=1) # Epochs are 1-indexed
    ])


def read_json(path: str | Path) -> dict:
    """Read a JSON file with an object at the top level."""
    return json.loads(Path(path).read_text())
