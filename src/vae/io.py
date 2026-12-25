import json
import matplotlib.pyplot as plt
from pathlib import Path


def read_json(path: str | Path) -> dict:
    """Read a JSON file with an object at the top level."""
    return json.loads(Path(path).read_text())


def save_figure(fig: plt.Figure, filename: str, out_dir: str | Path) -> None:
    """Save fig in out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / filename, dpi=300) # dpi only matters for png
