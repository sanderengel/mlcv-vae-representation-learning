import json
from pathlib import Path


def read_json(path: str | Path) -> dict:
    """Read a JSON file with an object at the top level."""
    return json.loads(Path(path).read_text())
