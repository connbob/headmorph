"""Where things live. Shipped files sit beside the package; anything written goes under HOME."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"
HOME = Path(os.environ.get("HEADMORPH_HOME") or ROOT)
CACHE = HOME / "cache"
PROJECTS = HOME / "projects"


def write(path: Path, data: bytes):
    """Write a file whole or not at all, in case the app is closed part-way."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
