"""Measure face landmarks on the stock HL2 heads, and the outlines of their hair. Writes data/bases.npz and data/hair.npz.

Needs a Garry's Mod install. Rerun after changing the detector, face model, fit or renderer (and bump
the version byte in base.load). Holds 478 measured points per head, none of Valve's meshes or textures.
"""
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from headmorph import base, paths, scalp


def measure(key):
    base._shipped, paths.CACHE = dict, Path(tempfile.mkdtemp())  # measure afresh
    b = base.load(key)
    return f"{b.key}_{b.tag}", np.stack([b.lms, b.fitted]).astype("f4")


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        out = dict(pool.map(measure, base.lenders()))
    np.savez_compressed(base.SHIPPED, **out)
    with ProcessPoolExecutor(5) as pool:
        keys = [k for k in base.lenders() if k in scalp.DONORS]
        np.savez_compressed(scalp.SHAPES, **{k: np.packbits(v) for k, v in zip(keys, pool.map(scalp.outline, keys))})
    print(base.SHIPPED, len(out), "heads", base.SHIPPED.stat().st_size, "bytes")
