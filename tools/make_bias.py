"""Measure the average offset between true HL2 head landmarks and what the photo fit recovers.

Writes data/bias.npy. Needs an HL2 or Garry's Mod install; only rerun if the detector, face model
or fit priors change. The result is an average over all citizen heads, not any one head's shape.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from headmorph import base, geometry


def one(key):
    b = base.load(key)
    s, R, t = geometry.similarity(b.lms[:468], b.fitted[:468])
    return s * b.lms @ R.T + t - b.fitted


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as ex:
        d = np.array(list(ex.map(one, base.available())))
    out = Path(__file__).resolve().parent.parent / "data" / "bias.npy"
    np.save(out, d.mean(0).astype("f4"))
    print(out, d.shape, "mean offset mm", 10 * np.linalg.norm(d.mean(0), axis=1).mean())
