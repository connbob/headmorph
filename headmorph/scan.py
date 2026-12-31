"""Turn a short selfie video into a handful of sharp, well-spread photos."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fit, landmarks
from .geometry import similarity

# (yaw, pitch) targets in degrees. The front view matters most, then three-quarter, then near-profile.
TARGETS = [(0, 0), (-38, 0), (38, 0), (-20, 0), (20, 0), (-56, 0), (56, 0), (0, 17), (0, -17)]
MAX_SAMPLES = 110


def pose(lms):
    _, R, _ = similarity(fit.model()["mean"][:468], lms[:468] * [1, -1, -1])
    return float(np.degrees(np.arctan2(R[0, 2], R[2, 2]))), float(np.degrees(np.arcsin(np.clip(-R[1, 2], -1, 1))))


def frames(path: Path, progress=lambda f: None):
    """Yield (index, RGB frame) samples spread over the clip."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("That video could not be opened.")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 600
        step = max(1, total // MAX_SAMPLES)
        i = 0
        while cap.grab() and i < 60 * 60 * 3:  # three minutes at 60 fps
            if i % step == 0:
                ok, f = cap.retrieve()
                if ok:
                    h, w = f.shape[:2]
                    k = 1600 / max(h, w)
                    if k < 1:
                        f = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    progress(min(i / total, 1.0))
                    yield i, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            i += 1
    finally:
        cap.release()


def pick(path: Path, progress=lambda f: None):
    """Return [(rgb, use_for_skin)] for the best frame near each target angle."""
    import cv2

    cands = []
    for _, rgb in frames(path, progress):
        lms = landmarks.detect(rgb)
        if lms is None or np.ptp(lms[:, 0]) < 110:
            continue
        yaw, pitch = pose(lms)
        (x0, y0), (x1, y1) = lms[:, :2].min(0).astype(int), lms[:, :2].max(0).astype(int)
        crop = rgb[max(y0, 0) : max(y1, 1), max(x0, 0) : max(x1, 1)]
        if crop.size == 0:
            continue
        g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
        gap = np.linalg.norm(lms[13, :2] - lms[14, :2]) / max(np.ptp(lms[:, 1]), 1)
        lid = (lms[145, 1] - lms[159, 1] + lms[374, 1] - lms[386, 1]) / max(np.ptp(lms[:, 1]), 1)
        cands.append(dict(rgb=rgb, yaw=yaw, pitch=pitch, sharp=sharp, gap=gap, lid=lid))
        if len(cands) > 40:  # keep memory flat: drop the blurriest frame of the most crowded angle
            cell = lambda c: (round(c["yaw"] / 12), round(c["pitch"] / 12))
            from collections import Counter

            top = Counter(map(cell, cands)).most_common(1)[0][0]
            worst = min((i for i, c in enumerate(cands) if cell(c) == top), key=lambda i: cands[i]["sharp"])
            cands.pop(worst)
    if not cands:
        raise ValueError("No face was visible in that video. Try again in brighter light, a little closer.")
    ref = np.median([c["sharp"] for c in cands]) + 1e-6
    lid = np.median([c["lid"] for c in cands]) + 1e-6
    out, used = [], set()
    for yaw, pitch in TARGETS:
        def score(c):
            off = np.hypot(c["yaw"] - yaw, c["pitch"] - pitch)
            return off / 8 - min(c["sharp"] / ref, 2.0) + 25 * c["gap"] + 2.5 * max(0, 1 - c["lid"] / lid)

        order = sorted((i for i in range(len(cands)) if i not in used), key=lambda i: score(cands[i]))
        if not order:
            break
        c = cands[order[0]]
        if out and np.hypot(c["yaw"] - yaw, c["pitch"] - pitch) > 11:
            continue
        used.add(order[0])
        out.append((c["rgb"], pitch == 0 and abs(yaw) in (0, 38), round(c["yaw"])))
    return out
