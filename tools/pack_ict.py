"""Condense USC-ICT ICT-FaceKit (MIT) into data/ict_face.npz.

    python tools/pack_ict.py path/to/ICT-FaceKit

Only needed to rebuild the shipped file. Keeps the face/head/neck region, 100 identity modes
and the expression shapes, and finds where each MediaPipe landmark sits on the surface.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from headmorph import geometry, landmarks, raster

NV = 11248  # face + head and neck; mouth socket, teeth, eyes follow
SCL = (21451, 24591)


def verts(path):
    with open(path) as f:
        return np.array([l.split()[1:4] for l in f if l.startswith("v ")], np.float64)


def main(root):
    d = Path(root) / "FaceXModel"
    names = json.loads((d / "vertex_indices.json").read_text())["expressions"]
    files = [d / "generic_neutral_mesh.obj"] + [d / f"identity{i:03d}.obj" for i in range(100)] + [d / f"{n}.obj" for n in names]
    with ProcessPoolExecutor() as ex:
        V = list(ex.map(verts, files))
    mean = V[0]
    polys = [[int(p.split("/")[0]) - 1 for p in l.split()[1:]] for l in open(files[0]) if l.startswith("f ")]
    tri = np.array([[p[0], p[i], p[i + 1]] for p in polys for i in range(1, len(p) - 1)])
    keep = tri[(tri < NV).all(1)]
    eyes = tri[((tri >= SCL[0]) & (tri < SCL[1])).all(1)]
    print("mean bounds", mean[:NV].min(0), mean[:NV].max(0), "eyes", mean[SCL[0]:SCL[1]].mean(0))

    skin = np.full((4, 4, 3), [0.78, 0.6, 0.5], np.float32)
    # Paint lips, brows and irises so the landmarker has something to lock on to.
    col = np.tile([0.78, 0.6, 0.5], (len(mean), 1)).astype(np.float32)
    lm68 = np.array(json.loads((d / "vertex_indices.json").read_text())["idx_to_landmark_verts"])
    P = mean[:NV]
    from matplotlib.path import Path as MP
    lip, inner = MP(mean[lm68[48:60], :2]), MP(mean[lm68[60:68], :2])
    front = P[:, 2] > np.median(P[lm68[lm68 < NV], 2]) - 4
    col[:NV][front & lip.contains_points(P[:, :2]) & ~inner.contains_points(P[:, :2])] = [0.62, 0.3, 0.3]
    for a in (lm68[17:22], lm68[22:27]):
        s = np.concatenate([np.linspace(mean[a[i]], mean[a[i + 1]], 12) for i in range(4)])
        dd = cKDTree(s).query(P)[0]
        col[:NV][dd < 0.38] = [0.22, 0.15, 0.12]
    col[SCL[0]:SCL[1]] = [0.9, 0.9, 0.9]
    col[22221:23021] = col[23791:24591] = [0.25, 0.18, 0.12]
    both = np.concatenate([keep, eyes])
    # Vertex colours via a one-texel-per-vertex texture.
    side = int(np.ceil(np.sqrt(len(mean))))
    tex = np.zeros((side, side, 3), np.float32)
    # Bilinear lookups between unrelated texels would smear, so expand to per-corner flat colours.
    pos = mean[both].reshape(-1, 3)
    tris = np.arange(len(pos)).reshape(-1, 3)
    N = raster.vertex_normals(mean, both)[both].reshape(-1, 3)
    fc = col[both].mean(1)
    uniq, inv = np.unique(np.round(fc, 3), axis=0, return_inverse=True)
    tex = np.repeat(np.repeat(uniq[None], 4, 0), 4, 1).astype(np.float32)
    uv = np.repeat(np.stack([(inv.ravel() * 4 + 2) / tex.shape[1], np.full(len(fc), 0.5)], 1), 3, 0)
    centre = mean[lm68].mean(0)
    L, views = geometry.surface_landmarks([(pos, tris, uv, tex)], [N], centre, landmarks.detect)
    if len(sys.argv) > 2:
        from PIL import Image
        ims = []
        for yaw in (0, -28, 50):
            im = geometry.render([(pos, tris, uv, tex)], [N], geometry.orbit(yaw, centre))[0]
            for x, y, _ in landmarks.detect(im):
                im[int(y) : int(y) + 2, int(x) : int(x) + 2] = [0, 255, 0]
            ims.append(im)
        Image.fromarray(np.hstack(ims)).save(sys.argv[2])

    # Landmark -> inverse-distance blend of its three nearest vertices (skin only, bar the irises).
    dist, idx = cKDTree(mean[:NV]).query(L, 3)
    w = 1 / np.maximum(dist, 1e-3)
    w /= w.sum(1, keepdims=True)
    ident = np.stack([v[idx] - mean[idx] for v in V[1:101]])
    expr = np.stack([v[idx] - mean[idx] for v in V[101:]])
    print("identity rms per mode", np.sqrt((ident**2).sum(-1).mean((1, 2)))[[0, 1, 5, 20, 60, 99]])
    out = Path(__file__).resolve().parent.parent / "data" / "ict_face.npz"
    np.savez_compressed(out, mean=(mean[idx] * w[..., None]).sum(1).astype("f4"),
                        identity=(ident * w[None, ..., None]).sum(2).astype("f4"),
                        expression=(expr * w[None, ..., None]).sum(2).astype("f4"), expression_names=np.array(names))
    print(out, out.stat().st_size // 1024, "KB; lift residual cm", np.linalg.norm((mean[idx] * w[..., None]).sum(1) - L, axis=1).mean())


if __name__ == "__main__":
    main(sys.argv[1])
