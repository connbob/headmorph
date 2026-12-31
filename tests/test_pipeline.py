import numpy as np
import pytest
from conftest import png, shot

from headmorph import base, export_gmod, export_sbox, morph, pipeline
from headmorph.geometry import similarity
from headmorph.source import mdl

ST = pipeline.Settings


def dist(a, b):
    s, R, t = similarity(a[:468], b[:468])
    return 10 * np.linalg.norm(s * a[:468] @ R.T + t - b[:468], axis=1).mean()


@pytest.fixture(scope="module")
def made(content):
    ph = [pipeline.load_photo(png(shot("male_04", y))) for y in (0, -35, 35)]
    face = pipeline.solve(ph)
    return ph, face, pipeline.make(face, ph, ST(base="male_07"), size=512)


def test_warp_moves_base_towards_subject(made):
    _, _, h = made
    truth, start = base.load("male_04").lms, base.load("male_07").lms
    assert dist(h.warp.target, truth) < 0.75 * dist(start, truth)


def test_suggests_the_matching_base(made):
    assert "male_04" in [k for k, _ in pipeline.suggest_bases(made[1])]


def test_body_never_moves_and_mesh_does_not_fold(made):
    h = made[2]
    b = h.base
    low = b.pos[:, 1] < h.warp.chin_y - 6
    assert np.array_equal(h.pos[low], b.pos[low])
    assert np.linalg.det(h.jac).min() > 0
    # Vertices split by UV seams must stay together or the skin cracks.
    # Eyeballs are separate rigid parts that merely touch the lids.
    skin = np.ones(len(b.pos), bool)
    for me in b.mdl.meshes:
        if me.materialtype == 1:
            skin[me.start : me.start + me.count] = False
    ids = np.nonzero(skin)[0]
    order = ids[np.argsort(b.weld[ids])]
    same = b.weld[order][1:] == b.weld[order][:-1]
    assert np.abs(np.diff((h.pos - b.pos)[order], axis=0)[same]).max() < 1e-9


def test_lids_stay_clear_of_eyeballs(made):
    h = made[2]
    b = h.base
    f = slice(b.face.start, b.face.start + b.face.count)
    for c, shift, r in h.warp.eyes:
        before = np.linalg.norm(b.pos[f] - c, axis=1)
        after = np.linalg.norm(h.pos[f] - c - shift, axis=1)
        near = before < 1.15 * r
        assert near.sum() > 10 and np.abs(before - after)[near].max() < 0.05


@pytest.mark.parametrize("name", list(morph.SLIDERS))
def test_every_slider_does_something_without_folding(content, name):
    b = base.load("female_01")
    for v in (-1, 1):
        pos, _, jac = morph.apply(b, morph.build(b, None, 1, {name: v}))
        assert 0.05 < np.linalg.norm(pos - b.pos, axis=1).max() < 2.5
        assert np.linalg.det(jac).min() > 0


@pytest.mark.parametrize("outfit", list(export_gmod.OUTFITS))
def test_gmod_export(made, outfit):
    files = export_gmod.build(made[2], "Te\"st Head", outfit)
    assert {"player.mdl", "npc.mdl", "hands.mdl"} == {k.rsplit("/", 1)[1] for k in files if k.endswith(".mdl")}
    for k in [k for k in files if k.endswith(".mdl")]:
        m = mdl.Mdl(files[k], files[k[:-4] + ".vvd"], files[k[:-4] + ".dx90.vtx"])
        assert max(me.start + me.count for me in m.meshes) <= len(m.verts)
        assert np.isfinite(m.verts["pos"]).all() and k == "models/" + m.name
    vmts = {k: v.decode() for k, v in files.items() if k.endswith(".vmt")}
    for text in vmts.values():  # each override must point at a texture we ship
        ours = [t for t in text.split('"') if t.startswith("models/headmorph/")]
        assert all(f"materials/{t}.vtf" in files for t in ours)
    lua = next(v for k, v in files.items() if k.endswith(".lua")).decode()
    assert '"Test Head"' in lua


def test_sbox_export(made):
    files = export_sbox.build(made[2], "Test Head")
    vmdl = next(v for k, v in files.items() if k.endswith(".vmdl")).decode()
    for k in files:
        if k.endswith((".vmat", ".fbx")):
            assert k in vmdl
    assert files[next(k for k in files if k.endswith(".fbx"))][:18] == b"Kaydara FBX Binary"
    s = export_sbox.morphs(made[2])
    assert {"jawOpen", "eyeBlink_L", "eyeBlink_R", "mouthSmile_L", "eyeLookUp_R"} <= set(s)
    x = made[2].pos[:, 0]
    d = np.abs(s["eyeBlink_L"]).sum(1)
    assert d[x > 0].max() > 0.3 and d[x < -1].max() < 0.05  # left means the subject's left
    assert s["eyeBlink_L"][:, 1].min() < -0.3 and s["jawOpen"][:, 1].min() < -0.8


def test_bad_photos_are_explained(content):
    with pytest.raises(pipeline.PhotoError, match="could not be read"):
        pipeline.load_photo(b"nope")
    with pytest.raises(pipeline.PhotoError, match="No face"):
        pipeline.load_photo(png(np.full((300, 300, 3), 90, "u1")))


def test_shine_scales_the_face_only():
    from headmorph.export_gmod import _less_shine

    vmt = '"$phong" "1"\n"$phongboost" "0.8"\n$RimLightBoost 3\n"$phongexponent" "12.0"'
    assert _less_shine(vmt, 0.25) == '"$phong" "1"\n"$phongboost" "0.2"\n$RimLightBoost "0.75"\n"$phongexponent" "12.0"'
    assert '"$phongboost" "0"' in _less_shine(vmt, 0)
