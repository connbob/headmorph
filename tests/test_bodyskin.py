"""Bodies out of addons take the head's skin colour."""
import numpy as np
import pytest
from test_hair import addon, searched  # noqa: F401

from headmorph import addon_parts, base, bodies, bodyskin, export_gmod, pipeline

SKIN = np.array([0.72, 0.53, 0.44])


@pytest.mark.parametrize("colour, skin", [((0.72, 0.53, 0.44), True), ((0.45, 0.32, 0.26), True), ((0.9, 0.7, 0.58), True),
                                          ((0.62, 0.55, 0.40), False), ((0.45, 0.25, 0.10), False), ((0.5, 0.5, 0.5), False), ((0.1, 0.07, 0.06), False)])
def test_cloth_of_a_similar_colour_is_not_skin(colour, skin):
    assert (bodyskin._like(np.array([colour]), SKIN)[0] > 0.5) == skin


def test_an_addon_body_takes_the_heads_skin_colour(addon):  # noqa: F811
    body = "addon:" + searched()["found"][0]["id"]  # everything found in it is the same model
    st = dict(base="male_07", body=body, skin=(0.3, 0.19, 0.14))
    h = pipeline.make(None, [], pipeline.Settings(**st), size=256)
    plain = pipeline.make(None, [], pipeline.Settings(**st, body_skin=False), size=256)
    b = bodies.stock(base.model_path(body))
    shown = [i for i in bodies.body_meshes(b) if bodyskin.find(b, i)]
    assert shown  # her hands and neck
    most = 0
    for i in bodies.body_meshes(b):
        if i not in b.textures:
            continue
        old, new = b.textures[i], bodies.sheet(b, i, h)
        assert export_gmod.skin_sheet(b, i, plain) is None
        changed = np.abs(new[..., :3] - old[..., :3]).max(-1) > 0.02
        assert changed.any() == (i in shown)
        if i in shown:
            m, tone = bodyskin.find(b, i)
            assert changed.mean() < 0.5  # the clothes stay
            most = max(most, changed.mean())
            got = np.median(new[changed][:, :3], 0)
            assert np.abs(got - bodies.tone(h)).max() < 0.1 and got.mean() < tone.mean() * 0.8
    assert most > 0.03
    files, off = (export_gmod.build(x, "Test", "group01", body) for x in (h, plain))
    ours = [k for k in files if "/player/" in k and k.endswith(".vtf") and k not in off or files[k] != off.get(k)]
    assert any("skin" in k and k.endswith(".vtf") for k in ours)  # it reaches the game too
