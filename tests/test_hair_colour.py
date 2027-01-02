"""A hair colour of your own goes on the hair, all of it, and on nothing else."""
import numpy as np
import pytest

from headmorph import base, pipeline, scalp, wear

pytestmark = pytest.mark.usefixtures("content")
YELLOW, GREEN = (1.0, 0.93, 0.0), (0.1, 0.75, 0.15)
BALDING = ("kleiner", "magnusson", "cohrt")


def own(key, size=512):
    b = base.load(key)
    return (b, *scalp._lifted(b, size))


def dyed(key, colour):
    b, rgb, P, inside = own(key)
    return b, rgb, scalp.recolour(b, rgb, inside, rgb, colour), P, inside


def bare(P, L):
    """Skin well away from hair: the middle of the forehead, the cheeks, nose, chin and throat."""
    near = np.linalg.norm(P[..., None, :] - L[[151, 9, 50, 280, 4, 205, 425, 101, 330, 152, 175]], axis=-1).min(-1) < 1.4
    throat = (P[..., 1] < L[152, 1] - 1) & (P[..., 1] > L[152, 1] - 5) & (P[..., 2] > L[152, 2] - 4)
    return (near & (P[..., 1] < L[10, 1] - 0.3) | throat) & (wear.beard_zone(P, L)[1] < 0.02)


@pytest.mark.parametrize("key", base.LABELS)
def test_all_of_the_hair_and_none_of_the_skin(key):
    b, before, after, P, inside = dyed(key, YELLOW)
    skin = bare(P, b.lms) & inside
    assert skin.sum() > 2000
    change = np.abs(after - before).max(-1)[skin]
    assert change.mean() < 0.002 and (change > 0.04).mean() < 0.002
    if key in scalp.SHAVED + BALDING + ("odessa", "alyx"):
        return
    top = inside & (P[..., 1] > b.lms[10, 1] + 3) & (P[..., 2] < b.lms[10, 2] - 4)
    yellow = np.minimum(after[..., 0], after[..., 1]) - after[..., 2]
    assert top.sum() > 1000 and (yellow[top] > 0.25).mean() > 0.97
    was, now = (np.log(a[top] @ scalp.LUM + 0.045) for a in (before, after))
    assert np.corrcoef(was, now)[0, 1] > 0.4 and now.std() > 0.03  # strands keep their light and shade, little as black hair has
    assert after[top].max() < 0.995  # and however bright the colour, no patch of it goes flat


def test_what_is_worn_in_the_hair_keeps_its_colour():
    b, before, after, P, inside = dyed("barney", GREEN)
    collar = inside & (np.arange(len(P))[:, None] > 0.61 * len(P))
    assert np.abs(after - before)[collar].max() < 0.02
    b, before, after, P, inside = dyed("alyx", GREEN)
    band = inside & (np.abs(P[..., 0]) < 3) & (P[..., 1] > b.lms[10, 1] + 0.5) & (P[..., 1] < b.lms[10, 1] + 1.5) & (P[..., 2] > 0)
    assert band.sum() > 50 and np.abs(after - before)[band].mean() < 0.03


@pytest.mark.parametrize("key", scalp.SHAVED)
def test_the_shadow_on_a_shaved_head_is_not_dyed(key):
    _, before, after, *_ = dyed(key, GREEN)
    assert (before == after).all()


@pytest.mark.parametrize("key, kw", [("female_04", dict(hair_style="keep")), ("male_07", dict(hair_style="borrow", hair_from="female_01")), ("male_02", dict(hair_style="none"))])
def test_the_finished_face_only_changes_at_the_hair(key, kw):
    a, b = (pipeline.make(None, [], pipeline.Settings(base=key, hair=c, **kw), size=512) for c in (None, GREEN))
    _, _, P, inside = own(key)
    skin = bare(P, a.base.lms) & inside
    assert np.abs(a.face_tex - b.face_tex)[skin].max(-1).mean() < 0.004
    if kw["hair_style"] == "none":  # a shaved scalp shows a shadow, whatever the colour
        top = lambda h: next(e for e in h.extras if e.name == "scalp").texture[..., :3]
        assert np.abs(top(a) - top(b)).mean() < 0.01
    else:
        assert np.abs(a.cmap.dst - b.cmap.dst).max() < 0.02 if a.cmap else b.cmap is None


def test_a_buzz_cut_stops_at_one_hairline_on_the_skin_and_on_the_smooth_top():
    from headmorph import texture

    buzz, bald = (pipeline.make(None, [], pipeline.Settings(base="male_07", hair_style=s), size=256) for s in ("buzz", "bald"))
    b = buzz.base
    ids, bary = texture.uv_layout(b, b.face, 256)
    P = texture.raster.interpolate(ids, bary, b.face.tris, buzz.pos)
    _, u = buzz.warp.dome.place(scalp._unit(P - scalp.CENTRE))
    change = np.abs(buzz.face_tex[..., :3] - bald.face_tex[..., :3]).max(-1)
    assert change[(ids >= 0) & (u > 1.012)].max() < 0.02  # no hair painted below the line the cap stops at
    assert np.median(change[(ids >= 0) & (u < 0.85)]) > 0.1
