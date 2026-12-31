import io

import numpy as np
import pytest
from PIL import Image

from headmorph.source import vpk


@pytest.fixture(scope="session")
def content():
    try:
        return vpk.find_content()
    except FileNotFoundError:
        pytest.skip("needs a Garry's Mod or HL2 install")


def shot(key, yaw=0, pitch=0, size=640):
    """A 'photo' of a stock HL2 head, whose true geometry is known."""
    from headmorph import base, geometry

    b = base.load(key)
    parts, normals = base.render_parts(b)
    c = np.array([0, -3.0, 0])
    R, t, f = geometry.orbit(yaw, c, distance=90, size=size)
    if pitch:
        R = geometry.rodrigues([np.radians(pitch), 0, 0]) @ R
        t = -R @ c + [0, 0, -90]
    return geometry.render(parts, normals, (R, t, f), size)[0]


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()
