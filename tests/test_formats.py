import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from headmorph.export_gmod import slugify
from headmorph.source import gma, mdl, vtf


def test_vtf_round_trip_keeps_colour_under_zero_alpha():
    a = np.zeros((64, 64, 4), "u1")
    a[..., :3] = [180, 90, 40]  # alpha 0 everywhere: a shine mask, not transparency
    data = vtf.write(Image.fromarray(a))
    assert struct.unpack_from("<HH", data, 16) == (64, 64) and data[56] == 7
    # Every mip must keep the colour, including the 1x1 at the start of the mip data.
    out = np.asarray(vtf.read(data))
    assert np.abs(out[..., :3].astype(int) - [180, 90, 40]).max() < 10 and out[..., 3].max() == 0
    small = vtf.resize(Image.fromarray(a), (1, 1))
    assert np.abs(np.array(small.getpixel((0, 0))[:3]) - [180, 90, 40]).max() <= 1


def test_vtf_iris_is_clamped_and_size_checked():
    im = Image.new("RGBA", (32, 32))
    assert struct.unpack_from("<I", vtf.write(im, clamp=True), 20)[0] & 0xC == 0xC
    with pytest.raises(ValueError):
        vtf.write(Image.new("RGB", (100, 64)))


def test_gma_layout():
    data = gma.write("T", {"lua/autorun/A.lua": b"hello", "models/x.mdl": b"12345678"})
    assert data[:5] == b"GMAD\x03" and b"lua/autorun/a.lua\0" in data
    assert struct.unpack("<I", data[-4:])[0] == zlib.crc32(data[:-4])
    assert data[:-4].endswith(b"hello12345678")


@pytest.mark.parametrize("name,want", [("My Head!", "my_head"), ("../../etc", "etc"), ("Ünï", "n"), ("", "head")])
def test_slug_is_path_safe(name, want):
    assert slugify(name) == want


@pytest.mark.parametrize("path", ["models/player/group01/male_07", "models/humans/group01/female_04"])
def test_mdl_no_op_patch_is_lossless(content, path):
    m = mdl.load(content, path)
    v = m.verts
    m.set_vertices(v["pos"].copy(), v["normal"].copy(), m.tangents[:, :3].copy())
    out_mdl, out_vvd = m.finish()
    assert out_vvd == content.read(path + ".vvd")
    assert out_mdl[:76] == content.read(path + ".mdl")[:76]


def test_mdl_patch_survives_reparse(content):
    p = "models/player/group01/male_07"
    m = mdl.load(content, p)
    pos = m.verts["pos"] + np.float32([0, 0, 1])
    m.set_vertices(pos, m.verts["normal"])
    m.add_material_dir("models\\headmorph\\x\\")
    m.rename("headmorph/x/player.mdl")
    a, b = m.finish()
    n = mdl.Mdl(a, b, content.read(p + ".dx90.vtx"))
    assert np.allclose(n.verts["pos"], pos) and n.name == "headmorph/x/player.mdl"
    assert n.cdmaterials[0] == "models\\headmorph\\x\\" and len(n.cdmaterials) == 4
    assert struct.unpack_from("<i", a, 76)[0] == len(a)


def test_the_version_is_the_same_everywhere():
    import tomllib
    from pathlib import Path

    from headmorph import BUILD

    root = Path(__file__).parent.parent
    version = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    assert version.removesuffix(".0") == BUILD
    assert f"headmorph-{version}.zip" in (root / "README.md").read_text("utf-8")
