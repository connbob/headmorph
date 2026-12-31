import socket
import time
import urllib.request

import cv2
import numpy as np
import pytest
from conftest import png, shot
from fastapi.testclient import TestClient

from headmorph import server


@pytest.fixture
def client(content, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", tmp_path)
    monkeypatch.setattr(server.access, "token", None)
    server.sessions.clear()
    return TestClient(server.app)


def test_photo_to_export(client, tmp_path):
    sid = client.post("/api/sessions").json()["id"]
    r = client.post(f"/api/sessions/{sid}/photos", files=[("files", ("a.png", png(shot("male_02")))), ("files", ("b.txt", b"x"))]).json()
    assert len(r["added"]) == 1 and r["errors"][0]["name"] == "b.txt"
    p = client.post(f"/api/sessions/{sid}/preview", json={"base": "male_05"}).json()
    assert {x["kind"] for x in p["parts"]} == {"face", "eye", "mouth", "body"} and p["iris"] is None or p["iris"].startswith("#")
    body = {"settings": {"base": "male_05"}, "title": "Bob", "size": 512}
    assert client.post(f"/api/sessions/{sid}/export", json=body | {"target": "gma"}).content[:4] == b"GMAD"
    assert client.post(f"/api/sessions/{sid}/export", json=body | {"target": "sbox"}).content[:2] == b"PK"
    # Survives a restart, then deletes completely.
    server.sessions.clear()
    assert len(client.get(f"/api/sessions/{sid}").json()["photos"]) == 1
    client.delete(f"/api/sessions/{sid}")
    assert not (tmp_path / sid).exists() and client.get(f"/api/sessions/{sid}").status_code == 404


def test_saved_heads(client, tmp_path):
    a = client.post("/api/sessions").json()["id"]
    assert client.get("/api/library").json() == []  # nothing in it yet
    client.post(f"/api/sessions/{a}/photos", files=[("files", ("a.png", png(shot("male_02"))))])
    client.patch(f"/api/sessions/{a}", json={"name": "Bob"})
    client.post(f"/api/sessions/{a}/preview", json={"base": "male_05", "hair_style": "buzz", "body": "female", "outfit": "group03"})
    b = client.post(f"/api/sessions/{a}/duplicate").json()["id"]
    server.sessions.clear()  # as after a restart
    heads = client.get("/api/library").json()
    assert {h["name"] for h in heads} == {"Bob", "Bob copy"} and all(h["photos"] == 1 and h["base"] == "male_05" for h in heads)
    assert client.get(f"/api/sessions/{b}/photos/{heads[0]['cover']}.jpg").headers["content-type"] == "image/jpeg"
    assert not server.sessions  # listing never opens them
    client.delete(f"/api/sessions/{a}")
    s = client.get(f"/api/sessions/{b}").json()
    assert s["settings"]["hair_style"] == "buzz" and s["settings"]["body"] == "female" and len(s["photos"]) == 1


def test_other_devices_only_see_heads_they_know(client, monkeypatch):
    ids = [client.post("/api/sessions").json()["id"] for _ in range(2)]
    for i in ids:
        client.patch(f"/api/sessions/{i}", json={"name": "x"})
    monkeypatch.setattr(server.access, "token", "sekrit")
    lan = TestClient(server.app, base_url="http://192.168.1.5:7860", client=("192.168.1.9", 5))
    lan.get("/?k=sekrit")
    assert lan.get("/api/library").json() == []
    assert [h["id"] for h in lan.get(f"/api/library?ids={ids[1]},../../etc").json()] == [ids[1]]


def test_touch_up_mask(client, tmp_path):
    sid = client.post("/api/sessions").json()["id"]
    pid = client.post(f"/api/sessions/{sid}/photos", files=[("files", ("a.png", png(shot("male_02"))))]).json()["added"][0]
    url = f"/api/sessions/{sid}/photos/{pid}"
    assert client.get(f"{url}/full.jpg").content[:2] == b"\xff\xd8" and client.get(f"{url}/mask.png").status_code == 404
    m = np.zeros((64, 64, 4), "u1")
    m[10:30, 10:30] = 255
    assert client.put(f"{url}/mask", content=png(m)).json()["photos"][0]["touched"] is True
    server.sessions.clear()
    assert client.get(f"/api/sessions/{sid}").json()["photos"][0]["touched"] is True
    assert client.put(f"{url}/mask", content=b"junk").status_code == 422
    assert client.put(f"{url}/mask", content=b"").json()["photos"][0]["touched"] is False
    client.delete(url)
    assert [p.name for p in (tmp_path / sid).iterdir()] == ["session.json"]


@pytest.mark.parametrize("bad", [{"hair_style": "x"}, {"body": "../x"}, {"outfit": "x"}, {"accessories": ["nope"]}, {"base": "nope"}])
def test_unknown_choices_are_refused(client, bad):
    sid = client.post("/api/sessions").json()["id"]
    assert client.post(f"/api/sessions/{sid}/preview", json=bad).status_code == 422


@pytest.mark.parametrize("ok,settings", [(True, {"sliders": {"jaw_width": 3}, "extreme": True}), (True, {"hair_style": "borrow", "hair_from": "female_04", "accessories": ["odessa"], "adjust": {"odessa": [1.1, 0.0, 0.0, 0.0]}}),
                                         (False, {"hair_from": "../x"}), (False, {"accessories": ["top_hat"] * 9}), (False, {"hair_style": "borrow", "hair_from": "addon:000000000000"})])
def test_new_choices(client, ok, settings):
    sid = client.post("/api/sessions").json()["id"]
    r = client.post(f"/api/sessions/{sid}/preview", json=settings)
    assert (r.status_code == 200) == ok and (ok or r.status_code == 422)
    if ok:
        server.sessions.clear()
        saved = client.get(f"/api/sessions/{sid}")
        assert saved.status_code == 404 or all(saved.json()["settings"][k] == v for k, v in settings.items())


def test_heads_saved_by_older_versions_still_open(client):
    old = {"base": "male_02", "hair_style": "wavy", "hair_length": 0.4, "fringe": 1, "hair_relief": 1, "glasses": "aviator", "sliders": {"mouth_crease": 1}}
    sid = client.post("/api/sessions").json()["id"]
    client.patch(f"/api/sessions/{sid}", json={"name": "x"})
    server.get(sid).settings = old
    s = client.get(f"/api/sessions/{sid}").json()["settings"]
    assert s["hair_style"] == "borrow" and s["hair_from"] == "chell" and s["accessories"] == ["kleiner"]
    assert client.post(f"/api/sessions/{sid}/preview", json=old).status_code == 200


def test_the_page_never_comes_from_an_older_copy(client):
    page = client.get("/").text
    assert f"app.js?v={server.BUILD}" in page and f"style.css?v={server.BUILD}" in page and "{build}" not in page + client.get("/phone").text
    assert f"?v={server.BUILD}" in server.Runner.urls()[0]
    assert client.get("/api/icon/user.png").content[:4] == b"\x89PNG" and client.get("/api/icon/nope.png").status_code == 404


def test_importing_an_addon(client, tmp_path, monkeypatch):
    from headmorph.source import addons

    monkeypatch.setattr(addons, "IMPORTED", tmp_path / "mine")
    r = client.post("/api/addons/mine", files={"file": ("x.rar", b"Rar!")})
    assert r.status_code == 422 and ".gma" in r.json()["detail"] and client.get("/api/addons/mine").json() == []
    monkeypatch.setattr(server.access, "token", "sekrit")
    lan = TestClient(server.app, base_url="http://192.168.1.5:7860", client=("192.168.1.9", 5))
    lan.get("/?k=sekrit")
    assert lan.post("/api/addons/mine", files={"file": ("x.gma", b"GMAD")}).status_code == 403


def test_hair_pictures(client):
    r = client.get("/api/hair/female_04.jpg")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert client.get("/api/hair/nobody.jpg").status_code == client.get("/api/wear/nobody.jpg").status_code == client.get("/api/bodies/male.jpg").status_code == 404 and client.get("/api/hair/addon:zz.jpg").status_code == 404


@pytest.mark.parametrize("yaw", [0, 30])
def test_overlay_lines_up_with_the_photo(client, yaw):
    """Seen from where the photo was taken, the head's landmarks fall on the photo's."""
    sid = client.post("/api/sessions").json()["id"]
    r = client.post(f"/api/sessions/{sid}/photos", files=[("files", (f"{y}.png", png(shot("male_02", y)))) for y in (0, yaw or -30)]).json()
    pid = r["added"][0 if yaw == 0 else 1]
    client.post(f"/api/sessions/{sid}/preview", json={"base": "male_07"})
    c = client.get(f"/api/sessions/{sid}/photos/{pid}/camera?head=male_07").json()
    s = server.get(sid)
    h, v = s.head(server.SettingsIn(base="male_07").settings(512)), s.photos[pid]["photo"].view
    d = h.warp.target[:468] - c["at"]
    x, y, z = (d @ np.array(c[k]) for k in ("right", "up", "back"))
    seen = np.stack([c["size"][0] / 2 + c["f"] * x / -z, c["size"][1] / 2 - c["f"] * y / -z], -1)
    assert (z < 0).all() and np.linalg.norm(seen - v.lms[:468, :2], axis=1).mean() < 0.035 * c["reach"]
    assert client.get(f"/api/sessions/{sid}/photos/{pid}/camera?head=nope").status_code == 404


def test_install_writes_addon(client, tmp_path, monkeypatch):
    addons = tmp_path / "addons"
    addons.mkdir()
    monkeypatch.setattr(server.vpk, "gmod_addons_dir", lambda: addons)
    sid = client.post("/api/sessions").json()["id"]
    r = client.post(f"/api/sessions/{sid}/export", json={"settings": {}, "title": "Bob", "size": 512, "target": "install"})
    assert r.status_code == 200 and (addons / "headmorph_bob/lua/autorun/headmorph_bob.lua").exists()


def test_phone_scan(client, tmp_path):
    f = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(f), cv2.VideoWriter_fourcc(*"mp4v"), 10, (480, 480))
    path = [(y, 0) for y in np.r_[np.zeros(3), np.linspace(0, -50, 9), np.linspace(-40, 50, 14)]] + [(0, 16), (0, -16)]
    for yaw, pitch in path:
        out.write(shot("male_08", yaw, pitch, 480)[..., ::-1])
    out.release()
    sid = client.post("/api/sessions").json()["id"]
    assert client.post(f"/api/sessions/{sid}/scan", files={"file": ("v.mp4", f.read_bytes())}).status_code == 200
    for _ in range(300):
        s = client.get(f"/api/sessions/{sid}").json()
        if not s["job"] or "error" in s["job"]:
            break
        time.sleep(0.1)
    assert s["job"] is None
    yaws = sorted(p["yaw"] for p in s["photos"])
    assert len(yaws) >= 6 and yaws[0] < -30 and yaws[-1] > 30 and min(map(abs, yaws)) < 8
    assert 2 <= sum(p["skin"] for p in s["photos"]) <= 4


def test_access_control(client, monkeypatch):
    assert client.get("/api/info", headers={"host": "evil.example"}).status_code == 403
    assert client.post("/api/sessions", headers={"origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/sessions/" + "../" * 3 + "etc").status_code in (404, 200)
    monkeypatch.setattr(server.access, "token", "sekrit")
    lan = TestClient(server.app, base_url="http://192.168.1.5:7860", client=("192.168.1.9", 5))
    assert lan.get("/api/info").status_code == 401
    assert lan.get("/?k=wrong").status_code == 401
    r = lan.get("/phone?s=abc&k=sekrit", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/phone?s=abc"
    assert lan.get("/api/info").json()["can_install"] is False
    sid = lan.post("/api/sessions").json()["id"]
    r = lan.post(f"/api/sessions/{sid}/export", json={"settings": {}, "title": "x", "target": "install"})
    assert r.status_code == 403


def test_first_run_uses_shipped_landmarks(content, tmp_path, monkeypatch):
    from headmorph import base, paths

    monkeypatch.setattr(paths, "CACHE", tmp_path)
    monkeypatch.setattr(base.landmarks, "detect", lambda im: pytest.fail("measured a stock head again"))
    base.load.cache_clear()
    seen = []
    server.prepare(lambda i, n: seen.append((i, n)))
    n = len(base.available())
    assert seen[0] == (0, n) and seen[-1] == (n, n)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"head6_{k}.jpg" for k in base.available())


@pytest.mark.parametrize("holder", ["0.0.0.0", "127.0.0.1"])
@pytest.mark.parametrize("lan", [False, True])
def test_port_in_use_is_refused(holder, lan):
    with socket.socket() as s:
        s.bind((holder, 0))
        s.listen()
        with pytest.raises(OSError):
            server.Runner().start(s.getsockname()[1], lan)


def test_runner_stops_and_restarts(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = server.Runner()
    for _ in range(2):
        run.start(port, False)
        with urllib.request.urlopen(run.urls()[0]) as r:
            assert r.status == 200
        run.stop()
        assert not run.running
