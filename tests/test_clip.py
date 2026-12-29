"""rillfacet.web.clip: records as single files for <rillfacet-clip>.

    PYTHONPATH=python python -m pytest tests -q
"""

import base64
import re

import numpy as np
import pytest

from rillfacet.scene_api import Material, Scene, box_mesh, segment_palette
from rillfacet.web.clip import embed_dir, read_clip, write_clip, write_html
from rillfacet.web.record import Recorder
from rillfacet.web.replay import CHUNK_TICKS, decode_chunk

try:
    embed_dir()
    needs_embed = pytest.mark.skipif(False, reason="")
except FileNotFoundError as e:
    needs_embed = pytest.mark.skip(reason=str(e))


def record(steps=300):
    """Two bodies (one at rest) with everything a clip keeps or drops."""
    sc, rec = Scene(), Recorder()
    v, t = box_mesh([[0, 0, 0], [2, 0, 0]], [[1, 1, 1], [3, 1, 1]])
    m = sc.rigid_mesh("bodies", v, np.repeat([0, 1], 8), t, [0, 12, 24],
                      uvs=np.zeros((16, 2)), materials=[Material("paint")])
    sc.labels("force", [[0, 0, 1]], fmt="{:.1f}")
    sc.images("cams", 1, ["front"], 4, 4)
    sc.look_at((5, -5, 3), (0, 0, 0))
    poses = np.zeros((steps + 1, 1, 2, 7), np.float32)
    poses[..., 6] = 1.0
    poses[:, 0, 1, 0] = np.linspace(0.0, 2.0, steps + 1)
    m.set_poses(poses[0])
    sc.add_backend(rec)
    rec.start(sc)
    for k in range(1, steps + 1):
        rec.tick(k)
        m.set_poses(poses[k])
        sc.objects["force"].set_values([k])
        sc.objects["cams"].set_images(np.zeros((1, 1, 4, 4, 3), np.uint8))
    return rec.finish(), poses


def test_clip_holds_the_whole_replay(tmp_path):
    rec, poses = record()
    msg = read_clip(write_clip(tmp_path / "a.rfclip", rec, tick_seconds=0.02,
                               name="push"))
    rp = msg["replay"]
    assert (rp["name"], rp["duration"], rp["tick_seconds"]) == ("push", 300, 0.02)
    assert [list(p) for p in rp["scene"]["camera"]] == [[5, -5, 3], [0, 0, 0]]
    i = next(i for i, t in enumerate(rp["tracks"]) if t["field"] == "poses")
    pose = rp["tracks"][i]["pose"]
    assert len(msg["chunks"]) == pose["chunks"] == -(-301 // CHUNK_TICKS)
    q = np.concatenate([decode_chunk(c) for c in msg["chunks"]])
    x = (q[:, 0, 0, 0] + 32768.0) / 65535.0 * pose["pos_span"][0] + pose["pos_lo"][0]
    assert np.abs(x - poses[:, 0, 1, 0]).max() < 1e-4
    assert pose["static_mask"].tolist() == [1, 0]


def test_clip_leaves_out_what_viewers_ignore(tmp_path):
    rec, _ = record(3)
    rp = read_clip(write_clip(tmp_path / "a.rfclip", rec, tick_seconds=0.02))["replay"]
    objs = {o["name"]: o for o in rp["scene"]["objects"]}
    assert set(objs) == {"bodies", "force"}
    assert "materials" not in objs["bodies"]["attrs"]
    assert not {"uvs", "metric_uvs", "triangle_material"} & set(objs["bodies"]["arrays"])
    assert {t["object"] for t in rp["tracks"]} == {"bodies", "force"}
    # The record itself is untouched.
    assert "cams" in {o["name"] for o in rec.snapshot["objects"]}


def test_same_record_gives_the_same_bytes(tmp_path):
    rec, _ = record(5)
    a, b = (write_clip(tmp_path / n, rec, tick_seconds=0.02) for n in "ab")
    assert a.read_bytes() == b.read_bytes()


def test_read_clip_rejects_other_messages(tmp_path):
    import gzip

    from rillfacet.web.protocol import encode
    p = tmp_path / "x"
    p.write_bytes(gzip.compress(encode(dict(type="hello"))))
    with pytest.raises(ValueError, match="not a version 1 clip"):
        read_clip(p)


def test_segment_palette_is_the_native_default():
    import rillfacet
    v, t = box_mesh(np.arange(15).reshape(5, 3), np.arange(15).reshape(5, 3) + 1)
    viewer = rillfacet.Viewer(headless=True, width=64, height=64)
    m = viewer.scene.add_mesh("m")
    m.set_geometry(v, t.astype(np.uint32))
    m.set_segments((12 * np.arange(6)).astype(np.uint32), list("abcde"))
    native = np.array([tuple(m.segment_color(k)) for k in range(5)])
    np.testing.assert_allclose(segment_palette(5), native, atol=1e-5)


def test_deforming_clip_is_thinned_and_has_its_range(tmp_path):
    from rillfacet.scene_api import Quantity
    from rillfacet.web.record import decode_sample_chunk
    s, r = Scene(), Recorder()
    u = np.linspace(0, 1, 50)
    rope = s.curves("rope", np.stack([u, 0 * u, 0 * u], 1),
                    quantity=Quantity("height", unit="m"))
    s.add_backend(r)
    r.start(s)
    for k in range(1, 102):
        r.tick(k)
        z = np.sin(6 * u + 0.05 * k)
        rope.set_vertices(np.stack([u, 0 * u, z], 1), z)
    msg = read_clip(write_clip(tmp_path / "a.rfclip", r.finish(), tick_seconds=0.01))
    tracks = {t["field"]: (i, t) for i, t in enumerate(msg["replay"]["tracks"])}
    i, t = tracks["vertices"]                        # 100 Hz -> 25 Hz, and the last
    assert t["t"].tolist() == [*range(0, 101, 4), 101]
    q = t["quant"]
    assert (list(q["shape"]), q["bits"], q["chunks"]) == ([1, 50, 3], 14, 1)
    c = next(c for c in msg["chunks"] if c["track"] == i)
    x = decode_sample_chunk(c["data"], c["count"], c["shape"]) / (2**14 - 1.0)
    x = x * q["span"] + q["lo"]
    np.testing.assert_allclose(x[-1, 0, :, 2], np.sin(6 * u + 5.05), atol=2e-4)
    assert tracks["values"][1]["quant"]["bits"] == 12
    lo, hi = msg["replay"]["scene"]["objects"][0]["attrs"]["quantity"]["range"]
    assert (round(lo, 2), round(hi, 2)) == (-1, 1)


def page_clip(path):
    """The clip inside a page of write_html, as read_clip reads it."""
    data = re.search(r'src="data:[^,]*,([^"]*)"', path.read_text("utf-8"))[1]
    clip = path.with_suffix(".rfclip")
    clip.write_bytes(base64.b64decode(data))
    return read_clip(clip)


def test_a_scene_is_a_still_clip(tmp_path):
    sc = Scene()
    v, t = box_mesh([[0, 0, 0]], [[1, 1, 1]])
    sc.deformable_mesh("box", v, t)
    rp = read_clip(write_clip(tmp_path / "a.rfclip", sc))["replay"]
    assert rp["duration"] == 0
    assert [o["name"] for o in rp["scene"]["objects"]] == ["box"]


def test_a_recording_needs_its_tick_duration(tmp_path):
    rec, _ = record(3)
    with pytest.raises(ValueError, match="tick_seconds"):
        write_clip(tmp_path / "a.rfclip", rec)


@needs_embed
def test_html_is_one_file_with_the_clip_inside(tmp_path):
    rec, _ = record(5)
    p = write_html(tmp_path / "a.html", rec, tick_seconds=0.02,
                   title="Push & slide", caption="<b>two</b> boxes")
    text = p.read_text("utf-8")
    assert page_clip(p)["replay"]["duration"] == 5
    assert "<h1>Push &amp; slide</h1>" in text and "<b>two" not in text
    # Nothing is loaded from elsewhere, and the script ends where it should.
    assert not re.search(r'(src|href)="(?!data:)', text)
    assert text.count("</script>") == 2


@needs_embed
def test_html_of_a_clip_file_keeps_its_bytes(tmp_path):
    rec, _ = record(5)
    clip = write_clip(tmp_path / "a.rfclip", rec, tick_seconds=0.02)
    before = clip.read_bytes()
    p = write_html(tmp_path / "b.html", clip)
    page_clip(p)
    assert p.with_suffix(".rfclip").read_bytes() == before
    with pytest.raises(ValueError, match="theme"):
        write_html(tmp_path / "c.html", clip, theme="blue")
