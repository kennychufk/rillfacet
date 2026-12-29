"""rillfacet.web.record: recording scene sessions and reading them back.

    PYTHONPATH=python python -m pytest tests -q
"""

import os

import numpy as np
import pytest

from rillfacet.scene_api import Scene, box_mesh
from rillfacet.web.record import (Recorder, decode_poses, decode_samples,
                                 encode_poses, encode_samples,
                                 pose_codec_error, read_index, read_record,
                                 RecordWriter, write_record)


def unit_pose(n, B):
    p = np.zeros((n, B, 7), np.float32)
    p[..., 6] = 1.0
    return p


def scene_with_recorder():
    sc = Scene()
    v, t = box_mesh([[0, 0, 0]], [[1, 1, 1]])
    body = np.zeros(len(v), int)
    rm = sc.rigid_mesh("bodies", np.concatenate([v, v]), np.r_[body, body + 1],
                       np.concatenate([t, t + len(v)]), [0, 12, 24], instances=2)
    rm.set_poses(unit_pose(2, 2))
    bars = sc.boxes("bars", [[0, 0, 0]], [[1, 1, 1]])
    lab = sc.labels("vals", [[0, 0, 0], [1, 0, 0]], fmt="{:.2f}")
    rec = Recorder()
    sc.add_backend(rec)
    return sc, rm, bars, lab, rec


def test_pose_codec_roundtrip_static_bodies_and_wraparound():
    rng = np.random.default_rng(0)
    K, n, B = 300, 2, 3
    poses = np.zeros((K, n, B, 7), np.float32)
    t = np.linspace(0, 1, K)[:, None]
    poses[:, :, 0, :3] = rng.normal(size=(n, 3)) * 0.01           # static body 0
    poses[:, :, 0, 6] = 1.0
    poses[:, :, 1, :3] = (np.sin(7 * t) * 2.0)[:, :, None]         # smooth
    poses[:, :, 2, :3] = np.where(t > 0.5, 3.0, -3.0)[:, :, None]  # jump: full-range deltas
    q = rng.normal(size=(K, n, 2, 4))
    poses[:, :, 1:, 3:] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    enc = encode_poses(poses)
    assert enc["static_mask"].tolist() == [True, False, False]
    dec = decode_poses(enc)
    assert np.array_equal(dec[:, :, 0], poses[:, :, 0])
    err = np.abs(dec[..., :3] - poses[..., :3]).max()
    assert err <= 1.01 * pose_codec_error(enc) + 1e-6
    assert np.abs(dec[..., 3:] - poses[..., 3:]).max() < 1e-4


def test_recorder_tracks_initial_state_and_updates():
    sc, rm, bars, lab, rec = scene_with_recorder()
    sc.set_channels(stale=np.ones(2))          # before start: not recorded
    sc.channels.clear()
    rec.start(sc, t=0)
    for k in range(1, 4):
        rec.tick(k)
        p = unit_pose(2, 2)
        p[:, :, 0] = k
        rm.set_poses(p)
        if k == 3:
            bars.set_boxes([[0, 0, 0]], [[2, 1, 1]], colors=[(1, 0, 0)])
            lab.set_values([1.0, 2.0])
            sc.set_channels(flux=np.array([0.5, 0.25]))
    r = rec.finish()
    t, v = r.track("bodies", "poses")
    assert t.tolist() == [0, 1, 2, 3] and v.shape == (4, 2, 2, 7)
    assert v[3, 0, 0, 0] == 3.0
    assert r.track("bars", "hi")[0].tolist() == [0, 3]      # initial + update
    assert r.track("vals", "values")[1][-1].tolist() == [1.0, 2.0]
    assert r.track("channels", "flux")[0].tolist() == [3]
    # The stored snapshot is static: no poses, no label values, no channels.
    objs = {o["name"]: o for o in r.snapshot["objects"]}
    assert "poses" not in objs["bodies"]["arrays"]
    assert "values" not in objs["vals"]["arrays"]
    assert r.snapshot["channels"] == {}
    # Not recording: updates are ignored.
    rm.set_poses(unit_pose(2, 2))
    assert not rec._tracks


def test_recorder_tracks_recolors_and_ignores_display():
    sc, rm, bars, lab, rec = scene_with_recorder()
    rm.set_display(visible=False)
    rec.start(sc, t=0)
    rec.tick(2)
    rm.set_segment_colors([(1, 0, 0), (0.5, 0.5, 0.5), (0, 1, 0),
                           (0.5, 0.5, 0.5)])
    rm.set_display(opacity=0.5)                # not a track
    bars.set_display(opacity=0.5)              # nor a boxes update
    r = rec.finish()
    t, c = r.track("bodies", "segment_colors")  # initial + the recolor
    assert t.tolist() == [0, 2] and c[1, 0].tolist() == [1, 0, 0]
    assert r.track("bars", "lo")[0].tolist() == [0]
    assert not any(f == "display" for _, f in r.tracks)
    objs = {o["name"]: o for o in r.snapshot["objects"]}
    assert objs["bodies"]["attrs"]["display"] == {"visible": False}


def test_recorder_copies_cuda_tensors():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    sc, rm, _, _, rec = scene_with_recorder()
    rec.start(sc)
    base = torch.as_tensor(unit_pose(2, 2), device="cuda")
    for k in range(1, 700):                     # more than one pinned chunk
        rec.tick(k)
        p = base.clone()
        p[:, :, 0] = k
        rm.set_poses(p)                         # p is reused/freed right away
    t, v = rec.finish().track("bodies", "poses")
    assert len(t) == 700 and np.array_equal(v[1:, 0, 0, 0], np.arange(1, 700))


def test_write_read_index_and_shared_scene(tmp_path):
    root = str(tmp_path / "evals")
    writer = RecordWriter(root)
    for step in (10, 20):
        sc, rm, _, lab, rec = scene_with_recorder()
        rec.start(sc)
        rec.tick(1)
        p = unit_pose(2, 2)
        p[1, 1, :3] = (step, 0, 0)
        rm.set_poses(p)
        lab.set_values([step, 0])
        writer.submit(f"t{step}", rec.finish(), meta=dict(timestep=step),
                      summary=dict(batch=dict(success=step / 100)))
    writer.flush()
    writer.close()
    assert not writer.errors
    assert len(os.listdir(os.path.join(root, "scenes"))) == 1    # one scene
    idx = read_index(root)
    assert [e["id"] for e in idx] == ["t10", "t20"]
    assert idx[1]["summary"] == {"success": 0.2}
    meta, r, summary = read_record(os.path.join(root, "t20"))
    assert meta["timestep"] == 20 and summary["batch"]["success"] == 0.2
    t, v = r.track("bodies", "poses")
    assert t.tolist() == [0, 1]
    assert abs(v[1, 1, 1, 0] - 20) <= pose_codec_error(
        encode_poses(v)) + 1e-3
    assert [o["name"] for o in r.snapshot["objects"]] == ["bodies", "bars", "vals"]
    # Rewriting an id replaces its index entry.
    sc, _, _, _, rec = scene_with_recorder()
    rec.start(sc)
    write_record(root, "t10", rec.finish(), meta=dict(timestep=10),
                 summary=dict(batch={}))
    assert [e["id"] for e in read_index(root)] == ["t20", "t10"]


def test_record_with_render_only_objects(tmp_path):
    """Materials, lights and camera sensors ride along in the snapshot."""
    from rillfacet.scene_api import Material
    sc = Scene()
    v, t = box_mesh([[0, 0, 0]], [[1, 1, 1]])
    rm = sc.rigid_mesh("bodies", v, np.zeros(len(v), int), t, [0, 12],
                       instances=2, materials=[Material("m", (1, 0, 0))])
    rm.set_poses(unit_pose(2, 1))
    sc.light("sun", "directional", intensity=2.0)
    sc.camera_sensor("wrist", 8, 8, np.eye(3), mount=rm)
    rec = Recorder()
    sc.add_backend(rec)
    rec.start(sc)
    rec.tick(1)
    rm.set_materials(roughness=0.1)
    writer = RecordWriter(str(tmp_path))
    writer.submit("t0", rec.finish(), meta={}, summary={})
    writer.flush()
    writer.close()
    assert not writer.errors
    _, r, _ = read_record(os.path.join(str(tmp_path), "t0"))
    objs = {o["name"]: o for o in r.snapshot["objects"]}
    assert objs["sun"]["kind"] == "light"
    assert objs["wrist"]["attrs"]["mount"] == "bodies"
    assert objs["bodies"]["attrs"]["materials"][0]["name"] == "m"


def image_record(K=5, n=2, C=4, H=48, W=64):
    x = np.zeros((K, n, C, H, W, 3), np.uint8)
    for k in range(K):
        for e in range(n):
            for c in range(C):
                x[k, e, c] = (30 * k + 40, 40 * e + 30, 30 * c + 40)
    rec = Recorder()
    sc = Scene(rec)
    cams = sc.images("cams", n, [f"v{c}" for c in range(C)], H, W)
    cams.set_images(x[0])
    rec.start(sc, t=0)
    for k in range(1, K):
        rec.tick(25 * k)
        cams.set_images(x[k])
    return rec.finish(), x


def test_image_track_is_jpeg_in_its_own_file(tmp_path):
    record, x = image_record()
    t, v = record.track("cams", "images")
    assert t.tolist() == [0, 25, 50, 75, 100] and v.shape == x.shape
    d = write_record(str(tmp_path), "r", record, meta={}, summary={})
    assert os.path.getsize(os.path.join(d, "images_0.bin")) < x.size / 4
    _, back, _ = read_record(d)
    t, v = back.track("cams", "images")
    assert v.shape == x.shape and np.abs(v.astype(int) - x).max() <= 4

    # the raw form leaves the bytes on disk until asked for
    _, raw, _ = read_record(d, raw_poses=True)
    enc = raw.track("cams", "images")[1]
    assert "data" not in enc and enc["offsets"][-1] == os.path.getsize(enc["path"])

    # pruning a record's frames leaves a record without images
    os.remove(os.path.join(d, "images_0.bin"))
    _, pruned, _ = read_record(d)
    assert ("cams", "images") not in pruned.tracks


def test_images_shape_is_checked_and_scene_rebuilds(tmp_path):
    from rillfacet.web.replay import build_scene, set_state
    record, x = image_record(K=2)
    d = write_record(str(tmp_path), "r", record, meta={}, summary={})
    _, back, _ = read_record(d)
    sc = Scene()
    build_scene(sc, back.snapshot)
    cams = sc.objects["cams"]
    assert cams.views == ["v0", "v1", "v2", "v3"]
    set_state(sc, back, 30)
    assert np.abs(cams.images.astype(int) - x[1]).max() <= 4
    with pytest.raises(ValueError):
        cams.set_images(np.zeros((1, 4, 48, 64, 3), np.uint8))


@pytest.mark.parametrize("bits", [16, 12])
def test_sample_codec_roundtrip(bits, monkeypatch):
    from rillfacet.web import record
    monkeypatch.setattr(record, "_SAMPLES", 20)
    rng = np.random.default_rng(0)
    v = np.cumsum(rng.normal(size=(50, 2, 30, 3)), axis=0).astype(np.float32)
    v[..., 2] *= 1e-3                                # one span for all axes
    e = encode_samples(v, bits)
    assert e["starts"].tolist() == [0, 20, 40] and len(e["offsets"]) == 4
    err = np.abs(decode_samples(e) - v).max()
    assert err < 0.51 * e["span"] / (2**bits - 1) + 1e-4 * e["span"] / 65535 + 1e-5
    # Constant, single and no samples.
    for x in (np.ones((3, 1, 4, 1)), v[:1], v[:0]):
        y = decode_samples(encode_samples(x))
        assert y.shape == x.shape
        np.testing.assert_allclose(y, x, atol=1e-3)


def test_deforming_objects_are_recorded(tmp_path):
    from rillfacet.scene_api import Quantity
    s, r = Scene(), Recorder()
    x = np.random.default_rng(1).uniform(size=(5, 3)).astype(np.float32)
    m = s.deformable_mesh("m", x, [[0, 1, 2], [2, 3, 4]],
                          quantity=Quantity("a", "face"))
    c = s.curves("c", x, quantity="s")
    p = s.points("p", x, (1, 0, 0), 0.1, quantity="q")
    s.add_backend(r)
    r.start(s)
    for k in range(1, 4):
        r.tick(10 * k)
        m.set_vertices(x + k, [k, 2 * k])
        c.set_vertices(x - k, x[:, 0] * k)
        p.set_points(x * k, radii=x[:, 1], values=x[:, 2] + k)
    rec = r.finish()
    objs = {o["name"]: o for o in rec.snapshot["objects"]}
    assert "vertices" not in objs["m"]["arrays"]     # they are the first sample
    write_record(tmp_path, "a", rec, meta={}, summary={})
    _, back, _ = read_record(tmp_path / "a")
    t, v = back.tracks[("m", "vertices")]
    assert t.tolist() == [0, 10, 20, 30] and v.shape == (4, 1, 5, 3)
    np.testing.assert_allclose(v[3, 0], x + 3, atol=1e-4)
    t, v = back.tracks[("m", "values")]
    np.testing.assert_allclose(v[:, 0], [[1, 2], [2, 4], [3, 6]], atol=1e-3)
    np.testing.assert_allclose(back.tracks[("p", "radii")][1][-1], x[:, 1])
    np.testing.assert_allclose(back.tracks[("p", "values")][1][-1], x[:, 2] + 3)
    # A scene rebuilt from the record.
    from rillfacet.web.replay import build_scene, set_state
    s2 = Scene()
    build_scene(s2, back.snapshot)
    set_state(s2, back, 20)
    objs = s2.objects
    np.testing.assert_allclose(objs["c"].vertices[0], x - 2, atol=1e-4)
    np.testing.assert_allclose(objs["m"].values[0], [2, 4], atol=1e-3)
    assert objs["c"].quantity.name == "s"


def test_recorder_copies_cuda_vertices():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    s, r = Scene(), Recorder()
    x = torch.rand(2, 5, 3, device="cuda")
    m = s.deformable_mesh("m", x, [[0, 1, 2]], quantity="q")
    s.add_backend(r)
    r.start(s)
    want = [x.cpu().numpy()]
    for k in range(1, 4):
        r.tick(k)
        x += 1
        m.set_vertices(x, x[..., 0])
        want.append(x.cpu().numpy())
    rec = r.finish()
    np.testing.assert_array_equal(rec.tracks[("m", "vertices")][1], want)
    np.testing.assert_array_equal(rec.tracks[("m", "values")][1],
                                  np.stack(want)[1:, ..., 0])


def test_a_changing_number_of_points_says_what_to_do():
    from rillfacet.scene_api import Scene
    sc, rec = Scene(), Recorder()
    contacts = sc.points("contacts", np.zeros((3, 3)), (1, 0, 0), 0.1)
    sc.add_backend(rec)
    rec.start(sc)
    with pytest.raises(ValueError, match=r"'contacts' points: shape changed from \(3, 3\) to \(2, 3\).*NaN"):
        contacts.set_points(np.zeros((2, 3)))
    contacts.set_points([[0, 0, 0], [1, 0, 0], [np.nan] * 3])
    assert rec.finish().track("contacts", "points")[1].shape == (2, 3, 3)
