"""Clips: recorded scene sessions as single files for web pages.

A clip plays in ``<rillfacet-clip src="NAME.rfclip">``, a small WebGL2 viewer
that needs no server: readers orbit, zoom and scrub it like a video. The
element is one script, :func:`embed_dir`, to copy next to the page::

    from rillfacet.scene_api import Scene
    from rillfacet.web.clip import write_clip
    from rillfacet.web.record import Recorder

    scene, rec = Scene(), Recorder()
    mesh = scene.rigid_mesh("bodies", ...)
    scene.look_at(eye, target)              # where the reader starts
    mesh.set_poses(poses)
    scene.add_backend(rec)
    rec.start(scene)
    for k in range(1, steps + 1):
        simulate()
        rec.tick(k)
        mesh.set_poses(poses)
    write_clip("slide.rfclip", rec.finish(), tick_seconds=dt)

Rigid bodies cost little (tens of KB). Cloth, ropes and soft bodies store every
vertex: they are thinned to ``rate`` samples a second, which playback
interpolates, and ``bits`` per coordinate, e.g. about 90 KB a second for a
cloth of 1,000 vertices colored by its speed.

The file is one gzipped message of the wire protocol (:mod:`.protocol`):
``{"type": "clip", "version": 1, "replay": <the replay message>, "chunks":
[<replay_chunk messages>]}``, see :mod:`.replay`. What only camera renderers
use (materials, UVs, images, ...) is left out.
"""
from __future__ import annotations

import gzip
import pathlib

import numpy as np

from .protocol import decode, encode
from .record import Record, decode_samples, encode_samples, is_samples
from .replay import ReplayData

__all__ = ["write_clip", "read_clip", "embed_dir"]

VERSION = 1

#: Object kinds the viewers draw, and what they need of a rigid mesh.
_KINDS = ("rigid_mesh", "mesh", "curves", "boxes", "points", "polyline",
          "labels")
_RIGID_ARRAYS = ("local_vertices", "vertex_body", "triangles",
                 "body_triangle_offsets", "offsets", "segment_colors",
                 "segment_visible")


def _strip(snapshot: dict) -> dict:
    objects = []
    for o in snapshot["objects"]:
        if o["kind"] not in _KINDS:
            continue
        if o["kind"] == "rigid_mesh":
            attrs = {k: v for k, v in o["attrs"].items() if k != "materials"}
            o = dict(o, attrs=attrs, arrays={
                k: a for k, a in o["arrays"].items() if k in _RIGID_ARRAYS})
        objects.append(o)
    return dict(snapshot, objects=objects)


def _thin(t, v, tick_seconds: float, rate: float, bits: int):
    """A track of :func:`encode_samples` at about ``rate`` samples a second:
    the first, the last, and those in between at least that far apart."""
    v = decode_samples(v) if isinstance(v, dict) else np.asarray(v)
    v = v.reshape(*v.shape[:3], -1)
    gap = (1.0 / (rate * tick_seconds) if rate * tick_seconds > 0 else 0) - 1e-6
    keep = [0] if len(t) else []
    for k in range(1, len(t)):
        if t[k] - t[keep[-1]] >= gap or k == len(t) - 1:
            keep.append(k)
    return np.asarray(t)[keep], encode_samples(v[keep], bits)


def write_clip(path, record: Record, *, tick_seconds: float, name: str = "",
               rate: float = 25.0, bits: int = 14) -> pathlib.Path:
    """Write ``record`` (:meth:`Recorder.finish`) as the clip ``path``.
    ``tick_seconds`` is the duration of one recorder tick. The view starts at
    the scene's camera (``Scene.look_at``), or frames everything. ``rate``
    (Hz) and ``bits`` are those of deformable meshes and curves: lower ones
    make smaller files (values that color them take at most 12 bits)."""
    snapshot = _strip(record.snapshot)
    kept = {o["name"] for o in snapshot["objects"]}
    tracks = {}
    for (obj, field), (t, v) in record.tracks.items():
        if obj not in kept:
            continue
        if isinstance(v, dict) and "starts" in v or (
                not isinstance(v, dict) and is_samples(field, v)):
            t, v = _thin(t, v, tick_seconds, rate,
                         bits if field == "vertices" else min(bits, 12))
        tracks[(obj, field)] = (t, v)
    rec = Record(snapshot, tracks)
    data = ReplayData({}, rec, {}, source="clip", name=name,
                      tick_seconds=tick_seconds)
    msg = dict(type="clip", version=VERSION, replay=data.header(0),
               chunks=list(data.chunks(0)))
    path = pathlib.Path(path)
    # mtime=0: the same record gives the same bytes.
    path.write_bytes(gzip.compress(encode(msg), 9, mtime=0))
    return path


def read_clip(path) -> dict:
    """The clip's message, arrays as numpy views (for tests and tools)."""
    msg = decode(gzip.decompress(pathlib.Path(path).read_bytes()))
    if msg.get("type") != "clip" or msg.get("version") != VERSION:
        raise ValueError(f"{path}: not a version {VERSION} clip")
    return msg


def embed_dir() -> pathlib.Path:
    """Directory of the ``<rillfacet-clip>`` element: serve or copy it whole
    and load ``rillfacet-embed.js`` from it as a module script. It is part of
    the web client, so an install without that has none."""
    d = pathlib.Path(__file__).parent / "static" / "embed"
    if not (d / "rillfacet-embed.js").is_file():
        raise FileNotFoundError(f"{d}: the web client is not built "
                                "(npm ci && npm run build in rillfacet/web)")
    return d
