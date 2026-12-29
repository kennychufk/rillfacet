"""Recorded scenes as files for web pages and for sending to people.

:func:`write_html` makes one self-contained page: it opens with a double-click
and needs no server, no network and no install. :func:`write_clip` makes a
``.rfclip`` for ``<rillfacet-clip src="NAME.rfclip">``, the same small WebGL2
viewer inside a page of your own; its script is in :func:`embed_dir`. Readers
orbit, zoom and scrub either like a video.

Both take a :class:`~rillfacet.scene_api.Scene` as it is, or a finished
recording::

    from rillfacet.scene_api import Scene
    from rillfacet.web.clip import write_html
    from rillfacet.web.record import Recorder

    scene, rec = Scene(), Recorder()
    mesh = scene.rigid_mesh("bodies", ...)
    scene.look_at(eye, target)              # where the reader starts
    mesh.set_poses(poses)
    write_html("start.html", scene)         # a still scene

    scene.add_backend(rec)
    rec.start(scene)
    for k in range(1, steps + 1):
        simulate()
        rec.tick(k)
        mesh.set_poses(poses)
    write_html("slide.html", rec.finish(), tick_seconds=dt)

Rigid bodies cost little (tens of KB). Cloth, ropes and soft bodies store every
vertex: they are thinned to ``rate`` samples a second, which playback
interpolates, and ``bits`` per coordinate, e.g. about 90 KB a second for a
cloth of 1,000 vertices colored by its speed. A page adds about 300 KB for the
viewer.

A clip is one gzipped message of the wire protocol (:mod:`.protocol`):
``{"type": "clip", "version": 1, "replay": <the replay message>, "chunks":
[<replay_chunk messages>]}``, see :mod:`.replay`. What only camera renderers
use (materials, UVs, images, ...) is left out.
"""
from __future__ import annotations

import base64
import gzip
import html
import os
import pathlib

import numpy as np

from ..scene_api import Scene
from .protocol import decode, encode
from .record import (Record, Recorder, decode_samples, encode_samples,
                     is_samples)
from .replay import ReplayData

__all__ = ["write_html", "write_clip", "read_clip", "embed_dir"]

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


def _clip_bytes(source, tick_seconds, name, rate, bits) -> bytes:
    if isinstance(source, Scene):
        rec = Recorder()
        rec.start(source)
        record = rec.finish()
    else:
        record = source
    if tick_seconds is None:
        if any(len(t) and t[-1] > 0 for t, _ in record.tracks.values()):
            raise ValueError("tick_seconds: a recording needs the duration "
                             "of one Recorder tick in seconds")
        tick_seconds = 1.0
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
    # mtime=0: the same record gives the same bytes.
    return gzip.compress(encode(msg), 9, mtime=0)


def write_clip(path, source, *, tick_seconds: float | None = None,
               name: str = "", rate: float = 25.0,
               bits: int = 14) -> pathlib.Path:
    """Write a ``.rfclip`` for ``<rillfacet-clip>``.

    Args:
        path: The file to write.
        source: A :class:`~rillfacet.web.record.Record`
            (:meth:`Recorder.finish() <rillfacet.web.record.Recorder.finish>`),
            or a :class:`~rillfacet.scene_api.Scene` to show as it is, still.
        tick_seconds: Duration of one recorder tick. Required for a record.
        name: Stored in the file.
        rate: Samples a second kept of cloth, soft bodies and ropes. Playback
            interpolates between them; fewer make a smaller file.
        bits: Bits per coordinate of the same (their values take at most 12).

    The view starts at the scene's camera (``Scene.look_at``), or frames
    everything. Returns ``path``.
    """
    path = pathlib.Path(path)
    path.write_bytes(_clip_bytes(source, tick_seconds, name, rate, bits))
    return path


#: The page of :func:`write_html`. The viewer follows the page's colors.
_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: {scheme}; }}
body {{ margin: 0; height: 100vh; height: 100dvh; display: flex; flex-direction: column;
  background: {background}; color: {text};
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
header {{ padding: 12px 16px; }}
h1 {{ margin: 0; font-size: 17px; font-weight: 600; }}
header p {{ margin: 2px 0 0; max-width: 80ch; opacity: 0.75; white-space: pre-line; }}
rillfacet-clip {{ flex: 1; min-height: 0; aspect-ratio: auto; border-radius: 0; }}
</style>
</head>
<body>
{header}<rillfacet-clip label="{label}" src="data:application/octet-stream;base64,{clip}"></rillfacet-clip>
<script>globalThis.rillfacetFont = {{
info: "data:application/json;base64,{font_info}",
image: "data:image/png;base64,{font_image}" }};</script>
<script type="module">{script}</script>
</body>
</html>
"""


def write_html(path, source, *, tick_seconds: float | None = None,
               title: str = "", caption: str = "", theme: str | None = None,
               rate: float = 25.0, bits: int = 14) -> pathlib.Path:
    """Write one HTML file with a 3D viewer of ``source`` inside.

    The file opens with a double-click in any browser with WebGL2, offline.
    Readers drag to orbit, Ctrl/Cmd + wheel to zoom, and scrub the time.

    Args:
        path: The file to write.
        source: A :class:`~rillfacet.web.record.Record`, a
            :class:`~rillfacet.scene_api.Scene` to show as it is, still, or
            the path of a ``.rfclip``.
        tick_seconds: Duration of one recorder tick. Required for a record.
        title: Heading, and the browser tab's title (default: the file name).
        caption: Text under the heading: say what is shown and what to look
            for.
        theme: ``"light"`` or ``"dark"``. Default: the reader's system.
        rate: As in :func:`write_clip`.
        bits: As in :func:`write_clip`.

    Returns ``path``. Raises :class:`FileNotFoundError` when the web client is
    not built (see :func:`embed_dir`).
    """
    if theme not in (None, "light", "dark"):
        raise ValueError(f"theme must be 'light', 'dark' or None, not {theme!r}")
    path = pathlib.Path(path)
    if isinstance(source, (str, os.PathLike)):
        read_clip(source)                     # raises if it is not a clip
        clip = pathlib.Path(source).read_bytes()
    else:
        clip = _clip_bytes(source, tick_seconds, title, rate, bits)
    embed = embed_dir()

    def b64(data: bytes) -> str:
        return base64.b64encode(data).decode("ascii")

    script = (embed / "rillfacet-embed.js").read_text("utf-8")
    # "</script" would end the script element, "<!--" change how it is parsed.
    script = script.replace("</script", "<\\/script").replace("<!--", "<\\!--")
    header = "".join([f"<h1>{html.escape(title)}</h1>" if title else "",
                      f"<p>{html.escape(caption)}</p>" if caption else ""])
    light, dark = ("#ffffff", "#24262b"), ("#17181b", "#e4e6ea")
    colors = {"light": light, "dark": dark}.get(theme) or tuple(
        f"light-dark({a}, {b})" for a, b in zip(light, dark))
    path.write_text(_PAGE.format(
        title=html.escape(title or path.stem),
        label=html.escape(caption or title or "3D view of a scene"),
        header=f"<header>{header}</header>\n" if header else "",
        scheme=theme or "light dark", background=colors[0], text=colors[1],
        clip=b64(clip),
        font_info=b64((embed / "font" / "label.json").read_bytes()),
        font_image=b64((embed / "font" / "label.png").read_bytes()),
        script=script), encoding="utf-8")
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
