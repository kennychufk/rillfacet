"""Records of a scene session: what an eval episode looked like, replayable
without a simulator or a GPU.

A :class:`Recorder` is a ``scene_api`` backend. Between :meth:`Recorder.start`
and :meth:`Recorder.finish` it logs every scene update against a clock the
caller advances with :meth:`Recorder.tick` (e.g. the physics step index), as
TRACKS: ``(object, field)`` -> sample times ``t [K]`` + values ``[K, ...]``.
Rigid-mesh poses become the ``(name, "poses")`` track, deformable meshes and
curves their ``vertices`` and ``values``, box sets their
``lo``/``hi``/``colors``, labels their ``values``, channels
``("channels", name)``, and so on. Replay shows, at time ``t``, each track's
latest sample at or before ``t`` over the start snapshot.

On disk (:func:`write_record` / :func:`read_record`), a record is a
directory ``<root>/<id>/`` with ``meta.json`` (caller metadata + the track
manifest), ``tracks.npz`` and ``summary.json``; the start snapshot is stored
once per content hash as ``<root>/scenes/<hash>.npz`` and ``<root>/index.json``
lists the records (append-only). Pose tracks are compressed: bodies that
never move are stored once, the rest quantized to int16 (positions over
their range, quaternions over [-1, 1]); :func:`pose_codec_error` reports the
worst position error. Vertices and their values (every one moves) are 16-bit
too, in chunks a replay sends as they are (:func:`encode_samples`): a sample
per simulation step of a large cloth is still a lot of data, so update the
scene at the rate you want to watch, e.g. 50 Hz. Image tracks (:class:`~rillfacet.scene_api.Images`) are
JPEG sheets (:mod:`.images`) in a file of their own, ``images_<track>.bin``
with the offsets in ``tracks.npz``: replays read it only when asked to, and
deleting it leaves a record that replays without images.
:class:`RecordWriter` does the compression and file I/O on a background
thread.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import queue
import threading
import zlib

import numpy as np

from ..scene_api import (Backend, Boxes, Curves, DeformableMesh, Images,
                         Labels, Points, Polyline, RigidMesh, _host)
from .images import decode_images, encode_images

__all__ = ["Recorder", "Record", "RecordWriter", "write_record",
           "read_record", "read_index", "encode_poses", "decode_poses",
           "pose_codec_error", "encode_samples", "decode_samples",
           "decode_sample_chunk", "load_images"]

#: Samples per pinned host chunk for GPU tracks.
_CHUNK = 512

#: Largest number of samples, and of bytes before compression (at least 8
#: samples), of an :func:`encode_samples` chunk.
_SAMPLES, _SAMPLE_BYTES = 256, 1 << 22

#: Per object kind: snapshot arrays that are dynamic (recorded as tracks,
#: left out of the stored snapshot) and the updates that log the initial
#: dynamic state.
_DYNAMIC = {"rigid_mesh": ("poses",), "labels": ("values",),
            "mesh": ("vertices", "values"), "curves": ("vertices", "values")}
_INITIAL = {"rigid_mesh": ("poses", "colors"), "boxes": ("boxes",),
            "mesh": ("vertices", "values"), "curves": ("vertices", "values"),
            "labels": ("values",), "points": ("points",),
            "polyline": ("points",), "images": ("images",)}


class _Track:
    """Samples of one field. torch CUDA samples are copied without blocking
    into pinned host chunks (valid after a device sync); anything else is
    copied to numpy right away."""

    def __init__(self):
        self.t: list = []
        self._items: list = []             # numpy array | index of a GPU sample
        self._chunks: list = []            # pinned torch [_CHUNK, *shape]
        self._ngpu = 0
        self._shape = None

    def append(self, t: int, x) -> None:
        shape = tuple(np.shape(x))
        if self._shape is None:
            self._shape = shape
        elif shape != self._shape:
            raise ValueError(f"shape changed from {self._shape} to {shape} "
                             "during a recording")
        if hasattr(x, "is_cuda") and x.is_cuda:
            import torch
            i = self._ngpu % _CHUNK
            if i == 0:
                self._chunks.append(torch.empty((_CHUNK, *self._shape),
                                                dtype=x.dtype,
                                                pin_memory=True))
            self._chunks[-1][i].copy_(x.detach(), non_blocking=True)
            self._items.append(self._ngpu)
            self._ngpu += 1
        else:
            if hasattr(x, "detach"):
                x = x.detach().cpu().numpy()
            self._items.append(np.array(x, copy=True))
        self.t.append(int(t))

    def arrays(self):
        """``(t [K] int32, values [K, ...])``; call after a device sync."""
        t = np.asarray(self.t, np.int32)
        gpu = None
        if self._chunks:
            import torch
            gpu = torch.cat(self._chunks)[:self._ngpu].numpy()
            if self._ngpu == len(self._items):
                return t, gpu
        return t, np.stack([gpu[x] if isinstance(x, int) else x
                            for x in self._items])


class Record:
    """A finished recording: the start ``snapshot`` (``Scene.snapshot()``)
    and ``tracks`` ``{(object, field): (t, values)}``."""

    def __init__(self, snapshot: dict, tracks: dict):
        self.snapshot, self.tracks = snapshot, tracks

    def track(self, obj: str, field: str):
        return self.tracks[(obj, field)]


class Recorder(Backend):
    """Scene backend logging updates between :meth:`start` and
    :meth:`finish` (ignored otherwise)."""

    def __init__(self):
        self.active = False
        self.t = 0
        self._scene = None
        self._snapshot = None
        self._tracks: dict = {}

    def start(self, scene, t: int = 0) -> None:
        """Begin logging at time ``t``. The scene's STATIC part (geometry,
        layout, colors) becomes the record's snapshot; its current DYNAMIC
        state (poses, box extents, label values, channels) is logged as the
        first samples at ``t``, so the snapshot of a scene is the same for
        every record of it (stored once, see :func:`write_record`)."""
        self._scene = scene
        snap = scene.snapshot()
        for o in snap["objects"]:
            for k in _DYNAMIC.get(o["kind"], ()):
                o["arrays"].pop(k, None)
        snap["channels"] = {}
        self._snapshot = snap
        self._tracks = {}
        self.t = int(t)
        self.active = True
        for obj in scene.objects.values():
            for what in _INITIAL.get(obj.kind, ()):
                if what == "poses" and obj.poses is None:
                    continue
                if what == "images" and obj.images is None:
                    continue
                self.update(obj, what)
        if scene.channels:
            self.set_channels(scene.channels)

    def tick(self, t: int) -> None:
        """Advance the clock: later updates are logged at ``t``."""
        self.t = int(t)

    def finish(self) -> Record:
        self.active = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass
        tracks = {k: tr.arrays() for k, tr in self._tracks.items()}
        self._tracks = {}
        return Record(self._snapshot, tracks)

    def _log(self, obj: str, field: str, x) -> None:
        tr = self._tracks.get((obj, field))
        if tr is None:
            tr = self._tracks[(obj, field)] = _Track()
        try:
            tr.append(self.t, x)
        except ValueError as e:
            raise ValueError(f"Recorder: {obj!r} {field}: {e}. Keep the count "
                             "fixed: NaN points are not drawn, and a path can "
                             "repeat its last point") from None

    # -- Backend ------------------------------------------------------------

    def update(self, obj, what: str) -> None:
        # Display defaults are in the snapshot, not per-frame state.
        if not self.active or what == "display":
            return
        n = obj.name
        if isinstance(obj, RigidMesh):
            if what == "poses":
                self._log(n, "poses", obj.poses)
            elif what == "colors":
                self._log(n, "segment_colors", obj.segment_colors)
            elif what == "visibility":
                self._log(n, "segment_visible", obj.segment_visible)
        elif isinstance(obj, Boxes):
            self._log(n, "lo", obj.lo)
            self._log(n, "hi", obj.hi)
            if obj.colors is not None:
                self._log(n, "colors", obj.colors)
        elif isinstance(obj, (DeformableMesh, Curves)):
            if what == "vertices":
                self._log(n, "vertices", obj.vertices)
            elif what == "values" and obj.values is not None:
                self._log(n, "values", obj.values)
        elif isinstance(obj, (Points, Polyline)):
            self._log(n, "points", obj.points)
            for k in ("radii", "values"):
                if getattr(obj, k, None) is not None:
                    self._log(n, k, getattr(obj, k))
        elif isinstance(obj, Labels) and what == "values":
            if obj.values is not None:
                self._log(n, "values", obj.values)
        elif isinstance(obj, Images) and what == "images":
            # On the host at once: a GPU track's pinned chunks hold 512
            # samples, far too much for images.
            self._log(n, "images", _host(obj.images, np.uint8))

    def set_channels(self, channels: dict) -> None:
        if not self.active:
            return
        for k, v in channels.items():
            self._log("channels", k, np.asarray(v))

    def create(self, obj) -> None:
        if self.active:
            raise RuntimeError("Recorder: scene objects added mid-record")


# --------------------------------------------------------------------------
# pose codec
# --------------------------------------------------------------------------

def encode_poses(poses: np.ndarray) -> dict:
    """Compress ``[K, n, B, 7]`` poses: static bodies (same pose in every
    sample, per env) once, the rest as int16."""
    poses = np.asarray(poses, np.float32)
    static = np.all(poses == poses[:1], axis=(0, 1, 3))        # [B]
    dyn = poses[:, :, ~static]
    out = dict(static_mask=static, static_poses=poses[0][:, static],
               shape=np.asarray(poses.shape, np.int64))
    if dyn.size:
        p = dyn[..., :3]
        lo = p.min(axis=(0, 1, 2))
        span = np.maximum(p.max(axis=(0, 1, 2)) - lo, 1e-9)
        out["pos_lo"], out["pos_span"] = lo, span
        pos_q = np.round((p - lo) / span * 65535.0 - 32768.0).astype(np.int16)
        rot_q = np.round(np.clip(dyn[..., 3:], -1, 1) * 32767.0
                         ).astype(np.int16)
        # Delta along time (wrapping int16): smooth motion -> small values
        # that compress well.
        out["pos_dq"] = np.diff(pos_q, axis=0, prepend=np.zeros_like(pos_q[:1]))
        out["rot_dq"] = np.diff(rot_q, axis=0, prepend=np.zeros_like(rot_q[:1]))
    return out


def decode_poses(enc: dict) -> np.ndarray:
    K, n, B, _ = (int(x) for x in enc["shape"])
    static = enc["static_mask"].astype(bool)
    poses = np.empty((K, n, B, 7), np.float32)
    poses[:, :, static] = enc["static_poses"][None]
    if "pos_dq" in enc:
        pos_q = np.cumsum(enc["pos_dq"], axis=0, dtype=np.int16)
        rot_q = np.cumsum(enc["rot_dq"], axis=0, dtype=np.int16)
        pos = ((pos_q.astype(np.float32) + 32768.0) / 65535.0
               * enc["pos_span"] + enc["pos_lo"])
        q = rot_q.astype(np.float32) / 32767.0
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        poses[:, :, ~static] = np.concatenate([pos, q], axis=-1)
    return poses


def pose_codec_error(enc: dict) -> float:
    """Worst-case position quantization error (world units)."""
    return 0.0 if "pos_span" not in enc else float(
        np.max(enc["pos_span"]) / 65535.0 / 2.0)


# --------------------------------------------------------------------------
# vertex codec
# --------------------------------------------------------------------------

def encode_samples(v: np.ndarray, bits: int = 16) -> dict:
    """Compress ``[K, n, M, C]`` samples in which everything moves (vertices:
    C = 3, their values: C = 1) to ``bits`` per number, over one span for all
    components. ``data`` holds zlib chunks, the ``i``-th of samples
    ``starts[i]``... at bytes ``offsets[i]:offsets[i + 1]``.

    A chunk is the quantized samples as differences in time (the first
    sample's are to 0), then of consecutive elements (neighbors move alike),
    zigzagged, component by component, all low bytes before all high bytes:
    half the size of time differences alone on simulated cloth and rods."""
    v = np.nan_to_num(np.asarray(v, np.float32))
    K, n, M, C = v.shape
    axes = (0, 1, 2)
    lo = v.min(axis=axes) if v.size else np.zeros(C, np.float32)
    span = max(float((v.max(axis=axes) - lo).max()) if v.size else 0.0, 1e-9)
    count = int(np.clip(_SAMPLE_BYTES // max(2 * n * M * C, 1), 8, _SAMPLES))
    starts, chunks = list(range(0, K, count)), []
    for k0 in starts:
        # [k, C, n * M] in wrapping 16-bit arithmetic
        x = (v[k0:k0 + count].astype(np.float64) - lo) / span
        q = np.round(x * (2**bits - 1)).astype(np.uint16)
        q = q.reshape(len(q), n * M, C).transpose(0, 2, 1)
        q = np.diff(q, axis=0, prepend=np.zeros_like(q[:1]))
        d = np.diff(q, axis=2, prepend=np.zeros_like(q[:, :, :1])
                    ).astype(np.int16)
        z = ((d << 1) ^ (d >> 15)).astype("<u2")
        b = np.ascontiguousarray(z).view(np.uint8).reshape(-1, 2)
        chunks.append(zlib.compress(b.T.tobytes(), 9))
    return dict(shape=np.asarray(v.shape, np.int64), bits=np.int64(bits),
                lo=lo, span=np.float32(span),
                starts=np.asarray(starts, np.int64),
                offsets=np.cumsum([0] + [len(c) for c in chunks]),
                data=np.frombuffer(b"".join(chunks), np.uint8))


def decode_sample_chunk(data, count: int, shape) -> np.ndarray:
    """The quantized samples ``[count, n, M, C]`` uint16 of one chunk of
    :func:`encode_samples` (what the browser does); ``shape`` [n, M, C]."""
    n, M, C = (int(x) for x in shape)
    b = np.frombuffer(zlib.decompress(bytes(data)), np.uint8).reshape(2, -1)
    z = b[0].astype(np.uint16) | (b[1].astype(np.uint16) << 8)
    d = ((z >> 1) ^ (0 - (z & 1)).astype(np.uint16)).reshape(count, C, n * M)
    q = np.cumsum(np.cumsum(d, axis=2, dtype=np.uint16), axis=0,
                  dtype=np.uint16)
    return q.transpose(0, 2, 1).reshape(count, n, M, C)


def decode_samples(enc: dict) -> np.ndarray:
    K, *shape = (int(x) for x in enc["shape"])
    ends = [*enc["starts"][1:], K]
    o = enc["offsets"]
    q = [decode_sample_chunk(enc["data"][o[i]:o[i + 1]], int(e - s), shape)
         for i, (s, e) in enumerate(zip(enc["starts"], ends))]
    if not q:
        return np.zeros((K, *shape), np.float32)
    scale = enc["span"] / np.float32(2 ** int(enc["bits"]) - 1)
    return np.concatenate(q).astype(np.float32) * scale + enc["lo"]


def is_samples(field: str, v) -> bool:
    """Tracks :func:`encode_samples` is for: ``vertices`` ``[K, n, V, 3]``
    and the ``values`` ``[K, n, M]`` of meshes and curves."""
    return ((field == "vertices" and np.ndim(v) == 4)
            or (field == "values" and np.ndim(v) == 3))


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------

def _npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _write_atomic(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _snapshot_npz(snapshot: dict) -> bytes:
    manifest, arrays = [], {}
    for i, o in enumerate(snapshot["objects"]):
        keys = []
        for k, a in o["arrays"].items():
            arrays[f"{i}/{k}"] = a
            keys.append(k)
        manifest.append(dict(kind=o["kind"], name=o["name"],
                             attrs=o["attrs"], arrays=keys))
    for k, v in snapshot.get("channels", {}).items():
        arrays[f"channels/{k}"] = np.asarray(v)
    arrays["manifest"] = np.frombuffer(json.dumps(dict(
        objects=manifest, camera=snapshot.get("camera"))).encode(), np.uint8)
    return _npz_bytes(arrays)


def _read_snapshot(path: str) -> dict:
    z = np.load(path)
    man = json.loads(bytes(z["manifest"]).decode())
    objs = [dict(kind=o["kind"], name=o["name"], attrs=o["attrs"],
                 arrays={k: z[f"{i}/{k}"] for k in o["arrays"]})
            for i, o in enumerate(man["objects"])]
    ch = {k.split("/", 1)[1]: z[k] for k in z.files
          if k.startswith("channels/")}
    return dict(objects=objs, camera=man["camera"], channels=ch)


def write_record(root: str, rid: str, record: Record, *, meta: dict,
                 summary: dict) -> str:
    """Write ``record`` as ``<root>/<rid>/`` and append it to
    ``<root>/index.json``. Returns the record directory."""
    d = os.path.join(root, rid)
    os.makedirs(os.path.join(root, "scenes"), exist_ok=True)
    os.makedirs(d, exist_ok=True)

    scene_bytes = _snapshot_npz(record.snapshot)
    scene_hash = hashlib.sha1(scene_bytes).hexdigest()[:16]
    scene_path = os.path.join(root, "scenes", f"{scene_hash}.npz")
    if not os.path.exists(scene_path):
        _write_atomic(scene_path, scene_bytes)

    arrays, manifest, codec_err = {}, [], 0.0
    for i, ((obj, field), (t, v)) in enumerate(sorted(record.tracks.items())):
        entry = dict(object=obj, field=field, key=str(i), samples=len(t))
        arrays[f"{i}/t"] = t
        if field == "poses" and v.ndim == 4 and v.shape[-1] == 7:
            enc = encode_poses(v)
            codec_err = max(codec_err, pose_codec_error(enc))
            for k, a in enc.items():
                arrays[f"{i}/poses.{k}"] = a
            entry["codec"] = "poses_q16"
        elif is_samples(field, v):
            for k, a in encode_samples(v.reshape(*v.shape[:3], -1)).items():
                arrays[f"{i}/samples.{k}"] = a
            entry["codec"] = "samples"
        elif field == "images" and v.ndim == 6:
            enc = encode_images(v)
            entry.update(codec="jpeg_sheet", file=f"images_{i}.bin")
            _write_atomic(os.path.join(d, entry["file"]), enc["data"])
            arrays[f"{i}/images.shape"] = enc["shape"]
            arrays[f"{i}/images.offsets"] = enc["offsets"]
        else:
            arrays[f"{i}/v"] = v
        manifest.append(entry)
    _write_atomic(os.path.join(d, "tracks.npz"), _npz_bytes(arrays))

    meta = dict(meta, id=rid, scene=f"scenes/{scene_hash}.npz",
                tracks=manifest, pose_error=codec_err)
    _write_atomic(os.path.join(d, "meta.json"),
                  json.dumps(meta, indent=1).encode())
    _write_atomic(os.path.join(d, "summary.json"),
                  json.dumps(summary, indent=1).encode())

    index = read_index(root)
    index = [e for e in index if e.get("id") != rid]
    index.append(dict(id=rid, **{k: meta[k] for k in ("timestep",
                                                      "checkpoint")
                                 if k in meta},
                      summary=summary.get("batch", {})))
    _write_atomic(os.path.join(root, "index.json"),
                  json.dumps(index, indent=1).encode())
    return d


def read_index(root: str) -> list:
    path = os.path.join(root, "index.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def load_images(enc: dict) -> dict:
    """An image track of ``read_record(raw_poses=True)`` with its ``data``
    (the file's bytes) read."""
    if "data" in enc:
        return enc
    with open(enc["path"], "rb") as f:
        return dict(enc, data=f.read())


def read_record(path: str, *, raw_poses: bool = False):
    """``(meta, Record, summary)`` of the record directory ``path``. Pose,
    vertex and image tracks are decoded, or with ``raw_poses`` left as their
    :func:`encode_poses` / :func:`encode_samples` dicts and, for images, ``{"shape", "offsets",
    "path"}`` (what the web replay sends, see :func:`load_images`). An image
    track whose file was deleted is left out."""
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(path, "summary.json")) as f:
        summary = json.load(f)
    root = os.path.dirname(os.path.normpath(path))
    snapshot = _read_snapshot(os.path.join(root, meta["scene"]))
    z = np.load(os.path.join(path, "tracks.npz"))
    tracks = {}
    for e in meta["tracks"]:
        k = e["key"]
        if e.get("codec") in ("poses_q16", "samples"):
            poses = e["codec"] == "poses_q16"
            pre = f"{k}/poses." if poses else f"{k}/samples."
            v = {n[len(pre):]: z[n] for n in z.files if n.startswith(pre)}
            if not raw_poses:
                v = decode_poses(v) if poses else decode_samples(v)
                if e["field"] == "values":
                    v = v[..., 0]
        elif e.get("codec") == "jpeg_sheet":
            file = os.path.join(path, e["file"])
            if not os.path.exists(file):
                continue
            v = dict(shape=z[f"{k}/images.shape"],
                     offsets=z[f"{k}/images.offsets"], path=file)
            if not raw_poses:
                v = decode_images(load_images(v))
        else:
            v = z[f"{k}/v"]
        tracks[(e["object"], e["field"])] = (z[f"{k}/t"], v)
    return meta, Record(snapshot, tracks), summary


class RecordWriter:
    """Writes records on a background thread (compression + file I/O stay
    off the caller's thread). :meth:`close` waits for pending writes."""

    def __init__(self, root: str):
        self.root = root
        self._q: queue.Queue = queue.Queue()
        self.errors: list = []
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="rillfacet record writer")
        self._thread.start()

    def submit(self, rid: str, record: Record, *, meta: dict, summary: dict,
               done=None) -> None:
        """Queue a write; ``done(path)`` is called on the writer thread."""
        self._q.put((rid, record, meta, summary, done))

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            rid, record, meta, summary, done = item
            try:
                path = write_record(self.root, rid, record, meta=meta,
                                    summary=summary)
                if done is not None:
                    done(path)
            except Exception as e:                  # noqa: BLE001
                self.errors.append((rid, e))
                print(f"[rillfacet] record {rid} failed: {e!r}")
            finally:
                self._q.task_done()

    def flush(self) -> None:
        self._q.join()

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()
