"""The rillfacet web viewer server: serves the browser client and streams
scenes to it over a WebSocket, from inside a running process (a training
loop), without slowing it down::

    server = VizServer(port=8080, name="my run")          # thread, starts now
    stream = StreamBackend(server.stream("live"))
    scene = Scene(stream)                                 # rillfacet.scene_api
    robots = scene.rigid_mesh(...)
    # in the training loop, once per step:
    if stream.wanted():            # a browser is connected and ready for more
        robots.set_poses(poses)
        stream.commit(scene, time=step)

One port serves both the client (plain HTTP GET, the built bundle in
``static/``) and the WebSocket (``/ws``). The server runs an asyncio loop on
a daemon thread; the caller's thread only snapshots the scene state
(:meth:`StreamBackend.commit`: host copies, and CUDA pose tensors copied to
pinned memory WITHOUT blocking) and never waits on the network.

Delivery is best effort, newest frame wins: each stream keeps only its
latest frame, and a client is sent the next one only after it acked the
previous one (or :data:`ACK_TIMEOUT` passed), so a slow link or a
background tab drops frames instead of queueing them. :meth:`Stream.wanted`
is False while nobody is connected, so an unwatched run pays nothing.
Frames carry the whole dynamic state (not deltas), so a dropped frame
loses nothing. A client connecting mid-run gets the latest scene first.

Images (:class:`~rillfacet.scene_api.Images`) are per client, off until it
sends ``{"type": "images", "on": true}``: they ride as an ``images`` message
behind that client's frames, so one browser's camera panel costs another
nothing and, with nobody asking, they are not even copied. JPEG encoding is
done off both the caller's thread and the server loop.

Requests: :meth:`VizServer.accept` names the browser requests the
producer handles (e.g. "save_checkpoint", "run_eval", "select_envs");
they queue up until it calls :meth:`VizServer.take_requests` from its own
thread (between training steps), and it can answer with
:meth:`VizServer.event` toasts.

Replay (:mod:`rillfacet.web.replay`): with ``evals=`` (a records directory)
clients are sent the eval index, again whenever it changes, and can open
any eval; with :attr:`VizServer.ring` (a :class:`~.replay.RingMailbox`)
they can ask the producing process for its latest training episodes. A
replay is read, encoded and sent off the caller's thread, its pose chunks
paced by the client's acks (at most :data:`REPLAY_WINDOW` in flight). Its
images go only to a client that asks (``replay_images``), paced by the
socket. :meth:`VizServer.offer_evals` takes a label per records directory
(e.g. a run's held-out and seen evals): the client picks the set.
See :mod:`rillfacet.web.protocol` for the messages.

HTTPS: WebGPU only runs in a secure context, which plain http is only on
localhost; elsewhere the client falls back to WebGL2. To give other machines
WebGPU and an encrypted connection, give the server a certificate
(``ssl_cert=`` / ``ssl_key=``, PEM files, or the environment variables
:data:`CERT_ENV` / :data:`KEY_ENV`, so every script using the server picks it
up); it then serves https and wss on the same port.
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import socket
import ssl
import threading
import time

import numpy as np

from ..scene_api import (Backend, Boxes, Curves, DeformableMesh, Images,
                         Labels, Points, Polyline, RigidMesh)
from .images import encode_sheet
from .protocol import VERSION, encode

#: Environment variables naming the PEM certificate (chain) and private key
#: used when ``VizServer`` is not given ``ssl_cert`` / ``ssl_key``.
CERT_ENV, KEY_ENV = "RILLFACET_WEB_CERT", "RILLFACET_WEB_KEY"

__all__ = ["VizServer", "Stream", "StreamBackend", "ACK_TIMEOUT",
           "REPLAY_WINDOW"]

#: Seconds a client may leave a frame unacked before it is sent the next one.
ACK_TIMEOUT = 2.0

#: Replay chunks a client may have unacked.
REPLAY_WINDOW = 4

#: Seconds to wait for the producing process to build a ring replay.
RING_TIMEOUT = 120.0

#: Seconds between checks of the eval index for new records.
EVALS_POLL = 1.0

#: The label of an eval set offered without one.
DEFAULT_EVALS = "evals"

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "static")


def _host_copy(x):
    """A host copy of ``x`` that later scene updates cannot change: numpy
    arrays are copied; CUDA tensors are copied into a fresh pinned buffer
    without blocking (valid once the commit's CUDA event completes)."""
    if hasattr(x, "detach"):
        x = x.detach()
        if x.is_cuda:
            import torch
            buf = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
            buf.copy_(x, non_blocking=True)
            return buf
        return x.cpu().numpy().copy()
    return np.array(x, copy=True) if isinstance(x, np.ndarray) else x


def _to_numpy(x):
    if isinstance(x, dict):
        return {k: _to_numpy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_to_numpy(v) for v in x]
    if hasattr(x, "detach"):
        return x.numpy()
    return x


class _Client:
    def __init__(self, conn, loop):
        self.conn = conn
        self.wake = asyncio.Event()
        self.loop = loop
        self.rate = 20.0
        self.scene_version = -1
        self.last_seq = 0
        self.awaiting = False
        self.sent_at = 0.0
        self.dropped = 0
        self.replay_task = None
        self.replay_id = 0
        self.replay_sent = 0
        self.replay_acked = 0
        self.replay_wake = asyncio.Event()
        self.replay_data = None
        self.images = False
        self.images_task = None

    def ready(self, now: float) -> bool:
        return not self.awaiting or now - self.sent_at > ACK_TIMEOUT


class Stream:
    """One scene stream (e.g. the training envs) and its subscribers."""

    def __init__(self, server: "VizServer", name: str, kind: str = "live"):
        self.server, self.name, self.kind = server, name, kind
        self._lock = threading.Lock()
        self.clients: set = set()
        self.scene_version = 0
        self._scene_msg = None
        self._scene_bytes = None
        self.seq = 0
        self._frame = None                # (seq, msg, cuda event | None)
        self._frame_bytes = (0, None)
        self._images = None               # (seq, {name: images}, time, event)
        self._images_bytes = (0, None)
        self._last_commit = 0.0
        self.scene_requested = False
        self.commits = 0
        #: JSON-able facts about the stream sent with its scene (e.g.
        #: ``envs`` shown and ``env_total``); set before the next commit.
        self.info: dict = {}

    # -- producer (the caller's thread) ---------------------------------------

    def wanted(self) -> bool:
        """True when a frame committed now would be sent to someone: a
        client is subscribed, ready for a new frame, and its rate allows
        one. Cheap; call every step."""
        clients = list(self.clients)
        if not clients:
            return False
        if self.scene_requested:
            return True
        now = time.monotonic()
        rate = max(c.rate for c in clients)
        if rate <= 0 or now - self._last_commit < 1.0 / rate:
            return False
        return any(c.ready(now) for c in clients)

    def images_wanted(self) -> bool:
        """True when a client of this stream asked for images."""
        return any(c.images for c in list(self.clients))

    def publish(self, frame: dict, event=None, scene: dict | None = None,
                images: dict | None = None):
        with self._lock:
            if scene is not None:
                self.scene_version += 1
                self._scene_msg = dict(scene, info=dict(self.info),
                                       type="scene", stream=self.name,
                                       version=self.scene_version)
                self._scene_bytes = None
                self.scene_requested = False
            self.seq += 1
            self._frame = (self.seq, dict(frame, type="frame",
                                          stream=self.name, seq=self.seq,
                                          scene_version=self.scene_version),
                           event)
            self._images = (self.seq, images, frame.get("time"),
                            event) if images else None
            self._last_commit = time.monotonic()
            self.commits += 1
        self.server._wake(self)

    # -- consumer (the server thread) -----------------------------------------

    def _scene(self):
        with self._lock:
            if self._scene_msg is None:
                return None, None
            if self._scene_bytes is None:
                self._scene_bytes = encode(_to_numpy(self._scene_msg))
            return self.scene_version, self._scene_bytes

    async def _frame_encoded(self):
        with self._lock:
            if self._frame is None:
                return 0, None
            seq, msg, event = self._frame
            if self._frame_bytes[0] == seq:
                return self._frame_bytes
        while event is not None and not event.query():
            await asyncio.sleep(0.001)
        data = encode(_to_numpy(msg))
        with self._lock:
            if self._frame is not None and self._frame[0] == seq:
                self._frame_bytes = (seq, data)
        return seq, data

    async def _images_encoded(self):
        """The ``images`` message of the latest frame, or None."""
        with self._lock:
            if self._images is None:
                return None
            seq, images, t, event = self._images
            if self._images_bytes[0] == seq:
                return self._images_bytes[1]
        while event is not None and not event.query():
            await asyncio.sleep(0.001)

        def build():
            out = {}
            for name, x in images.items():
                a = _to_numpy(x)
                out[name] = dict(shape=list(a.shape[:4]), data=np.frombuffer(
                    encode_sheet(a), np.uint8))
            return encode(dict(type="images", stream=self.name, seq=seq,
                               time=t, images=out))

        data = await asyncio.get_running_loop().run_in_executor(None, build)
        with self._lock:
            if self._images is not None and self._images[0] == seq:
                self._images_bytes = (seq, data)
        return data


class VizServer:
    """HTTP + WebSocket server on ``host:port``, started on construction
    (a daemon thread). If the port is taken, the next free one up to
    ``port + 20`` is used; :attr:`url` tells which. ``evals`` is a records
    directory (:class:`~.replay.EvalLibrary`) to offer for replay
    (:meth:`offer_evals` adds more); set
    :attr:`ring` to a :class:`~.replay.RingMailbox` to offer the producer's
    in-memory episodes. ``ssl_cert`` (PEM, the key may be in it too) and
    ``ssl_key`` serve https / wss instead; they default to the environment
    variables :data:`CERT_ENV` / :data:`KEY_ENV`, and ``ssl_cert=""`` turns
    TLS off whatever the environment says."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080, *,
                 name: str = "", static_dir: str | None = None,
                 evals: str | None = None, verbose: bool = True,
                 ssl_cert: str | None = None, ssl_key: str | None = None):
        self.host, self.name = host, name
        if ssl_cert is None:
            ssl_cert = os.environ.get(CERT_ENV, "")
            ssl_key = ssl_key or os.environ.get(KEY_ENV) or None
        self._ssl = None
        if ssl_cert:
            # Built here, not on the server thread, so a bad path or key
            # raises in the caller instead of reading as a taken port.
            self._ssl = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            self._ssl.load_cert_chain(ssl_cert, ssl_key)
        elif ssl_key:
            raise ValueError(f"rillfacet web: a key without a certificate "
                             f"(set ssl_cert or {CERT_ENV})")
        self.static_dir = static_dir or STATIC_DIR
        self.eval_sets: dict = {}          # label -> EvalLibrary
        self._evals_dirty: set = set()
        if evals:
            self.offer_evals(evals)
        self.ring = None
        self.accepted: set = set()
        self._requests: list = []
        self._req_lock = threading.Lock()
        self.streams: dict = {}
        self._loop = None
        self._server = None
        self._clients: set = set()
        self._stopped = threading.Event()
        self.port = None
        err = None
        for p in range(int(port), int(port) + 21):
            started = threading.Event()
            self._error = None
            self._thread = threading.Thread(
                target=self._run, args=(p, started), daemon=True,
                name="rillfacet web server")
            self._thread.start()
            started.wait()
            if self._error is None:
                self.port = p
                break
            err = self._error
        if self.port is None:
            raise OSError(f"rillfacet web: no free port in {port}..{port + 20}: {err}")
        if verbose:
            print(f"[rillfacet] web viewer at {self.url}")

    @property
    def url(self) -> str:
        host = socket.gethostname() if self.host in ("0.0.0.0", "") else self.host
        return f"{'https' if self._ssl else 'http'}://{host}:{self.port}/"

    @property
    def evals(self):
        """The first eval set offered (an ``EvalLibrary``), or None."""
        return next(iter(self.eval_sets.values()), None)

    def accept(self, *kinds: str) -> None:
        """Queue browser requests of these types for :meth:`take_requests`
        (clients connecting later are told which are available)."""
        self.accepted.update(kinds)

    def take_requests(self) -> list:
        """Pending browser requests (``{"type", ...}`` dicts), oldest first.
        Cheap when there are none; call from the producing thread."""
        if not self._requests:
            return []
        with self._req_lock:
            out, self._requests = self._requests, []
        return out

    def event(self, text: str, level: str = "info") -> None:
        """Show ``text`` as a toast in every connected client (any thread)."""
        loop = self._loop
        if loop is None:
            return
        data = encode(dict(type="event", level=level, text=str(text)))

        async def send():
            for c in list(self._clients):
                try:
                    await c.conn.send(data)
                except Exception:                  # noqa: BLE001 (closed)
                    pass
        try:
            asyncio.run_coroutine_threadsafe(send(), loop)
        except RuntimeError:                       # loop closed
            pass

    def offer_evals(self, root: str, label: str = DEFAULT_EVALS) -> None:
        """Offer the records under ``root`` for replay, as the eval set
        ``label`` (replacing a set of that name; ``root`` may not exist
        yet). Connected clients get its index within :data:`EVALS_POLL`, and
        a client connecting later the list of sets."""
        from .replay import EvalLibrary
        self.eval_sets[label] = EvalLibrary(root)
        self._evals_dirty.add(label)        # push it to connected clients

    def stream(self, name: str, kind: str = "live") -> Stream:
        s = self.streams.get(name)
        if s is None:
            s = self.streams[name] = Stream(self, name, kind)
        return s

    @property
    def num_clients(self) -> int:
        return len(self._clients)

    def close(self) -> None:
        if self._loop is not None and not self._stopped.is_set():
            self._loop.call_soon_threadsafe(self._shutdown)
            self._stopped.wait(5.0)

    # -- asyncio side -----------------------------------------------------------

    def _run(self, port, started):
        from websockets.asyncio.server import serve

        # A browser's speculative connection closes without a request; the
        # library logs each as an error with a traceback. Not a fault.
        log = logging.getLogger("rillfacet.web")
        if not log.filters:
            log.addFilter(lambda r: "opening handshake failed"
                          not in r.getMessage())

        async def main():
            self._loop = asyncio.get_running_loop()
            try:
                self._server = await serve(
                    self._handler, self.host, port,
                    process_request=self._http, compression=None,
                    ssl=self._ssl,
                    max_size=1 << 20, logger=log)
            except OSError as e:
                self._error = e
                started.set()
                return
            started.set()
            watch = asyncio.create_task(self._watch_evals())
            await self._server.wait_closed()
            watch.cancel()

        try:
            asyncio.run(main())
        finally:
            if self._error is None:
                self._stopped.set()

    def _shutdown(self):
        if self._server is not None:
            self._server.close()

    def _wake(self, stream: Stream) -> None:
        loop = self._loop
        if loop is None:
            return

        def wake():
            for c in stream.clients:
                c.wake.set()
        try:
            loop.call_soon_threadsafe(wake)
        except RuntimeError:                       # loop closed
            pass

    def _http(self, conn, request):
        from websockets.datastructures import Headers
        from websockets.http11 import Response
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            return None                            # the WebSocket handshake
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        full = os.path.normpath(os.path.join(self.static_dir, rel))
        if (not full.startswith(os.path.normpath(self.static_dir) + os.sep)
                or not os.path.isfile(full)):
            if not os.path.isdir(self.static_dir):
                return conn.respond(503, "rillfacet web client not built: "
                                    "install rillfacet with Node.js (npm) "
                                    "available, or run `npm ci && npm run "
                                    "build` in rillfacet/web\n")
            return conn.respond(404, "not found\n")
        with open(full, "rb") as f:
            body = f.read()
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if full.endswith((".js", ".mjs")):
            ctype = "text/javascript"
        headers = Headers([("Content-Type", ctype),
                           ("Content-Length", str(len(body))),
                           ("Cache-Control", "no-cache")])
        return Response(200, "OK", headers, body)

    async def _handler(self, conn):
        client = _Client(conn, self._loop)
        self._clients.add(client)
        subs: dict = {}
        await conn.send(encode(dict(
            type="hello", version=VERSION, name=self.name,
            streams=[dict(name=s.name, kind=s.kind)
                     for s in self.streams.values()],
            replay=dict(evals=bool(self.eval_sets),
                        ring=self.ring is not None,
                        eval_sets=list(self.eval_sets)),
            accepts=sorted(self.accepted))))
        for label, lib in list(self.eval_sets.items()):
            await conn.send(self._evals_msg(label, lib.entries))
        sender = asyncio.create_task(self._send_loop(client, subs))
        try:
            async for raw in conn:
                if isinstance(raw, bytes):
                    continue
                try:
                    m = json.loads(raw)
                except ValueError:
                    continue
                kind = m.get("type")
                if kind in self.accepted:
                    with self._req_lock:
                        self._requests.append(m)
                    continue
                if kind == "images":
                    client.images = bool(m.get("on"))
                    continue
                if kind == "open_replay":
                    if client.replay_task is not None:
                        client.replay_task.cancel()
                    self._stop_replay_images(client)
                    client.replay_data = None
                    client.replay_task = asyncio.create_task(
                        self._serve_replay(client, m))
                    continue
                if kind == "replay_images":
                    self._stop_replay_images(client)
                    if (m.get("on") and client.replay_data is not None
                            and int(m.get("id", -1)) == client.replay_id):
                        client.images_task = asyncio.create_task(
                            self._serve_replay_images(
                                client, int(m.get("from", 0))))
                    continue
                if kind == "replay_ack":
                    if int(m.get("id", -1)) == client.replay_id:
                        client.replay_acked = max(client.replay_acked,
                                                  int(m.get("n", 0)))
                        client.replay_wake.set()
                    continue
                s = self.streams.get(m.get("stream", ""))
                if s is None:
                    continue
                if m.get("type") == "subscribe":
                    client.rate = float(m.get("rate", 20.0))
                    subs[s.name] = s
                    s.clients.add(client)
                    if s._scene_msg is None:
                        s.scene_requested = True
                elif m.get("type") == "unsubscribe":
                    subs.pop(s.name, None)
                    s.clients.discard(client)
                elif m.get("type") == "ack":
                    if int(m.get("seq", -1)) >= client.last_seq:
                        client.awaiting = False
                client.wake.set()
        except Exception:                          # noqa: BLE001 (closed)
            pass
        finally:
            sender.cancel()
            if client.replay_task is not None:
                client.replay_task.cancel()
            self._stop_replay_images(client)
            for s in subs.values():
                s.clients.discard(client)
            self._clients.discard(client)

    # -- replay -----------------------------------------------------------------

    @staticmethod
    def _evals_msg(label: str, entries: list) -> bytes:
        return encode(dict(type="evals", set=label, evals=entries))

    async def _watch_evals(self):
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(EVALS_POLL)
            for label, lib in list(self.eval_sets.items()):
                changed, entries = await loop.run_in_executor(None, lib.index)
                if not (changed or label in self._evals_dirty):
                    continue
                self._evals_dirty.discard(label)
                data = self._evals_msg(label, entries)
                for c in list(self._clients):
                    try:
                        await c.conn.send(data)
                    except Exception:              # noqa: BLE001 (closed)
                        pass

    async def _serve_replay(self, client: _Client, m: dict):
        loop = asyncio.get_running_loop()
        client.replay_id += 1
        rid = client.replay_id
        client.replay_sent = client.replay_acked = 0
        try:
            if m.get("source") == "ring":
                if self.ring is None:
                    raise ValueError("this server has no training ring")
                data = await asyncio.wait_for(
                    asyncio.wrap_future(self.ring.ask()), RING_TIMEOUT)
            else:
                lib = self.eval_sets.get(m.get("set")) or self.evals
                if lib is None:
                    raise ValueError("this server has no saved evals")
                data = await loop.run_in_executor(
                    None, lib.load, str(m.get("id", "")))
            client.replay_data = data
            head = await loop.run_in_executor(
                None, lambda: encode(data.header(rid)))
            await client.conn.send(head)
            chunks = data.chunks(rid)
            while True:
                msg = await loop.run_in_executor(None, next, chunks, None)
                if msg is None:
                    break
                while client.replay_sent - client.replay_acked >= REPLAY_WINDOW:
                    client.replay_wake.clear()
                    try:
                        await asyncio.wait_for(client.replay_wake.wait(),
                                               ACK_TIMEOUT)
                    except asyncio.TimeoutError:
                        break
                await client.conn.send(encode(msg))
                client.replay_sent += 1
        except asyncio.CancelledError:
            pass
        except Exception as e:                     # noqa: BLE001
            try:
                await client.conn.send(encode(dict(
                    type="event", level="error",
                    text=f"replay failed: {type(e).__name__}: {e}")))
            except Exception:                      # noqa: BLE001 (closed)
                pass

    @staticmethod
    def _stop_replay_images(client: _Client) -> None:
        if client.images_task is not None:
            client.images_task.cancel()
            client.images_task = None

    async def _serve_replay_images(self, client: _Client, start: int):
        loop = asyncio.get_running_loop()
        chunks = client.replay_data.image_chunks(client.replay_id, start)
        try:
            while True:
                msg = await loop.run_in_executor(None, next, chunks, None)
                if msg is None:
                    break
                await client.conn.send(encode(msg))
        except asyncio.CancelledError:
            pass
        except Exception as e:                     # noqa: BLE001
            try:
                await client.conn.send(encode(dict(
                    type="event", level="error",
                    text=f"replay images failed: {type(e).__name__}: {e}")))
            except Exception:                      # noqa: BLE001 (closed)
                pass

    async def _send_loop(self, client: _Client, subs: dict):
        try:
            while True:
                try:
                    await asyncio.wait_for(client.wake.wait(), 0.25)
                except asyncio.TimeoutError:
                    pass
                client.wake.clear()
                for s in list(subs.values()):
                    version, scene = s._scene()
                    if scene is not None and version != client.scene_version:
                        await client.conn.send(scene)
                        client.scene_version = version
                    if s.seq <= client.last_seq or scene is None:
                        continue
                    if not client.ready(time.monotonic()):
                        continue
                    seq, data = await s._frame_encoded()
                    if data is None or seq <= client.last_seq:
                        continue
                    client.dropped += seq - client.last_seq - 1 if client.last_seq else 0
                    await client.conn.send(data)
                    client.last_seq = seq
                    client.awaiting = True
                    client.sent_at = time.monotonic()
                    if client.images:
                        images = await s._images_encoded()
                        if images is not None:
                            await client.conn.send(images)
        except asyncio.CancelledError:
            pass
        except Exception:                          # noqa: BLE001 (closed)
            pass


class StreamBackend(Backend):
    """Scene backend that streams through ``stream``: call :meth:`wanted`
    every step and, when True, update the scene and :meth:`commit`."""

    def __init__(self, stream: Stream):
        self.stream = stream
        self._structure_dirty = True
        # Rigid meshes whose segment colors changed after creation: their
        # colors ride along in every frame from then on (a frame may be
        # dropped, the latest one is what a client gets).
        self._recolored: set = set()

    def create(self, obj) -> None:
        self._structure_dirty = True
        self._recolored.discard(obj.name)

    def update(self, obj, what: str) -> None:
        if isinstance(obj, RigidMesh) and what == "colors":
            self._recolored.add(obj.name)
        elif what == "display":
            self._structure_dirty = True

    def remove(self, name: str) -> None:
        self._structure_dirty = True
        self._recolored.discard(name)

    def look_at(self, eye, target) -> None:
        self._structure_dirty = True

    def wanted(self) -> bool:
        return self.stream.wanted()

    def images_wanted(self) -> bool:
        """True when a client wants images: set them before :meth:`commit`.
        Otherwise a commit does not touch them."""
        return self.stream.images_wanted()

    def commit(self, scene, *, time=None, **extra) -> None:
        """Snapshot the scene's current state as the stream's latest frame
        (and its structure, when that changed or a new client needs it).
        ``time`` is shown by clients (e.g. the training step); ``extra``
        JSON-able fields ride along in the frame."""
        snap = None
        if (self._structure_dirty or self.stream.scene_requested
                or self.stream._scene_msg is None):
            snap = scene.snapshot()
            for o in snap["objects"]:
                o["arrays"] = {k: np.array(v, copy=True)
                               for k, v in o["arrays"].items()}
            snap["channels"] = {k: _host_copy(v)
                                for k, v in snap["channels"].items()}
            self._structure_dirty = False
        objects, cuda = {}, False
        for o in scene.objects.values():
            f = {}
            if isinstance(o, RigidMesh):
                if o.poses is not None:
                    f["poses"] = _host_copy(o.poses)
                    cuda |= hasattr(f["poses"], "is_pinned")
                if o.name in self._recolored:
                    f["segment_colors"] = o.segment_colors.copy()
            elif isinstance(o, Boxes):
                f.update(lo=o.lo.copy(), hi=o.hi.copy())
                if o.colors is not None:
                    f["colors"] = o.colors.copy()
            elif isinstance(o, Labels):
                if o.values is not None:
                    f["values"] = o.values.copy()
            elif isinstance(o, (DeformableMesh, Curves)):
                f["vertices"] = _host_copy(o.vertices)
                if o.values is not None:
                    f["values"] = _host_copy(o.values)
                cuda |= any(hasattr(x, "is_pinned") for x in f.values())
            elif isinstance(o, (Points, Polyline)):
                for k in ("points", "radii", "values"):
                    if getattr(o, k, None) is not None:
                        f[k] = getattr(o, k).copy()
            if f:
                objects[o.name] = f
        images = None
        if self.images_wanted():
            images = {o.name: _host_copy(o.images)
                      for o in scene.objects.values()
                      if isinstance(o, Images) and o.images is not None}
            cuda |= any(hasattr(x, "is_pinned") for x in images.values())
        event = None
        if cuda:
            import torch
            event = torch.cuda.Event()
            event.record()
        frame = dict(time=time, objects=objects,
                     channels={k: _host_copy(v)
                               for k, v in scene.channels.items()}, **extra)
        self.stream.publish(frame, event, scene=snap, images=images)
