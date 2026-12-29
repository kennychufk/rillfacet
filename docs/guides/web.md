---
description: Stream a running program to the browser, save episodes as records, replay them later, show camera images, and serve over https.
order: 23
---

# Watch and replay in the browser

```{picture} live
:alt: The web client: a grid of colored cubes that move in a wave, a top bar with the frame rate, and an Inspect panel.

`python -m rillfacet.examples.live`
```

Leave a program running without a window, and look in from any browser when you
want to. It suits training runs, where one always-headless run replaces "restart
with the GUI on".

## Live

```python
from rillfacet.scene_api import Scene
from rillfacet.web.server import StreamBackend, VizServer

server = VizServer("0.0.0.0", 8080, name="my run")       # the next free port if 8080 is taken
backend = StreamBackend(server.stream("live"))
scene = Scene(backend)
robots = scene.rigid_mesh(...)

for step in range(steps):
    train_step()
    if backend.wanted():                                 # a browser is connected and ready
        robots.set_poses(poses)                          # CUDA tensors are fine
        scene.set_channels(reward=reward)                # numbers per env, for the panel
        backend.commit(scene, time=step)
```

An unwatched program pays for one check per step. Frames are best effort: the
newest one wins, and CUDA tensors are copied without blocking.

The browser client has the viewport of the native viewer: the same navigation,
selection, measuring, styles and panels ([Controls](controls.md)). It has two
extras: a double-click shows one environment alone (Esc shows all again), and the
right panel lists the channels of the selected one.

:::{warning}
`0.0.0.0` lets everyone on your network watch, and there is no password. Use
`127.0.0.1` with an SSH tunnel on a network you do not trust.
:::

## Record episodes, replay them later

A `Recorder` keeps one episode; a `RecordWriter` compresses and saves it on a
background thread. A training loop can save the evaluation of every checkpoint
this way.

```python
from rillfacet.web.record import Recorder, RecordWriter

writer = RecordWriter("runs/a/evals")
recorder = Recorder()
scene.add_backend(recorder)

recorder.start(scene)
for k in range(1, steps + 1):
    ...
    recorder.tick(k)
    robots.set_poses(poses)
writer.submit("000100", recorder.finish(), meta={"step": 100}, summary={})
writer.close()
```

Look at them without the program that made them, and without a GPU:

```bash
python -m rillfacet.web.replay runs/a          # the run, or its evals/ folder
```

To offer them next to the live view, pass `VizServer(evals="runs/a/evals")`.
`server.offer_evals(dir, label)` adds further sets.

`rillfacet.web.record.read_record(path)` gives `(meta, record, summary)`, and
`write_html(path, record, tick_seconds=dt)` makes a page of it to send around.

## Modes of the client

| Mode | Shows |
|---|---|
| Live | the stream |
| Training ring | the latest episodes, which the program builds on request: `server.ring = RingMailbox()` |
| Evals | saved records, on a timeline of their own |

In a replay, Space plays, ←/→ step, Home and End jump, `[` and `]` go to the
previous and next one. Shift + Home frames the scene.

`server.accept("save_checkpoint", ...)` names requests that the browser may send.
The program collects them with `server.take_requests()` between steps and answers
with `server.event("saved")`, which shows a note.

## Camera images

To see what a vision policy sees, add the pixels you already have:

```python
cams = scene.images("cams", instances=16, views=["wrist", "front"], height=48, width=64)
if backend.images_wanted():                              # someone opened the cameras panel
    cams.set_images(images)                              # uint8 [16, 2, 48, 64, 3]
```

The client has a "cameras" switch, off by default. While it is off, nothing is
copied or sent. This needs `pip install rillfacet[images]`. A step travels as one
JPEG: 16 environments with 4 views of 64 x 48 take about 60 KB.

## WebGPU, WebGL2 and https

The client draws with WebGPU, using the shaders of the native viewer. Where that is
missing, it draws the same picture with WebGL2, and a badge in the top bar says
why. `?renderer=webgl` or `?renderer=webgpu` at the end of the address forces one.

Browsers allow WebGPU only on `localhost` and over https. To have it from other
machines, give the server a certificate in PEM format:

```bash
export RILLFACET_WEB_CERT=server.crt RILLFACET_WEB_KEY=server.key
```

or pass `VizServer(ssl_cert=..., ssl_key=...)`. The browsers must trust the
certificate, for example through a private certificate authority that you import on
each machine.
