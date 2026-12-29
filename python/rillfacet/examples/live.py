"""Watch a running program in the browser, while it runs.

Open http://localhost:8080/ (or the machine's address). The program pays almost
nothing while no browser is connected. Stop it with Ctrl+C.
"""

import time

import numpy as np

from rillfacet.assets import merge_bodies
from rillfacet.primitives import box
from rillfacet.scene_api import Scene
from rillfacet.web.server import StreamBackend, VizServer

SIDE, DT = 12, 1 / 60
B = SIDE * SIDE
i, j = np.divmod(np.arange(B), SIDE)
xy = 0.32 * (np.stack([i, j], 1) - (SIDE - 1) / 2)

server = VizServer("127.0.0.1", 8080, name="live example")      # "0.0.0.0" to watch from other machines
backend = StreamBackend(server.stream("live"))
scene = Scene(backend)
tiles = scene.rigid_mesh("tiles", **merge_bodies([box((0.28, 0.28, 0.28))] * B),
                         colors=np.stack([0.2 + 0.6 * i / SIDE, 0.5 + 0 * i, 0.9 - 0.6 * j / SIDE], 1))
scene.look_at(eye=(4.0, -4.5, 3.6), target=(0, 0, 0.4))
print(f"watch at {server.url}")

poses = np.zeros((1, B, 7), np.float32)
poses[..., 6] = 1
poses[0, :, :2] = xy
try:
    step = 0
    while True:
        t = step * DT                                   # your simulation or training step goes here
        poses[0, :, 2] = 0.6 + 0.35 * np.sin(2.5 * np.hypot(*xy.T) - 3 * t)
        if backend.wanted():                            # someone is watching and ready for a frame
            tiles.set_poses(poses)
            scene.set_channels(height=poses[0, :, 2].mean(keepdims=True))
            backend.commit(scene, time=step)
        step += 1
        time.sleep(DT)
except KeyboardInterrupt:
    server.close()
