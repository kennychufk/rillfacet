"""Ropes: a row of hanging chains let go together, colored by tension.

Writes ropes.html.
"""

import numpy as np

from rillfacet.scene_api import Quantity, Scene
from rillfacet.web.clip import write_html
from rillfacet.web.record import Recorder

R, N, DT, STEPS, SUBSTEPS = 12, 25, 0.02, 400, 10
length = np.linspace(1.0, 2.2, R)                       # each rope is a little longer than the last
segment = length / (N - 1)
y = np.linspace(-1.65, 1.65, R)

# Straight ropes held out at 60 degrees: positions [R, N, 3].
s = np.arange(N)[None, :, None] * segment[:, None, None]
pos = np.stack([0 * y, y, np.full(R, 2.6)], 1)[:, None] + s * [np.sin(np.pi / 3), 0, -np.cos(np.pi / 3)]
vel = np.zeros_like(pos)
h = DT / SUBSTEPS
weight = np.ones(N)
weight[0] = 0                                           # the first node is fixed


def step():
    """Position-based dynamics. Returns the tension per segment [R, N-1], in rope weights."""
    global pos, vel
    old = pos.copy()
    vel[:, 1:, 2] -= 9.81 * h
    pos = pos + h * vel
    pull = np.zeros((R, N - 1))
    for _ in range(12):
        for first in (0, 1):
            a = np.arange(first, N - 1, 2)
            d = pos[:, a + 1] - pos[:, a]
            dist = np.linalg.norm(d, axis=2)
            c = (dist - segment[:, None]) / (weight[a] + weight[a + 1])
            move = (c / dist)[..., None] * d
            pos[:, a] += weight[a][:, None] * move
            pos[:, a + 1] -= weight[a + 1][:, None] * move
            pull[:, a] += c
    vel = (pos - old) / h * (1 - 0.05 * h)
    return pull / h**2 / (9.81 * N)


scene = Scene()
scene.boxes("bar", [[-0.04, -1.8, 2.58]], [[0.04, 1.8, 2.68]], color=(0.35, 0.36, 0.4))
edges = np.concatenate([np.stack([np.arange(N - 1), np.arange(1, N)], 1) + r * N for r in range(R)])
ropes = scene.curves("ropes", pos.reshape(-1, 3), edges, radius=0.028,
                     quantity=Quantity("tension", on="edge", unit="rope weights", colormap="plasma", range=(0, 1.6)))
ropes.set_vertices(pos.reshape(-1, 3), np.zeros(len(edges)))
scene.look_at(eye=(3.9, -3.3, 2.3), target=(0, 0, 1.6))

recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)
for k in range(1, STEPS + 1):
    tension = np.mean([step() for _ in range(SUBSTEPS)], axis=0)
    recorder.tick(k)
    ropes.set_vertices(pos.reshape(-1, 3), tension.ravel())

write_html("ropes.html", recorder.finish(), tick_seconds=DT, title="Pendulum wave",
           caption="Twelve ropes, each a little longer than the last, drift out of step.")
