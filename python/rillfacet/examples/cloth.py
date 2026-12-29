"""A deforming mesh: cloth falling over a ball, colored by its speed.

Every vertex moves, so every vertex is sent. Writes cloth.html.
"""

import numpy as np

from rillfacet.primitives import sphere
from rillfacet.scene_api import Quantity, Scene
from rillfacet.web.clip import write_html
from rillfacet.web.record import Recorder

N, SIZE, DT, STEPS, SUBSTEPS = 45, 2.4, 0.02, 200, 12
BALL, RADIUS = np.array([0, 0, 0.75]), 0.72

u, w = np.meshgrid(np.linspace(-SIZE / 2, SIZE / 2, N), np.linspace(-SIZE / 2, SIZE / 2, N), indexing="ij")
pos = np.stack([u + 0.12, w - 0.06, np.full_like(u, 1.9)], -1).reshape(-1, 3)
vel = np.zeros_like(pos)
cell = (np.arange(N - 1)[:, None] * N + np.arange(N - 1)).ravel()
tris = np.concatenate([np.stack([cell, cell + N, cell + N + 1], 1), np.stack([cell, cell + N + 1, cell + 1], 1)])

# Springs between neighbors (stretch), across cells (shear) and to the second neighbor (bending),
# in groups that share no vertex, so each group is solved at once.
index = np.arange(N * N).reshape(N, N)
groups = []
for di, dj, stiffness in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.5), (1, -1, 0.5), (2, 0, 0.12), (0, 2, 0.12)):
    first = index[:N - di, max(0, -dj):N - max(0, dj)]
    second = index[di:, max(0, dj):N + min(0, dj)]
    along = np.indices(first.shape)[0 if di else 1]
    for parity in (0, 1):
        pick = along // max(di, abs(dj)) % 2 == parity
        a, b = first[pick], second[pick]
        groups.append((a, b, np.linalg.norm(pos[a] - pos[b], axis=1), stiffness))


def step(dt):
    """One step of position-based dynamics."""
    global pos, vel
    vel[:, 2] -= 9.81 * dt
    vel *= 1 - 0.6 * dt
    old = pos.copy()
    pos = pos + dt * vel
    for a, b, rest, stiffness in groups:
        d = pos[b] - pos[a]
        length = np.linalg.norm(d, axis=1)
        move = (0.5 * stiffness * (length - rest) / length)[:, None] * d
        pos[a] += move
        pos[b] -= move
    out = pos - BALL
    dist = np.linalg.norm(out, axis=1)
    hit = dist < RADIUS + 0.015
    pos[hit] = BALL + out[hit] * ((RADIUS + 0.015) / dist[hit])[:, None]
    ground = pos[:, 2] < 0.015
    pos[ground, 2] = 0.015
    touching = hit | ground
    pos[touching] -= 0.25 * (pos - old)[touching] * [1, 1, 0]       # friction
    vel = (pos - old) / dt


scene = Scene()
ball = sphere(RADIUS)
scene.deformable_mesh("ball", ball.vertices + BALL, ball.triangles, color=(0.93, 0.6, 0.25))
cloth = scene.deformable_mesh("cloth", pos, tris, quantity=Quantity("speed", unit="m/s", range=(0, 3)))
cloth.set_vertices(pos, np.zeros(len(pos)))
scene.look_at(eye=(3.3, -3.6, 2.7), target=(0, 0, 0.75))

recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)
for k in range(1, STEPS + 1):
    for _ in range(SUBSTEPS):
        step(DT / SUBSTEPS)
    recorder.tick(k)
    cloth.set_vertices(pos, np.linalg.norm(vel, axis=1))

write_html("cloth.html", recorder.finish(), tick_seconds=DT, title="Cloth over a ball",
           caption="2,025 vertices, colored by speed.")
