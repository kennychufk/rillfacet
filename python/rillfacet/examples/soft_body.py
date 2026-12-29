"""A soft body: a beam of tetrahedra, twisted and colored by its shear.

The scene takes all vertices and one value per tetrahedron, and keeps only the
outer surface. Writes soft_body.html.
"""

import numpy as np

from rillfacet.scene_api import Quantity, Scene
from rillfacet.web.clip import write_html
from rillfacet.web.record import Recorder

NX, NY, NZ, DX, DT, STEPS = 32, 8, 8, 0.1, 0.04, 125

grid = np.stack(np.meshgrid(np.arange(NX + 1), np.arange(NY + 1), np.arange(NZ + 1), indexing="ij"), -1)
rest = (grid.reshape(-1, 3) - [NX / 2, NY / 2, NZ / 2]) * DX
corner = np.arange(len(rest)).reshape(NX + 1, NY + 1, NZ + 1)
cube = [corner[i:NX + i, j:NY + j, k:NZ + k].ravel() for i in (0, 1) for j in (0, 1) for k in (0, 1)]
tets = np.concatenate([np.stack([cube[c] for c in tet], 1) for tet in
                       ((0, 4, 6, 7), (0, 6, 2, 7), (0, 2, 3, 7), (0, 3, 1, 7), (0, 1, 5, 7), (0, 5, 4, 7))])
rest_edges = np.linalg.inv(np.moveaxis(rest[tets[:, 1:]] - rest[tets[:, :1]], 1, 2))


def deform(t):
    """The beam at time t: ends twist against each other while it sways."""
    s = np.sin(2 * np.pi * t / (DT * STEPS))
    a = 1.5 * s * rest[:, 0] / (NX * DX / 2)
    y = np.cos(a) * rest[:, 1] - np.sin(a) * rest[:, 2]
    z = np.sin(a) * rest[:, 1] + np.cos(a) * rest[:, 2]
    return np.stack([rest[:, 0], y, z + 1.0 + 0.25 * s**2 * np.cos(1.9 * rest[:, 0])], 1)


def shear(x):
    """Per tetrahedron: how far its deformation gradient is from a rotation."""
    F = np.moveaxis(x[tets[:, 1:]] - x[tets[:, :1]], 1, 2) @ rest_edges
    return np.linalg.norm(np.swapaxes(F, 1, 2) @ F - np.eye(3), axis=(1, 2)) / 2


scene = Scene()
beam = scene.soft_body("beam", deform(0), tets,
                       quantity=Quantity("Green strain", on="cell", colormap="inferno", range=(0, 1.2)))
beam.set_vertices(deform(0), shear(deform(0)))
scene.look_at(eye=(2.6, -4.2, 2.7), target=(0, 0, 0.95))

recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)
for k in range(1, STEPS + 1):
    x = deform(k * DT)
    recorder.tick(k)
    beam.set_vertices(x, shear(x))

write_html("soft_body.html", recorder.finish(), tick_seconds=DT, title="Twisted beam",
           caption=f"{len(tets):,} tetrahedra, colored by strain.")
