"""A video: the camera circles a mesh.

    python -m rillfacet.examples.turntable [MODEL.glb|.gltf|.obj]

Without a model it films a bumpy ball. Writes turntable.mp4 (needs ffmpeg; numbered
PNGs without it).
"""

import sys

import numpy as np

import rillfacet as viz
from rillfacet.assets import load_mesh


def bumpy_ball(n=400):
    """A sphere with waves on it."""
    v, u = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing="ij")
    r = 1 + 0.16 * np.sin(v)**4 * np.cos(6 * u + 5 * np.cos(v)) + 0.05 * np.cos(9 * v)
    verts = np.stack([r * np.sin(v) * np.cos(u), r * np.sin(v) * np.sin(u), r * np.cos(v)], -1).reshape(-1, 3)
    a = (np.arange(n - 1)[:, None] * 2 * n + np.arange(2 * n - 1)).ravel()
    return verts, np.concatenate([np.stack([a, a + 2 * n, a + 2 * n + 1], 1), np.stack([a, a + 2 * n + 1, a + 1], 1)])


if len(sys.argv) > 1:
    model = load_mesh(sys.argv[1])
    verts, tris = model.vertices, model.triangles
else:
    verts, tris = bumpy_ball()

# Center it on the floor, 2 units across.
lo, hi = verts.min(0), verts.max(0)
verts = (verts - [*(lo + hi)[:2] / 2, lo[2]]) * 2 / (hi - lo).max()

viewer = viz.Viewer(headless=True, width=960, height=540)
viewer.set_ui_visible(False)
viewer.settings.style = viz.Style.EnvironmentPBR
mesh = viewer.scene.add_mesh("model")
mesh.set_geometry(verts, tris)
mesh.smooth_shading = True
mesh.color, mesh.metallic, mesh.roughness = (0.95, 0.62, 0.35), 0.9, 0.32

FRAMES = 150
viewer.start_recording("turntable.mp4", fps=30)
for k in range(FRAMES):
    a = 2 * np.pi * k / FRAMES
    viewer.camera.look_at((3.7 * np.cos(a), 3.7 * np.sin(a), 2.1), (0, 0, verts[:, 2].max() / 2))
    viewer.frame()
viewer.stop_recording()
