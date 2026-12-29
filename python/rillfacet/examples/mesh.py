"""One mesh colored by a value, as a web page and as a picture.

Writes mesh.html (a 3D viewer in one file) and mesh.png.
"""

import numpy as np

import rillfacet as viz
from rillfacet.scene_api import NativeBackend, Quantity, Scene
from rillfacet.web.clip import write_html

# A tube around a (2, 3) torus knot. Your own vertices [V, 3] and triangles [T, 3] go here.
n, m = 400, 32
t = np.linspace(0, 2 * np.pi, n, endpoint=False)
center = np.stack([(2 + np.cos(3 * t)) * np.cos(2 * t), (2 + np.cos(3 * t)) * np.sin(2 * t), np.sin(3 * t)], 1)
tangent = np.roll(center, -1, 0) - np.roll(center, 1, 0)
tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
side = np.cross(tangent, center * [1, 1, 0])
side /= np.linalg.norm(side, axis=1, keepdims=True)
up = np.cross(side, tangent)
a = np.linspace(0, 2 * np.pi, m, endpoint=False)[None, :, None]
verts = (center[:, None] + 0.42 * (np.cos(a) * side[:, None] + np.sin(a) * up[:, None])).reshape(-1, 3)
verts[:, 2] += 1.6
i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
quad = [((i + di) % n * m + (j + dj) % m).ravel() for di, dj in ((0, 0), (0, 1), (1, 1), (1, 0))]
tris = np.concatenate([np.stack([quad[0], quad[2], quad[1]], 1), np.stack([quad[0], quad[3], quad[2]], 1)])

scene = Scene()
knot = scene.deformable_mesh("knot", verts, tris, quantity=Quantity("height", unit="m", colormap="turbo"))
knot.set_values(verts[:, 2])
scene.look_at(eye=(4.5, -5.5, 4.5), target=(0, 0, 1.4))

write_html("mesh.html", scene, title="Torus knot", caption="Colored by height.")

# The same scene in the native renderer, offscreen.
viewer = viz.Viewer(headless=True, width=1280, height=720)
viewer.set_ui_visible(False)
scene.add_backend(NativeBackend(viewer))
viewer.frame()
viewer.screenshot("mesh.png")
