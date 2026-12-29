"""Inside a solid: a plane sweeps through a tetrahedral mesh.

The cut is filled in, so values inside the body show. Writes slice.mp4 (with
ffmpeg installed) and slice.png.
"""

import numpy as np

import rillfacet as viz

# A block of tetrahedra with a value at every vertex, e.g. the temperature around two hot rods.
n = np.array([48, 24, 24])
grid = np.stack(np.meshgrid(*[np.arange(k + 1) for k in n], indexing="ij"), -1).reshape(-1, 3)
points = (grid / n[1] - [1, 0.5, 0]) * 2.0
corner = np.arange(len(points)).reshape(n + 1)
cube = [corner[i:n[0] + i, j:n[1] + j, k:n[2] + k].ravel() for i in (0, 1) for j in (0, 1) for k in (0, 1)]
tets = np.concatenate([np.stack([cube[c] for c in tet], 1) for tet in
                       ((0, 4, 6, 7), (0, 6, 2, 7), (0, 2, 3, 7), (0, 3, 1, 7), (0, 1, 5, 7), (0, 5, 4, 7))])
x, y, z = points.T
rod1 = np.hypot(y - 0.45 * np.sin(2 * x), z - 1.35)
rod2 = np.hypot(x - 0.6, z - 0.55)
temperature = 20 + 180 * np.exp(-6 * rod1**2) + 140 * np.exp(-9 * rod2**2)

viewer = viz.Viewer(headless=True, width=960, height=540)
viewer.set_ui_visible(False)
block = viewer.scene.add_volume("block")
block.set_geometry(points, tets)
block.add_scalar("temperature", viz.ElementKind.Vertex, temperature)
block.color_source, block.color_quantity = viz.ColorSource.Quantity, "temperature"
block.colormap, block.range = "plasma", (0, 200)
block.isolines, block.isoline_spacing = True, 20
viewer.camera.look_at((3.6, -4.4, 3.4), (0, 0, 0.85))

cut = viewer.settings.slice
cut.enabled, cut.axis = True, 0                         # axis 0, 1, 2 = x, y, z
FRAMES = 120
viewer.frame()                                          # the first frame settles the camera
viewer.start_recording("slice.mp4", fps=30)
for k in range(FRAMES):
    cut.offset = 1.9 * np.cos(2 * np.pi * k / FRAMES)
    viewer.frame()
viewer.stop_recording()

cut.offset = 0.6
viewer.frame()
viewer.screenshot("slice.png")
