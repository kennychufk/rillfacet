"""The four styles, wireframes, and the light theme, on one scene.

Writes look_*.png.
"""

import numpy as np

import rillfacet as viz
from rillfacet.primitives import box, cylinder, sphere

viewer = viz.Viewer(headless=True, width=800, height=500)
viewer.set_ui_visible(False)

# (mesh, position, color, metallic, roughness, smooth)
parts = [
    (sphere(0.5, segments=64, rings=32), (-1.15, 0, 0.5), (0.95, 0.75, 0.35), 1.0, 0.25, True),
    (box((0.85, 0.85, 0.85)), (0, 0.25, 0.425), (0.85, 0.32, 0.28), 0.0, 0.4, False),
    (cylinder(0.38, 1.1), (1.1, 0.1, 0.55), (0.25, 0.55, 0.85), 0.0, 0.2, True),
    (sphere(0.27, segments=8, rings=5), (0.3, -0.8, 0.27), (0.45, 0.75, 0.45), 0.0, 0.6, False),
]
for k, (mesh, at, color, metallic, roughness, smooth) in enumerate(parts):
    m = viewer.scene.add_mesh(f"part{k}")
    m.set_geometry(mesh.vertices + np.array(at), mesh.triangles)
    m.color, m.metallic, m.roughness, m.smooth_shading = color, metallic, roughness, smooth
viewer.camera.look_at((1.9, -4.0, 2.3), (0, -0.1, 0.45))
s = viewer.settings


def shot(name):
    viewer.frame()
    viewer.screenshot(f"look_{name}.png")


for style in (viz.Style.Studio, viz.Style.MatCap, viz.Style.EnvironmentPBR, viz.Style.Technical):
    s.style = style
    shot(style.name.lower())

s.style, s.theme = viz.Style.Studio, viz.Theme.Light
shot("light")

s.theme, s.shading = viz.Theme.Dark, viz.Shading.Wireframe
s.flat_edge_angle, s.wire_object_colors = 1.0, True     # no diagonals on flat faces
shot("wireframe")
