"""Vectors: the field of a magnetic dipole as arrows and field lines.

Arrow sets, and per-arrow colors by length, need the native renderer: web
pages do not draw them. Writes arrows.png.
"""

import numpy as np

import rillfacet as viz


def field(p):
    """Field of a dipole at the origin that points up."""
    r = np.linalg.norm(p, axis=-1, keepdims=True)
    return (3 * p * p[..., 2:] / r**2 - [0, 0, 1]) / r**3


viewer = viz.Viewer(headless=True, width=1280, height=720)
viewer.set_ui_visible(False)
scene = viewer.scene
CENTER = np.array([0, 0, 2.2])

magnet = scene.add_curves("magnet")
magnet.set_polyline([[0, 0, 1.95], [0, 0, 2.45]])
magnet.radius, magnet.color = 0.2, (0.85, 0.2, 0.2)

for k, turn in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
    for size in (1.1, 2.0):
        a = np.linspace(0.32, np.pi - 0.32, 80)         # a field line: r = size * sin(a)^2
        r = size * np.sin(a)**2
        line = np.stack([r * np.sin(a) * np.cos(turn), r * np.sin(a) * np.sin(turn), r * np.cos(a)], 1)
        curve = scene.add_curves(f"line {k} {size}")
        curve.set_polyline(line + CENTER)
        curve.radius = 0.014
        curve.add_scalar("log |B|", viz.ElementKind.Vertex, np.log10(np.linalg.norm(field(line), axis=1)))
        curve.color_source, curve.color_quantity = viz.ColorSource.Quantity, "log |B|"
        curve.colormap, curve.range = "plasma", (-1.2, 1.2)

# Arrows on a vertical plane, all of about the same length so that weak ones can be seen.
x, z = np.meshgrid(np.linspace(-2.6, 2.6, 21), np.linspace(-1.9, 1.9, 15))
p = np.stack([x, 0 * x, z], -1).reshape(-1, 3)
p = p[np.linalg.norm(p, axis=1) > 0.55]
b = field(p)
arrows = scene.add_vectors("B")
arrows.set_vectors(p + CENTER, b / np.linalg.norm(b, axis=1, keepdims=True))
arrows.length_scale, arrows.radius, arrows.color = 0.2, 0.012, (0.95, 0.75, 0.3)

viewer.camera.look_at((2.6, -5.6, 3.6), CENTER)
viewer.frame()
viewer.screenshot("arrows.png")
