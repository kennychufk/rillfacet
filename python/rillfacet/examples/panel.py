"""An interactive tool: sliders, a plot, and dragging things with the mouse.

Ctrl + left drag (Cmd on macOS) pulls the ball. With --headless it scripts a
drag instead of opening a window, and writes panel.png.
"""

import collections
import sys

import numpy as np

import rillfacet as viz
from rillfacet import imgui, implot
from rillfacet.primitives import sphere

HEADLESS = "--headless" in sys.argv
viewer = viz.Viewer(title="Spring pendulum", headless=HEADLESS, width=1280, height=720)
ball = viewer.scene.add_mesh("ball")
shape = sphere(0.22)
ball.set_geometry(shape.vertices, shape.triangles)
ball.color, ball.smooth_shading = (0.9, 0.35, 0.25), True
spring = viewer.scene.add_curves("spring")
spring.radius, spring.draggable = 0.02, False
viewer.camera.look_at((2.6, -4.4, 2.6), (0.3, 0, 1.6))
viewer.drag_enabled = True

ANCHOR = np.array([0, 0, 3.0])
pos, vel = np.array([0.9, 0, 1.6]), np.zeros(3)
stiffness, damping, paused = 40.0, 0.4, False
history = collections.deque(maxlen=400)


def coil(a, b, turns=9, n=220):
    """Points along a coil from a to b."""
    s = np.linspace(0, 1, n)[:, None]
    axis = (b - a) / np.linalg.norm(b - a)
    side = np.cross(axis, [0, 1, 0])
    side /= np.linalg.norm(side)
    angle = 2 * np.pi * turns * s
    width = 0.09 * np.minimum(1, 12 * np.minimum(s, 1 - s))
    return a + s * (b - a) + width * (np.cos(angle) * side + np.sin(angle) * np.cross(axis, side))


def simulate(dt):
    global pos, vel
    d = pos - ANCHOR
    length = np.linalg.norm(d)
    force = -stiffness * (length - 1.2) * d / length - damping * vel - [0, 0, 9.81]
    if viewer.drag.active:                              # a soft spring to the cursor
        force += 60 * (np.array(viewer.drag.target) - pos) - 8 * vel
    vel = vel + dt * force
    pos = pos + dt * vel


def callback():                                         # every frame, before the scene is drawn
    global stiffness, damping, paused
    if not paused:
        for _ in range(8):
            simulate(1 / 480)
    history.append(pos[2])
    placed = np.eye(4)
    placed[:3, 3] = pos
    ball.transform = placed                             # moves it without sending the vertices again
    spring.set_polyline(coil(ANCHOR, pos))
    viewer.overlay.text(f"{np.linalg.norm(vel):.1f} m/s", tuple(pos + [0.3, 0, 0.1]), size_px=16)

    scale = viewer.ui_scale                             # 2 on a HiDPI desktop
    imgui.SetNextWindowPos((12 * scale, 12 * scale), 4)
    imgui.SetNextWindowSize((330 * scale, 330 * scale), 4)
    imgui.Begin("Spring")
    _, stiffness = imgui.SliderFloat("stiffness", stiffness, 5, 120)
    _, damping = imgui.SliderFloat("damping", damping, 0, 3)
    _, paused = imgui.Checkbox("pause", paused)
    if implot.BeginPlot("height", (-1, 190 * scale)):
        implot.SetupAxes("frame", "z [m]")
        implot.SetupAxisLimits(implot.ImAxis_X1, 0, 400)
        implot.SetupAxisLimits(implot.ImAxis_Y1, 0, 3)
        implot.PlotLine("ball", list(history))
        implot.EndPlot()
    imgui.End()


viewer.set_callback(callback)
if HEADLESS:
    for _ in range(260):
        viewer.frame()
    x, y, _ = viewer.camera.project(tuple(pos), *viewer.viewport)
    viewer.begin_drag(x, y)
    for k in range(40):
        viewer.drag_to(x + 5 * k, y - 2 * k)
        viewer.frame()
    viewer.request_screenshot("panel.png", with_ui=True)
    viewer.frame()
else:
    viewer.run()
