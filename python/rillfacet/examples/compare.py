"""Expected against actual: a see-through reference over the real thing.

Two trajectories of one body in one scene, with the error as a line and a
label. The view to make when a simulation is off and you need to see how.
Writes compare.html.
"""

import numpy as np

from rillfacet.assets import merge_bodies
from rillfacet.primitives import box
from rillfacet.scene_api import Scene
from rillfacet.web.clip import write_html
from rillfacet.web.record import Recorder

DT, STEPS, G = 0.01, 140, 9.81
START, V0, SPIN = np.array([-2.0, 0, 0.4]), np.array([2.6, 0, 7.0]), 5.0


def quat_y(angle):
    return [0, np.sin(angle / 2), 0, np.cos(angle / 2)]


# Reference: the exact parabola. "Simulated": explicit Euler with a step ten times too long.
t = DT * np.arange(STEPS + 1)
exact = START + V0 * t[:, None] - [0, 0, G / 2] * t[:, None]**2
h = 10 * DT
coarse = [START]
v = V0.copy()
for _ in range(STEPS // 10):
    coarse.append(coarse[-1] + h * v)
    v = v - [0, 0, G * h]
coarse = np.stack([np.interp(t, h * np.arange(len(coarse)), c) for c in np.array(coarse).T], 1)

brick = merge_bodies([box((0.5, 0.3, 0.2))])
scene = Scene()
reference = scene.rigid_mesh("reference", **brick, colors=(0.2, 0.75, 0.4))
reference.set_display(opacity=0.35)
simulated = scene.rigid_mesh("simulated", **brick, colors=(0.9, 0.45, 0.2))
scene.polyline("reference path", exact, color=(0.2, 0.75, 0.4), radius=0.022)
scene.polyline("simulated path", coarse, color=(0.9, 0.45, 0.2), radius=0.022)
gap = scene.polyline("error", [exact[0], coarse[0]], color=(0.95, 0.15, 0.2), radius=0.035)
error = scene.labels("error value", [[0, 0, 3.75]], fmt="error {:.2f} m", align=(0.5, 0.5), size_px=18)
scene.look_at(eye=(0.4, -6.6, 2.6), target=(-0.1, 0, 1.85))


def show(k):
    q = quat_y(SPIN * t[k])
    reference.set_poses(np.array([[[*exact[k], *q]]]))
    simulated.set_poses(np.array([[[*coarse[k], *q]]]))
    gap.set_points([exact[k], coarse[k]])
    error.set_values([np.linalg.norm(exact[k] - coarse[k])])


show(0)
recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)
for k in range(1, STEPS + 1):
    recorder.tick(k)
    show(k)

write_html("compare.html", recorder.finish(), tick_seconds=2 * DT, title="Explicit Euler overshoots",
           caption="Green: exact. Orange: explicit Euler with a 0.1 s step. Red: the error. Half speed.")
