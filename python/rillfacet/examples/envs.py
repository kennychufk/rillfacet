"""Many copies of one system side by side, e.g. a batch of RL environments.

One rigid mesh is drawn for 25 instances on a grid. Each instance has its own
poses, color and label. Writes envs.html.
"""

import numpy as np

from rillfacet.assets import merge_bodies
from rillfacet.primitives import box
from rillfacet.scene_api import Scene
from rillfacet.web.clip import write_html
from rillfacet.web.record import Recorder

E, DT, STEPS, LENGTH = 25, 0.02, 400, 1.0
row, col = np.divmod(np.arange(E), 5)
offsets = np.stack([1.9 * (col - 2), 1.7 * (row - 2), np.zeros(E)], 1)

# Cart-poles balanced by the same controller, with gains that grow over the grid.
gain = np.linspace(4, 60, E)
x, v = np.zeros(E), np.zeros(E)
theta, omega = np.full(E, 0.25), np.zeros(E)

scene = Scene()
cartpole = scene.rigid_mesh("cartpole", **merge_bodies([box((0.55, 0.35, 0.22)), box((0.1, 0.1, LENGTH))]),
                            instances=E, offsets=offsets, body_names=["cart", "pole"])
angle = scene.labels("angle", offsets + [0, -0.55, 0.02], fmt="{:.0f}\N{DEGREE SIGN}", align=(0.5, 0.5),
                     world_height=0.36)
scene.look_at(eye=(4.9, -10.2, 7.4), target=(0.35, -0.85, 0.1))


def show():
    """Send the current state: poses [E, 2, 7], and red for the poles that fell."""
    poses = np.zeros((E, 2, 7))
    poses[:, 0, 0], poses[:, 0, 2], poses[:, 0, 6] = x, 0.15, 1
    poses[:, 1, :3] = np.stack([x + LENGTH / 2 * np.sin(theta), 0 * x, 0.25 + LENGTH / 2 * np.cos(theta)], 1)
    poses[:, 1, 4], poses[:, 1, 6] = np.sin(theta / 2), np.cos(theta / 2)
    cartpole.set_poses(poses)
    ok = np.clip(1 - np.abs(theta) / 0.6, 0, 1)[:, None]
    pole = ok * [0.2, 0.7, 0.4] + (1 - ok) * [0.9, 0.25, 0.2]
    cartpole.set_segment_colors(np.stack([np.full((E, 3), 0.55), pole], 1))     # segment = env * 2 + body
    angle.set_values(np.round(np.degrees(theta)) + 0.0)       # + 0.0: no "-0"


show()
recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)
for k in range(1, STEPS + 1):
    force = gain * theta + 0.25 * gain * omega + 0.6 * x + 1.2 * v
    up = np.abs(theta) < 1.45                           # a fallen pole stays down
    acc = np.where(up, np.clip(force, -12, 12), -4 * v)
    alpha = (9.81 * np.sin(theta) - acc * np.cos(theta)) / LENGTH
    v += DT * acc
    x = np.clip(x + DT * v, -0.6, 0.6)
    omega = np.where(up, omega + DT * alpha, 0)
    theta = np.clip(theta + DT * omega, -1.5, 1.5)
    recorder.tick(k)
    if k % 2 == 0:
        show()

write_html("envs.html", recorder.finish(), tick_seconds=DT, title="25 cart-poles, one controller",
           caption="The feedback gain grows from the front left to the back right. Weak gains drop the pole.")
