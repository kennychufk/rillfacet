"""Rigid bodies: a robot arm drawing a curve in the air.

Geometry is sent once per body, then one pose per body and frame, so this is
the cheapest way to show anything rigid. Writes robot.html.
"""

import numpy as np

from rillfacet.assets import merge_bodies
from rillfacet.primitives import box, cylinder, sphere
from rillfacet.scene_api import Scene, compose
from rillfacet.web.clip import write_html
from rillfacet.web.record import Recorder

L1, L2 = 1.0, 0.9          # upper arm and forearm [m]
DT, STEPS = 0.02, 400

# One mesh per body, in the body's own frame. For a real robot: load_mesh("link.glb").
bodies = {
    "base": cylinder(0.24, 0.3),
    "shoulder": cylinder(0.17, 0.34),
    "upper_arm": box((L1, 0.14, 0.2)),
    "elbow": cylinder(0.14, 0.3),
    "forearm": box((L2, 0.11, 0.15)),
    "tool": sphere(0.09),
}
COLORS = [(0.25, 0.27, 0.3), (0.95, 0.55, 0.15), (0.85, 0.87, 0.9), (0.95, 0.55, 0.15), (0.85, 0.87, 0.9),
          (0.9, 0.2, 0.2)]


def rot(axis, angle):
    """Quaternion xyzw of a rotation about a unit axis."""
    return [*(np.sin(angle / 2) * np.asarray(axis, float)), np.cos(angle / 2)]


def tool_path(t):
    s = 2 * np.pi * t / (DT * STEPS)
    return np.array([1.1 + 0.25 * np.cos(2 * s), 0.8 * np.sin(s), 0.9 + 0.35 * np.sin(3 * s)])


def arm_poses(target):
    """World poses [6, 7] (xyz + quaternion xyzw) of the bodies that put the tool at target."""
    shoulder = np.array([0, 0, 0.45])
    d = target - shoulder
    yaw, reach = np.arctan2(d[1], d[0]), np.linalg.norm(d)
    bend = np.arccos(np.clip((L1**2 + L2**2 - reach**2) / (2 * L1 * L2), -1, 1))
    lift = np.arcsin(d[2] / reach) + np.arccos(np.clip((L1**2 + reach**2 - L2**2) / (2 * L1 * reach), -1, 1))
    along_y = rot([1, 0, 0], np.pi / 2)                 # cylinders lie along their hinge
    upper = compose([*shoulder, *rot([0, 0, 1], yaw)], [0, 0, 0, *rot([0, 1, 0], -lift)])
    fore = compose(compose(upper, [L1, 0, 0, 0, 0, 0, 1]), [0, 0, 0, *rot([0, 1, 0], np.pi - bend)])
    return np.stack([
        [0, 0, 0.15, 0, 0, 0, 1],
        compose(upper, [0, 0, 0, *along_y]),
        compose(upper, [L1 / 2, 0, 0, 0, 0, 0, 1]),
        compose(fore, [0, 0, 0, *along_y]),
        compose(fore, [L2 / 2, 0, 0, 0, 0, 0, 1]),
        compose(fore, [L2, 0, 0, 0, 0, 0, 1]),
    ])


scene = Scene()
arm = scene.rigid_mesh("arm", **merge_bodies(list(bodies.values())), body_names=list(bodies), colors=COLORS,
                       smooth=True)
goal = np.stack([tool_path(k * DT) for k in range(STEPS)])
scene.polyline("goal", goal, color=(0.2, 0.5, 0.95), radius=0.016, closed=True)
speed = scene.labels("speed", [[0.6, 0, 1.75]], fmt="tool speed {:.2f} m/s", align=(0.5, 1.0), size_px=16)
scene.look_at(eye=(2.9, -2.0, 1.9), target=(0.6, 0, 0.72))

arm.set_poses(arm_poses(goal[0])[None])                 # [instances, bodies, 7]
recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)
for k in range(1, STEPS + 1):
    recorder.tick(k)
    arm.set_poses(arm_poses(tool_path(k * DT))[None])
    if k % 5 == 0:
        speed.set_values([np.linalg.norm(tool_path(k * DT) - tool_path((k - 1) * DT)) / DT])

write_html("robot.html", recorder.finish(), tick_seconds=DT, title="Two-link arm",
           caption="The red tool follows the blue curve.")
