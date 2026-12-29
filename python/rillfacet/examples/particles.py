"""Particles: points along the Lorenz attractor, colored by speed.

Writes particles.html.
"""

import numpy as np

from rillfacet.scene_api import Quantity, Scene
from rillfacet.web.clip import write_html
from rillfacet.web.record import Recorder

N, DT, STEPS = 600, 0.04, 125


def velocity(p):
    x, y, z = p.T
    return np.stack([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z], 1)


def advance(p, h):
    """One Runge-Kutta step."""
    a = velocity(p)
    b = velocity(p + h / 2 * a)
    c = velocity(p + h / 2 * b)
    return p + h / 6 * (a + 2 * b + 2 * c + velocity(p + h * c))


SCALE = 0.1                                             # attractor units to meters
rng = np.random.default_rng(0)
p = rng.normal(size=(N, 3)) * 0.5 + [1, 1, 20]
for _ in range(1500):                                   # settle onto the attractor
    p = advance(p, 0.005)

trail = [np.array([[1.0, 1.0, 20.0]])]
for _ in range(3000):
    trail.append(advance(trail[-1], 0.01))

scene = Scene()
scene.polyline("attractor", SCALE * np.concatenate(trail[500:]), color=(0.55, 0.6, 0.68), radius=0.012)
dots = scene.points("particles", SCALE * p, color=(1, 1, 1), radius=0.045,
                    quantity=Quantity("speed", colormap="turbo", range=(0, 250)))
dots.set_points(SCALE * p, values=np.linalg.norm(velocity(p), axis=1))
scene.look_at(eye=(3.4, -5.4, 3.3), target=(0, 0, 2.35))

recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)
for k in range(1, STEPS + 1):
    for _ in range(4):
        p = advance(p, 0.004)
    recorder.tick(k)
    dots.set_points(SCALE * p, values=np.linalg.norm(velocity(p), axis=1))

write_html("particles.html", recorder.finish(), tick_seconds=DT, title="Lorenz attractor",
           caption="600 particles, colored by speed.")
