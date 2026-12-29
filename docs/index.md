---
description: A 3D viewer for simulations. Give it arrays, get an interactive page, a window, a video or camera images.
order: 0
---

# A 3D viewer for simulations

```{clip} cloth
:alt: A square cloth falls onto a ball and drapes over it, colored by its speed.

This is not a video. Drag to look around, scrub the time, open it in full screen.
[The script that made it](examples/scenes.md#cloth) needs only numpy.
```

rillfacet draws what simulators produce: meshes, moving bodies, cloth, ropes,
particles, and any quantity on them. You give it plain arrays, from numpy or
torch. It never depends on a simulator.

```python
from rillfacet.scene_api import Scene
from rillfacet.web.clip import write_html

scene = Scene()
scene.deformable_mesh("part", vertices, triangles)     # [V, 3], [T, 3]
scene.look_at(eye=(3, -4, 3), target=(0, 0, 1))
write_html("part.html", scene)                         # one file, opens anywhere
```

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Get started
:link: start/index
:link-type: doc
Install it and draw the first scene, as a page, a picture and a window.
:::

:::{grid-item-card} Examples
:link: examples/index
:link-type: doc
Sixteen short scripts, each with its result to turn around in 3D.
:::

:::{grid-item-card} For coding agents
:link: agents
:link-type: doc
Which call for which output, recipes, and what usually goes wrong.
:::

:::{grid-item-card} Guides
:link: guides/index
:link-type: doc
Share results, watch live runs, build tools, render cameras for vision.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc
Every class and function in Python and C++.
:::

:::{grid-item-card} Internals
:link: internals/index
:link-type: doc
How the renderers work, and how to change them.
:::
::::

*The name:* a **rill** is a small stream, like the stream of poses and meshes
flowing from a simulator. A **facet** is one flat face of a mesh.

```{toctree}
:hidden:

start/index
examples/index
For coding agents <agents>
guides/index
reference/index
internals/index
contributing
```
