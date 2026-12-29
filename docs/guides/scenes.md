---
description: The Scene API - rigid meshes, cloth, soft bodies, ropes, points, boxes, paths and labels, coloring by a quantity, many instances.
order: 21
---

# Describe a scene

```{clip} envs
:alt: 25 cart-poles on a grid, each with the angle of its pole. The front row falls over and turns red.

One rigid mesh with 25 instances, and one set of labels.
```

A `Scene` holds named objects. Adding one returns a handle; its setters change it.
The scene is split by how often things change, so that streaming and recording
stay cheap.

| Object | Stored once | Every frame |
|---|---|---|
| `rigid_mesh` | vertices in each body's frame, triangles | a pose per body |
| `deformable_mesh`, `soft_body` | triangles | every vertex, values |
| `curves` | edges | every node, values |
| `boxes`, `points`, `polyline` | | all of it, when it changes |
| `labels` | positions, texts or a number format | numbers |

**Conventions.** z is up. Poses are `[x, y, z, qx, qy, qz, qw]`. Colors are sRGB
in 0..1. Arrays are numpy, lists or torch tensors on any device.

## Rigid bodies

```python
from rillfacet.assets import load_mesh, merge_bodies
from rillfacet.scene_api import Scene

scene = Scene()
links = [load_mesh(f"visual/{name}.glb") for name in names]     # one mesh per body, in its frame
robot = scene.rigid_mesh("robot", **merge_bodies(links), body_names=names)
robot.set_poses(poses[None])                                    # [instances, bodies, 7]
```

`load_mesh` reads glTF and OBJ. glTF is y-up, and comes back z-up.
`rillfacet.primitives` has boxes, spheres and cylinders.

A *segment* is one body of one instance, numbered `instance * bodies + body`.
Viewers select, hide and color segments:

```python
robot.set_segment_color(3, (0.9, 0.2, 0.2))
robot.set_segment_colors(colors)                                # all at once, [segments, 3]
robot.set_segment_visible(0, False)
```

## Many copies

```python
import numpy as np

grid = np.stack(np.meshgrid(2 * np.arange(8), 2 * np.arange(8), [0]), -1).reshape(-1, 3)
robots = scene.rigid_mesh("robots", **merge_bodies(links), instances=64, offsets=grid)
robots.set_poses(poses)                                         # [64, bodies, 7], each around its own origin
```

`offsets` only moves the drawing: your simulation keeps all copies at the origin.
Cloth and curves take `instances` and `offsets` too.

## Cloth, soft bodies, ropes

```python
from rillfacet.scene_api import Quantity

cloth = scene.deformable_mesh("cloth", verts, tris, quantity=Quantity("speed", unit="m/s", range=(0, 2)))
jelly = scene.soft_body("jelly", verts, tets, quantity=Quantity("stress", on="cell", unit="Pa"))
rope = scene.curves("rope", nodes, radius=0.01)                 # one chain, or pass edges [E, 2]

cloth.set_vertices(verts, speed)                                # [V, 3] and [V], every frame
```

`soft_body` takes all vertices and values of the tetrahedral mesh and keeps the
outer surface. A slice plane therefore shows a hollow shell; to see inside, use
the viewer's [`add_volume`](../examples/native.md#slice).

## Color by a quantity

A `Quantity` is one number per element, a colormap and a unit. Viewers show a
legend.

| Argument | |
|---|---|
| `on` | `"vertex"`, `"face"`, `"cell"` (tetrahedra), `"edge"` (curves) |
| `range` | the values that the colors span |
| `colormap` | `viridis`, `turbo`, `coolwarm`, `plasma`, `magma`, `inferno`, `cividis`, `RdBu_r`, `twilight`, `jet`, `gray` |

Give a `range` when the scene moves. Without one, the colors span the values of the
current frame, and one color means something else a moment later. A recording spans
all of its values.

## Paths, contacts, boxes, labels

```python
scene.polyline("goal", path, color=(0.2, 0.5, 0.95), radius=0.02)
contacts = scene.points("contacts", points, color=(0.95, 0.2, 0.2), radius=0.03)
scene.boxes("workspace", lo=[[-1, -1, 0]], hi=[[1, 1, 1]]).set_display(opacity=0.2)
force = scene.labels("force", [[0, 0, 1.2]], fmt="{:.1f} N")
force.set_values([12.5])
```

- Tubes need a radius of about 2 pixels on screen to show their color; thinner
  ones are all outline.
- Labels are `size_px` pixels tall, or `world_height` in scene units: then they
  shrink with distance, like a sign.
- The number of points may change from frame to frame, except in a recording.
  There, set unused points to NaN and repeat the last point of a growing path.

## What the viewer starts with

`scene.look_at(eye, target)` sets the first view. `obj.set_display(visible=False)`
or `opacity=0.3` are starting values too: people change them in the viewer. Create
an overlay that is only sometimes wanted hidden, and it costs nothing on screen
until someone ticks it.
