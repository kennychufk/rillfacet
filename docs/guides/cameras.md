---
description: Render color, depth and segmentation from cameras in many environments at once, with lenses, sensor noise, lights, backgrounds and randomized materials.
order: 26
---

# Render cameras

```{picture} cameras
:alt: Three rows of eight small images: objects on differently textured tables, their depth in gray, and their labels in flat colors.

Eight environments from one call: color, depth, labels. [`cameras.py`](../examples/native.md#cameras)
```

For vision policies and synthetic data, a scene can also hold cameras, lights and
materials. Viewers ignore them; a *renderer* is a backend that turns them into
torch tensors.

```python
from rillfacet.render.camera import look_at
from rillfacet.render.raster import RasterRenderer
from rillfacet.scene_api import Scene

renderer = RasterRenderer()
scene = Scene(renderer)
robot = scene.rigid_mesh("robot", **merge_bodies(links), instances=E)
robot.set_poses(poses)                                           # [E, B, 7], CUDA is fine
scene.camera_sensor("wrist", 320, 180, K, dist=dist, mount=robot, body=6, local_pose=camera_in_body)

out = renderer.render("wrist", outputs=("rgb", "depth", "segmentation"))
```

| Output | Shape | |
|---|---|---|
| `rgb` | `[E, H, W, 3]` | sRGB, 0..1 |
| `linear` | `[E, H, W, 3]` | linear radiance after the sensor |
| `depth` | `[E, H, W]` | meters along the view axis, 0 where nothing is hit |
| `segmentation` | `[E, H, W]` | body labels, -1 where nothing is hit; `renderer.segment_labels()` names them |

Every environment is rendered on its own: they do not see each other.

## Choose a renderer

All three have the same interface.

| | `RasterRenderer` | `MitsubaRenderer` | `CyclesRenderer` |
|---|---|---|---|
| module | `rillfacet.render.raster` | `rillfacet.render.mitsuba` | `rillfacet.render.cycles` |
| install | included | `rillfacet[mitsuba]`, needs CUDA | `rillfacet[cycles]` |
| method | rasterization | path tracing | path tracing (Blender) |
| for | reinforcement learning at thousands of environments | reference images, batches of hundreds | the cleanest images, a few environments |
| depth of field | no | yes | yes |
| light between surfaces | no | yes | yes |

Measured on an RTX 5070 Ti:

| Renderer | Scene | Time |
|---|---|---|
| raster | wrist camera 640 x 384, 17,600 triangles, 512² shadows, color only | 3.4 ms for 128 envs, 27 ms for 1,024, 106 ms for 4,096 |
| Mitsuba | the same, `direct` integrator, 4 samples per pixel | 215 ms for 128 envs |
| Mitsuba | simple scene, 224 x 224, depth of field, all outputs, 4 samples per pixel | 260 ms for 256 envs (`path`), 117 ms (`direct`) |
| Cycles | robot with visual meshes, 320 x 180, all outputs, 16 samples per pixel | 15 ms per env |

With the raster renderer, most time goes to triangles and pixels: use low-detail
meshes, and `oversample=0.75` for very wide lenses. `render_chunks` yields the
environments in groups without copying them. How each renderer works, and where
they differ: [Camera renderers](../internals/camera-renderers.md).

`bpy`, Blender as a Python module, has wheels for one Python version per release
(bpy 5: Python 3.13).

## Cameras and lenses

Intrinsics and distortion are OpenCV's: `K` in pixels and up to 12 distortion
coefficients. The camera looks along +z, with x to the right and y down. A camera
is mounted on a body (`mount`, `body`, `local_pose`), or stands in the world when
you leave out `mount` and give `instances`. `render.camera.look_at` makes a pose,
and `scale_intrinsics` adapts a calibration to another resolution.

These may differ per environment, and `set_lens` changes the lower four later:

| Argument | |
|---|---|
| `K`, `dist` | `[E, 3, 3]`, `[E, n]`: a random lens per environment |
| `aperture_radius`, `focus_distance` | depth of field, in meters |
| `gain` | exposure and white balance, per color channel |
| `vignetting` | light lost at the far corner, 0..1 |
| `shot_noise`, `read_noise` | sensor noise of variance `shot_noise * x + read_noise²` |

All renderers apply the same sensor model. `rillfacet.render.sensor` documents it,
with published ranges for the noise.

## Materials

`load_mesh` brings the materials of a glTF file. Or make them:

```python
from rillfacet.primitives import box
from rillfacet.scene_api import Material

steel = Material("steel", base_color=(0.7, 0.7, 0.72), metallic=1.0, roughness=0.3)
table = box((1.2, 0.8, 0.04), material=steel)
```

Every environment has its own copy of the parameters, so randomizing them is
writing an array. Nothing is rebuilt:

```python
M = len(robot.materials)
robot.set_materials(base_color=rng.uniform(0, 1, (E, M, 3)), roughness=rng.uniform(0.1, 0.9, (E, M)))
```

A `Material` also takes a `base_color_texture`, a `normal_texture` (raster and
Mitsuba), and [procedural textures](textures.md). `transmission > 0` makes a thin
see-through sheet, such as a plastic tube or an oven window: light passes without
bending, tinted by the base color and blurred by the roughness. In the raster
renderer such sheets cast no shadow.

## Lights and backgrounds

```python
scene.light("sun", "directional", direction=(0.4, 0.3, -1.0), intensity=2.5)
scene.light("sky", "ambient", intensity=0.4)
scene.light("room", "envmap", envmap="studio.hdr")
```

Lights are shared by all environments. Backgrounds are per environment: they are
seen, but light nothing.

```python
from rillfacet.sky import random_skies

skies = random_skies(rng, 32, 256)                                # 32 panoramas, [32, 256, 512, 3]
background = scene.background("sky", skies, instances=E, index=rng.integers(0, 32, E))
background.set(yaw=rng.uniform(0, 6.28, E))                       # e.g. at the start of an episode
```
