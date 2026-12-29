---
description: How the raster, Mitsuba and Cycles camera renderers work, where their images differ, and how they were measured.
order: 42
---

# Camera renderers

How to use them: [Render cameras](../guides/cameras.md). The module docstrings in
`python/rillfacet/render/` have further detail.

## What they share

- **Separate worlds.** Every environment is rendered by itself. Mitsuba and Cycles
  place environments `env_spacing` apart, beyond the cameras' `far`. The raster
  renderer draws each into its own tile.
- **Lenses.** Raster and Cycles render a pinhole image that covers the field of
  view, then resample it through the exact OpenCV distortion. Mitsuba distorts each
  ray. Strong wide-angle models often fold just outside the calibrated area; pixels
  there get the nearest reachable ray, with a warning.
- **The sensor** (`render/sensor.py`) runs on linear radiance `L`:
  `x = gain * (1 - vignetting * r²) * L`, where `r` is 1 at the corner farthest from
  the principal point. Then comes Gaussian noise of variance
  `shot_noise * x + read_noise²`, clamped at 0.
- **Backgrounds** are filtered to the size of a pixel, from the same chain of
  smaller images everywhere.
- **Procedural textures** have one reference in torch
  (`solid_texture.evaluate`, `uv_texture.evaluate`), and the tests compare every
  renderer with it. Mitsuba runs the same Python code; raster has a WGSL port
  (`shaders/common/{noise,solid_texture,uv_texture}.wgsl`), Cycles an OSL port.
  One row per environment and material holds either kind
  (`uv_texture.render_rows`).

## Where the images differ

| | Raster | Mitsuba | Cycles |
|---|---|---|---|
| sky light | reaches every surface, nothing blocks it | blocked by geometry | blocked by geometry |
| see-through materials | no shadow; blur does not grow with distance | full shadow; only untextured | full shadow |
| fine texture detail | faded out below a pixel | averaged over samples | averaged over samples |
| depth of field, light between surfaces | no | yes | yes |
| motion blur | no | no | no |

Next to Mitsuba's `direct` integrator, the raster renderer is within 1 % on
surfaces in the sun. Surfaces that face a table or a wall instead of the sky come
out brighter, up to 1.5 times on a robot-and-oven scene with a sky of 0.5. Labels
agree on all pixels away from edges, and depth to 1e-5
(`tests/test_render_raster.py`).

## Raster

`src/rillfacet/camera_raster.*`, `shaders/camera_raster.wgsl`. All environments are
drawn by instanced draws into the tiles of a layered image. The vertex shader reads
the poses from a texture, and clip distances keep each environment in its tile. A
compute pass resamples the lens, adds the background and runs the sensor.

- Shading is Mitsuba's principled model: Burley diffuse and GGX. Up to 4
  directional lights; the first casts shadows.
- Shadow maps cover the whole scene, or with `shadow_extent` a box in front of each
  camera, which is much sharper for a camera close to its subject.
- `render_chunks` yields raw types (uint8, float16, int16) in buffers that are
  reused: copy a chunk before you ask for the one after the next.
- Noise is drawn per environment, so images do not depend on the chunk size.

(without-leaving-the-gpu)=
### Without leaving the GPU

On Linux with Vulkan and an NVIDIA card, poses and images never pass through the
CPU (`cuda_share.*`). The textures are allocated as exportable Vulkan memory and
imported by both Dawn and CUDA, with a semaphore in each direction. Torch gets the
images with one copy on the GPU. Elsewhere, poses are uploaded and images are read
back; `renderer.info` tells which.

## Mitsuba

`render/mitsuba.py`, variant `cuda_ad_rgb`. Mitsuba traces its kernels on the CPU
for every render, at a cost that grows with the number of shapes. So there is one
Mitsuba mesh per rigid mesh and textured material, holding all environments, and
poses are applied to its vertices on the GPU. Camera rays are made in torch, which
keeps poses and lenses as tensors. Large batches are split by `max_samples`. The
first render compiles for less than a second, or a few with procedural textures.

## Cycles

`render/cycles/`. One Blender mesh per body and one object per environment and
body. What differs between environments sits in object properties, which shared
materials read. Cycles renders one camera per call, so a frame is one render per
environment. Depth and labels come from a second render with one sample; only film
settings change in between, which keeps the scene on the GPU.

OSL, which the procedural textures need, runs on the CPU and on OptiX, not on CUDA.
A scene with such textures takes about 1.25 times as long.

## Measurements

All on an RTX 5070 Ti.

| Renderer | Case | Time |
|---|---|---|
| raster | wrist camera, 640 x 384, 17,600 triangles, 512² shadows, `rgb` | 3.4 ms for 128 envs, 27 ms for 1,024, 106 ms for 4,096 |
| raster | the same, all outputs | 131 ms for 4,096 |
| raster | the same with 134,000 triangles, `rgb` | 178 ms for 4,096 |
| raster | 224 x 224, plain, solid textures, with bump | 35, 55, 96 ms for 4,096 |
| raster | 224 x 224, plain, UV textures, with bump | 20, 24, 29 ms for 4,096 |
| Mitsuba | 224 x 224, depth of field, all outputs, 4 samples per pixel | 260 ms for 256 (`path`), 117 ms (`direct`) |
| Mitsuba | the same at 1 sample per pixel, `direct` | 165 ms for 1,024 |
| Cycles | robot, 320 x 180, all outputs, 16 samples per pixel | 15 ms per environment |

Most of the raster renderer's time goes to memory traffic of the wide pinhole
image, where `oversample=0.75` saves a third, and to triangles.
