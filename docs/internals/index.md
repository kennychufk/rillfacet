---
description: Where things are in the source tree, the passes of a frame, and how a scene reaches each renderer.
order: 40
---

# Internals

For those who change rillfacet. Start with the picture in
[Guides](../guides/index.md): a scene feeds backends. There are three renderers
behind them:

| Renderer | Draws for | Code | Shaders |
|---|---|---|---|
| native | windows, pictures, videos | C++, WebGPU through Dawn | WGSL in `shaders/` |
| [web client](web-client.md) | live pages, replays, clips | TypeScript, WebGPU or WebGL2 | the same WGSL; ports to GLSL |
| [camera renderers](camera-renderers.md) | training images | C++ and Python | `camera_raster.wgsl`; Mitsuba and Cycles plugins |

## Where things are

```text
src/rillfacet/          the C++ library
  viewer, ui            window loop, headless mode, input, panels, gizmo
  scene                 the structures and their quantities
  camera, selection     navigation; picking, box select, measuring
  overlay, text         lines and labels in 3D, signed distance field font
  renderer              the passes of a frame (below)
  environment           panoramas and matcaps
  camera_raster         the raster camera renderer
  cuda_share            textures and semaphores shared with CUDA
  gpu, shader_library   WebGPU device; WGSL loader with #include and hot reload
src/python/module.cpp   the Python module _rillfacet, with imgui and implot
shaders/                WGSL, shared by the native viewer and the web client
  styles/               one function per style
python/rillfacet/       the Python package
  scene_api             Scene, its objects, NativeBackend
  assets, primitives    meshes from files, simple shapes
  solid_texture, uv_texture, sky    procedural textures and panoramas
  render/               the camera renderers
  web/                  server, recorder, replay, clips
  examples/, guide.md   what agents and people copy from
web/                    the web client and the clip viewer
tests/                  all headless; the camera tests need CUDA and Mitsuba, or bpy
```

## A frame of the native renderer

1. **Shadow**: the scene from the light.
2. **Prepass**: depth, normals and ids. Ids are what picking reads.
3. **Ambient occlusion** from depth and normals.
4. **Main pass**, 4x multisampled: the style shades each surface.
5. **Transparency**: weighted blended, so nothing is sorted.
6. **Composite**: tone mapping, outlines from the ids and normals.
7. **Overlays** and labels, then the panels.

Depth is reversed with an infinite far plane, and z is up.

## WebGPU limits

Everything is plain WebGPU, so the shaders run unchanged in browsers. Two parts are
native only: waiting for the GPU (`Gpu::wait`; browsers can only await) and the
window. WebGPU cannot share CUDA memory. The native viewer therefore copies
simulator data through the CPU, and the raster camera renderer imports Vulkan
memory [on its own](camera-renderers.md#without-leaving-the-gpu).

```{toctree}
:hidden:

web-client
camera-renderers
```
