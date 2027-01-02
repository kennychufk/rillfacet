---
description: How the browser client and the clip viewer are built, how their two renderers relate, and how to compare them with the native one.
order: 41
---

# Web client

`web/` holds two programs: the client that `VizServer` serves, and the small
viewer behind `<rillfacet-clip>` and `write_html` (`web/src/embed/`).

## Two renderers, one picture

WebGPU is the reference. `web/src/renderer.ts` uses the WGSL files of the native
viewer. `web/src/gl/` ports its passes to WebGL2, with GLSL versions of the
shaders. Both extend `web/src/scene.ts`, which holds the scene, the flags and the
overlays. The clip viewer uses the WebGL2 renderer with the Studio style. What a
page sets on it (body colors, hidden bodies) is kept by the element
(`embed/element.ts`), which frees its renderer while the clip is far away, and goes
through `web/src/scene.ts`, so both renderers support it.

After a change in `shaders/`, port it to `web/src/gl/shaders/`, then compare:

```bash
PYTHONPATH=python python web/tools/golden_gl.py EVALS_DIR RECORD_ID OUT_DIR \
    --ticks 0 100 --display '{}' '{"style": "pbr"}' '{"shading": "wireframe"}'
```

| Tool in `web/tools/` | Does |
|---|---|
| `golden_gl.py` | WebGL2 against WebGPU; with `--embed`, the clip viewer |
| `golden.py` | the browser against the native viewer |
| `screenshot.mjs` | opens the client in Chromium and evaluates an expression; `window.__rillfacet` has the stream's statistics |

Headless Chromium may have no WebGPU adapter, so these open a real window.

## Build

```bash
cd web && npm ci
npm run build          # type check, then bundle into python/rillfacet/web/static/
npm run dev            # development server; passes /ws on to port 8080
```

The bundle is not committed. CMake builds it when `web/` or `shaders/` change and
npm is on the `PATH`; `pip install .` always does. The CMake options are in
[Build from source](../start/build.md#the-python-module).

## The stream

One WebSocket per browser carries everything. A frame is sent only after the
browser acknowledged the last one, and the newest one wins, so a slow browser never
holds up the program. CUDA tensors are copied to pinned memory without blocking.

A replay goes out as one message with the scene and all small tracks, then chunks
with the poses and vertices. Between samples the client interpolates.

## Files

A **record** (`rillfacet.web.record`) is a folder: `meta.json`, `tracks.npz`,
`summary.json`, and `images_<track>.bin` for camera images; without that file it
replays without images. Scenes are stored once for all records that share them,
under `scenes/`.

A **clip** (`.rfclip`, `rillfacet.web.clip`) is one file for one recording. In both,
poses are 16-bit integers stored as differences in time, and bodies that never move
are stored once. Vertices are stored as differences in time and along the mesh.
