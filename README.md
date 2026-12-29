<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/kennychufk/public-assets/main/rillfacet/logo/rillfacet-lockup-on-dark.svg">
    <img src="https://raw.githubusercontent.com/kennychufk/public-assets/main/rillfacet/logo/rillfacet-lockup.svg" alt="rillfacet" width="420">
  </picture>
</p>

<p align="center"><b>See your simulation.</b><br>Arrays in; interactive 3D out: a web page, a window, a video, or camera images.</p>

<p align="center">
  <a href="https://pypi.org/project/rillfacet/"><img src="https://img.shields.io/pypi/v/rillfacet?color=2a6fbb" alt="PyPI version"></a>
  <a href="https://pypi.org/project/rillfacet/"><img src="https://img.shields.io/pypi/pyversions/rillfacet?logo=python&logoColor=white" alt="Python versions"></a>
  <a href="https://github.com/kennychufk/rillfacet/actions/workflows/wheels.yml"><img src="https://img.shields.io/github/actions/workflow/status/kennychufk/rillfacet/wheels.yml?branch=master&label=wheels" alt="Build status"></a>
  <a href="https://kennychufk.github.io/rillfacet/"><img src="https://img.shields.io/badge/docs-with%203D%20views-e8833a" alt="Documentation"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-555" alt="Linux, macOS, Windows">
  <img src="https://img.shields.io/badge/WebGPU-005A9C?logo=webgpu&logoColor=white" alt="WebGPU">
  <a href="https://github.com/kennychufk/rillfacet/blob/master/LICENSE"><img src="https://img.shields.io/pypi/l/rillfacet?color=555" alt="License: GPL-3.0-or-later"></a>
</p>

<p align="center">
  <a href="https://kennychufk.github.io/rillfacet/examples/index.html"><img src="https://media.githubusercontent.com/media/kennychufk/public-assets/main/rillfacet/docs/hero.webp" alt="Six animated scenes: a robot arm, a batch of cart-poles, cloth falling on a ball, a twisting beam, swinging ropes and a particle stream" width="880"></a>
</p>

<p align="center"><a href="https://kennychufk.github.io/rillfacet/examples/index.html"><b>Turn these around in 3D →</b></a></p>

```bash
pip install rillfacet
```

## One file that anyone can open

```python
from rillfacet.scene_api import Quantity, Scene
from rillfacet.web.clip import write_html

scene = Scene()
part = scene.deformable_mesh("part", vertices, triangles, quantity=Quantity("error", unit="mm"))
part.set_values(error)
write_html("part.html", scene, title="Fit error")
```

`part.html` has the 3D viewer inside. Double-click it, mail it, attach it to an
issue: it needs no server, no network and no install. Record a simulation, and the
same call gives a page [with a timeline](https://kennychufk.github.io/rillfacet/guides/share.html).

## What it does

- **Draws what simulators make**: rigid bodies, cloth, soft bodies, ropes,
  particles, labels, and any quantity as color, for one system or thousands of
  copies.
- **Goes where you need it**: a
  [web page](https://kennychufk.github.io/rillfacet/guides/share.html), a
  [live view](https://kennychufk.github.io/rillfacet/guides/web.html) of a running
  program, a [native window](https://kennychufk.github.io/rillfacet/guides/viewer.html)
  with your own sliders, a picture or a video without any window.
- **Lets you look closer**: slice solids open, select faces, measure, drag. The
  controls follow Blender.
- **Renders cameras** for vision policies and synthetic data: color, depth and
  labels, with real lens distortion, sensor noise and random materials. [4,096
  environments at 640 x 384 take about 0.1 s](https://kennychufk.github.io/rillfacet/guides/cameras.html)
  on an RTX 5070 Ti.
- **Depends on no simulator.** NumPy arrays, lists and torch tensors (CUDA too).

<table>
  <tr>
    <td width="33%" align="center"><a href="https://kennychufk.github.io/rillfacet/examples/native.html#slice"><img src="https://media.githubusercontent.com/media/kennychufk/public-assets/main/rillfacet/docs/slice.webp" alt="Two hot rods inside a sliced block"></a><br>Look inside a solid</td>
    <td width="33%" align="center"><a href="https://kennychufk.github.io/rillfacet/examples/native.html#arrows"><img src="https://media.githubusercontent.com/media/kennychufk/public-assets/main/rillfacet/docs/arrows.webp" alt="Arrows around a magnet"></a><br>Show a vector field</td>
    <td width="33%" align="center"><a href="https://kennychufk.github.io/rillfacet/examples/scenes.html#compare"><img src="https://media.githubusercontent.com/media/kennychufk/public-assets/main/rillfacet/docs/compare.webp" alt="A solid brick and its see-through reference drift apart"></a><br>Compare expected with actual</td>
  </tr>
  <tr>
    <td width="33%" align="center"><a href="https://kennychufk.github.io/rillfacet/examples/native.html#panel"><img src="https://media.githubusercontent.com/media/kennychufk/public-assets/main/rillfacet/docs/panel.webp" alt="A spring with sliders and a plot"></a><br>Build a tool</td>
    <td width="33%" align="center"><a href="https://kennychufk.github.io/rillfacet/examples/native.html#live"><img src="https://media.githubusercontent.com/media/kennychufk/public-assets/main/rillfacet/docs/live.webp" alt="The browser client"></a><br>Watch a run in the browser</td>
    <td width="33%" align="center"><a href="https://kennychufk.github.io/rillfacet/examples/native.html#cameras"><img src="https://media.githubusercontent.com/media/kennychufk/public-assets/main/rillfacet/docs/cameras.webp" alt="Color, depth and label images"></a><br>Render what cameras see</td>
  </tr>
</table>

## For coding agents

Agents often need to *show* a result. The package has what they need to know:
which call makes which output, recipes, and what usually goes wrong. Add one line to
your project's `CLAUDE.md` or `AGENTS.md`:

```markdown
To visualize 3D data or simulation results, use rillfacet: read `python -m rillfacet.guide` first.
```

`python -m rillfacet.examples` lists sixteen short scripts to copy from. Agents that
browse can read [llms.txt](https://kennychufk.github.io/rillfacet/llms.txt).

## A window of your own

```python
import rillfacet as viz

viewer = viz.Viewer()
cloth = viewer.scene.add_mesh("cloth")
cloth.set_geometry(vertices, triangles)

def callback():                          # every frame
    simulator.step()
    cloth.set_positions(simulator.positions)

viewer.set_callback(callback)
viewer.run()
```

`Viewer(headless=True)` draws the same offscreen. The C++ library has [the same
classes](https://kennychufk.github.io/rillfacet/start/cpp.html).

## Requirements

- Python 3.10 or newer on Linux (x86-64), macOS 12+ (Apple silicon) or Windows 10+
  (x64).
- Web pages and streaming need nothing else. Native windows, pictures and videos need a
  graphics driver: on Linux Vulkan, for which Mesa's software driver will do.
- `ffmpeg` for `.mp4` files.

To build it yourself, see [Build from
source](https://kennychufk.github.io/rillfacet/start/build.html). To change it, see
[AGENTS.md](https://github.com/kennychufk/rillfacet/blob/master/AGENTS.md) and
[STYLE.md](https://github.com/kennychufk/rillfacet/blob/master/STYLE.md).

*The name:* a **rill** is a small stream, like the stream of poses and meshes
flowing from a simulator. A **facet** is one flat face of a mesh.

## License

GPL-3.0-or-later; versions up to 0.1.4 were MIT. The optional Cycles renderer uses
Blender's `bpy`, which is GPL-3.0-or-later too. Wheels also contain Dawn, GLFW, Dear
ImGui, ImPlot, nanobind and fonts under their own licenses, listed in
[THIRD_PARTY_LICENSES.txt](https://github.com/kennychufk/rillfacet/blob/master/THIRD_PARTY_LICENSES.txt).
