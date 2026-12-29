---
description: Install rillfacet and draw the same scene as a web page, a picture and a window.
order: 1
---

# Get started

```bash
pip install rillfacet
```

Wheels are for Python 3.10 and newer on Linux (x86-64), macOS 12 and newer (Apple
silicon) and Windows 10 and newer (x64). [Building from source](build.md) covers
the rest.

| To | You also need |
|---|---|
| write web pages and stream to a browser | nothing |
| draw pictures, videos and windows on Linux | a Vulkan driver: your GPU's, or `mesa-vulkan-drivers` without one |
| write `.mp4` files | `ffmpeg` on the `PATH` |
| render [camera images](../guides/cameras.md) | `torch`; more for path tracing |

## The first scene

A scene is a list of named objects. This one has a single mesh, colored by a
number at every vertex:

```{clip} mesh
:alt: A torus knot colored by height, from blue at the floor to red at the top.
```

The script makes the page above, and a picture of the same scene:

```{literalinclude} ../../python/rillfacet/examples/mesh.py
:language: python
```

Run it with `python -m rillfacet.examples.mesh`. Put your own `verts` and `tris`
in, and you have a viewer for your data.

- [Describe a scene](../guides/scenes.md): the other things you can draw.
- [Share results](../guides/share.md): pages, clips, pictures and videos.

(first-window)=
## A window

For a tool that you use yourself, open a window. A callback runs every frame:

```{picture} hello
:alt: A square sheet with a circular ripple, colored by height, with lines of equal height.

`python -m rillfacet.examples.hello`
```

```{literalinclude} ../../python/rillfacet/examples/hello.py
:language: python
:start-at: viewer = viz.Viewer
```

Navigation follows Blender: middle drag orbits, Shift + middle drag pans, the
wheel zooms. All of them are in [Controls](../guides/controls.md). To add sliders
and mouse interaction, see [Build a tool](../guides/viewer.md).

```{toctree}
:hidden:

build
cpp
```
