---
description: How the parts of rillfacet fit together, and a guide for each task.
order: 20
---

# Guides

```{image} ../_static/how-it-fits.svg
:alt: Your arrays go into a Scene. NativeBackend draws it in a Viewer, giving a window, .png or .mp4. StreamBackend serves a live page through a VizServer. Recorder keeps every update, for .html, .rfclip or a saved replay. RasterRenderer and the other renderers give camera images.
:width: 100%
```

You describe *what* to show once, as a `Scene`. *Backends* decide where it goes,
and one scene can have several at the same time: a window for you, a recording for
your colleague.

The native `Viewer` can also be filled directly. That gives you everything it can
draw, such as arrows and cut-open solids, but only there:

| | `Scene` | `Viewer.scene` |
|---|---|---|
| goes to | pages, browsers, recordings, windows, cameras | windows, pictures, videos |
| copies of a system (`instances`) | built in | you concatenate them |
| rigid bodies | poses | vertices, or one `transform` per structure |
| arrows, cut-open solids, textures | no | yes |
| start here for | nearly everything | tools, and pictures that need the right column |

## By task

- [Describe a scene](scenes.md): objects, colors, copies.
- [Share results](share.md): pages, clips, pictures, videos.
- [Watch and replay in the browser](web.md): training runs and other long programs.
- [Build a tool](viewer.md): windows, sliders, dragging, images, text.
- [Change the look](looks.md): styles, wireframes, slices, shaders.
- [Render cameras](cameras.md): images for vision and synthetic data.
- [Procedural textures](textures.md): wood, marble, tiles and fabric for cameras.
- [Controls](controls.md): the mouse and keyboard.

```{toctree}
:hidden:

scenes
share
web
viewer
looks
cameras
textures
controls
```
