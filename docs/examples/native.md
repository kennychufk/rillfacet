---
description: Examples for the native viewer, camera images and live streaming - arrows, slicing a solid, styles, a turntable video, a tool with sliders, camera images, a live page.
order: 12
---

# Pictures, videos and tools

These use the native renderer, which draws a few things that web pages do not:
arrows, filled cuts through solids, textures, and four styles.

(arrows)=
## Vectors

`add_vectors` draws arrows. Vectors attached to a mesh with `add_vector` can be
shown as arrows too (`show_arrows`).

```{picture} arrows
:alt: Yellow arrows show the field around a red magnet, with field lines colored by strength.
```

```{literalinclude} ../../python/rillfacet/examples/arrows.py
:language: python
```

(slice)=
## Inside a solid

The slice plane cuts everything. Through a tetrahedral mesh (`add_volume`), the cut
is filled in with the values inside.

```{video} slice
:alt: A plane sweeps through a block. The cut shows two hot rods inside, with lines of equal temperature.
```

```{literalinclude} ../../python/rillfacet/examples/slice.py
:language: python
```

(looks)=
## Styles and wireframes

::::{grid} 2 2 3 3
:gutter: 2

:::{grid-item-card} Studio
:img-top: {{media}}/look_studio.webp
:::
:::{grid-item-card} MatCap
:img-top: {{media}}/look_matcap.webp
:::
:::{grid-item-card} EnvironmentPBR
:img-top: {{media}}/look_environmentpbr.webp
:::
:::{grid-item-card} Technical
:img-top: {{media}}/look_technical.webp
:::
:::{grid-item-card} Light theme
:img-top: {{media}}/look_light.webp
:::
:::{grid-item-card} Wireframe
:img-top: {{media}}/look_wireframe.webp
:::
::::

When to use which: [Change the look](../guides/looks.md).

```{literalinclude} ../../python/rillfacet/examples/looks.py
:language: python
```

(turntable)=
## A video

Pass a model of your own: `python -m rillfacet.examples.turntable part.glb`.

```{video} turntable
:alt: The camera circles a copper-colored ball with waves on its surface.
```

```{literalinclude} ../../python/rillfacet/examples/turntable.py
:language: python
```

(panel)=
## A tool with sliders

Sliders, a plot, and pulling the ball with the mouse. [Build a tool](../guides/viewer.md)
explains the parts.

```{picture} panel
:alt: A red ball on a blue spring, next to a window with sliders for stiffness and damping and a plot of the ball's height.
```

```{literalinclude} ../../python/rillfacet/examples/panel.py
:language: python
```

(cameras)=
## What cameras see

One call renders a camera in every environment: color, depth and labels, as torch
tensors. Needs `torch` and `pillow`. See [Render cameras](../guides/cameras.md).

```{picture} cameras
:alt: Three rows of eight small images: objects on differently textured tables, their depth in gray, and their labels in flat colors.
```

```{literalinclude} ../../python/rillfacet/examples/cameras.py
:language: python
```

(live)=
## Watch a running program

The program serves a page while it runs. See [Watch and replay in the
browser](../guides/web.md).

```{picture} live
:alt: The web client in a browser: a grid of colored cubes that move in a wave, a top bar with the frame rate, and an Inspect panel.
```

```{literalinclude} ../../python/rillfacet/examples/live.py
:language: python
```
