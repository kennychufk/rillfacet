---
description: Sixteen short runnable scripts with their results - meshes, robots, environments, cloth, ropes, particles, vectors, slices, cameras, live streaming.
order: 10
---

# Examples

Every example is one script that runs in seconds, needs only numpy unless it says
otherwise, and ships with the package:

```bash
python -m rillfacet.examples               # the list
python -m rillfacet.examples.cloth         # run one; it writes to the current directory
python -m rillfacet.examples show cloth    # print one, to copy from
```

## Pages to turn around

::::{grid} 2 2 3 4
:gutter: 2

:::{grid-item-card} mesh
:img-top: {{media}}/mesh.webp
:link: mesh
:link-type: ref
A shape colored by a value
:::
:::{grid-item-card} robot
:img-top: {{media}}/robot.webp
:link: robot
:link-type: ref
Rigid bodies
:::
:::{grid-item-card} envs
:img-top: {{media}}/envs.webp
:link: envs
:link-type: ref
Many copies side by side
:::
:::{grid-item-card} cloth
:img-top: {{media}}/cloth.webp
:link: cloth
:link-type: ref
A deforming mesh
:::
:::{grid-item-card} soft_body
:img-top: {{media}}/soft_body.webp
:link: soft-body
:link-type: ref
Tetrahedra
:::
:::{grid-item-card} ropes
:img-top: {{media}}/ropes.webp
:link: ropes
:link-type: ref
Curves
:::
:::{grid-item-card} particles
:img-top: {{media}}/particles.webp
:link: particles
:link-type: ref
Points
:::
:::{grid-item-card} compare
:img-top: {{media}}/compare.webp
:link: compare
:link-type: ref
Expected against actual
:::
::::

## Pictures, videos and tools

::::{grid} 2 2 3 4
:gutter: 2

:::{grid-item-card} arrows
:img-top: {{media}}/arrows.webp
:link: arrows
:link-type: ref
Vectors
:::
:::{grid-item-card} slice
:img-top: {{media}}/slice.webp
:link: slice
:link-type: ref
Inside a solid
:::
:::{grid-item-card} looks
:img-top: {{media}}/look_environmentpbr.webp
:link: looks
:link-type: ref
Styles and wireframes
:::
:::{grid-item-card} turntable
:img-top: {{media}}/turntable.webp
:link: turntable
:link-type: ref
A video
:::
:::{grid-item-card} panel
:img-top: {{media}}/panel.webp
:link: panel
:link-type: ref
Sliders and dragging
:::
:::{grid-item-card} cameras
:img-top: {{media}}/cameras.webp
:link: cameras
:link-type: ref
Color, depth, labels
:::
:::{grid-item-card} live
:img-top: {{media}}/live.webp
:link: live
:link-type: ref
In the browser, live
:::
:::{grid-item-card} hello
:img-top: {{media}}/hello.webp
:link: first-window
:link-type: ref
The smallest window
:::
::::

```{toctree}
:hidden:

scenes
native
```
