---
description: Styles, themes, wireframes, transparency, the slice plane, and editing the shaders while the viewer runs.
order: 25
---

# Change the look

`viewer.settings` holds what the Display panel shows. The browser client has the same
styles, wireframes and slice plane in a Display panel of its own.

::::{grid} 2 2 4 4
:gutter: 2

:::{grid-item-card} Studio
:img-top: {{media}}/look_studio.webp
The default. Clear shapes and true colors, for data.
:::
:::{grid-item-card} MatCap
:img-top: {{media}}/look_matcap.webp
A picture of a lit ball as light. Shows small bumps.
:::
:::{grid-item-card} EnvironmentPBR
:img-top: {{media}}/look_environmentpbr.webp
Metal and roughness under a panorama. For presentations.
:::
:::{grid-item-card} Technical
:img-top: {{media}}/look_technical.webp
Soft shading with sharp edges drawn. For mechanical parts.
:::
::::

```python
s = viewer.settings
s.style = viz.Style.EnvironmentPBR        # first: it resets the settings below
s.theme = viz.Theme.Light
s.shadows, s.ssao, s.grid = True, True, False
mesh.metallic, mesh.roughness = 0.9, 0.3  # used by EnvironmentPBR
```

`s.ao_radius` is in scene units: for a scene of a few centimeters, set it to a few
millimeters. `s.environment_file` takes a `.hdr` panorama.

## See through things

```python
mesh.opacity = 0.4                        # drawn see-through, and not pickable
s.wireframe = True                        # edges on top of the surface
s.shading = viz.Shading.Wireframe         # edges only
s.flat_edge_angle = 1.0                   # hide the diagonals of flat faces
```

Leave `flat_edge_angle` at 0 for cloth: on a flat sheet every edge is flat.

## Cut things open

```{video} slice
:alt: A plane sweeps through a block. The cut shows two hot rods inside, with lines of equal temperature.
```

```python
s.slice.enabled, s.slice.axis, s.slice.offset = True, 0, 0.6     # cut at x = 0.6
floor.sliced = False                                             # keep this one whole
```

Surface meshes show their inside. Tetrahedral meshes (`add_volume`) are filled in
at the cut, and the cut faces can be selected and inspected like any other.

## Edit the shaders

Each style is one short function, `fn shade(s: Surface) -> vec3f`, in
`shaders/styles/`. Edit and save it while the viewer runs: the picture updates at
once. A mistake shows as a red banner, and the last working version keeps drawing.
`python3 scripts/check_shaders.py` checks all shaders without a window. In an
installed package the files are in `rillfacet/shaders/`.

If you change a style for good, port it to WebGL2 as well:
[Web client](../internals/web-client.md).
