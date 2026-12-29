---
description: The native Viewer, its settings, camera, structures, selection, drags and overlay.
order: 33
---

# Viewer

How to use it: [Build a tool](../guides/viewer.md). Everything here is in the
module `rillfacet`.

## Viewer

```{eval-rst}
.. autoclass:: rillfacet.Viewer
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.RenderSettings
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.SlicePlane
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Camera
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Ray
   :members:
   :undoc-members:
   :show-inheritance:
```

## Structures

```{eval-rst}
.. autoclass:: rillfacet.Scene
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Structure
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.QuantityStructure
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.SurfaceMesh
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.VolumeMesh
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.CurveNetwork
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.PointCloud
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.VectorSet
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Quantity
   :members:
   :undoc-members:
   :show-inheritance:
```

## Selecting, measuring, dragging

```{eval-rst}
.. autoclass:: rillfacet.Selection
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Hit
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Drag
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Anchor
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Measurement
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.MeasurementList
   :members:
   :undoc-members:
   :show-inheritance:
```

## Overlay

```{eval-rst}
.. autoclass:: rillfacet.Overlay
   :members:
   :undoc-members:
   :show-inheritance:
```

## Enumerations

```{eval-rst}
.. autoclass:: rillfacet.Style
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Theme
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.Shading
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.OutlineMode
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.ColorSource
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.ElementKind
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.QuantityType
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.PickMode
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.ViewPreset
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.MatcapPreset
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: rillfacet.EnvironmentPreset
   :members:
   :undoc-members:
   :show-inheritance:
```

## Colormaps

```{eval-rst}
.. autofunction:: rillfacet.colormap_names
```

## imgui and implot

`rillfacet.imgui` and `rillfacet.implot` follow [Dear
ImGui](https://github.com/ocornut/imgui) and
[ImPlot](https://github.com/epezent/implot), with the same names. A function that
writes through a pointer in C++ returns the new value: `changed, value =
imgui.SliderFloat(label, value, low, high)`. `help(rillfacet.imgui)` lists what is
bound.
