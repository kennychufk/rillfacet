---
description: Native windows with imgui panels, plots, mouse dragging, picking, images, 3D text, threads, HiDPI and scripted tests.
order: 24
---

# Build a tool

```{picture} panel
:alt: A red ball on a blue spring, next to a window with sliders for stiffness and damping and a plot of the ball's height.

[`panel.py`](../examples/native.md#panel): sliders, a plot, and pulling the ball with the mouse.
```

```python
import rillfacet as viz
from rillfacet import imgui

viewer = viz.Viewer(title="My tool")
mesh = viewer.scene.add_mesh("part")
mesh.set_geometry(verts, tris)
speed = 1.0

def callback():                                          # every frame, before the scene is drawn
    global speed
    _, speed = imgui.SliderFloat("speed", speed, 0, 5)
    if imgui.Button("Reset"):
        reset()
    simulate(speed * viewer.frame_seconds)
    mesh.set_positions(positions)

viewer.set_callback(callback)
viewer.run()
```

Or keep your own loop and call `viewer.frame()` in it; it returns `False` once the
window is closed.

## Structures

`viewer.scene` has `add_mesh`, `add_volume` (tetrahedra), `add_curves`,
`add_points` and `add_vectors`. All but the last carry quantities:

```python
mesh.add_scalar("speed", viz.ElementKind.Vertex, speed)  # again every frame to animate
mesh.color_source = viz.ColorSource.Quantity
mesh.color_quantity = "speed"
mesh.colormap, mesh.range = "viridis", (0, 2)
mesh.isolines, mesh.isoline_spacing = True, 0.25

force = mesh.add_vector("force", viz.ElementKind.Vertex, forces)
force.show_arrows, force.arrow_scale = True, 0.01
```

To move a whole structure, set its `transform` (4 x 4, world from local). It costs
the same whatever the size. From then on `set_geometry` and `set_positions` take
local coordinates, while `positions`, bounds and picks are in the world.

To use the [scene API](scenes.md) in a window, attach a `NativeBackend(viewer)`,
and call `scene.draw_overlay()` in the callback for its labels.
`backend.structure(name)` gives the native structure behind an object.

## Panels and plots

`rillfacet.imgui` has the common part of Dear ImGui: widgets, tables, tabs, child
windows, styling, images. What writes through a pointer in C++ returns the new
value here: `changed, value = imgui.SliderFloat(...)`. `rillfacet.implot` draws
line plots.

- **HiDPI.** Fonts and panels follow the desktop's scale. Multiply sizes and
  positions that you write as numbers by `viewer.ui_scale`.
- **Docking.** Display and Inspect start docked on the right. Drag a tab to float
  it, or to dock it elsewhere, your own windows too. `viewer.view_area` is the part
  of the window that panels leave free.

## Mouse and picking

`viewer.pick(x, y)` says what is under a pixel, with the exact point.
`viewer.selection.items` is what the user selected.

With `viewer.drag_enabled = True`, Ctrl + left drag (Cmd on macOS) grabs an
element. The viewer draws the line to the cursor and reports the drag; what moves
is up to you:

```python
drag = viewer.drag
if drag.active and drag.object == cloth.id:
    for vertex, weight in zip(drag.vertices, drag.weights):     # the grabbed point is their weighted sum
        pull(vertex, weight, toward=drag.target)
```

`drag.phase` is `Started` and `Released` for one frame each. Set
`structure.draggable = False` for what should not be grabbed. Call `cancel_drag()`
after you rebuild the scene.

## Text, lines, images

The overlay is cleared every frame, so draw it from the callback:

```python
viewer.overlay.text("gripper", (0, 0, 1.2), size_px=16)          # or world_height=0.1
viewer.overlay.line(a, b, color=(1, 0.3, 0.2, 1), width_px=3)
```

An image is stored by name, and can be replaced every frame, for example with a
camera stream:

```python
viewer.scene.set_image("camera", frame)                          # [H, W, 3], uint8 or 0..1
imgui.Image(viewer.image_texture("camera"), (320, 240))          # in a panel

board.set_uvs(uv)                                                # or on a mesh, [V, 2]
board.texture, board.color_source, board.unlit = "camera", viz.ColorSource.Texture, True
```

`mesh.normal_map = name` reads an image as a tangent-space normal map in glTF's
convention. It changes the shading only, not the outline or the shadow.

## Threads and frame rate

`run()` and `frame()` release Python's global lock except inside the callback, so
your worker threads keep running while a frame is drawn. Change structures only
from the callback, or from the thread that calls `frame()`.

A window waits for the display between frames. While the display is off or locked,
that takes about a second per frame on X11. A loop that also does other work should
use `Viewer(vsync=False, max_fps=60)`. `request_close()` ends `run()`.

Keep one viewer at a time in a process: two with visible panels disturb each other.

## Test a tool without a window

With `headless=True` the same program renders offscreen. `begin_drag`, `drag_to`
and `end_drag` script a drag, and `imgui.GetIO()` takes input events
(`AddKeyEvent`, `AddMousePosEvent`, `AddMouseButtonEvent`). On macOS, Ctrl and Cmd
are swapped as usual there: script `ImGuiMod_Super` for Ctrl.
`request_screenshot(path, with_ui=True)` shows the panels too.
