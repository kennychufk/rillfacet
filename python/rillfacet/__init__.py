"""rillfacet: a 3D viewer for simulations, native and in the browser.

    from rillfacet.scene_api import Scene
    from rillfacet.web.clip import write_html
    scene = Scene()
    scene.deformable_mesh("part", vertices, triangles)   # [V, 3], [T, 3]
    write_html("part.html", scene)                       # one file, opens anywhere

    import rillfacet as viz
    v = viz.Viewer()                                     # a window; headless=True: offscreen
    v.scene.add_mesh("part").set_geometry(vertices, triangles)
    v.run()

    python -m rillfacet.guide      # which API for which job, recipes and pitfalls (start here)
    python -m rillfacet.examples   # runnable scripts to copy from

Docs: https://kennychufk.github.io/rillfacet/
"""

from ._rillfacet import *  # noqa: F401,F403
from ._rillfacet import imgui  # noqa: F401
