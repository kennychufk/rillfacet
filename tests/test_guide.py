"""The agent guide and the examples do what they say.

    PYTHONPATH=python python -m pytest tests/test_guide.py -q
"""

import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

import rillfacet as viz
from rillfacet.examples.__main__ import main, scripts
from rillfacet.primitives import sphere
from rillfacet.web.clip import embed_dir

GUIDE = pathlib.Path(viz.__file__).with_name("guide.md").read_text("utf-8")

#: What each example writes. live serves until it is stopped, hello opens a window.
WRITES = {
    "arrows": ["arrows.png"], "cameras": ["cameras.png"], "cloth": ["cloth.html"], "compare": ["compare.html"],
    "envs": ["envs.html"], "looks": ["look_studio.png", "look_wireframe.png"], "mesh": ["mesh.html", "mesh.png"],
    "panel": ["panel.png"], "particles": ["particles.html"], "robot": ["robot.html"], "ropes": ["ropes.html"],
    "slice": ["slice.png"], "soft_body": ["soft_body.html"], "turntable": [],
}
NEEDS = {"cameras": ("torch", "PIL")}


@pytest.mark.parametrize("name", WRITES)
def test_example_writes_its_files(name, tmp_path):
    for module in NEEDS.get(name, ()):
        pytest.importorskip(module)
    if any(f.endswith(".html") for f in WRITES[name]):
        try:
            embed_dir()
        except FileNotFoundError as e:
            pytest.skip(str(e))
    args = ["--headless"] if name == "panel" else []
    package = str(pathlib.Path(viz.__file__).resolve().parent.parent)
    code = f"import sys, runpy; sys.path.insert(0, {package!r}); sys.argv[1:] = {args!r}; " \
           f"runpy.run_module('rillfacet.examples.{name}', run_name='__main__')"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=600)  # software Vulkan on a CI runner is slow
    assert r.returncode == 0, r.stderr
    assert "WebGPU error" not in r.stdout + r.stderr
    for f in WRITES[name]:
        assert (tmp_path / f).stat().st_size > 1000


def test_every_example_is_tested_and_in_the_guide():
    assert set(scripts()) == set(WRITES) | {"live", "hello"}
    listed = GUIDE[GUIDE.index("## Examples"):]
    for name in scripts():
        assert f"`{name}`" in listed


def test_examples_are_listed_and_printed(capsys):
    assert main([]) == 0
    assert "Expected against actual" in capsys.readouterr().out
    assert main(["show", "mesh"]) == 0
    assert capsys.readouterr().out == scripts()["mesh"].read_text("utf-8")
    assert main(["show", "nothing"]) == 2


def test_the_recipes_of_the_guide_run_in_order(tmp_path, monkeypatch):
    """Pasted one after the other into one script, with data for the names they leave open."""
    try:
        embed_dir()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    monkeypatch.chdir(tmp_path)
    recipes = GUIDE[GUIDE.index("## Recipes"):GUIDE.index("## What to put")]
    ball = sphere(1.0)
    names = dict(verts=ball.vertices, tris=ball.triangles, error=np.abs(ball.vertices[:, 0]), steps=3, dt=0.04,
                 frames=3, simulate=lambda dt: None)
    exec("\n".join(re.findall(r"```python\n(.*?)```", recipes, re.S)), names)
    assert (tmp_path / "part.html").exists() and (tmp_path / "run.html").exists()
    assert (tmp_path / "part.png").exists()


def test_the_guide_names_calls_that_exist():
    from rillfacet.scene_api import Scene
    for call in re.findall(r"scene\.(\w+)\(", GUIDE):
        assert hasattr(Scene, call), call
    for call in re.findall(r"viewer\.(\w+)", GUIDE):
        assert hasattr(viz.Viewer, call), call
