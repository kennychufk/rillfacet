"""Sphinx configuration. Build: see docs/contributing.md."""

import os
import pathlib
import re
import shutil
import subprocess
import sys

DOCS = pathlib.Path(__file__).parent
REPO = DOCS.parent
sys.path.insert(0, str(DOCS / "_ext"))
if list((REPO / "python/rillfacet").glob("_rillfacet*")):       # built in the tree; else the installed one
    sys.path.insert(0, str(REPO / "python"))

from media import FOLDER  # noqa: E402

from rillfacet.web.clip import embed_dir  # noqa: E402

project = "rillfacet"
author = "Kenny Chu"
html_show_copyright = False
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx_design", "sphinx_copybutton",
              "media", "llms"]
myst_enable_extensions = ["colon_fence", "deflist", "attrs_inline"]
myst_heading_anchors = 3
exclude_patterns = ["_build"]

html_theme = "furo"
html_title = "rillfacet"
html_baseurl = "https://kennychufk.github.io/rillfacet/"
LOGO = f"https://raw.githubusercontent.com/kennychufk/public-assets/main/{pathlib.PurePosixPath(FOLDER).parent}/logo"
html_favicon = f"{LOGO}/favicon.svg"
html_theme_options = {
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/kennychufk/rillfacet/",
    "source_branch": "master",
    "source_directory": "docs/",
    "footer_icons": [],
}
html_context = {"logo_url": LOGO}
templates_path = ["_templates"]
html_static_path = ["_static", str(embed_dir())]
html_css_files = ["docs.css"]
html_js_files = [("rillfacet-embed.js", {"type": "module"})]
if os.environ.get("RILLFACET_DOCS_MEDIA"):
    html_static_path.append(os.path.abspath(os.environ["RILLFACET_DOCS_MEDIA"]))

autodoc_member_order = "bysource"
default_role = "code"                                           # `name` in a docstring
toc_object_entries_show_parents = "hide"
autodoc_typehints = "none"
# Only needed to render, not to read the docstrings.
autodoc_mock_imports = ["mitsuba", "drjit", "bpy", "torch"]


def tidy_signature(app, what, name, obj, options, signature, returns):
    """Signatures of the bindings, which are the first line of their docstrings."""
    init = getattr(obj, "__init__", None).__doc__ if what == "class" else None
    if init and init.startswith("__init__(self") and "\n__init__(" not in init:        # not overloaded
        signature, returns = init.splitlines()[0].removeprefix("__init__").removesuffix(" -> None"), None
    if signature:
        signature = re.sub(r"^\(self(, )?", "(", signature)
        # `x: object` says nothing, and Sphinx would link it to Hit.object.
        return re.sub(r": object\b", "", signature), returns and returns.replace("object", "Any")


def setup(app):
    app.connect("autodoc-process-signature", tidy_signature)


if shutil.which("doxygen"):
    extensions.append("breathe")
    out = DOCS / "_build" / "doxygen"
    out.mkdir(parents=True, exist_ok=True)
    headers = " ".join(f"src/rillfacet/{h}.h" for h in ("viewer", "scene", "camera", "selection", "overlay", "renderer",
                                                        "environment"))
    subprocess.run(["doxygen", "-"], check=True, cwd=REPO, text=True, input=f"""
        PROJECT_NAME = rillfacet
        INPUT = {headers}
        OUTPUT_DIRECTORY = {out}
        GENERATE_HTML = NO
        GENERATE_LATEX = NO
        GENERATE_XML = YES
        JAVADOC_AUTOBRIEF = NO
        EXTRACT_ALL = YES
        AUTOLINK_SUPPORT = NO
        QUIET = YES
        WARN_IF_UNDOCUMENTED = NO
        WARN_AS_ERROR = FAIL_ON_WARNINGS
    """)
    breathe_projects = {"rillfacet": str(out / "xml")}
    breathe_default_project = "rillfacet"
else:
    print("doxygen not found: skipping the C++ reference")
    exclude_patterns.append("reference/cpp.md")
