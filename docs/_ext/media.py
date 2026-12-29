"""Directives for the pictures, videos and 3D clips of the docs.

    ```{clip} cloth
    :alt: A square cloth falls onto a ball and drapes over it.

    An optional caption.
    ```

`clip` shows NAME.rfclip in the 3D viewer around NAME.webp, `picture` shows
NAME.webp and `video` NAME.mp4. `diagram` puts docs/_static/NAME.svg into the
page itself, where it takes the colors of the theme (docs.css). Elsewhere, such as in the options of a card,
`{{media}}/NAME.webp` is the address of a picture.

The files are in the public-assets repository. With the environment variable
RILLFACET_DOCS_MEDIA=DIR the pages take them from DIR, to see new ones before
they are published (scripts/docs_media.py makes them).
"""

import html
import os
import pathlib

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective

REPO = "kennychufk/public-assets"
FOLDER = "rillfacet/docs"
#: Clips are plain files there; the rest is in Git LFS, which another host serves.
CLIPS = f"https://raw.githubusercontent.com/{REPO}/main/{FOLDER}"
BINARY = f"https://media.githubusercontent.com/media/{REPO}/main/{FOLDER}"
SUFFIX = {"clip": "rfclip", "picture": "webp", "video": "mp4"}
DIAGRAMS = pathlib.Path(__file__).parent.parent / "_static"


def url(filename):
    """Where a media file is published."""
    return f"{CLIPS if filename.endswith('.rfclip') else BINARY}/{filename}"


class media(nodes.General, nodes.Element):
    """One picture, video or clip: `kind`, `name`, `alt`."""


class Media(SphinxDirective):
    required_arguments = 1
    has_content = True
    option_spec = {"alt": directives.unchanged_required}

    def run(self):
        if "alt" not in self.options:
            raise self.error(f"{self.name}: say in :alt: what it shows")
        if self.name == "diagram":
            self.env.note_dependency(str(DIAGRAMS / f"{self.arguments[0]}.svg"))
        figure = nodes.container(classes=["media"])
        figure += media(kind=self.name, name=self.arguments[0], alt=self.options["alt"])
        if self.content:
            caption = nodes.container(classes=["media-caption"])
            self.state.nested_parse(self.content, self.content_offset, caption)
            figure += caption
        return [figure]


def visit_html(self, node):
    name = node["name"]
    alt = html.escape(node["alt"], quote=True)
    picture = f'<img src="{url(name + ".webp")}" alt="{alt}" loading="lazy">'
    if node["kind"] == "diagram":
        svg = (DIAGRAMS / f"{name}.svg").read_text("utf-8")
        self.body.append(svg.replace("<svg ", f'<svg role="img" aria-label="{alt}" ', 1))
    elif node["kind"] == "clip":
        self.body.append(f'<rillfacet-clip src="{url(name + ".rfclip")}" label="{alt}">{picture}</rillfacet-clip>')
    elif node["kind"] == "video":
        self.body.append(f'<video src="{url(name + ".mp4")}" aria-label="{alt}" controls loop muted playsinline '
                         'preload="metadata"></video>')
    else:
        self.body.append(picture)


def visit_text(self, node):
    self.add_text(node["alt"])
    raise nodes.SkipNode


def expand(app, docname, source):
    # MyST's own substitutions do not reach into the options of a directive.
    source[0] = source[0].replace("{{media}}", BINARY)


def use_local(app, pagename, templatename, context, doctree):
    if os.environ.get("RILLFACET_DOCS_MEDIA") and "body" in context:
        static = "../" * pagename.count("/") + "_static"
        context["body"] = context["body"].replace(BINARY, static).replace(CLIPS, static)


def setup(app):
    app.connect("source-read", expand)
    app.connect("html-page-context", use_local)
    app.add_node(media, html=(visit_html, lambda self, node: None), text=(visit_text, None))
    for name in (*SUFFIX, "diagram"):
        app.add_directive(name, Media)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
