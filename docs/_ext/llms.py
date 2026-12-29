"""llms.txt and llms-full.txt (https://llmstxt.org): the docs for agents.

llms.txt lists every page that has a `description` in its front matter.
llms-full.txt is those pages in one file, and PAGE.md next to PAGE.html is one of
them: plain Markdown, with included code in place and media replaced by their
alt texts. The generated reference is linked as HTML.
"""

import pathlib
import re

from media import BINARY, SUFFIX, url

FENCE = re.compile(r"^(`{3,}|:{3,})\{([\w-]+)\}[ \t]*(.*?)\n(.*?)^\1[ \t]*$", re.M | re.S)


def _options(body):
    return dict(re.findall(r"^:([\w-]+):[ \t]*(.*)$", body, re.M))


def markdown(path):
    """A page as plain Markdown."""
    text = re.sub(r"\A---\n.*?\n---\n", "", path.read_text("utf-8"), flags=re.S).replace("{{media}}", BINARY)
    text = re.sub(r"^\([\w-]+\)=\n", "", text, flags=re.M)         # labels

    def directive(m):
        name, arg, body = m[2], m[3].strip(), m[4]
        if name in SUFFIX:
            return f"[{name}: {_options(body)['alt']}]({url(f'{arg}.{SUFFIX[name]}')})"
        if name == "diagram":
            return f"[diagram: {_options(body)['alt']}]"
        if name == "literalinclude":
            code = (path.parent / arg).read_text("utf-8")
            return f"```{_options(body).get('language', '')}\n{code}```"
        if name == "include":
            return markdown(path.parent / arg)
        if name in ("toctree", "raw"):
            return ""
        body = re.sub(r"^:[\w-]+:.*\n", "", body, flags=re.M)
        return FENCE.sub(directive, "\n".join(x for x in (arg, body.strip()) if x))

    return re.sub(r"\n{3,}", "\n\n", FENCE.sub(directive, text)).strip()


def write(app, exception):
    if exception or app.builder.format != "html":
        return
    out, base = pathlib.Path(app.outdir), app.config.html_baseurl.rstrip("/")
    env = app.env
    index = [f"# {app.config.project}", "", f"> {env.metadata[app.config.root_doc]['description']}", "",
             "Agents: read the first page below. `pip install rillfacet` has it too: `python -m rillfacet.guide`.",
             "All pages in one file: " + f"{base}/llms-full.txt", ""]
    full = []
    # Agents first, then in the order of the table of contents.
    pages = sorted((d for d in env.found_docs if "description" in env.metadata[d]),
                   key=lambda d: (d != "agents", int(env.metadata[d].get("order", 99)), d))
    for doc in pages:
        generated = doc.startswith("reference/")
        page = f"{base}/{doc}.{'html' if generated else 'md'}"
        index.append(f"- [{env.titles[doc].astext()}]({page}): {env.metadata[doc]['description']}")
        if not generated:
            text = markdown(pathlib.Path(env.doc2path(doc))) + "\n"
            (out / f"{doc}.md").write_text(text, "utf-8")
            full.append(f"<!-- {base}/{doc}.html -->\n\n{text}")
    (out / "llms.txt").write_text("\n".join(index) + "\n", "utf-8")
    (out / "llms-full.txt").write_text("\n\n".join(full), "utf-8")


def setup(app):
    app.connect("build-finished", write)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
