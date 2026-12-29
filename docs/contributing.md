# Writing documentation

The rules for comments, docstrings, examples and pages are in
[`STYLE.md`](https://github.com/kennychufk/rillfacet/blob/master/STYLE.md).

## Build

```bash
pip install sphinx furo myst-parser sphinx-design sphinx-copybutton breathe
sphinx-build -W --keep-going docs docs/_build/html
python -m http.server -d docs/_build/html 8000
```

This takes rillfacet from the source tree if it is built there, else the installed
one. It needs the web client, which plays the clips. `-W` turns broken links into
errors. The C++ reference needs `doxygen` and is left out without it.

The workflow `wheels.yml` builds the docs with every push. It publishes them with a
release, so that they match what `pip install` gives, or by hand with "Run
workflow".

## Where a page goes

| Section | Answers | Changes when |
|---|---|---|
| `start/` | How do I get it running? | the installation changes |
| `examples/` | What can it do, and what code does that? | an example is added |
| `guides/` | How do I do this task? | an API changes |
| `python/rillfacet/guide.md` | What does an agent need to know? | an API that agents use changes |
| `reference/` | What exactly does this call do? | generated from the code |
| `internals/` | How does it work inside? | the code is restructured |

A page starts with a `description` and an `order` between `---` lines. They go into
[llms.txt](https://kennychufk.github.io/rillfacet/llms.txt), the index for agents.

## Pictures, videos and 3D clips

They are **never committed here**, but to `rillfacet/docs/` in
[public-assets](https://github.com/kennychufk/public-assets), which is public. A
page shows them by name, always with a text that says what they show:

````markdown
```{clip} cloth
:alt: A square cloth falls onto a ball and drapes over it.

An optional caption.
```
````

`clip` is a 3D view, `picture` a picture, `video` a video.

`diagram` shows a hand-written SVG from `docs/_static/`, which is committed. It
becomes part of the page, so that it follows the light and dark theme. Therefore:

- Use the colors `var(--diagram-ink)`, `--diagram-soft` (small text),
  `--diagram-box` and `--diagram-line`; fixed colors only where they are readable
  on both backgrounds.
- Give the `<svg>` an `id`, start every style rule with it, and put it into the
  names of markers: they share one page with everything else.

`how-it-fits.svg` is an example.

Every one is made by an example, so that readers can make it too:

```bash
PYTHONPATH=python python scripts/docs_media.py OUT_DIR             # all
PYTHONPATH=python python scripts/docs_media.py OUT_DIR cloth       # one
RILLFACET_DOCS_MEDIA=OUT_DIR sphinx-build docs docs/_build/html    # look at them before publishing
```

## Add an example

1. Write `python/rillfacet/examples/NAME.py`. The first line of its docstring
   becomes its line in the list.
2. Add it to `WRITES` in `tests/test_guide.py`, and to the end of
   `python/rillfacet/guide.md`.
3. Make its media, look at them, and publish them to public-assets.
4. Show it in `docs/examples/`.
