---
description: How to use rillfacet from code - which call for which output, recipes to paste, conventions, and what usually goes wrong.
order: 0
---

```{include} ../python/rillfacet/guide.md
```

## Point your agents here

The page above ships inside the package, so an agent can read it wherever
rillfacet is installed. One line in a project's `CLAUDE.md` or `AGENTS.md` is
enough:

```markdown
To visualize 3D data or simulation results, use rillfacet: read `python -m rillfacet.guide` first.
```

Agents that browse can fetch [llms.txt](https://kennychufk.github.io/rillfacet/llms.txt),
an index of these docs in Markdown, or
[llms-full.txt](https://kennychufk.github.io/rillfacet/llms-full.txt), all of them in one file.
