# Style guide: comments and documentation

For people and coding agents. Docs structure and build: `docs/contributing.md`.

## Principles

1. **Show it.** This is a visualization tool: a page about something you can see
   has a 3D clip, a picture or a video of it, made by code the reader can run.
2. **Describe the present.** The code as it is, not how it got here. No dates,
   phase or ticket names, "used to", "now", "no longer". Git keeps the history.
3. **Say what the code cannot.** Units, shapes, frames, reasons. Do not restate
   the next line.
4. **One home per fact.** Explain it once, where it belongs, and link to it.
5. **A wrong comment is worse than none.** Change the comment with the code. When
   you cannot confirm one, check the code or delete the comment.

When history explains a constraint, state the constraint:

```cpp
// Bad:  Phase 3 moved this out of the draw loop, it was slow with 4096 envs.
// Good: One instanced draw covers all envs: a draw per env is CPU-bound from a few hundred on.
```

## Declarations

Document every public class, and every public member whose name does not say it
all. First a one-sentence summary, then only what the signature does not tell:

- shape and layout: `[E, B, 7]`
- units, frame and convention: radians, world frame, quaternion xyzw, sRGB or linear
- what it accepts: numpy, lists, torch on any device
- when to call it: once, every frame, only from the callback
- what it costs, if it copies, allocates or waits for the GPU
- what it raises

**C++ headers**: `///` before a declaration, `///<` after a field. Prose and
Markdown, no `@param` lists. Private members get a short `//`, if any.

```cpp
/// Positions of the same vertices, 3 floats each, e.g. once per simulation step.
void set_positions(const float* xyz);
float ao_radius = 0.35f;  ///< world units
```

**Python**: Google-style docstrings. Use an `Args:` section when a function has
several arguments worth explaining, prose otherwise. Shapes go in double
backticks: ``` ``[V, 3]`` ```.

**Bindings** (`src/python/module.cpp`): the docstrings are the Python reference.
Write them for someone who has not read the C++, and name every argument with
`nb::arg`, so that the signature is readable.

## Inside functions

Explain why, not what. Worth a comment:

- an invariant, with the test that pins it:
  `// Bit-identical without transmissive slots (tests/test_render_transmission.py).`
- a convention at a boundary: `// Row-major in, column-major glm.`
- a trap of a driver or browser: `// A FIFO present blocks while the display is locked.`
- a pair that must match: `// Must match Item in shaders/overlay_lines.wgsl.`
- an alternative that looks better and is not, in one line.

Above about 10 lines, move the text to `docs/internals/` and link to it.

**Shaders** (WGSL, GLSL): the first lines say what the pass draws, what it reads
and what it writes. Name the space of every vector that is not in world space.
A GLSL port names the WGSL file it follows.

**TypeScript**: `//` comments with the same rules. A file starts with what it is
for and which Python or C++ file it mirrors.

## Examples

`python/rillfacet/examples/` holds the code that the docs show and record, and
that agents copy. An example:

- shows one capability, and its docstring's first line says which
- runs as it is, in seconds, without a simulator or a data file
- reads from top to bottom: data, scene, loop, output
- comments the shapes at the point where data enters rillfacet
- looks good: a caption, a sensible camera, a colormap with a range

Look at the output before you commit it.

## Tests

A test's docstring or name says which behavior it pins, not which project phase
added it.

## Docs prose

- Start with what the reader gets. Put the common case first.
- Short sentences and plain words. Define a term at first use.
- State numbers with their conditions: scene, env count, hardware.
- Give every figure an `alt` text that says what it shows: agents and search
  cannot see it.
- Code blocks are complete enough to paste. Longer code is an example, included
  from the package.
- No plans, status reports or handoffs in `docs/`.
