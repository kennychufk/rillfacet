# Working on rillfacet

For agents that change this repository. To *use* rillfacet, read
`python/rillfacet/guide.md` (`python -m rillfacet.guide`).

## Build and test

```bash
./scripts/build_dawn.sh                       # once, about 10 minutes
cmake -S . -B build -G Ninja -DRILLFACET_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python)
cmake --build build                           # C++, the Python module and the web client
export PYTHONPATH=python
python -m pytest tests/test_python.py -q      # one file per process: Cycles and Mitsuba do not share one
python3 scripts/check_shaders.py              # validate the WGSL
cd web && npm run build                       # the web client alone
```

An installed `rillfacet` shadows the tree unless `PYTHONPATH=python` is set.

## Rules

- `STYLE.md` covers every comment, docstring, example and page.
- Never commit pictures, videos or clips. They go to
  [public-assets](https://github.com/kennychufk/public-assets); see
  `docs/contributing.md`.
- The WebGPU renderers share `shaders/`. After a shader change, port it to
  `web/src/gl/shaders/` and compare with `web/tools/golden_gl.py`.
- A change of the public API changes its docstring, and `python/rillfacet/guide.md`
  when agents use that part.
- Look at what you draw: render it headless and open the picture.

Where things are: `docs/internals/index.md`.
