---
description: Build rillfacet from source, what each part needs, and the wheels.
order: 2
---

# Build from source

```bash
./scripts/build_dawn.sh                       # once, about 10 minutes
cmake -S . -B build -G Ninja && cmake --build build
./build/showcase                              # a demo without a simulator
```

`build_dawn.sh` builds a pinned commit of Dawn, the WebGPU library, into
`third_party/dawn`. The other libraries are downloaded during the build, so it
needs access to github.com and googlesource.com.

## What it needs on Linux

| For | Needs | apt | dnf |
|---|---|---|---|
| the C++ build | GCC 13 or newer, or Clang; CMake 3.24 or newer; Ninja, git, Python 3 | `build-essential cmake ninja-build git ca-certificates pkg-config python3` | `gcc-c++ make cmake ninja-build git ca-certificates pkgconf-pkg-config python3` |
| windows | X11 headers | `libx11-dev libx11-xcb-dev libxcb1-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev` | `libX11-devel libxcb-devel libXrandr-devel libXinerama-devel libXcursor-devel libXi-devel` |
| the Python module | Python 3.10 or newer with headers | `python3-dev python3-venv` | `python3-devel` |
| running | a Vulkan driver | `libvulkan1 mesa-vulkan-drivers` | `vulkan-loader mesa-vulkan-drivers` |
| the web client | Node.js 20.19+ or 22.12+ | | |

GCC 12 (Debian 12) cannot compile Dawn. `docker/verify.sh` builds and tests from
bare images of Ubuntu 24.04, Debian 13 and Fedora 44, with Mesa's software
Vulkan; `docker/install_deps.sh` has the exact install commands.

## The Python module

For development, build into the source tree and use it from there:

```bash
pip install nanobind numpy "websockets>=13" pytest
cmake -S . -B build -G Ninja -DRILLFACET_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python)
cmake --build build
PYTHONPATH=python python -m pytest tests/test_python.py -q
```

The build also makes the web client when npm is on the `PATH`. CMake options:

| Option | Effect |
|---|---|
| `-DRILLFACET_WEB=OFF` | no web client: the server answers 503 and `write_html` raises |
| `-DRILLFACET_WEB_DIST=DIR` | take an already built web client from `DIR` |

## Wheels

```bash
pip install .                      # needs Dawn built as above, and npm
docker/verify.sh --wheel           # build in a container, install and test in a clean image
docker/verify.sh --manylinux       # manylinux_2_28 wheels, tested on Ubuntu, Debian and Fedora
```

Pass CMake options to pip as `-C cmake.define.RILLFACET_WEB=OFF`. If your user is
not in the `docker` group, set `DOCKER="sudo docker"`. The release wheels are
built by `.github/workflows/wheels.yml`.
