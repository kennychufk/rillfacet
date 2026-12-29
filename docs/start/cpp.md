---
description: Use the viewer from C++ - link the static library, fill a scene, run.
order: 3
---

# Use it from C++

The Python viewer is a thin layer over a C++ library with the same structures.
Add the repository to your CMake project, after building Dawn once with
[`scripts/build_dawn.sh`](build.md):

```cmake
add_subdirectory(rillfacet)
target_link_libraries(my_app PRIVATE rillfacet)     # C++20
```

```cpp
#include "rillfacet/viewer.h"

#include <cmath>

int main() {
  rillfacet::Viewer viewer;
  if (!viewer.ok()) return 1;

  const float xyz[] = {-1, -1, 0, 1, -1, 0, 0, 1, 0, 0, 0, 1.5f};
  const uint32_t tris[] = {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3};
  auto& mesh = viewer.scene().add_mesh("tetrahedron");
  mesh.set_geometry(xyz, 4, tris, 4);
  mesh.add_scalar("height", rillfacet::ElementKind::Vertex, {0, 0, 0, 1.5f});
  mesh.color_source = rillfacet::ColorSource::Quantity;
  mesh.color_quantity = "height";

  float t = 0;
  viewer.set_callback([&] {                         // every frame
    t += viewer.frame_seconds();
    float moved[12];
    for (int i = 0; i < 12; ++i) moved[i] = xyz[i];
    moved[11] += 0.3f * std::sin(2 * t);
    mesh.set_positions(moved);
  });
  viewer.run();
}
```

`examples/showcase.cpp` uses every kind of structure:

```bash
./build/showcase                                           # a window
./build/showcase --headless --style 2 --out shot.png       # a picture
```

The classes are in the [C++ reference](../reference/cpp.md). The scene API, web
pages, streaming and camera rendering are Python only.
