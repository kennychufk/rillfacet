// Depth only (src/shaders/surface.wgsl fs_shadow).
#include "frame.glsl"
#include "clip.glsl"

in vec3 v_world;

void main() {
  if (clipped(v_world)) discard;
}
