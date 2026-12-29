// View normals and ids of the meshes (src/shaders/surface.wgsl fs_prepass).
#include "frame.glsl"

in vec3 v_world;
#ifdef MESH
in vec3 v_normal;
#else
flat in vec3 v_normal;
#endif
flat in vec3 v_color;
flat in uvec4 v_ids;
layout(location = 0) out vec4 normal;
layout(location = 1) out uvec4 ids;  // object id, face, segment, flags (bit 0 segment selected)

#include "clip.glsl"

void main() {
  if (clipped(v_world)) discard;
  normal = vec4(to_view(gl_FrontFacing ? v_normal : -v_normal), 1.0);
  ids = uvec4(v_ids.xyz, (v_ids.w >> 1u) & 1u);
}
