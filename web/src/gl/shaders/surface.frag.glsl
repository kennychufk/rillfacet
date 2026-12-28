// Lit color of the meshes (src/shaders/surface.wgsl fs_main, solid shading).
#include "frame.glsl"
#include "scene.glsl"
#include STYLE

in vec3 v_world;
flat in vec3 v_normal;
flat in vec3 v_color;
flat in uvec4 v_ids;
out vec4 color;

void main() {
  Surface s;
  s.n = gl_FrontFacing ? v_normal : -v_normal;  // two-sided lighting
  s.p = v_world;
  s.v = view_dir(v_world);
  s.albedo = v_color;
  s.ao = sample_ao();
  s.shadow = sample_shadow(v_world, s.n);
  s.metallic = 0.0;
  s.roughness = 0.45;
  color = vec4(shade(s) * frame.style.y, 1.0);
}
