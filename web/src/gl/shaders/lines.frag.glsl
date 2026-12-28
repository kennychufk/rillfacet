// GLSL port of shaders/overlay_lines.wgsl fs_main: a capsule, dimmed where
// geometry is in front.
#include "frame.glsl"

in vec2 v_px;
in float v_depth;
flat in vec4 v_ends;
flat in vec4 v_color;
flat in vec4 v_border;
flat in vec2 v_params;
uniform sampler2D depth_tex;
out vec4 color;

void main() {
  vec2 ba = v_ends.zw - v_ends.xy;
  float h = clamp(dot(v_px - v_ends.xy, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  float d = length(v_px - v_ends.xy - ba * h);
  float r = v_params.x * 0.5;
  float fill = 1.0 - smoothstep(r - 0.5, r + 0.5, d);
  float outer = 1.0 - smoothstep(r + v_border.a - 0.5, r + v_border.a + 0.5, d);

  // Dots test the depth at their center, lines at every pixel.
  vec2 probe = dot(ba, ba) < 1.0 ? v_ends.xy : v_px;
  ivec2 size = textureSize(depth_tex, 0);
  ivec2 at = clamp(ivec2(probe), ivec2(0), size - 1);
  float scene = texelFetch(depth_tex, ivec2(at.x, size.y - 1 - at.y), 0).r;
  bool hidden = occluded(scene, v_depth) && frame.wire_mode.x < 0.5;  // wireframe shading is see-through

  bool plain = v_border.a <= 0.0;
  vec3 rgb = mix(v_border.rgb, v_color.rgb, plain ? 1.0 : fill / max(outer, 1e-4));
  float a = (plain ? fill : outer) * v_color.a * (hidden ? v_params.y : 1.0);
  color = vec4(rgb * a, a);
}
