// GLSL port of shaders/composite.wgsl: background gradient, tone mapping,
// outlines from the prepass ids, see-through surfaces (OIT), selection outline,
// sRGB encoding.
#include "frame.glsl"

uniform sampler2D color_tex;
uniform usampler2D id_tex;
uniform sampler2D depth_tex;
uniform sampler2D normal_tex;
#ifdef OIT
uniform sampler2D accum_tex;   // rgb: weighted color sum, a: how much of the background shows
uniform sampler2D weight_tex;  // sum of the weights
#endif
out vec4 result;

// Khronos PBR Neutral tone mapper.
vec3 tonemap_neutral(vec3 c) {
  float start = 0.8 - 0.04;
  float x = min(c.r, min(c.g, c.b));
  c -= x < 0.08 ? x - 6.25 * x * x : 0.04;
  float peak = max(c.r, max(c.g, c.b));
  if (peak < start) return c;
  float d = 1.0 - start;
  float new_peak = 1.0 - d * d / (peak + d - start);
  c *= new_peak / peak;
  float g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
  return mix(c, vec3(new_peak), g);
}

bool is_object(uint id) {
  return id != 0u && id != GROUND_ID;
}

const ivec2 DIRS[8] = ivec2[8](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1),
                               ivec2(1, 1), ivec2(-1, -1), ivec2(1, -1), ivec2(-1, 1));

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(id_tex, 0);
  vec2 top_down = vec2(gl_FragCoord.x, frame.viewport.y - gl_FragCoord.y);

  vec3 bg = mix(frame.bg_top.rgb, frame.bg_bottom.rgb, top_down.y * frame.viewport.w);
  vec4 c = texelFetch(color_tex, px, 0);
  vec3 surface = c.rgb / max(c.a, 1e-4);
  if (frame.post.x > 0.5) surface = tonemap_neutral(surface);
  vec3 rgb = surface * c.a + bg * (1.0 - c.a);

  // Outlines: compare this pixel against 8 neighbours `w` pixels away.
  uvec4 ids = texelFetch(id_tex, px, 0);
  int w = int(max(frame.post.y, 1.0));
  vec3 n0 = texelFetch(normal_tex, px, 0).xyz;
  float z0 = view_depth(texelFetch(depth_tex, px, 0).r);
  float edge = 0.0;
  float select_edge = 0.0;
  float mode = frame.style.w;  // 0 off, 1 silhouettes, 2 silhouettes + creases
  for (int k = 0; k < 8; k++) {
    ivec2 q = clamp(px + DIRS[k] * w, ivec2(0), size - 1);
    uvec4 other = texelFetch(id_tex, q, 0);
    if (mode > 0.5 && (is_object(ids.x) || is_object(other.x)) && (other.x != ids.x || other.z != ids.z)) {
      edge += 1.0;
    } else if (mode > 1.5 && is_object(ids.x) && is_object(other.x)) {
      vec3 n1 = texelFetch(normal_tex, q, 0).xyz;
      float z1 = view_depth(texelFetch(depth_tex, q, 0).r);
      if (dot(n0, n1) < 0.8 || abs(z1 - z0) > 0.03 * z0) edge += 0.6;
    }
    if ((other.w & 1u) != (ids.w & 1u)) select_edge += 1.0;
  }
  rgb = mix(rgb, frame.outline_color.rgb, min(edge / 3.0, 1.0) * frame.outline_color.a);

#ifdef OIT
  // See-through surfaces over everything opaque.
  vec4 acc = texelFetch(accum_tex, px, 0);
  if (acc.a < 0.999) {
    vec3 t_rgb = acc.rgb / max(texelFetch(weight_tex, px, 0).r, 1e-5);
    if (frame.post.x > 0.5) t_rgb = tonemap_neutral(t_rgb);
    rgb = mix(rgb, t_rgb, 1.0 - acc.a);
  }
#endif
  // Selected segments get a bright outline, drawn on both sides of the edge;
  // wireframe shading colors the selected wires instead.
  if (select_edge > 0.0 && frame.wire_mode.x < 0.5)
    rgb = mix(rgb, frame.select_color.rgb, (ids.w & 1u) == 0u ? 1.0 : 0.6);

  // Tiny noise hides banding in the background gradient.
  float noise = fract(sin(dot(top_down, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
  result = vec4(linear_to_srgb(rgb) + noise / 255.0, 1.0);
}
