// Color of the meshes (src/shaders/surface.wgsl, for MESH the native
// mesh.wgsl): fs_main, or with OIT fs_transparent, with WIRE fs_wire. The
// style is STYLE_MATCAP, STYLE_PBR, STYLE_TECHNICAL or none for Studio.
#include "frame.glsl"
#include "scene.glsl"
#include "clip.glsl"
#include "style.glsl"

in vec3 v_world;
#ifdef MESH
in vec3 v_normal;
in float v_value;
uniform uint color_mode;
uniform vec2 scalar_range;
uniform float cmap_row;
#else
flat in vec3 v_normal;
#endif
flat in vec3 v_color;
flat in uvec4 v_ids;
flat in uint v_face_flags;
in vec3 v_bary;
uniform vec4 material;  // x = metallic, y = roughness, z = opacity
#ifdef OIT
layout(location = 0) out vec4 accum;   // rgb: weighted color sum, a: product of (1 - opacity)
layout(location = 1) out vec4 weight;  // r: sum of the weights
#else
out vec4 color;
#endif

vec3 base_albedo() {
#ifdef MESH
  if (color_mode != 0u) return value_color(v_value, scalar_range, cmap_row);
#endif
  return v_color;
}

vec3 surface_normal() {
#ifdef MESH
  return dot(v_normal, v_normal) < 1e-12 ? vec3(0.0, 0.0, 1.0) : normalize(v_normal);
#else
  return v_normal;
#endif
}

// Coverage (0..1) of this triangle's edges at the pixel; edges flagged flat
// are skipped. Each triangle draws the inner half of its edges.
float edge_coverage(vec3 bary_width, float width_px) {
  vec3 d = v_bary / max(bary_width, vec3(1e-6));  // pixels to the edge opposite each corner
  if ((v_face_flags & 4u) != 0u) d.z = 1e6;
  if ((v_face_flags & 8u) != 0u) d.x = 1e6;
  if ((v_face_flags & 16u) != 0u) d.y = 1e6;
  float edge = min(d.x, min(d.y, d.z));
  float w = width_px * 0.5;
  return 1.0 - smoothstep(w - 0.5, w + 0.5, edge);
}

// Wire color: theme or object color, orange when its body is selected.
vec3 wire_color(vec3 albedo) {
  if ((v_ids.w & 2u) != 0u) return (v_ids.w & 4u) != 0u ? frame.active_color.rgb : frame.select_color.rgb;
  return frame.wire_mode.z > 0.5 ? albedo : frame.wire.rgb;
}

// Lit surface color, selection tint and wire overlay.
vec3 surface_color(vec3 bary_width) {
  Surface s;
  vec3 n = surface_normal();
  s.n = gl_FrontFacing ? n : -n;  // two-sided lighting
  s.p = v_world;
  s.v = view_dir(v_world);
  s.albedo = base_albedo();
  s.ao = sample_ao();
  s.shadow = sample_shadow(v_world, s.n);
  s.metallic = material.x;
  s.roughness = material.y;
  vec3 c = shade(s) * frame.style.y;
  if ((v_face_flags & 1u) != 0u) c = mix(c, frame.select_color.rgb, 0.45);
  if ((v_ids.w & 2u) != 0u) c = mix(c, frame.select_color.rgb, 0.15);
  if (frame.wire.a > 0.0) c = mix(c, wire_color(frame.wire.rgb), edge_coverage(bary_width, frame.wire.a));
  return c;
}

void main() {
  vec3 bary_width = fwidth(v_bary);  // before any discard
#if defined(WIRE)
  float cov = edge_coverage(bary_width, frame.wire.a);
  vec3 albedo = base_albedo();
  vec3 fill = albedo;
  float fill_a = frame.wire_mode.y;
  if ((v_face_flags & 1u) != 0u) {
    fill = (v_face_flags & 2u) != 0u ? frame.active_color.rgb : frame.select_color.rgb;
    fill_a = max(fill_a, 0.3);
  }
  float a = cov + fill_a * (1.0 - cov);
  if (a <= 0.001 || clipped(v_world)) discard;
  color = vec4(wire_color(albedo) * cov + fill * fill_a * (1.0 - cov), a);
#elif defined(OIT)
  // Weighted blended OIT. One blend state serves both targets (WebGL2 has no
  // per-target blending): colors add up, alphas multiply as 1 - a.
  if (clipped(v_world)) discard;
  float a = material.z;
  float z = view_depth(gl_FragCoord.z) / 50.0;
  float w = a * clamp(0.03 / (1e-5 + pow(z, 4.0)), 1e-2, 3e3);
  accum = vec4(surface_color(bary_width) * a * w, a);
  weight = vec4(a * w);
#else
  if (clipped(v_world)) discard;
  color = vec4(surface_color(bary_width), 1.0);
#endif
}
