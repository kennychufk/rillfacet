// GLSL port of shaders/overlay_lines.wgsl: screen-space lines and dots, one
// instance per item (OverlayLine). Pixel coordinates run from the top.
#include "frame.glsl"

layout(location = 0) in vec4 a_a;       // xyz, w = width in pixels
layout(location = 1) in vec4 a_b;       // xyz, w = opacity where hidden behind geometry
layout(location = 2) in vec4 a_color;
layout(location = 3) in vec4 a_border;  // sRGB, a = border width in pixels
out vec2 v_px;
out float v_depth;
flat out vec4 v_ends;                   // both ends in pixels
flat out vec4 v_color;
flat out vec4 v_border;
flat out vec2 v_params;                 // width, hidden opacity

const vec2 CORNERS[6] = vec2[6](vec2(0, -1), vec2(1, -1), vec2(1, 1), vec2(0, -1), vec2(1, 1), vec2(0, 1));

vec2 to_pixels(vec4 c) {
  vec2 ndc = c.xy / c.w;
  return vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * frame.viewport.xy;
}

void main() {
  vec4 ca = frame.view_proj * vec4(a_a.xyz, 1.0);
  vec4 cb = frame.view_proj * vec4(a_b.xyz, 1.0);
  // Clip against the near plane (reversed-Z: visible where w >= z).
  float da = ca.w - ca.z;
  float db = cb.w - cb.z;
  if (da < 0.0 && db < 0.0) {
    gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    return;
  }
  if (da < 0.0) ca = mix(ca, cb, da / (da - db) + 1e-4);
  else if (db < 0.0) cb = mix(cb, ca, db / (db - da) + 1e-4);
  vec2 pa = to_pixels(ca);
  vec2 pb = to_pixels(cb);
  float r = a_a.w * 0.5 + a_border.a + 1.0;
  vec2 dir = pb - pa;
  float len = length(dir);
  dir = len > 1e-3 ? dir / len : vec2(1.0, 0.0);
  vec2 k = CORNERS[gl_VertexID];
  vec2 px = mix(pa - dir * r, pb + dir * r, k.x) + vec2(-dir.y, dir.x) * r * k.y;
  v_px = px;
  v_ends = vec4(pa, pb);
  v_depth = mix(ca.z / ca.w, cb.z / cb.w, k.x);
  v_color = a_color;
  v_border = a_border;
  v_params = vec2(a_a.w, a_b.w);
  gl_Position = vec4(px.x * frame.viewport.z * 2.0 - 1.0, 1.0 - px.y * frame.viewport.w * 2.0, 0.5, 1.0);
}
