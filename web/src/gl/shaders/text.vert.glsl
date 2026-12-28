// GLSL port of shaders/overlay_text.wgsl: labels anchored to 3D points, one
// instance per glyph (GlyphInstance in src/text.ts).
#include "frame.glsl"

layout(location = 0) in vec4 a_anchor;  // world xyz, w = opacity when the anchor is hidden
layout(location = 1) in vec4 a_rect;    // relative to the anchor in pixels: x, y (y down), w, h
layout(location = 2) in vec4 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_halo;
layout(location = 5) in vec4 a_params;  // x = halo thickness in SDF units, y = 1 to ignore depth
uniform sampler2D depth_tex;
out vec2 v_uv;
flat out vec4 v_color;
flat out vec4 v_halo;
flat out vec2 v_params;                 // halo thickness, opacity

const vec2 CORNERS[6] = vec2[6](vec2(0, 0), vec2(1, 0), vec2(1, 1), vec2(0, 0), vec2(1, 1), vec2(0, 1));

void main() {
  vec4 c = frame.view_proj * vec4(a_anchor.xyz, 1.0);
  if (c.w <= 0.0 || c.z > c.w) {
    gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    return;
  }
  vec3 ndc = c.xyz / c.w;
  // Snap the anchor to whole pixels (from the top) so text stays crisp.
  vec2 anchor_px = floor(vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * frame.viewport.xy + 0.5);
  vec2 k = CORNERS[gl_VertexID];
  vec2 px = anchor_px + a_rect.xy + a_rect.zw * k;
  gl_Position = vec4(px.x * frame.viewport.z * 2.0 - 1.0, 1.0 - px.y * frame.viewport.w * 2.0, 0.5, 1.0);
  v_uv = mix(a_uv.xy, a_uv.zw, k);
  v_color = a_color;
  v_halo = a_halo;

  ivec2 size = textureSize(depth_tex, 0);
  ivec2 at = clamp(ivec2(anchor_px), ivec2(0), size - 1);
  float scene = texelFetch(depth_tex, ivec2(at.x, size.y - 1 - at.y), 0).r;
  bool hidden = occluded(scene, ndc.z) && a_params.y < 0.5 && frame.wire_mode.x < 0.5;
  v_params = vec2(a_params.x, hidden ? a_anchor.w : 1.0);
}
