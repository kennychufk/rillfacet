// GLSL port of shaders/ssao.wgsl: ambient occlusion from the prepass depth and
// normals, then (BLUR) a 4x4 blur that keeps depth edges. Sample patterns are
// laid out from the top, like the WGSL's.
#include "frame.glsl"

uniform sampler2D depth_tex;
#ifdef BLUR
uniform sampler2D ao_raw;
#else
uniform sampler2D normal_tex;
#endif
out vec4 color;

vec3 view_pos(ivec2 px) {
  float d = texelFetch(depth_tex, px, 0).r;
  vec2 uv = (vec2(px) + 0.5) * frame.viewport.zw;
  vec4 v = frame.inv_proj * vec4(uv * 2.0 - 1.0, max(d, 1e-7), 1.0);
  return v.xyz / v.w;
}

#ifdef BLUR
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(ao_raw, 0);
  float z0 = view_pos(px).z;
  float sum = 0.0;
  float weight = 0.0;
  for (int y = -1; y <= 2; y++)
    for (int x = -2; x <= 1; x++) {
      ivec2 q = clamp(px + ivec2(x, y), ivec2(0), size - 1);
      float w = 1.0 / (1e-4 + abs(view_pos(q).z - z0) / max(abs(z0), 1e-3) * 50.0 + 1.0);
      sum += texelFetch(ao_raw, q, 0).r * w;
      weight += w;
    }
  color = vec4(vec3(sum / weight), 1.0);
}
#else
const int SAMPLES = 16;
const float TURNS = 7.0;

void main() {
  color = vec4(1.0);
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(depth_tex, 0);
  if (texelFetch(depth_tex, px, 0).r <= 0.0) return;  // sky
  vec3 p = view_pos(px);
  vec3 n = texelFetch(normal_tex, px, 0).xyz;

  float radius = frame.ao.x;
  float scale = frame.viewport.y * frame.proj[1][1] * 0.5;
  float radius_px = is_ortho() ? radius * scale : radius * scale / max(-p.z, 1e-4);
  if (radius_px < 1.0) return;
  int tile = (px.x & 3) + 4 * ((size.y - 1 - px.y) & 3);
  float spin = float((tile * 7) % 16) / 16.0 * 2.0 * PI;
  float r2 = radius * radius;
  float sum = 0.0;
  for (int i = 0; i < SAMPLES; i++) {
    float alpha = (float(i) + 0.5) / float(SAMPLES);
    float angle = alpha * TURNS * 2.0 * PI + spin;
    ivec2 offset = ivec2(vec2(cos(angle), sin(angle)) * alpha * min(radius_px, 120.0));
    ivec2 q = clamp(px + ivec2(offset.x, -offset.y), ivec2(0), size - 1);
    if (texelFetch(depth_tex, q, 0).r <= 0.0) continue;
    vec3 v = view_pos(q) - p;
    float vv = dot(v, v);
    float vn = dot(v, n);
    float f = max(r2 - vv, 0.0);
    sum += f * f * f * max((vn - frame.ao.y * radius) / (0.01 * r2 + vv), 0.0);
  }
  float ao = max(0.0, 1.0 - sum * frame.ao.z * 5.0 / (r2 * r2 * r2 * float(SAMPLES)));
  color = vec4(vec3(ao), 1.0);
}
#endif
