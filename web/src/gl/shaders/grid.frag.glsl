// GLSL port of shaders/grid.wgsl: the infinite grid, which also catches the
// sun shadow and ambient occlusion. PREPASS: the ground's normal and id.
#include "frame.glsl"
#include "scene.glsl"

in vec2 ndc;

vec3 unproject(vec2 p, float z) {
  vec4 h = frame.inv_view_proj * vec4(p, z, 1.0);
  return h.xyz / h.w;
}

bool is_background() {
  return frame.grid_plane.y > 0.5;
}

struct PlaneHit {
  vec3 pos;
  vec2 uv;
  float t;
  float depth;
  float facing;
};

PlaneHit plane_hit() {
  // Two unprojected points a near-plane distance apart would give a noisy
  // direction (reversed-Z: 0.001 = 1000x the near distance).
  vec3 o = frame.camera_pos.xyz;
  vec3 d = normalize(unproject(ndc, 0.001) - o);
  if (is_ortho()) {
    o = unproject(ndc, 1.0);
    d = -normalize(vec3(frame.view[0].z, frame.view[1].z, frame.view[2].z));
  }
  int n = int(frame.grid_plane.x);
  PlaneHit h;
  h.facing = abs(d[n]);
  h.t = (frame.grid_params.x - o[n]) / (abs(d[n]) < 1e-20 ? 1e-20 : d[n]);
  h.pos = o + d * h.t;
  h.uv = vec2(h.pos[int(frame.grid_plane.z)], h.pos[int(frame.grid_plane.w)]);
  vec4 clip = frame.view_proj * vec4(h.pos, 1.0);
  h.depth = is_background() ? 1e-7 : clamp(clip.z / clip.w, 0.0, 1.0);
  return h;
}

#ifdef PREPASS
layout(location = 0) out vec4 normal;
layout(location = 1) out uvec4 ids;

void main() {
  PlaneHit g = plane_hit();
  if (g.t <= 0.0 || is_background()) discard;
  normal = vec4(to_view(vec3(0.0, 0.0, 1.0)), 1.0);
  ids = uvec4(GROUND_ID, 0u, 0u, 0u);
  gl_FragDepth = g.depth;
}
#else
out vec4 color;  // premultiplied alpha

// Coverage of lines every `spacing` world units, `width_px` wide. A direction
// fades out once its lines get closer than a few pixels. `dp` is fwidth(p).
float lines(vec2 p, vec2 dp, float spacing, float width_px) {
  vec2 coord = p / spacing;
  vec2 w = max(dp / spacing, vec2(1e-8));
  vec2 dist = abs(fract(coord - 0.5) - 0.5) / w;
  vec2 keep = smoothstep(vec2(2.5), vec2(7.0), 1.0 / w);
  vec2 cov = (1.0 - smoothstep(vec2(width_px * 0.5 - 0.5), vec2(width_px * 0.5 + 0.5), dist)) * keep;
  return max(cov.x, cov.y);
}

float axis_line(float v, float width_px) {
  float d = abs(v) / max(fwidth(v), 1e-8);
  return 1.0 - smoothstep(width_px * 0.5 - 0.5, width_px * 0.5 + 0.5, d);
}

void main() {
  PlaneHit g = plane_hit();

  // Four decades of lines whose weights cross-fade while zooming.
  vec2 duv = fwidth(g.uv);
  float footprint = max(length(duv), 1e-8);
  float level = log2(footprint * 12.0) / log2(10.0);
  float base = pow(10.0, floor(level));
  float fade = fract(level);
  float wa = frame.grid_minor.a * 0.5;
  float wb = frame.grid_minor.a;
  float wc = frame.grid_major.a;
  float a0 = lines(g.uv, duv, base, 1.0) * wa * (1.0 - fade);
  float a1 = lines(g.uv, duv, base * 10.0, 1.0) * mix(wb, wa, fade);
  float a2 = lines(g.uv, duv, base * 100.0, 1.25) * mix(wc, wb, fade);
  float a3 = lines(g.uv, duv, base * 1000.0, 1.25) * wc * fade;
  float au = axis_line(g.uv.y, 2.0);
  float av = axis_line(g.uv.x, 2.0);
  if (g.t <= 0.0 && !is_background()) discard;

  float vis = frame.grid_params.z;
  if (!is_background()) {
    float horizon = smoothstep(0.03, 0.3, g.facing);
    float far = 1.0 - smoothstep(0.5, 1.0, length(g.pos - frame.camera_pos.xyz) / frame.grid_params.y);
    vis *= horizon * far;
  }

  float minor = max(a0, a1);
  float major = max(a2, a3);
  vec3 rgb = major >= minor ? frame.grid_major.rgb : frame.grid_minor.rgb;
  float a = max(minor, major) * vis;
  if (au * frame.axis_u.a * vis > a) {
    rgb = frame.axis_u.rgb;
    a = au * frame.axis_u.a * vis;
  }
  if (av * frame.axis_v.a * vis > a) {
    rgb = frame.axis_v.rgb;
    a = av * frame.axis_v.a * vis;
  }

  // Shadow + ambient occlusion catcher: black with alpha = darkness.
  float shade_a = 0.0;
  if (frame.grid_params.w > 0.5 && !is_background()) {
    float lit = sample_shadow(g.pos, vec3(0.0, 0.0, 1.0)) * sample_ao();
    shade_a = (1.0 - lit) * 0.75 * smoothstep(0.0, 0.1, g.facing);
  }
  color = vec4(rgb * a, a + shade_a * (1.0 - a));
  gl_FragDepth = g.depth;
}
#endif
