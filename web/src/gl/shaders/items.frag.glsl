// Points (POINTS) and curves, the fragment stages of shaders/points.wgsl and
// curves.wgsl: a sphere or a capsule ray-traced inside its proxy, with its
// true depth. fs_main, or with PREPASS fs_prepass.
#include "frame.glsl"
#include "clip.glsl"
#ifndef PREPASS
#include "scene.glsl"
#include "style.glsl"
#endif

flat in uint v_index;
flat in vec2 v_values;
in vec3 v_proxy;

struct Hit {
  vec3 pos;     // world
  vec3 normal;  // world
  vec3 view_normal;
  float along;  // curves: 0 at the first node, 1 at the second
  float depth;
};

#ifdef POINTS
flat in vec4 v_sphere;

Hit trace() {
  vec3 o = vec3(0.0);
  vec3 d = normalize(v_proxy);
  if (is_ortho()) {
    o = v_proxy + vec3(0.0, 0.0, 1.0);
    d = vec3(0.0, 0.0, -1.0);
  }
  vec3 oc = o - v_sphere.xyz;
  float b = dot(oc, d);
  float h = b * b - (dot(oc, oc) - v_sphere.w * v_sphere.w);
  if (h < 0.0) discard;
  vec3 p = o + d * (-b - sqrt(h));
  Hit hit;
  hit.view_normal = (p - v_sphere.xyz) / v_sphere.w;
  hit.pos = (frame.inv_view * vec4(p, 1.0)).xyz;
  hit.normal = normalize((frame.inv_view * vec4(hit.view_normal, 0.0)).xyz);
  hit.along = 0.0;
  vec4 clip = frame.proj * vec4(p, 1.0);
  hit.depth = clip.z / clip.w;
  return hit;
}
#else
flat in vec3 v_from;
flat in vec3 v_to;
uniform float radius;

// Ray vs capsule (Inigo Quilez), returns the ray distance or -1.
float capsule_hit(vec3 ro, vec3 rd, vec3 pa, vec3 pb, float r) {
  vec3 ba = pb - pa;
  vec3 oa = ro - pa;
  float baba = dot(ba, ba);
  float bard = dot(ba, rd);
  float baoa = dot(ba, oa);
  float rdoa = dot(rd, oa);
  float oaoa = dot(oa, oa);
  float a = baba - bard * bard;
  float b = baba * rdoa - baoa * bard;
  float c = baba * oaoa - baoa * baoa - r * r * baba;
  float h = b * b - a * c;
  if (h >= 0.0 && abs(a) > 1e-12) {
    float t = (-b - sqrt(h)) / a;
    float y = baoa + t * bard;
    if (y > 0.0 && y < baba) return t;
  }
  // End caps.
  float best = -1.0;
  for (int e = 0; e < 2; e++) {
    vec3 oc = e == 0 ? oa : ro - pb;
    float b2 = dot(rd, oc);
    float h2 = b2 * b2 - (dot(oc, oc) - r * r);
    if (h2 > 0.0) {
      float t2 = -b2 - sqrt(h2);
      if (t2 > 0.0 && (best < 0.0 || t2 < best)) best = t2;
    }
  }
  return best;
}

Hit trace() {
  vec3 ro = frame.camera_pos.xyz;
  vec3 rd = normalize(v_proxy - ro);
  if (is_ortho()) {
    rd = -normalize(vec3(frame.view[0].z, frame.view[1].z, frame.view[2].z));
    ro = v_proxy - rd * (2.0 * (length(v_to - v_from) + 4.0 * radius));
  }
  float t = capsule_hit(ro, rd, v_from, v_to, radius);
  if (t < 0.0) discard;
  Hit hit;
  hit.pos = ro + rd * t;
  vec3 ba = v_to - v_from;
  hit.along = clamp(dot(hit.pos - v_from, ba) / max(dot(ba, ba), 1e-20), 0.0, 1.0);
  hit.normal = normalize(hit.pos - (v_from + ba * hit.along));
  hit.view_normal = to_view(hit.normal);
  vec4 clip = frame.view_proj * vec4(hit.pos, 1.0);
  hit.depth = clip.z / clip.w;
  if (clipped(hit.pos)) discard;
  return hit;
}
#endif

#ifdef PREPASS
uniform uint object_id;
uniform bool selected;
layout(location = 0) out vec4 normal;
layout(location = 1) out uvec4 ids;

void main() {
  Hit hit = trace();
  normal = vec4(hit.view_normal, 1.0);
  ids = uvec4(object_id, v_index, 0u, selected ? 1u : 0u);
  gl_FragDepth = hit.depth;
}
#else
uniform vec4 material;  // x = metallic, y = roughness
uniform uint color_mode;
uniform vec3 base_color;  // linear
uniform vec2 scalar_range;
uniform float cmap_row;
out vec4 color;

void main() {
  Hit hit = trace();
  Surface s;
  s.p = hit.pos;
  s.n = hit.normal;
  s.v = view_dir(hit.pos);
  s.albedo = color_mode == 0u ? base_color : value_color(mix(v_values.x, v_values.y, hit.along), scalar_range, cmap_row);
  s.ao = sample_ao();
  s.shadow = sample_shadow(s.p, s.n);
  s.metallic = material.x;
  s.roughness = material.y;
  color = vec4(shade(s) * frame.style.y, 1.0);
  gl_FragDepth = hit.depth;
}
#endif
