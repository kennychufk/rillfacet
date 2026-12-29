// Points (POINTS) and curves without storage buffers, the vertex stages of
// shaders/points.wgsl and curves.wgsl: a square per point, a box per edge.
#include "frame.glsl"
#include "clip.glsl"

uniform uint first;                       // element of instance 0
flat out uint v_index;
flat out vec2 v_values;                   // at the point, or the edge's two nodes
out vec3 v_proxy;                         // points: view space; curves: world

#ifdef POINTS
layout(location = 0) in vec4 a_point;     // center, radius
layout(location = 1) in float a_value;
flat out vec4 v_sphere;                   // view space

void main() {
  float r = a_point.w;
  vec3 c = (frame.view * vec4(a_point.xyz, 1.0)).xyz;
  int k = gl_VertexID % 6;
  vec2 corner = vec2(k == 0 || k == 3 || k == 5 ? -1.0 : 1.0, k < 2 || k == 3 ? -1.0 : 1.0);
  // 1.3x covers the perspective bulge of the silhouette.
  v_proxy = vec3(c.xy + corner * r * 1.3, c.z + r);
  gl_Position = to_clip(frame.proj * vec4(v_proxy, 1.0));
  // Points beyond the slice plane are dropped whole.
  if (clipped(a_point.xyz)) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
  v_sphere = vec4(c, r);
  v_values = vec2(a_value);
  v_index = first + uint(gl_InstanceID);
}
#else
layout(location = 0) in vec3 a_from;
layout(location = 1) in vec3 a_to;
layout(location = 2) in vec2 a_values;
uniform float radius;
flat out vec3 v_from;
flat out vec3 v_to;

// 12 triangles of a box, as corners (x, y, z in {0, 1}) packed in 3 bits.
const int BOX[36] = int[36](0, 1, 3, 0, 3, 2,  4, 6, 7, 4, 7, 5,  0, 4, 5, 0, 5, 1,
                            2, 3, 7, 2, 7, 6,  0, 2, 6, 0, 6, 4,  1, 5, 7, 1, 7, 3);

void main() {
  vec3 axis = a_to - a_from;
  float len = length(axis);
  vec3 dir = len > 1e-12 ? axis / len : vec3(0.0, 0.0, 1.0);
  vec3 t = normalize(cross(dir, abs(dir.x) > 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
  vec3 b = cross(dir, t);
  int k = BOX[gl_VertexID];
  vec3 f = vec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
  v_proxy = a_from + dir * (f.z * (len + 2.0 * radius) - radius) + (t * (f.x * 2.0 - 1.0) + b * (f.y * 2.0 - 1.0)) * radius * 1.01;
  gl_Position = to_clip(frame.view_proj * vec4(v_proxy, 1.0));
  v_from = a_from;
  v_to = a_to;
  v_values = a_values;
  v_index = first + uint(gl_InstanceID);
}
#endif
