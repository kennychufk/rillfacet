// Vertex stage of the meshes (src/shaders/rigid.wgsl, dynamic.wgsl and the
// native mesh.wgsl without storage buffers). RIGID: a static vertex buffer of
// body-local corners, with poses and segments in textures; one instance per
// env. MESH (deformable): vertices pulled from textures, one instance per env.
// Else boxes: one instance per box. SHADOW: positions for the sun shadow map.
#include "frame.glsl"

uniform uint object_id;
uniform uint box_flags;                   // boxes: flags of the object's one segment
uniform usampler2D faces;                 // per face: flags (src/scene.ts uploadFaces)

ivec2 face_texel(uint i) {
  return ivec2(i & 2047u, i >> 11u);      // FACE_WIDTH in renderer.ts
}

#if defined(RIGID) || defined(MESH)
ivec2 texel(uint i) {
  return ivec2(i & 1023u, i >> 10u);      // DATA_WIDTH in renderer.ts
}

uniform uvec2 counts;                     // per instance: bodies (MESH: vertices), faces
uniform usampler2D segments;              // x = packed sRGB color, y = flags (src/scene.ts uploadSegments)
#endif

#if defined(MESH)
uniform highp sampler2D positions;        // per vertex: world position, value
uniform highp sampler2D normals;          // per vertex, if smooth: not normalized
uniform highp sampler2D face_values;
uniform usampler2D triangles;             // of one instance
uniform bool smooth_normals;
uniform uint color_mode;                  // 0 base_color, 2 value per vertex, 3 per face
uniform vec3 base_color;                  // linear
#elif defined(RIGID)
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in uvec2 a_ids;      // body, face
layout(location = 3) in vec3 a_offset;    // per instance (display grid)
uniform sampler2D poses;                  // 2 texels per segment: t, q (xyzw)

vec3 quat_rotate(vec4 q, vec3 v) {
  vec3 u = 2.0 * cross(q.xyz, v);
  return v + q.w * u + cross(q.xyz, u);
}
#else
layout(location = 0) in vec3 a_p0;        // the corner's triangle, in the unit box
layout(location = 1) in vec3 a_p1;
layout(location = 2) in vec3 a_p2;
layout(location = 3) in vec3 a_lo;        // per box
layout(location = 4) in vec3 a_hi;
layout(location = 5) in uint a_color;
#endif

out vec3 v_world;
#ifndef SHADOW
#ifdef MESH
out vec3 v_normal;
out float v_value;
#else
flat out vec3 v_normal;
#endif
flat out vec3 v_color;
flat out uvec4 v_ids;                     // object id, face, segment, segment flags
flat out uint v_face_flags;
out vec3 v_bary;
#endif

void main() {
  uint inst = uint(gl_InstanceID);
#if defined(MESH)
  uint s = inst;
  uint t = uint(gl_VertexID / 3);
  uvec3 v = texelFetch(triangles, texel(t), 0).xyz + inst * counts.x;
  int corner = gl_VertexID % 3;
  vec4 p0 = texelFetch(positions, texel(v.x), 0);
  vec4 p1 = texelFetch(positions, texel(v.y), 0);
  vec4 p2 = texelFetch(positions, texel(v.z), 0);
  vec4 pv = corner == 0 ? p0 : corner == 1 ? p1 : p2;
  vec3 p = pv.xyz;
  uint face = inst * counts.y + t;
  uint face_flags = texelFetch(faces, face_texel(face), 0).x;
  uvec2 seg = texelFetch(segments, texel(s), 0).xy;
  vec3 c = cross(p1.xyz - p0.xyz, p2.xyz - p0.xyz);
  vec3 n = dot(c, c) > 1e-30 ? normalize(c) : vec3(0.0, 0.0, 1.0);
#ifndef SHADOW
  if (smooth_normals) {
    vec3 vn = texelFetch(normals, texel(corner == 0 ? v.x : corner == 1 ? v.y : v.z), 0).xyz;
    if (dot(vn, vn) > 1e-30) n = normalize(vn);
  }
  v_value = color_mode == 3u ? texelFetch(face_values, texel(face), 0).x : pv.w;
#endif
#elif defined(RIGID)
  uint s = inst * counts.x + a_ids.x;
  vec4 q = texelFetch(poses, texel(2u * s + 1u), 0);
  vec3 p = texelFetch(poses, texel(2u * s), 0).xyz + quat_rotate(q, a_pos) + a_offset;
  vec3 n = quat_rotate(q, a_normal);
  uvec2 seg = texelFetch(segments, texel(s), 0).xy;
  uint face = inst * counts.y + a_ids.y;
  uint face_flags = texelFetch(faces, face_texel(face), 0).x;
#else
  uint s = 0u;
  vec3 size = a_hi - a_lo;
  vec3 p0 = a_lo + a_p0 * size, p1 = a_lo + a_p1 * size, p2 = a_lo + a_p2 * size;
  int corner = gl_VertexID % 3;
  vec3 p = corner == 0 ? p0 : corner == 1 ? p1 : p2;
  vec3 c = cross(p1 - p0, p2 - p0);
  vec3 n = dot(c, c) > 1e-30 ? normalize(c) : vec3(0.0, 0.0, 1.0);
  uint face = inst * 12u + uint(gl_VertexID / 3);
  uint face_flags = texelFetch(faces, face_texel(face), 0).x;
  uvec2 seg = uvec2(a_color, box_flags | ((face_flags >> 5u) & 1u));
#endif
  v_world = p;
#ifdef SHADOW
  gl_Position = to_clip(frame.light_view_proj * vec4(p, 1.0));
#else
  gl_Position = to_clip(frame.view_proj * vec4(p, 1.0));
  v_normal = n;
#ifdef MESH
  v_color = base_color;
#else
  v_color = unpack_srgb(seg.x);
#endif
  v_ids = uvec4(object_id, face, s, seg.y);
  v_face_flags = face_flags;
  int k = gl_VertexID % 3;
  v_bary = vec3(k == 0, k == 1, k == 2);
#endif
  if ((seg.y & 1u) != 0u) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);  // hidden: culled
}
