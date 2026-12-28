// GLSL port of shaders/styles/technical.wgsl (Gooch cool-to-warm shading).
vec3 shade(Surface s) {
  vec3 n = to_view(s.n);
  float t = dot(n, normalize(vec3(-0.40, 0.60, 0.70))) * 0.5 + 0.5;
  float k = frame.style2.x;
  float contrast = frame.style2.y;
  vec3 cool = s.albedo * (1.0 - 0.45 * contrast) * pow(vec3(0.90, 0.96, 1.10), vec3(k));
  vec3 warm = s.albedo * (1.0 + 0.10 * contrast) * pow(vec3(1.06, 1.02, 0.92), vec3(k));
  float occlusion = mix(0.7, 1.0, s.ao) * mix(0.75, 1.0, s.shadow);
  return mix(cool, warm, t) * occlusion;
}
