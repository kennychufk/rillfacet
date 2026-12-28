// GLSL port of shaders/styles/studio.wgsl (Blender "Workbench" look).
float wrap_diffuse(vec3 n, vec3 l, float wrap) {
  return max((dot(n, l) + wrap) / (1.0 + wrap), 0.0);
}

vec3 shade(Surface s) {
  vec3 n = to_view(s.n);  // the lights follow the camera
  vec3 key = normalize(vec3(-0.45, 0.60, 0.66));
  vec3 fill = normalize(vec3(0.80, 0.05, 0.60));
  vec3 rim = normalize(vec3(0.10, 0.45, -0.89));

  float wrap = frame.style2.y;
  float diffuse = 0.80 * wrap_diffuse(n, key, wrap)
                + 0.30 * wrap_diffuse(n, fill, wrap)
                + 0.25 * max(dot(n, rim), 0.0);
  float sky = s.n.z * 0.5 + 0.5;
  float ambient = frame.style2.z * mix(0.55, 1.0, sky);

  vec3 h = normalize(key + vec3(0.0, 0.0, 1.0));
  float spec = pow(max(dot(n, h), 0.0), 60.0) * frame.style2.x;

  float occlusion = s.ao * mix(0.55, 1.0, s.shadow);
  return s.albedo * (ambient + diffuse) * occlusion + vec3(spec) * occlusion;
}
