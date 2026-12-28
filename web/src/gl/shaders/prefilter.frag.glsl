// GLSL port of shaders/env_prefilter.wgsl: one mip of the environment for
// reflections of one roughness (GGX importance sampling).
precision highp float;
precision highp int;
precision highp sampler2D;
const float PI = 3.14159265358979;
const uint SAMPLES = 256u;
uniform sampler2D src;
uniform vec4 params;  // roughness, mips and width of src
uniform vec2 size;    // of this mip
out vec4 color;

vec3 dir_from_uv(vec2 uv) {
  float phi = (uv.x - 0.5) * 2.0 * PI;
  float theta = uv.y * PI;
  return vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
}

vec2 uv_from_dir(vec3 d) {
  return vec2(atan(d.y, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.z, -1.0, 1.0)) / PI);
}

vec2 hammersley(uint i) {
  uint bits = (i << 16u) | (i >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return vec2(float(i) / float(SAMPLES), float(bits) * 2.3283064365386963e-10);
}

void main() {
  vec2 uv = gl_FragCoord.xy / size;  // row 0 = +z, as uploaded
  vec3 n = dir_from_uv(uv);
  float a = params.x * params.x;
  if (a < 1e-4) {
    color = textureLod(src, uv, 0.0);
    return;
  }
  vec3 helper = abs(n.z) > 0.999 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
  vec3 t = normalize(cross(helper, n));
  vec3 b = cross(n, t);
  float texel_sa = 4.0 * PI / (params.z * params.z * 0.5);
  vec3 sum = vec3(0.0);
  float weight = 0.0;
  for (uint i = 0u; i < SAMPLES; i++) {
    vec2 xi = hammersley(i);
    float phi = 2.0 * PI * xi.x;
    float cos_t = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    float sin_t = sqrt(1.0 - cos_t * cos_t);
    vec3 h = normalize(t * (sin_t * cos(phi)) + b * (sin_t * sin(phi)) + n * cos_t);
    vec3 l = 2.0 * dot(n, h) * h - n;
    float n_dot_l = dot(n, l);
    if (n_dot_l <= 0.0) continue;
    // A blurrier source mip for low-probability directions.
    float d = (a * a - 1.0) * cos_t * cos_t + 1.0;
    float pdf = (a * a) / (PI * d * d) * 0.25;
    float sample_sa = 1.0 / (float(SAMPLES) * pdf + 1e-6);
    float mip = clamp(0.5 * log2(sample_sa / texel_sa) + 1.0, 0.0, params.y - 1.0);
    sum += textureLod(src, uv_from_dir(l), mip).rgb * n_dot_l;
    weight += n_dot_l;
  }
  color = vec4(sum / max(weight, 1e-6), 1.0);
}
