// The style compiled in: shade(Surface).
#if defined(STYLE_MATCAP)
#include "styles/matcap.glsl"
#elif defined(STYLE_PBR)
#include "styles/pbr.glsl"
#elif defined(STYLE_TECHNICAL)
#include "styles/technical.glsl"
#else
#include "styles/studio.glsl"
#endif
