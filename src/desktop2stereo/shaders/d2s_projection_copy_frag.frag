#version 450
#extension GL_GOOGLE_include_directive : require
#include "d2s_screen_light_curtain.glsl"

layout(set = 0, binding = 0) uniform sampler2D source_texture;
layout(push_constant) uniform CopyParams { vec4 extent_edge; vec4 crop; } params;
layout(location = 0) in vec2 texture_uv;
layout(location = 0) out vec4 output_color;

// extent_edge.w selects the vertical-curved (transposed) swapchain mapping:
// 0 keeps the media orientation, 1..4 swap the axes with optional flips.
vec2 source_uv_for(vec2 uv, float mode) {
    if (mode < 0.5) return uv;
    if (mode < 1.5) return vec2(uv.y, uv.x);
    if (mode < 2.5) return vec2(uv.y, 1.0 - uv.x);
    if (mode < 3.5) return vec2(1.0 - uv.y, uv.x);
    return vec2(1.0 - uv.y, 1.0 - uv.x);
}

void main() {
    vec2 source_uv = source_uv_for(texture_uv, params.extent_edge.w);
    vec4 color = texture(source_texture, source_uv);
    if (params.extent_edge.z < 0.0) {
        color = screen_quad_light_curtain(
            source_texture, source_uv, params.crop, params.extent_edge.xy, -params.extent_edge.z, color.rgb
        );
    } else if (params.extent_edge.z > 0.0) {
        vec2 distance_px = min(source_uv, 1.0 - source_uv) * params.extent_edge.xy;
        vec2 edge = smoothstep(vec2(0.0), vec2(params.extent_edge.z), distance_px);
        color.a = edge.x * edge.y;
    }
    // Premultiply the feather here, in linear light. VirtualDesktopXR does it
    // on sRGB-encoded values for Vulkan apps, which darkens the whole band.
    if (params.extent_edge.z != 0.0) color.rgb *= color.a;
    output_color = color;
}
