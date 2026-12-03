#version 450

layout(set = 0, binding = 0) uniform sampler2D source_texture;
layout(push_constant) uniform CopyParams { vec4 extent_edge; } params;
layout(location = 0) in vec2 texture_uv;
layout(location = 0) out vec4 output_color;

void main() {
    vec4 color = texture(source_texture, texture_uv);
    if (params.extent_edge.z > 0.0) {
        vec2 distance_px = min(texture_uv, 1.0 - texture_uv) * params.extent_edge.xy;
        vec2 edge = smoothstep(vec2(0.0), vec2(params.extent_edge.z), distance_px);
        color.a = edge.x * edge.y;
    }
    output_color = color;
}
