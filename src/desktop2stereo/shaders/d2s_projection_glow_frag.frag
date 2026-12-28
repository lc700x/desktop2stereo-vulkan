#version 450

layout(set = 0, binding = 0) uniform sampler2D glow_texture;
layout(set = 0, binding = 1, std430) readonly buffer GlowState {
    vec4 head_mode;
    vec4 glow;
    vec4 geometry;
    vec4 veil;
    vec4 reserved;
    vec4 shell;
} state;

layout(push_constant) uniform ScreenParams {
    mat4 view_projection;
    vec4 center;
    vec4 right;
    vec4 up;
    vec4 size_curve;
    vec4 curve_info;
} screen;

layout(location = 0) in vec2 texture_uv;
layout(location = 1) in vec2 effect_uv;
layout(location = 2) in vec3 world_position;
layout(location = 0) out vec4 output_color;

vec3 sample_region_cell(vec2 cell, vec2 grid) {
    vec2 q = (clamp(cell, vec2(0.0), grid - vec2(1.0)) + vec2(0.5)) / grid;
    // The Vulkan Glow producer already mirrors the source rows to preserve
    // the legacy Filament external-image convention. Direct Vulkan sampling
    // must not apply Filament's second texture-coordinate inversion.
    return textureLod(glow_texture, q, 0.0).rgb;
}

vec3 sample_region_average(vec2 p) {
    vec2 grid = vec2(8.0, 6.0);
    vec2 position = clamp(p, vec2(0.0), vec2(1.0)) * grid - vec2(0.5);
    vec2 base = floor(position);
    vec2 blend = fract(position);
    blend = blend * blend * (vec2(3.0) - vec2(2.0) * blend);
    vec3 lower = mix(
        sample_region_cell(base, grid),
        sample_region_cell(base + vec2(1.0, 0.0), grid),
        blend.x
    );
    vec3 upper = mix(
        sample_region_cell(base + vec2(0.0, 1.0), grid),
        sample_region_cell(base + vec2(1.0, 1.0), grid),
        blend.x
    );
    return mix(lower, upper, blend.y);
}

// Picture border pixel behind this wall point, bottom-left based. The line of
// sight from the head to the wall is followed to the screen surface, then
// pulled along the line to the picture's centre onto its border. A border
// pixel therefore continues straight out of the picture wherever the wall
// stands. With Soft Screen Edges the border is the inner end of the feather.
vec2 veil_sight_uv() {
    vec3 forward = normalize(cross(screen.right.xyz, screen.up.xyz));
    mat3 to_screen = transpose(mat3(screen.right.xyz, screen.up.xyz, forward));
    vec3 head = to_screen * (state.head_mode.xyz - screen.center.xyz);
    vec3 ray = to_screen * (world_position - state.head_mode.xyz);
    vec2 half_size = max(screen.size_curve.xy, vec2(0.00001));
    float curve = screen.size_curve.z;
    vec2 sight;
    if (curve <= 0.0) {
        // Scaled by the ray's depth: finite beside and behind the head too.
        sight = (head.xy * -ray.z + ray.xy * head.z) * (head.z < 0.0 ? -1.0 : 1.0);
        sight /= half_size;
    } else {
        // x runs along the arc, y along the straight cylinder axis.
        bool vertical = screen.curve_info.x > 0.5;
        vec2 origin = vertical ? head.yx : head.xy;
        vec2 direction = vertical ? ray.yx : ray.xy;
        vec2 extent = vertical ? half_size.yx : half_size;
        float radius = extent.x / curve;
        vec2 from_axis = vec2(origin.x, head.z - radius);
        vec2 along = vec2(direction.x, ray.z);
        float a = max(dot(along, along), 0.00000001);
        float b = dot(from_axis, along);
        float c = dot(from_axis, from_axis) - radius * radius;
        float t = (sqrt(max(b * b - a * c, 0.0)) - b) / a;
        vec2 hit = from_axis + along * t;
        sight = vec2(atan(hit.x, -hit.y) / curve, (origin.y + direction.y * t) / extent.y);
        sight = vertical ? sight.yx : sight;
    }
    vec2 border = vec2(1.0);
    if (state.reserved.x > 0.0) {
        border -= 1.95 * state.reserved.x * min(half_size.x, half_size.y) / half_size;
    }
    sight /= border;
    sight /= max(max(abs(sight.x), abs(sight.y)), 0.00001);
    return vec2(0.5) + 0.5 * sight * border;
}

// Shared low-frequency edge colour for Glow and Veil. Sampling the 8x6 region
// interpolation of the 320x180 source (instead of sharp LOD 0 texels) gives
// both effects the same pixel-aligned colour and the same beta3 soft blur.
vec3 glow_edge_color(vec2 uv, vec2 screen_half, float edge_t) {
    vec2 raw = (uv - (vec2(0.5) - screen_half)) /
        max(screen_half * 2.0, vec2(0.00001));
    // v = 0 is the bottom edge both on screen and in the producer's rows.
    vec2 content_uv = raw;
    vec2 direction = normalize(content_uv - vec2(0.5) + vec2(0.00001, 0.0));
    vec2 denominator = max(abs(direction), vec2(0.00001));
    float edge_scale = min(0.5 / denominator.x, 0.5 / denominator.y);
    vec2 edge_uv = clamp(vec2(0.5) + direction * edge_scale, vec2(0.0), vec2(1.0));
    float blur = smoothstep(0.0, 1.0, edge_t);
    vec2 light_uv = edge_uv - direction * mix(0.015, 0.060, blur);
    vec3 local_color = sample_region_average(
        clamp(light_uv, vec2(0.0), vec2(1.0))
    );
    vec3 edge_color = sample_region_average(edge_uv);
    return mix(local_color, edge_color, blur * 0.5);
}

void screen_glow() {
    float base_width = max(state.glow.y, 0.75);
    float screen_long = max(state.shell.z, 2.4);
    float distance_to_head = max(state.shell.w, 0.5);
    float range = base_width * (screen_long / 2.4)
        * (distance_to_head / 2.0) * 20.0;
    vec2 glow_size = state.geometry.xy;
    vec2 screen_half = vec2(
        state.geometry.z / max(glow_size.x, 0.00001),
        state.geometry.w / max(glow_size.y, 0.00001)
    );
    vec2 centered = texture_uv - vec2(0.5);
    vec2 p = abs(centered) - screen_half;
    float signed_distance = max(p.x, p.y);
    bool soft_screen = state.reserved.x > 0.0;
    float inner = min(screen_half.x, screen_half.y) * 0.075;
    bool inner_pass = effect_uv.x >= 0.5;
    if (inner_pass) {
        if (soft_screen || inner <= 0.0 || signed_distance > 0.0 || signed_distance < -inner) {
            discard;
        }
    } else if (!soft_screen && signed_distance <= 0.0) {
        discard;
    }
    // With soft edges the outer mesh already extends behind the image.
    // No second inner pass means no doubled halo at their old join.
    float edge_position = inner_pass ? signed_distance + inner : signed_distance;
    float glow_inverse_range = max(glow_size.x, glow_size.y) / max(range, 0.0001);
    float edge_t = clamp(edge_position * glow_inverse_range, 0.0, 1.0);
    float amount = pow(max(1.0 - smoothstep(0.0, 1.0, edge_t), 0.0), 0.58);
    if (inner_pass) {
        float density = smoothstep(0.0, max(inner, 0.000001), signed_distance + inner);
        density = density * density * (3.0 - 2.0 * density);
        amount *= density;
    }
    amount *= state.glow.x * state.glow.z * state.veil.y;
    if (amount <= 0.001) discard;
    vec3 color = glow_edge_color(texture_uv, screen_half, edge_t);
    // Match beta3: the outer Glow pass must remain translucent. An opaque
    // alpha here paints the band geometry as a dark overlay and creates the
    // curved black silhouette that does not align with the Cylinder screen.
    float alpha = min(amount, 1.0);
    output_color = vec4(color * alpha, alpha);
}

// Veil reads the exact screen border with a single tap: no blur. uv is in the
// bottom-left convention (y = 0 bottom).
vec3 veil_edge_color(vec2 uv) {
    if (state.veil.w <= 0.5) {
        // No live screen image: the reduced Glow copy.
        return textureLod(glow_texture, uv, 0.0).rgb;
    }
    // The live screen image is top-left based. Apply the screen's own content
    // fit (veil.z) and crop (shell = x, y, width, height), then stay on texel
    // centres so the border row is returned unmixed.
    vec2 media = vec2(uv.x, 1.0 - uv.y);
    float fit = state.veil.z;
    if (fit > 1.0001) {
        media.x = 0.5 + (media.x - 0.5) * fit;
    } else if (fit > 0.0 && fit < 0.9999) {
        media.y = 0.5 + (media.y - 0.5) / fit;
    }
    vec2 half_texel = 0.5 / vec2(textureSize(glow_texture, 0));
    vec2 source_uv = clamp(
        state.shell.xy + clamp(media, vec2(0.0), vec2(1.0)) * state.shell.zw,
        state.shell.xy + half_texel,
        state.shell.xy + state.shell.zw - half_texel
    );
    return textureLod(glow_texture, source_uv, 0.0).rgb;
}

void veil_glow() {
    float depth = clamp(effect_uv.x, 0.0, 1.0);
    vec3 source = veil_edge_color(veil_sight_uv());
    float falloff = pow(max(1.0 - smoothstep(0.0, 1.0, depth), 0.0), 0.58);
    float alpha = falloff * state.veil.y * state.veil.x * state.glow.z;
    if (alpha <= 0.002) discard;
    alpha = min(alpha, 1.0);
    // The ONE / ONE_MINUS_SRC_ALPHA pipeline expects premultiplied alpha.
    output_color = vec4(source * alpha, alpha);
}

void surround_glow() {
    float radial_distance = clamp(effect_uv.x, 0.0, 1.0);
    float edge_field = exp2(-5.0 * radial_distance)
        * (1.0 - smoothstep(0.88, 1.0, radial_distance));
    float amount = edge_field * state.glow.x * state.glow.w * state.veil.y;
    if (amount <= 0.002) discard;
    // Let dark trim borrow a little colour from the same region just inside
    // the image. The curve lifts dim light without colouring a black source.
    vec3 shell_color = sample_region_average(mix(texture_uv, vec2(0.5), 0.16));
    shell_color = mix(shell_color, sqrt(max(shell_color, vec3(0.0))), 0.30);
    float alpha = min(amount, 1.0);
    output_color = vec4(shell_color * alpha, alpha);
}

void main() {
    int mode = int(round(state.head_mode.w));
    if (mode == 1) {
        screen_glow();
    } else if (mode == 2) {
        veil_glow();
    } else {
        surround_glow();
    }
}
