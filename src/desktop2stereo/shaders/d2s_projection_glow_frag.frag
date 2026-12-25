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
layout(location = 3) flat in int veil_wall;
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

vec2 veil_inset() {
    if (state.reserved.x <= 0.5) {
        return vec2(0.0);
    }
    vec2 half_size = max(screen.size_curve.xy, vec2(0.00001));
    return 0.062 * min(half_size.x, half_size.y) / half_size;
}

// The side walls are planar trapezoids: a constant wall parameter is a
// straight 3D line, but the rasterizer only knows affine vertex attributes.
// Interpolating `v` directly across the two triangles bends every colour ray
// where it crosses the quad diagonal. Rebuild `v` from world position and the
// exact depth so each texture row stays one straight ray.
vec2 veil_side_uv(int wall, float depth) {
    vec2 inset = veil_inset();
    vec3 local = world_position - screen.center.xyz;
    vec3 local_head = state.head_mode.xyz - screen.center.xyz;
    float half_height = max(screen.size_curve.y, 0.00001);
    float head_y = dot(local_head, screen.up.xyz);
    float rear_half_height = (1.0 - 2.0 * inset.y) * half_height;
    float front_half_height = max(half_height, abs(head_y) + 0.65);
    float wall_half_height = mix(
        rear_half_height, front_half_height, depth
    );
    float wall_v = 0.5 + 0.5 * dot(local, screen.up.xyz)
        / max(wall_half_height, 0.00001);
    return clamp(vec2(wall == 4 ? 1.0 : 0.0, wall_v), vec2(0.0), vec2(1.0));
}

// Flat top/bottom walls are planar as well: their rear and front edge lines
// are parallel, so both the depth and the horizontal parameter are affine in
// world position. Rebuilding `u` there removes the same diagonal crease.
// With a vertical curve the rear edge sits behind the flat plane by the
// vertical arc sagitta, so depth is measured from that rear offset instead.
vec2 veil_flat_horizontal_uv(int wall, out float depth) {
    vec2 inset = veil_inset();
    vec3 forward = normalize(cross(screen.right.xyz, screen.up.xyz));
    vec3 local = world_position - screen.center.xyz;
    vec3 local_head = state.head_mode.xyz - screen.center.xyz;
    float head_x = dot(local_head, screen.right.xyz);
    float head_z = dot(local_head, forward);
    float screen_distance = abs(head_z);
    float front_depth = max(
        max(head_z + 0.55, screen_distance + 0.35), 0.75
    );
    float half_width = max(screen.size_curve.x, 0.00001);
    float rear_half_width = (1.0 - 2.0 * inset.x) * half_width;
    float front_half_width = max(half_width, abs(head_x) + 0.65);
    float rear_z = 0.0;
    if (screen.size_curve.z > 0.0 && screen.curve_info.x > 0.5) {
        float half_angle = screen.size_curve.z;
        float radius = max(screen.size_curve.y, 0.00001) / half_angle;
        float rear_v = wall == 2 ? 1.0 - inset.y : inset.y;
        float rear_angle = mix(-half_angle, half_angle, rear_v);
        rear_z = radius * (1.0 - cos(rear_angle));
    }
    depth = clamp(
        (dot(local, forward) - rear_z)
        / max(front_depth - rear_z, 0.00001),
        0.0, 1.0
    );
    float wall_half_width = mix(rear_half_width, front_half_width, depth);
    float wall_u = 0.5 + 0.5 * dot(local, screen.right.xyz)
        / max(wall_half_width, 0.00001);
    return clamp(vec2(wall_u, wall == 2 ? 1.0 : 0.0), vec2(0.0), vec2(1.0));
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
    bool soft_screen = state.reserved.x > 0.5;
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

// Veil reads the exact screen border in the producer's bottom-left convention
// (q.y = 0 bottom, q.y = 1 top). With Soft Screen Edges the support surface
// is inset by the same 0.062 band as soft_edge_support_surface, so the border
// sample moves to that inner edge instead of the outer texture border.
vec3 veil_edge_color(vec2 uv) {
    vec2 inset = vec2(0.0);
    if (state.reserved.x > 0.5) {
        vec2 half_size = max(state.geometry.zw, vec2(0.00001));
        inset = 0.062 * min(half_size.x, half_size.y) / half_size;
    }
    vec2 box_min = inset;
    vec2 box_max = vec2(1.0) - inset;
    vec2 edge_uv = clamp(mix(box_min, box_max, uv), box_min, box_max);
    vec2 direction = normalize(edge_uv - vec2(0.5) + vec2(0.00001, 0.0));
    // A one-texel local blur removes isolated sparks without averaging over
    // distant interior colours or dimming the border.
    vec2 texel = 1.0 / vec2(textureSize(glow_texture, 0));
    vec2 tangent = vec2(-direction.y, direction.x) * texel;
    vec2 inward = -direction * texel;
    vec3 color = textureLod(glow_texture, edge_uv, 0.0).rgb * 0.44;
    color += textureLod(
        glow_texture, clamp(edge_uv + tangent, box_min, box_max), 0.0
    ).rgb * 0.14;
    color += textureLod(
        glow_texture, clamp(edge_uv - tangent, box_min, box_max), 0.0
    ).rgb * 0.14;
    color += textureLod(
        glow_texture, clamp(edge_uv + inward, box_min, box_max), 0.0
    ).rgb * 0.28;
    return color;
}

void veil_glow() {
    float depth = clamp(effect_uv.x, 0.0, 1.0);
    vec2 uv = texture_uv;
    if (screen.curve_info.x > 0.5) {
        // Vertical curve: left/right walls are the 64x8 arc mesh, so their
        // interpolated texture_uv stays exact; top/bottom planar trapezoids
        // rebuild their horizontal parameter from world position.
        if (veil_wall == 1 || veil_wall == 2) {
            uv = veil_flat_horizontal_uv(veil_wall, depth);
        }
    } else if (veil_wall == 3 || veil_wall == 4) {
        uv = veil_side_uv(veil_wall, depth);
    } else if (
        (veil_wall == 1 || veil_wall == 2)
        && screen.size_curve.z <= 0.0
    ) {
        uv = veil_flat_horizontal_uv(veil_wall, depth);
    }
    uv = clamp(uv, vec2(0.0), vec2(1.0));
    vec3 source = veil_edge_color(uv);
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
