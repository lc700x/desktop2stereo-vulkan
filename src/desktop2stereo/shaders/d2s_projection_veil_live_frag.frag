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

// The same block the vertex stage fills. The pipeline layout already hands it to
// both stages, so a fragment can work out where the picture is without another
// binding: the screen's own frame, and the half width, half height and half
// angle that say how far it is wrapped
layout(push_constant) uniform ScreenParams {
    mat4 view_projection;
    vec4 center;
    vec4 right;
    vec4 up;
    vec4 size_curve;
} screen;

layout(location = 0) in vec2 texture_uv;
layout(location = 1) in vec2 effect_uv;
// This point of the wall in the room, so the fragment knows which line of sight
// it sits on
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

vec3 screen_forward() {
    return normalize(cross(screen.right.xyz, screen.up.xyz));
}

// The point of the picture this line of sight lands on, as the picture's own uv.
//
// The picture sits on a cylinder of radius half_width / half_angle, its middle
// on the screen plane and the eye inside it. Shooting the ray at that cylinder
// and taking the angle where it lands is what the wall has to show: a pixel just
// past the picture's edge then carries the colour of the direction that leaves
// the picture there, whatever the wall's own shape is doing.
//
// The far root is the one in front, because the eye is inside the cylinder and
// the near root is behind it. A ray that grazes the cylinder lands a long way
// round it, so the angle saturates towards the picture's edge and the edge
// column arrives as one smooth band rather than a run of stripes. Clamping the
// result to the picture's uv is what puts it on that edge.
vec2 sight_uv(vec3 world) {
    vec3 forward = screen_forward();
    vec3 origin = state.head_mode.xyz - screen.center.xyz;
    vec3 ray = world - state.head_mode.xyz;
    float dx = dot(ray, screen.right.xyz);
    float dy = dot(ray, screen.up.xyz);
    float dz = dot(ray, forward);
    float ox = dot(origin, screen.right.xyz);
    float oy = dot(origin, screen.up.xyz);
    float oz = dot(origin, forward);
    float half_width = max(screen.size_curve.x, 0.00001);
    float half_height = max(screen.size_curve.y, 0.00001);
    float half_angle = screen.size_curve.z;
    float along;
    float across;
    if (half_angle <= 0.00001) {
        // A flat picture: the ray meets the plane it lies on
        along = abs(dz) > 0.000001 ? -oz / dz : 0.0;
        across = ox + dx * along;
        return vec2(0.5 + across / (half_width * 2.0),
                    0.5 + (oy + dy * along) / (half_height * 2.0));
    }
    float radius = half_width / half_angle;
    float center_z = oz - radius;
    float a = dx * dx + dz * dz;
    float b = 2.0 * (ox * dx + center_z * dz);
    float c = ox * ox + center_z * center_z - radius * radius;
    float disc = max(b * b - 4.0 * a * c, 0.0);
    along = a > 0.000000001 ? (-b + sqrt(disc)) / (2.0 * a) : 0.0;
    float hit_x = ox + dx * along;
    float hit_z = center_z + dz * along;
    // The picture's middle sits at -radius from the axis, so the angle is
    // measured off -z: 0 in the middle, +-half_angle at the two edges
    across = 0.5 + atan(hit_x, -hit_z) / (2.0 * half_angle);
    return vec2(across, 0.5 + (oy + dy * along) / (half_height * 2.0));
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
    float inner = min(screen_half.x, screen_half.y) * 0.075;
    bool inside = signed_distance <= 0.0;
    if (inside) {
        if (inner <= 0.0 || signed_distance < -inner) discard;
    }
    float edge_position = inside ? signed_distance + inner : signed_distance;
    float glow_inverse_range = max(glow_size.x, glow_size.y) / max(range, 0.0001);
    float edge_t = clamp(edge_position * glow_inverse_range, 0.0, 1.0);
    float amount = pow(max(1.0 - smoothstep(0.0, 1.0, edge_t), 0.0), 0.58);
    if (inside) {
        float density = smoothstep(0.0, max(inner, 0.000001), signed_distance + inner);
        density = density * density * (3.0 - 2.0 * density);
        amount *= density;
    }
    amount *= state.glow.x * state.glow.z * state.veil.y;
    if (amount <= 0.001) discard;
    vec2 raw = (texture_uv - (vec2(0.5) - screen_half)) /
        max(screen_half * 2.0, vec2(0.00001));
    vec2 content_uv = raw;
    vec2 direction = normalize(content_uv - vec2(0.5) + vec2(0.00001, 0.0));
    vec2 denominator = max(abs(direction), vec2(0.00001));
    float edge_scale = min(0.5 / denominator.x, 0.5 / denominator.y);
    vec2 edge_uv = clamp(vec2(0.5) + direction * edge_scale, vec2(0.0), vec2(1.0));
    float blur = smoothstep(0.0, 1.0, edge_t);
    vec2 light_uv = edge_uv - direction * mix(0.015, 0.060, blur);
    vec3 local_color = textureLod(
        glow_texture, clamp(light_uv, vec2(0.0), vec2(1.0)), 0.0
    ).rgb;
    vec3 edge_color = textureLod(glow_texture, edge_uv, 0.0).rgb;
    vec3 color = mix(local_color, edge_color, blur * 0.5);
    output_color = vec4(color * min(amount, 1.0), 1.0);
}

void veil_glow() {
    vec2 uv = clamp(texture_uv, vec2(0.0), vec2(1.0));
    float depth = clamp(effect_uv.x, 0.0, 1.0);
    float thickness = 3.0;
    float beam = exp(-depth / 0.34);
    beam = pow(max(beam, 0.0), 1.0 / thickness);
    float inset = 0.02;
    float edge_distance = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    float edge = 1.0 - smoothstep(inset, inset * 4.0, edge_distance);
    // Which wall this is. The sides hold u at 0 or 1 along their whole length,
    // the ceiling holds v at 1 and the floor v at 0, so a fragment can tell them
    // apart without another attribute
    bool side_wall = uv.x <= 0.0001 || uv.x >= 0.9999;
    bool ceiling = !side_wall && uv.y >= 0.9999;
    // Read by line of sight, the ceiling and the sides carry what the eye sees
    // looking up and out, which is what makes the top read as a cone over the
    // viewer. The floor keeps the picture's edge stretched along it, which is
    // what makes it read as a flat plane running out from under the picture
    // instead of a second cone. state.reserved.y is the runtime's switch
    vec2 sample_uv = uv;
    if (state.reserved.y > 0.5 && (ceiling || side_wall)) {
        sample_uv = clamp(sight_uv(world_position), vec2(0.0), vec2(1.0));
    }
    // Live-source Veil: sample the per-eye screen texture the screen quad just
    // drew (top-left row order) instead of the 320x180 Glow reduction, which
    // d2s_glow_source.comp mirrors into the Filament bottom-left convention.
    // Flipping V here keeps the same frame and full resolution.
    sample_uv = vec2(sample_uv.x, 1.0 - sample_uv.y);
    // The picture's crop, in source uv: the screen shows only this rectangle, so
    // the walls must take only this rectangle too. Without it, a cropped picture
    // would have walls carrying the whole frame, which is why this path used to
    // be dropped the moment a crop was set
    sample_uv = vec2(
        state.veil.z + sample_uv.x * state.reserved.z,
        state.veil.w + sample_uv.y * state.reserved.w
    );
    vec3 source = textureLod(glow_texture, sample_uv, 0.0).rgb;
    float alpha = edge * beam * state.veil.y * state.veil.x * state.glow.z;
    if (alpha <= 0.002) discard;
    alpha = min(alpha, 1.0);
    output_color = vec4(source * alpha, 1.0);
}

void surround_glow() {
    float radial_distance = clamp(effect_uv.x, 0.0, 1.0);
    float edge_field = exp2(-5.0 * radial_distance)
        * (1.0 - smoothstep(0.88, 1.0, radial_distance));
    float amount = edge_field * state.glow.x * state.glow.w * state.veil.y;
    if (amount <= 0.002) discard;
    vec3 shell_color = sample_region_average(texture_uv);
    output_color = vec4(shell_color * min(amount, 1.0), 1.0);
}

void main() {
    int mode = int(round(state.head_mode.w));
    if (mode == 1) {
        screen_glow();
    } else if (mode == 2 || mode == 4) {
        veil_glow();
    } else {
        surround_glow();
    }
}
