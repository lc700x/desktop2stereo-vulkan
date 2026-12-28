#version 450

layout(push_constant) uniform ScreenParams {
    mat4 view_projection;
    vec4 center;
    vec4 right;
    vec4 up;
    vec4 size_curve;
    vec4 curve_info;
} screen;

layout(set = 0, binding = 1, std430) readonly buffer GlowState {
    vec4 head_mode;
    vec4 glow;
    vec4 geometry;
    vec4 veil;
    vec4 reserved;
    vec4 shell;
} state;

layout(location = 0) out vec2 texture_uv;
layout(location = 1) out vec2 effect_uv;
layout(location = 2) out vec3 world_position;

const int GLOW_SEGMENTS = 64;
const int GLOW_BAND_SEGMENTS = 48;
const int GLOW_BAND_MARGIN_STEPS = 24;
// Surround is a low-frequency blurred field. A 48 x 24 grid per edge keeps
// curvature smooth while reducing its geometry to one quarter of the legacy
// migration density.
const int GLOW_SHELL_SEGMENTS = 48;
const int SHELL_RADIAL_SEGMENTS = 24;
const int FLAT_DEPTH_STEPS = 8;
const int FLAT_EDGE_STEPS = 8;
// The curved Veil rim is an arc while the front plane is straight, so a
// single depth step makes the interpolated wall parameters kink along the
// quad diagonal. Eight depth steps keep every projected ray straight.
const int VEIL_CURVED_DEPTH_STEPS = 8;

vec3 screen_forward() {
    return normalize(cross(screen.right.xyz, screen.up.xyz));
}

vec3 screen_surface(float u, float v) {
    float half_width = screen.size_curve.x;
    float half_height = screen.size_curve.y;
    float local_x = (u - 0.5) * half_width * 2.0;
    float local_y = (v - 0.5) * 2.0 * half_height;
    float local_z = 0.0;
    if (screen.size_curve.z > 0.0) {
        if (screen.curve_info.x > 0.5) {
            float radius = half_height / screen.size_curve.z;
            float angle = mix(-screen.size_curve.z, screen.size_curve.z, v);
            local_y = radius * sin(angle);
            local_z = radius * (1.0 - cos(angle));
        } else {
            float radius = half_width / screen.size_curve.z;
            float angle = mix(-screen.size_curve.z, screen.size_curve.z, u);
            local_x = radius * sin(angle);
            local_z = radius * (1.0 - cos(angle));
        }
    }
    return screen.center.xyz
        + screen.right.xyz * local_x
        + screen.up.xyz * local_y
        + screen_forward() * local_z;
}

vec3 soft_edge_support_surface(vec2 uv) {
    if (state.reserved.x > 0.0) {
        // reserved.x is the feather as a fraction of the shorter dimension.
        // Let the existing light surface reach just inside that band.
        // Its colour UV stays on the light mesh; never duplicate the image.
        vec2 half_size = max(screen.size_curve.xy, vec2(0.00001));
        vec2 inset = 0.975 * state.reserved.x * min(half_size.x, half_size.y) / half_size;
        uv = mix(inset, vec2(1.0) - inset, uv);
    }
    return screen_surface(uv.x, uv.y);
}

vec3 extended_screen_surface(float local_x, float local_y) {
    float half_width = max(screen.size_curve.x, 0.00001);
    float half_height = max(screen.size_curve.y, 0.00001);
    float clamped_x = clamp(local_x, -half_width, half_width);
    float clamped_y = clamp(local_y, -half_height, half_height);
    float u = clamped_x / (half_width * 2.0) + 0.5;
    float v = clamped_y / (half_height * 2.0) + 0.5;
    vec3 result = screen_surface(u, v);
    if (screen.size_curve.z > 0.0 && screen.curve_info.x > 0.5) {
        float angle = mix(-screen.size_curve.z, screen.size_curve.z, v);
        vec3 tangent = screen.up.xyz * cos(angle) + screen_forward() * sin(angle);
        result += tangent * (local_y - clamped_y);
        result += screen.right.xyz * (local_x - clamped_x);
    } else {
        vec3 tangent = screen.right.xyz;
        if (screen.size_curve.z > 0.0) {
            float angle = mix(-screen.size_curve.z, screen.size_curve.z, u);
            tangent = screen.right.xyz * cos(angle) + screen_forward() * sin(angle);
        }
        result += tangent * (local_x - clamped_x);
        result += screen.up.xyz * (local_y - clamped_y);
    }
    return result;
}


vec3 glow_band_world(vec2 uv) {
    // The band UV bounds are defined over the full Glow mesh. Converting
    // them with the SBS extent puts the outer bands behind the opaque screen.
    vec2 local = (uv - vec2(0.5)) * state.geometry.xy;
    return extended_screen_surface(local.x, local.y);
}

float glow_range_meters() {
    float base_width = max(state.glow.y, 0.75);
    float screen_long = max(state.shell.z, 2.4);
    float distance_to_head = max(state.shell.w, 0.5);
    return base_width * (screen_long / 2.4)
        * (distance_to_head / 2.0) * 20.0;
}

void glow_band_range(
    int band,
    out float s0,
    out float s1,
    out float t0,
    out float t1,
    out int steps,
    out bool along_u,
    out float inner_flag
) {
    float screen_half_x = state.geometry.z / max(state.geometry.x, 0.00001);
    float screen_half_y = state.geometry.w / max(state.geometry.y, 0.00001);
    float u0 = 0.5 - screen_half_x;
    float u1 = 0.5 + screen_half_x;
    float v0 = 0.5 - screen_half_y;
    float v1 = 0.5 + screen_half_y;

    float range = glow_range_meters();
    float uv_glow_range = range / max(max(state.geometry.x, state.geometry.y), 0.00001);
    float uo0 = max(0.0, u0 - uv_glow_range);
    float uo1 = min(1.0, u1 + uv_glow_range);
    float vo0 = max(0.0, v0 - uv_glow_range);
    float vo1 = min(1.0, v1 + uv_glow_range);
    if (state.reserved.x > 0.0) {
        // Carry the outer Glow behind the soft image edge as one surface.
        vec2 inset = 1.9625 * state.reserved.x * min(state.geometry.z, state.geometry.w) / state.geometry.xy;
        u0 += inset.x;
        u1 -= inset.x;
        v0 += inset.y;
        v1 -= inset.y;
    }
    float inner_uv = min(screen_half_x, screen_half_y) * 0.075;
    float u0i = min(0.5, u0 + inner_uv);
    float u1i = max(0.5, u1 - inner_uv);
    float v0i = min(0.5, v0 + inner_uv);
    float v1i = max(0.5, v1 - inner_uv);

    inner_flag = band >= 8 ? 1.0 : 0.0;
    // Horizontal curves subdivide bands along u; vertical curves bend along v,
    // so their bands subdivide the t range instead. The top and bottom outer
    // bands (1 and 4) are the exception: they share their side edges with the
    // single-quad corners, and slicing those edges along t lets the chords part
    // once Soft Screen Edges moves the band into the arc (black corner cones).
    along_u = screen.curve_info.x > 0.5
        ? (band == 1 || band == 4)
        : (band < 6 || (band >= 8 && band < 10));
    steps = GLOW_BAND_SEGMENTS;
    if (band == 0 || band == 2 || band == 3 || band == 5) {
        steps = 1;
    }

    if (band == 0) {
        s0 = uo0; s1 = u0; t0 = vo0; t1 = v0;
    } else if (band == 1) {
        s0 = u0; s1 = u1; t0 = vo0; t1 = v0;
    } else if (band == 2) {
        s0 = u1; s1 = uo1; t0 = vo0; t1 = v0;
    } else if (band == 3) {
        s0 = uo0; s1 = u0; t0 = v1; t1 = vo1;
    } else if (band == 4) {
        s0 = u0; s1 = u1; t0 = v1; t1 = vo1;
    } else if (band == 5) {
        s0 = u1; s1 = uo1; t0 = v1; t1 = vo1;
    } else if (band == 6) {
        s0 = uo0; s1 = u0; t0 = v0; t1 = v1;
    } else if (band == 7) {
        s0 = u1; s1 = uo1; t0 = v0; t1 = v1;
    } else if (band == 8) {
        s0 = u0; s1 = u1; t0 = v0; t1 = v0i;
    } else if (band == 9) {
        s0 = u0; s1 = u1; t0 = v1i; t1 = v1;
    } else if (band == 10) {
        s0 = u0; s1 = u0i; t0 = v0i; t1 = v1i;
    } else {
        s0 = u1i; s1 = u1; t0 = v0i; t1 = v1i;
    }
}

vec3 veil_front(float u, float v) {
    vec3 local_head = state.head_mode.xyz - screen.center.xyz;
    float head_x = dot(local_head, screen.right.xyz);
    float head_y = dot(local_head, screen.up.xyz);
    float head_z = dot(local_head, screen_forward());
    float screen_distance = abs(head_z);
    float front_depth = max(max(head_z + 0.55, screen_distance + 0.35), 0.75);
    float front_half_width = max(screen.size_curve.x, abs(head_x) + 0.65);
    float front_half_height = max(screen.size_curve.y, abs(head_y) + 0.65);
    return screen.center.xyz
        + screen.right.xyz * ((u * 2.0 - 1.0) * front_half_width)
        + screen.up.xyz * ((v * 2.0 - 1.0) * front_half_height)
        + screen_forward() * front_depth;
}

void quad_corner(int vertex, out bool high_s, out bool high_t) {
    int corner = int[6](0, 1, 2, 1, 3, 2)[vertex % 6];
    high_s = (corner & 1) != 0;
    high_t = (corner & 2) != 0;
}

vec2 shell_edge_uv(int side, float along) {
    if (side == 0) return vec2(along, 1.0);
    if (side == 1) return vec2(1.0, 1.0 - along);
    if (side == 2) return vec2(1.0 - along, 0.0);
    return vec2(0.0, along);
}

vec3 spherical_interpolate(vec3 start, vec3 end, float amount) {
    float cosine = clamp(dot(start, end), -1.0, 1.0);
    float angle = acos(cosine);
    float sine = sin(angle);
    if (abs(sine) <= 0.00001) {
        return normalize(start * (1.0 - amount) + end * amount);
    }
    return normalize(
        start * (sin((1.0 - amount) * angle) / sine)
        + end * (sin(amount * angle) / sine)
    );
}

vec3 shell_surface(int side, float radial_t, float along, out vec2 source_uv) {
    source_uv = shell_edge_uv(side, along);
    vec3 source_position = soft_edge_support_surface(source_uv);
    vec3 shell_forward = screen.center.xyz - state.head_mode.xyz;
    if (length(shell_forward) <= 0.00001) {
        shell_forward = -screen_forward();
    } else {
        shell_forward = normalize(shell_forward);
    }
    vec3 shell_right = screen.right.xyz
        - shell_forward * dot(screen.right.xyz, shell_forward);
    if (length(shell_right) <= 0.00001) {
        shell_right = cross(shell_forward, screen.up.xyz);
    }
    shell_right = normalize(shell_right);
    vec3 shell_up = normalize(cross(shell_right, shell_forward));
    vec3 source_direction = source_position - state.head_mode.xyz;
    float source_distance = length(source_direction);
    if (source_distance <= 0.00001) {
        source_direction = shell_forward;
        source_distance = 0.0;
    } else {
        source_direction /= source_distance;
    }
    float rim_x = (source_uv.x - 0.5) * 2.0;
    float rim_y = (source_uv.y - 0.5) * 2.0;
    vec3 rim_direction = normalize(
        shell_right * rim_x + shell_up * rim_y + shell_forward * 0.02
    );
    vec3 direction = spherical_interpolate(source_direction, rim_direction, radial_t);
    float radius = max(state.shell.x, max(max(
        screen.size_curve.x * 2.0,
        screen.size_curve.y * 2.0
    ), 1.0) * 0.85);
    float height = max(state.shell.y, screen.size_curve.y * 2.0 * 1.8);
    float vertical_radius = max(height * 0.5, 1.0);
    float local_x = dot(direction, shell_right);
    float local_y = dot(direction, shell_up);
    float local_z = dot(direction, shell_forward);
    float inverse_distance_squared =
        local_x * local_x / (radius * radius)
        + local_y * local_y / (vertical_radius * vertical_radius)
        + local_z * local_z / (radius * radius);
    float intersection_distance = inversesqrt(max(inverse_distance_squared, 0.00000001));
    vec3 shell_target = state.head_mode.xyz + direction * intersection_distance;
    float shell_distance = length(shell_target - state.head_mode.xyz);
    float surface_distance = mix(source_distance, shell_distance, radial_t);
    return radial_t <= 0.0
        ? source_position
        : state.head_mode.xyz + direction * surface_distance;
}

void main() {
    int mode = int(round(state.head_mode.w));
    vec3 position = vec3(0.0);
    texture_uv = vec2(0.0);
    effect_uv = vec2(0.0);
    if (mode == 1) {
        int quad = gl_VertexIndex / 6;
        bool high_s;
        bool high_t;
        quad_corner(gl_VertexIndex, high_s, high_t);
        float screen_half_x = state.geometry.z / max(state.geometry.x, 0.00001);
        float screen_half_y = state.geometry.w / max(state.geometry.y, 0.00001);
        float u0 = 0.5 - screen_half_x;
        float u1 = 0.5 + screen_half_x;
        float v0 = 0.5 - screen_half_y;
        float v1 = 0.5 + screen_half_y;
        if (state.reserved.x > 0.0) {
            vec2 inset = 1.9625 * state.reserved.x * min(state.geometry.z, state.geometry.w) / state.geometry.xy;
            u0 += inset.x;
            u1 -= inset.x;
            v0 += inset.y;
            v1 -= inset.y;
        }
        float inner_uv = min(screen_half_x, screen_half_y) * 0.075;
        float u0i = min(0.5, u0 + inner_uv);
        float u1i = max(0.5, u1 - inner_uv);
        float v0i = min(0.5, v0 + inner_uv);
        float v1i = max(0.5, v1 - inner_uv);

        if (screen.size_curve.z <= 0.0) {
            float u;
            float v;
            float inner_flag;
            if (quad == 0) {
                u = high_s ? 1.0 : 0.0; v = high_t ? v0 : 0.0;
                inner_flag = 0.0;
            } else if (quad == 1) {
                u = high_s ? 1.0 : 0.0; v = high_t ? 1.0 : v1;
                inner_flag = 0.0;
            } else if (quad == 2) {
                u = high_s ? u0 : 0.0; v = high_t ? v1 : v0;
                inner_flag = 0.0;
            } else if (quad == 3) {
                u = high_s ? 1.0 : u1; v = high_t ? v1 : v0;
                inner_flag = 0.0;
            } else if (quad == 4) {
                u = high_s ? u1 : u0; v = high_t ? v0i : v0;
                inner_flag = 1.0;
            } else if (quad == 5) {
                u = high_s ? u1 : u0; v = high_t ? v1 : v1i;
                inner_flag = 1.0;
            } else if (quad == 6) {
                u = high_s ? u0i : u0; v = high_t ? v1i : v0i;
                inner_flag = 1.0;
            } else {
                u = high_s ? u1 : u1i; v = high_t ? v1i : v0i;
                inner_flag = 1.0;
            }
            position = glow_band_world(vec2(u, v));
            texture_uv = vec2(u, v);
            effect_uv = vec2(inner_flag, 0.0);
        } else {
            int ends[12] = int[12](1, 49, 50, 51, 99, 100, 148, 196, 244, 292, 340, 388);
            int band = 11;
            int within = quad;
            int previous = 0;
            for (int index = 0; index < 12; ++index) {
                if (quad < ends[index]) {
                    band = index;
                    within = quad - previous;
                    break;
                }
                previous = ends[index];
            }
            float s0;
            float s1;
            float t0;
            float t1;
            int steps;
            bool along_u;
            float inner_flag;
            glow_band_range(
                band, s0, s1, t0, t1, steps, along_u, inner_flag
            );
            float amount0 = float(within) / float(max(steps, 1));
            float amount1 = float(within + 1) / float(max(steps, 1));
            float sub_s0 = s0;
            float sub_s1 = s1;
            float sub_t0 = t0;
            float sub_t1 = t1;
            if (along_u) {
                sub_s0 = mix(s0, s1, amount0);
                sub_s1 = mix(s0, s1, amount1);
            } else {
                sub_t0 = mix(t0, t1, amount0);
                sub_t1 = mix(t0, t1, amount1);
            }
            float u = high_s ? sub_s1 : sub_s0;
            float v = high_t ? sub_t1 : sub_t0;
            position = glow_band_world(vec2(u, v));
            texture_uv = vec2(u, v);
            effect_uv = vec2(inner_flag, 0.0);
        }
    } else if (mode == 2) {
        int quad = gl_VertexIndex / 6;
        bool high_s;
        bool high_t;
        quad_corner(gl_VertexIndex, high_s, high_t);
        float u;
        float v;
        float depth;
        if (screen.size_curve.z <= 0.0) {
            int side = quad / (FLAT_DEPTH_STEPS * FLAT_EDGE_STEPS);
            int within = quad % (FLAT_DEPTH_STEPS * FLAT_EDGE_STEPS);
            int depth_step = within / FLAT_EDGE_STEPS;
            int edge_step = within % FLAT_EDGE_STEPS;
            float edge_t = (float(edge_step) + (high_s ? 1.0 : 0.0))
                / float(FLAT_EDGE_STEPS);
            depth = (float(depth_step) + (high_t ? 1.0 : 0.0))
                / float(FLAT_DEPTH_STEPS);
            vec2 a = vec2[4](
                vec2(0.0, 0.0), vec2(1.0, 0.0),
                vec2(1.0, 1.0), vec2(0.0, 1.0)
            )[side];
            vec2 b = vec2[4](
                vec2(1.0, 0.0), vec2(1.0, 1.0),
                vec2(0.0, 1.0), vec2(0.0, 0.0)
            )[side];
            vec2 uv = mix(a, b, edge_t);
            u = uv.x;
            v = uv.y;
        } else if (screen.curve_info.x > 0.5) {
            // Vertical curve: the left/right walls follow the arc (64 rim
            // segments x 8 depth steps) while top/bottom stay single quads.
            int wall_quads = GLOW_SEGMENTS * VEIL_CURVED_DEPTH_STEPS;
            if (quad < wall_quads * 2) {
                bool right_wall = quad >= wall_quads;
                int within = right_wall ? quad - wall_quads : quad;
                int segment = within / VEIL_CURVED_DEPTH_STEPS;
                int depth_step = within % VEIL_CURVED_DEPTH_STEPS;
                v = (float(segment) + (high_s ? 1.0 : 0.0))
                    / float(GLOW_SEGMENTS);
                u = right_wall ? 1.0 : 0.0;
                depth = (float(depth_step) + (high_t ? 1.0 : 0.0))
                    / float(VEIL_CURVED_DEPTH_STEPS);
            } else {
                bool top_wall = quad == wall_quads * 2 + 1;
                v = top_wall ? 1.0 : 0.0;
                u = high_s ? 1.0 : 0.0;
                depth = high_t ? 1.0 : 0.0;
            }
        } else {
            int wall_quads = GLOW_SEGMENTS * VEIL_CURVED_DEPTH_STEPS;
            if (quad < wall_quads * 2) {
                bool top_wall = quad >= wall_quads;
                int within = top_wall ? quad - wall_quads : quad;
                int segment = within / VEIL_CURVED_DEPTH_STEPS;
                int depth_step = within % VEIL_CURVED_DEPTH_STEPS;
                u = (float(segment) + (high_s ? 1.0 : 0.0))
                    / float(GLOW_SEGMENTS);
                v = top_wall ? 1.0 : 0.0;
                depth = (float(depth_step) + (high_t ? 1.0 : 0.0))
                    / float(VEIL_CURVED_DEPTH_STEPS);
            } else {
                bool right_wall = quad == wall_quads * 2 + 1;
                u = right_wall ? 1.0 : 0.0;
                v = high_s ? 1.0 : 0.0;
                depth = high_t ? 1.0 : 0.0;
            }
        }
        // Hard edges: reach just under the picture so no dark rim shows between
        // its antialiased border and the wall.
        vec3 rear;
        if (state.reserved.x > 0.0) {
            rear = soft_edge_support_surface(vec2(u, v));
        } else {
            vec2 half_size = max(screen.size_curve.xy, vec2(0.00001));
            vec2 overlap = 0.005 * min(half_size.x, half_size.y) / half_size;
            vec2 under = vec2(u, v) + (vec2(1.0) - 2.0 * vec2(u, v)) * overlap;
            rear = screen_surface(under.x, under.y);
        }
        vec3 front = veil_front(u, v);
        position = mix(rear, front, depth);
        texture_uv = vec2(u, v);
        effect_uv = vec2(depth, 0.0);
    } else {
        int quad = gl_VertexIndex / 6;
        bool high_segment;
        bool high_radial;
        quad_corner(gl_VertexIndex, high_segment, high_radial);
        int quads_per_side = SHELL_RADIAL_SEGMENTS * GLOW_SHELL_SEGMENTS;
        int side = quad / quads_per_side;
        int within = quad % quads_per_side;
        int radial = within / GLOW_SHELL_SEGMENTS;
        int segment = within % GLOW_SHELL_SEGMENTS;
        float radial_t = (float(radial) + (high_radial ? 1.0 : 0.0))
            / float(SHELL_RADIAL_SEGMENTS);
        float along = (float(segment) + (high_segment ? 1.0 : 0.0))
            / float(GLOW_SHELL_SEGMENTS);
        position = shell_surface(side, radial_t, along, texture_uv);
        effect_uv = vec2(radial_t, 0.0);
    }
    world_position = position;
    gl_Position = screen.view_projection * vec4(position, 1.0);
}
