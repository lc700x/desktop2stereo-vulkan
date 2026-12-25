// Spatial-video style edge: the picture blurs progressively and dissolves into
// whatever is behind it, never into a black matte. `band` is the feather width
// in uv, the same number of pixels on both axes.

// Distance inwards from a rounded rectangle, in band widths.
float feather_depth(vec2 uv, vec2 band) {
    vec2 half_size = 0.5 / band;
    float radius = min(2.0, min(half_size.x, half_size.y));
    vec2 q = abs(uv - 0.5) / band - (half_size - radius);
    return radius - length(max(q, vec2(0.0))) - min(max(q.x, q.y), 0.0);
}

// Cubic B-spline read of one mip level. texelFetch, because the sampler caps the
// LOD; the smooth kernel hides the coarse texel grid.
vec3 feather_level(sampler2D image, vec2 uv, vec4 crop, int level) {
    ivec2 size = textureSize(image, level);
    ivec2 first = clamp(ivec2(ceil(crop.xy * vec2(size) - 0.001)), ivec2(0), size - 1);
    ivec2 last = clamp(ivec2(floor((crop.xy + crop.zw) * vec2(size) + 0.001)) - 1, first, size - 1);
    vec2 position = uv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(position));
    vec2 f = position - vec2(base);
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 weights[4] = vec2[](
        (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0,
        (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0,
        (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0,
        f3 / 6.0
    );
    vec3 total = vec3(0.0);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            ivec2 texel = clamp(base + ivec2(x - 1, y - 1), first, last);
            total += texelFetch(image, texel, level).rgb * weights[x].x * weights[y].y;
        }
    }
    return total;
}

vec4 screen_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 band, vec3 sharp_color
) {
    float depth = feather_depth(uv, band);
    if (depth >= 1.0) return vec4(sharp_color, 1.0);

    // Smootherstep alpha: no slope step where the fade starts or ends.
    float ramp = clamp(depth / 0.85, 0.0, 1.0);
    float alpha = ramp * ramp * ramp * (ramp * (ramp * 6.0 - 15.0) + 10.0);

    // Blur grows towards the edge. Without mips it stays at level zero.
    vec2 band_texels = band * crop.zw * vec2(textureSize(image, 0));
    float max_lod = log2(max(max(band_texels.x, band_texels.y) / 6.0, 1.0));
    float lod = max_lod * (1.0 - smoothstep(0.0, 1.0, max(depth, 0.0)));
    float level = clamp(lod, 0.0, float(textureQueryLevels(image) - 1));
    int low = int(floor(level));
    vec2 position = crop.xy + uv * crop.zw;
    vec3 blurred = feather_level(image, position, crop, low);
    float blend = level - float(low);
    if (blend > 0.0) {
        blurred = mix(blurred, feather_level(image, position, crop, low + 1), blend);
    }
    return vec4(mix(sharp_color, blurred, clamp(lod, 0.0, 1.0)), alpha);
}

vec4 screen_quad_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 image_size, float width_px, vec3 sharp_color
) {
    vec2 size = max(image_size * crop.zw, vec2(1.0));
    float width = clamp(width_px, 1.0, max(1.0, 0.2 * min(size.x, size.y)));
    return screen_light_curtain(image, (uv - crop.xy) / crop.zw, crop, vec2(width) / size, sharp_color);
}
