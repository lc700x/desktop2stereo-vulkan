// Let the image dissolve into its own low-frequency colour, not a black matte.
vec4 screen_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 band, vec3 sharp_color
) {
    vec2 distance_to_edge = min(uv, vec2(1.0) - uv) / band;
    float t = min(distance_to_edge.x, distance_to_edge.y);
    if (t >= 1.0) return vec4(sharp_color, 1.0);

    if (t <= 0.0) return vec4(sharp_color, 0.0);

    // Blur at the original image coordinate. Shifting taps inward repeated
    // features around the edges (for example, a second copy of the taskbar).
    vec2 half_texel = 0.5 / vec2(textureSize(image, 0));
    vec2 first = crop.xy + half_texel;
    vec2 last = max(first, crop.xy + crop.zw - half_texel);
    vec2 center = crop.xy + uv * crop.zw;
    vec2 spread = min(band * crop.zw * 0.16, 6.0 * half_texel);
    vec3 blurred = textureLod(image, clamp(center, first, last), 0.0).rgb * 0.50;
    blurred += textureLod(image, clamp(center + spread, first, last), 0.0).rgb * 0.125;
    blurred += textureLod(image, clamp(center - spread, first, last), 0.0).rgb * 0.125;
    blurred += textureLod(image, clamp(center + vec2(spread.x, -spread.y), first, last), 0.0).rgb * 0.125;
    blurred += textureLod(image, clamp(center + vec2(-spread.x, spread.y), first, last), 0.0).rgb * 0.125;

    float core = smoothstep(0.10, 1.0, t);
    float luminance = dot(blurred, vec3(0.2126, 0.7152, 0.0722));
    // A dark source releases the background sooner instead of tinting it black.
    float opacity = smoothstep(0.0, 1.0, t) *
        mix(mix(0.42, 1.0, smoothstep(0.01, 0.30, luminance)), 1.0, core);
    return vec4(mix(blurred, sharp_color, core), opacity);
}

vec4 screen_quad_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 image_size, float width_px, vec3 sharp_color
) {
    vec2 size = max(image_size * crop.zw, vec2(1.0));
    float width = clamp(width_px, 1.0, max(1.0, 0.12 * min(size.x, size.y)));
    return screen_light_curtain(image, (uv - crop.xy) / crop.zw, crop, vec2(width) / size, sharp_color);
}
