// The picture fades to transparent over a rounded rectangle, without blur, so
// the light behind it shows through. `band` is the feather width in uv, the
// same number of pixels on both axes; the corner radius is 0.4 of it.
vec4 screen_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 band, vec3 sharp_color
) {
    vec2 half_size = 0.5 / band;
    float radius = min(0.4, min(half_size.x, half_size.y));
    vec2 q = abs(uv - 0.5) / band - (half_size - radius);
    float depth = radius - length(max(q, vec2(0.0))) - min(max(q.x, q.y), 0.0);
    // The compositor blends in linear light, where an even alpha ramp looks
    // bright almost to the edge. Raise it so the fade reads over the full band.
    return vec4(sharp_color, pow(smoothstep(0.0, 1.0, depth), 2.2));
}

vec4 screen_quad_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 image_size, float width_px, vec3 sharp_color
) {
    vec2 size = max(image_size * crop.zw, vec2(1.0));
    float width = clamp(width_px, 1.0, max(1.0, 0.15 * min(size.x, size.y)));
    return screen_light_curtain(image, (uv - crop.xy) / crop.zw, crop, vec2(width) / size, sharp_color);
}
