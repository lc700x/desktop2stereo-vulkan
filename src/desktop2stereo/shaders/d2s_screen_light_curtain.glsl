// The picture fades to transparent towards its edges, without blur, so the
// light behind it shows through. `band` is the feather width in uv, the same
// number of pixels on both axes.
vec4 screen_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 band, vec3 sharp_color
) {
    // One ramp per axis, multiplied: the corner rounds off by itself and has no
    // diagonal crease, which a distance to the nearest edge always has.
    vec2 ramp = smoothstep(vec2(0.0), vec2(1.0), min(uv, vec2(1.0) - uv) / band);
    // The compositor blends in linear light, where an even alpha ramp looks
    // bright almost to the edge. Raise it so the fade reads over the full band.
    return vec4(sharp_color, pow(ramp.x * ramp.y, 1.6));
}

vec4 screen_quad_light_curtain(
    sampler2D image, vec2 uv, vec4 crop, vec2 image_size, float width_px, vec3 sharp_color
) {
    vec2 size = max(image_size * crop.zw, vec2(1.0));
    float width = clamp(width_px, 1.0, max(1.0, 0.08 * min(size.x, size.y)));
    return screen_light_curtain(image, (uv - crop.xy) / crop.zw, crop, vec2(width) / size, sharp_color);
}
