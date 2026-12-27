// The look of the soil. All detail is calculated from noise, so no textures are needed.
// Shared by the normal view (ground.wgsl) and the ray tracer (ray_tracer.wgsl). Needs
// frame.wgsl, noise.wgsl and pbr.wgsl.

// Length of each side, in meters. Must match `LAWN_SIZE` in grass.rs.
const LAWN_SIZE = 4.0;

// How much light from the sky gets past the grass. Shadows only know the sun.
const SKYLIGHT = 0.5;

// The color of a place on the ground as the camera sees it. `pixel` is how many meters of
// soil one pixel covers. `sunlight` is how much of the sun reaches it, from 0 to 1.
fn light_soil(position: vec3f, pixel: f32, sunlight: f32) -> vec3f {
    let place = position.xz;

    // The slope of the bumps, from the height at two places right next to this one.
    let gap = max(pixel, 0.0005);
    let height = bumps(place, pixel);
    let slope_x = (bumps(place + vec2f(gap, 0.0), pixel) - height) / gap;
    let slope_z = (bumps(place + vec2f(0.0, gap), pixel) - height) / gap;
    let n = normalize(vec3f(-slope_x, 1.0, -slope_z));

    // Lighter crumbs on darker soil, with patches of moss.
    let crumbs = visible(0.012, pixel, noise(place / 0.012));
    let lumps = visible(0.05, pixel, noise(place / 0.05));
    let moss = smoothstep(0.5, 0.9, noise(place / 0.3));
    let soil = mix(vec3f(0.03, 0.018, 0.01), vec3f(0.13, 0.085, 0.05), crumbs * lumps);
    let color = mix(soil, vec3f(0.04, 0.06, 0.015), moss * 0.7);

    let v = normalize(frame.camera_position.xyz - position);
    let surface = make_surface(color, 0.0, 1.0);
    let direct = reflect_light(surface, n, v, frame.to_light.xyz) * frame.light_color.rgb
        * sunlight;
    let ambient = ambient_light(n) * surface.diffuse;
    return direct + ambient * SKYLIGHT;
}

// Height of the soil in meters: big lumps with smaller ones on top.
fn bumps(place: vec2f, pixel: f32) -> f32 {
    return 0.012 * visible(0.05, pixel, noise(place / 0.05))
        + 0.004 * visible(0.012, pixel, noise(place / 0.012))
        + 0.0015 * visible(0.004, pixel, noise(place / 0.004));
}

// Fades noise to its average when its details get smaller than a pixel. Otherwise
// each pixel would show a random detail, which flickers. Mipmaps do the same job for
// textures.
fn visible(detail_size: f32, pixel: f32, value: f32) -> f32 {
    return mix(value, 0.5, smoothstep(0.25, 1.0, pixel / detail_size));
}
