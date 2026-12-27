// The look of the flames. Shared by the normal view (fire.wgsl) and the ray tracer
// (ray_tracer.wgsl). Needs frame.wgsl and noise.wgsl.

// How far the middle of the light is above the ground. Must match campfire.rs.
const LIGHT_HEIGHT = 0.32;
// The flames stay inside a box: this far to each side, and this high.
const FLAME_WIDTH = 0.32;
const FLAME_HEIGHT = 0.95;

// How bright the fire looks along a ray, from 0 to 1. Flames have no surface: they are glowing
// gas. So walk through them in small steps, and add up the glow. `direction` must have length 1.
// What is farther away than `limit` is hidden.
fn flame(origin: vec3f, direction: vec3f, limit: f32) -> vec3f {
    let to_light = frame.fire.xyz - origin;
    // Hot air and smoke around the fire shine a little as well.
    let closest = max(dot(to_light, direction), 0.0);
    let gap = distance(to_light, direction * closest);
    var glow = vec3f(0.0);
    if closest < limit {
        glow = vec3f(1.0, 0.36, 0.09) * 0.28 * exp(-gap * gap / 0.05);
    }

    // Where does the ray enter and leave the box?
    let start = origin - (frame.fire.xyz - vec3f(0.0, LIGHT_HEIGHT, 0.0));
    let inverse = 1.0 / select(direction, vec3f(1e-20), abs(direction) < vec3f(1e-20));
    let a = (vec3f(-FLAME_WIDTH, 0.0, -FLAME_WIDTH) - start) * inverse;
    let b = (vec3f(FLAME_WIDTH, FLAME_HEIGHT, FLAME_WIDTH) - start) * inverse;
    let enter = max(max(min(a.x, b.x), min(a.y, b.y)), max(min(a.z, b.z), 0.0));
    let leave = min(min(max(a.x, b.x), max(a.y, b.y)), min(max(a.z, b.z), limit));
    if enter < leave {
        const STEPS = 28;
        let step = (leave - enter) / f32(STEPS);
        for (var i = 0; i < STEPS; i++) {
            glow += flame_glow(start + direction * (enter + (f32(i) + 0.5) * step)) * step;
        }
    }
    // Never brighter than 1.
    return 1.0 - exp(-glow);
}

// How brightly a place in the flames glows, per meter. `place` is seen from the ground below them.
fn flame_glow(place: vec3f) -> vec3f {
    let height = place.y / FLAME_HEIGHT;
    let time = frame.time;
    // The higher, the more they sway.
    let sway = vec2f(
        noise(vec2f(time * 1.7 - height * 2.0, 3.0)),
        noise(vec2f(time * 1.5 - height * 2.0, 9.0)),
    ) - 0.5;
    let from_middle = length(place.xz - sway * 0.16 * height);
    let width = 0.2 * pow(saturate(1.0 - height), 0.6) * smoothstep(-0.12, 0.12, height);
    // Hot in the middle and at the bottom. The noise below adds 1.4 at most, so skip it where that
    // isn't enough.
    let shape = 1.1 - 1.1 * from_middle / max(width, 0.001) - height * 0.85;
    if shape <= -1.4 || from_middle > width * 1.6 {
        return vec3f(0.0);
    }
    // The flames rise, so the pattern moves up. Small parts are faster.
    let large = noise_3d(vec3f(place.x * 7.5, place.y * 5.5 - time * 4.2, place.z * 7.5));
    let small = noise_3d(vec3f(place.x * 24.0, place.y * 15.0 - time * 8.0, place.z * 24.0));
    let heat = saturate(shape + (large - 0.5) * 2.0 + (small - 0.5) * 0.8);
    // Dark red at the outside, yellow where it is hottest.
    let color = mix(vec3f(1.0, 0.13, 0.01), vec3f(1.0, 0.62, 0.2), smoothstep(0.1, 0.8, heat));
    let top = 1.0 - smoothstep(0.55, 0.95, height);
    return color * heat * 26.0 * top;
}

// Like `noise`, but in space.
fn noise_3d(position: vec3f) -> f32 {
    let layer = floor(position.z);
    let blend = smoothstep(0.0, 1.0, position.z - layer);
    // Each layer is a flat map of its own.
    return mix(
        noise(position.xy + layer * vec2f(37.0, 17.0)),
        noise(position.xy + (layer + 1.0) * vec2f(37.0, 17.0)),
        blend,
    );
}
