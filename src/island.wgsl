// The shape and the look of the island and the sea around it. Shared by the normal view
// (island_ground.wgsl) and the ray tracer (ray_tracer.wgsl). Needs soil.wgsl, night_sky.wgsl,
// frame.wgsl, noise.wgsl and pbr.wgsl.

// Height of the sea. The middle of the island is at 0. Must match island.rs, like the next two
// functions.
const SEA_LEVEL = -0.06;

// The distance from the middle, but changed a little, so that the island isn't perfectly round.
fn from_middle(place: vec2f) -> f32 {
    let angle = atan2(place.y, place.x);
    return length(place) + 0.07 * sin(3.0 * angle + 1.0) + 0.05 * sin(5.0 * angle + 4.0);
}

// Flat in the middle, then falling more and more steeply. That continues below the sea.
fn island_height(place: vec2f) -> f32 {
    let beach = max(from_middle(place) - 1.5, 0.0);
    return -0.08 * beach * beach;
}

// How much of the ground is covered by grass, from 0 to 1. There is none on the beach, and none
// in a clearing in the middle. Must match island.rs.
fn grass_part(place: vec2f) -> f32 {
    let distance = from_middle(place);
    return smoothstep(0.3, 0.55, distance) * (1.0 - smoothstep(1.1, 1.4, distance));
}

// What can be seen from above: the island or the sea.
fn surface_height(place: vec2f) -> f32 {
    return max(island_height(place), SEA_LEVEL);
}

// Which way the island faces. The waves are only painted on, so the sea faces up.
fn surface_normal(place: vec2f) -> vec3f {
    if island_height(place) <= SEA_LEVEL {
        return vec3f(0.0, 1.0, 0.0);
    }
    let gap = 0.002;
    let height = island_height(place);
    let slope_x = (island_height(place + vec2f(gap, 0.0)) - height) / gap;
    let slope_z = (island_height(place + vec2f(0.0, gap)) - height) / gap;
    return normalize(vec3f(-slope_x, 1.0, -slope_z));
}

// The distance to the island or the sea. `direction` must have length 1.
fn distance_to_island(origin: vec3f, direction: vec3f) -> f32 {
    if direction.y >= 0.0 {
        return 1e30;
    }
    // The surface is between these two heights. The camera is always above them.
    var near = max(-origin.y / direction.y, 0.0);
    let far = (SEA_LEVEL - origin.y) / direction.y;
    let step = (far - near) / 8.0;
    for (var i = 0; i < 8; i++) {
        let next = near + step;
        if is_below_island(origin + direction * next) {
            // The surface is between `near` and `next`. Halve the gap until it is tiny.
            var low = near;
            var high = next;
            for (var j = 0; j < 12; j++) {
                let middle = (low + high) * 0.5;
                if is_below_island(origin + direction * middle) {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            return high;
        }
        near = next;
    }
    return far;
}

fn is_below_island(place: vec3f) -> bool {
    return place.y < island_height(place.xz);
}

// The color of a place on the island or the sea as the camera sees it. `pixel` is how many meters
// of it one pixel covers. `sunlight` is how much of the light reaches it, from 0 to 1.
fn light_island(position: vec3f, pixel: f32, sunlight: f32) -> vec3f {
    let place = position.xz;
    // The waves run up the beach and back again.
    let wave = sin(frame.time * 0.9) + 2.0 * noise(place / 0.25 + frame.time * 0.2) - 1.0;
    let depth = SEA_LEVEL + 0.006 * wave - island_height(place);
    let sand = light_sand(position, pixel, sunlight, smoothstep(-0.025, 0.0, depth));
    if depth <= 0.0 {
        return sand;
    }

    let light = light_at(position);
    let v = normalize(frame.camera_position.xyz - position);
    let n = wave_normal(place, pixel);
    // Water swallows red light first, so the sand below looks more and more blue. Deep down
    // nothing is left of it.
    var color = vec3f(0.002, 0.008, 0.014);
    color += sand * exp(-depth * vec3f(14.0, 7.0, 5.0));

    // Like all surfaces, water becomes a mirror when seen from the side.
    let mirrored = fresnel_schlick(saturate(dot(n, v)), vec3f(0.02));
    var up = reflect(-v, n);
    up.y = abs(up.y);
    color = mix(color, night_sky(up, false), mirrored);
    // The fire glitters on the waves. Waves that are too small to see make the water rougher.
    var surface = make_surface(vec3f(0.0), 0.0, mix(0.13, 0.3, smoothstep(0.0, 0.05, pixel)));
    surface.f0 = vec3f(0.02);
    color += reflect_light(surface, n, v, light.direction) * light.color * sunlight;

    // Foam where the sea meets the sand. It gets holes further out.
    let holes = 0.6 * noise(place / 0.07 + frame.time * 0.15)
        + 0.4 * visible(0.018, pixel, noise(place / 0.018 - frame.time * 0.2));
    let foam = smoothstep(0.0, 0.35, 1.0 - depth / 0.022 - holes);
    let white = 0.6 * (light.color * saturate(light.direction.y) * sunlight / PI
        + ambient_light(vec3f(0.0, 1.0, 0.0)));
    color = mix(color, white, foam * 0.7);
    // A soft edge, or it would look like stairs.
    color = mix(sand, color, smoothstep(0.0, 0.002, depth));

    // Far away, the sea fades into the sky.
    let far = 1.0 - exp(-distance(position, frame.camera_position.xyz) / 60.0);
    return mix(color, night_sky(normalize(-v * vec3f(1.0, 0.0, 1.0)), false), far);
}

// Dry sand, darker where it is `wet`, and soil between the blades of grass.
fn light_sand(position: vec3f, pixel: f32, sunlight: f32, wet: f32) -> vec3f {
    let place = position.xz;
    // The slope of the bumps, like in soil.wgsl.
    let gap = max(pixel, 0.001);
    let height = sand_bumps(place, pixel);
    let slope_x = (sand_bumps(place + vec2f(gap, 0.0), pixel) - height) / gap;
    let slope_z = (sand_bumps(place + vec2f(0.0, gap), pixel) - height) / gap;
    let n = normalize(surface_normal(place) - vec3f(slope_x, 0.0, slope_z) * (1.0 - 0.8 * wet));

    let grains = visible(0.004, pixel, noise(place / 0.004));
    let stains = noise(place / 0.35);
    let sand = mix(vec3f(0.42, 0.31, 0.18), vec3f(0.62, 0.49, 0.31), 0.5 * grains + 0.5 * stains);
    let crumbs = visible(0.012, pixel, noise(place / 0.012));
    let soil = mix(vec3f(0.04, 0.03, 0.015), vec3f(0.13, 0.095, 0.05), crumbs);
    let covered = saturate(grass_part(place) * 1.5 - 0.3 * stains);
    let color = mix(sand, soil, covered) * (1.0 - 0.55 * wet);

    let light = light_at(position);
    let v = normalize(frame.camera_position.xyz - position);
    let surface = make_surface(color, 0.0, mix(1.0, 0.45, wet));
    let direct = reflect_light(surface, n, v, light.direction) * light.color * sunlight;
    // Less light from the sky gets past the grass. Shadows only know the fire.
    return direct + ambient_light(n) * surface.diffuse * mix(1.0, SKYLIGHT, covered);
}

// Height of the sand in meters: soft dunes, lumps and grains.
fn sand_bumps(place: vec2f, pixel: f32) -> f32 {
    return 0.02 * noise(place / 0.22)
        + 0.006 * visible(0.06, pixel, noise(place / 0.06))
        + 0.0012 * visible(0.008, pixel, noise(place / 0.008));
}

fn wave_normal(place: vec2f, pixel: f32) -> vec3f {
    let gap = max(pixel, 0.004);
    let height = waves(place, pixel);
    let slope_x = (waves(place + vec2f(gap, 0.0), pixel) - height) / gap;
    let slope_z = (waves(place + vec2f(0.0, gap), pixel) - height) / gap;
    return normalize(vec3f(-slope_x, 1.0, -slope_z));
}

// Height of the waves in meters. Each size of waves has its own direction and speed.
fn waves(place: vec2f, pixel: f32) -> f32 {
    let time = frame.time;
    return 0.03 * visible(0.6, pixel, noise((place + vec2f(0.12, 0.2) * time) / 0.6))
        + 0.011 * visible(0.2, pixel, noise((place + vec2f(-0.13, 0.08) * time) / 0.2))
        + 0.003 * visible(0.07, pixel, noise((place + vec2f(0.06, -0.09) * time) / 0.07));
}
