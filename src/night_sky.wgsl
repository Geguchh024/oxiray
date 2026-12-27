// The sky at night. Shared by everything that shows it or mirrors it. Needs noise.wgsl.

// Where the moon is, seen from the island.
const TO_MOON = vec3f(-0.4, 0.1, -0.9);
// How large it looks: the radius of its disk if it was 1 m away. Larger than the real one.
const MOON_RADIUS = 0.028;

// The color in this direction, which must have length 1. Mirrors on the waves leave out the stars,
// because they would only flicker there.
fn night_sky(direction: vec3f, stars: bool) -> vec3f {
    let height = saturate(direction.y);
    var color = mix(vec3f(0.02, 0.035, 0.07), vec3f(0.003, 0.006, 0.018), sqrt(height));

    let to_moon = normalize(TO_MOON);
    let from_moon = distance(direction, to_moon);
    color += vec3f(0.05, 0.065, 0.09) * exp(-from_moon * 7.0);
    let disk = 1.0 - smoothstep(MOON_RADIUS * 0.94, MOON_RADIUS, from_moon);
    // Darker plains on the moon.
    let spots = noise(direction.xy / MOON_RADIUS * 2.2 + 50.0);
    color = mix(color, vec3f(0.95, 0.93, 0.85) * mix(0.55, 1.0, spots), disk);

    if stars && direction.y > 0.0 && disk == 0.0 {
        color += star(direction) * smoothstep(0.0, 0.25, direction.y);
    }
    return color;
}

// Cuts the sky into small squares, with at most one star in each.
fn star(direction: vec3f) -> vec3f {
    // The sky as a flat map, seen from below. That hardly stretches the squares.
    let map = direction.xz / (1.0 + direction.y) * 45.0;
    let cell = vec2i(floor(map));
    let brightness = random(cell);
    if brightness < 0.8 {
        return vec3f(0.0);
    }
    let middle = 0.2 + 0.6 * vec2f(random(cell + 1000), random(cell + 2000));
    let near = 1.0 - smoothstep(0.02, 0.06, distance(fract(map), middle));
    let tint = mix(vec3f(1.0, 0.85, 0.7), vec3f(0.75, 0.85, 1.0), random(cell + 3000));
    return tint * near * pow((brightness - 0.8) * 5.0, 3.0);
}
