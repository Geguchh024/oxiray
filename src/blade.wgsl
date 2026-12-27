// The shape, the movement and the look of a blade of grass. Shared by the normal view
// (grass.wgsl) and the ray tracer (bent_grass.wgsl and ray_tracer.wgsl). Needs frame.wgsl,
// noise.wgsl and pbr.wgsl.

// Everything that makes one blade different from the others. Must match `Blade` in grass.rs.
struct Blade {
    @location(0) root: vec3f,
    // Direction it bends towards, as an angle around the vertical axis.
    @location(1) facing: f32,
    @location(2) width: f32,
    @location(3) length: f32,
    // How far it curves from root to tip without wind, in radians.
    @location(4) bend: f32,
    // A random number from 0 to 1, for differences in color.
    @location(5) tint: f32,
}

// How wide a blade is, compared to its root. `along` goes from 0 (root) to 1 (tip).
fn blade_width(along: f32) -> f32 {
    return 1.0 - along * along;
}

// The direction of the flat side. It stays the same, however the blade bends.
fn blade_right(facing: f32) -> vec3f {
    return vec3f(cos(facing), 0.0, -sin(facing));
}

// Which way the wind blows (x and z), with length 1.
const WIND_DIRECTION = vec2f(0.8, 0.6);
// How fast the gusts drift, in meters per second.
const WIND_SPEED = 1.2;
// How far the strongest gust bends a blade of 6 cm, in radians.
const WIND_STRENGTH = 1.0;
// Size of the gusts in meters.
const GUST_SIZE = 0.6;

// Returns which way the blade curves (x and z). The length says how far, in radians.
// grass_tree.rs relies on how strong this wind can get, and on the shape of the blade.
fn bend_in_wind(blade: Blade, time: f32) -> vec2f {
    // Moving the place where we look against the wind makes the gusts drift with it.
    let gust = noise((blade.root.xz - WIND_DIRECTION * WIND_SPEED * time) / GUST_SIZE);
    // Squared, so that calm areas are larger than strong gusts. Never quite still.
    let strength = WIND_STRENGTH * (0.1 + 0.9 * gust * gust);
    // Every blade also trembles at its own pace, short ones faster. `facing` is
    // random, so using it as the starting point keeps neighbors out of step.
    let flutter = sin(time * 0.5 / blade.length + blade.facing) * (0.05 + 0.15 * strength);
    // Long blades give way more easily.
    let push = (strength + flutter) * blade.length / 0.06;

    let at_rest = vec2f(sin(blade.facing), cos(blade.facing)) * blade.bend;
    return at_rest + WIND_DIRECTION * push;
}

// Avoids dividing by 0 when the wind bends a blade exactly straight.
const MIN_BEND = 1e-3;

// The middle of the blade, relative to its root. The blade is part of a circle, so
// bending never makes it longer. `along` goes from 0 (root) to 1 (tip).
fn point_on_blade(blade_length: f32, bend: vec2f, along: f32) -> vec3f {
    let total_angle = max(length(bend), MIN_BEND);
    let radius = blade_length / total_angle;
    let angle = total_angle * along;
    // Equal to radius * (1 - cos(angle)), but precise for small angles too.
    let sideways = radius * 2.0 * sin(angle * 0.5) * sin(angle * 0.5);
    let direction = bend / total_angle;
    return vec3f(direction.x * sideways, radius * sin(angle), direction.y * sideways);
}

// The direction in which the blade continues at this place.
fn blade_tangent(bend: vec2f, along: f32) -> vec3f {
    let angle = length(bend) * along;
    let sideways = bend / max(length(bend), MIN_BEND) * sin(angle);
    return vec3f(sideways.x, cos(angle), sideways.y);
}

// Fresh green grass, with drier blades here and there, mostly in patches.
fn blade_color(root: vec2f, tint: f32, along: f32) -> vec3f {
    let fresh = mix(vec3f(0.09, 0.24, 0.02), vec3f(0.2, 0.39, 0.04), tint);
    let dry = vec3f(0.48, 0.42, 0.14);
    let patches = smoothstep(0.4, 1.0, noise(root / 0.5));
    let old = smoothstep(0.85, 1.0, tint);
    // Blades dry out from the tip.
    return mix(fresh, dry, saturate(patches * 0.35 + old * 0.5) * (0.4 + 0.6 * along));
}

// The color of sunlight after passing through a blade: yellower.
const THROUGH = vec3f(1.1, 1.0, 0.4);

// A spot on a blade, in world space.
struct BladeSpot {
    position: vec3f,
    normal: vec3f,
    // Points from the middle of the blade to its nearest edge.
    outward: vec3f,
    along: f32,
    color: vec3f,
}

// The color of a spot as the camera sees it. `sunlight` is how much of the sun reaches it,
// from 0 to 1.
fn light_blade(spot: BladeSpot, sunlight: f32) -> vec3f {
    let to_camera = frame.camera_position.xyz - spot.position;
    let v = normalize(to_camera);
    // A blade is a single sheet that is seen from both sides.
    let facing = select(-1.0, 1.0, dot(spot.normal, v) >= 0.0);
    // Lean the normal towards the edges, so that the flat blade looks rounded.
    var n = normalize(spot.normal * facing + spot.outward * 0.6);
    // Far away, many blades share a pixel. Shade them more like one surface that
    // faces up, or every pixel would show the direction of a random blade.
    let far = smoothstep(0.7, 3.5, length(to_camera));
    n = normalize(mix(n, vec3f(0.0, 1.0, 0.0), far * 0.7));

    // Less light from the sky gets down to the roots. Shadows only know the sun.
    let open = mix(0.25, 1.0, spot.along);

    let light = light_at(spot.position);
    let l = light.direction;
    let surface = make_surface(spot.color, 0.0, 0.5);
    let reflected = reflect_light(surface, n, v, l);
    // Blades are thin: sun on the other side shines through, softly spread out.
    let through = spot.color * THROUGH * saturate(-dot(n, l)) / PI;
    let direct = (reflected + through) * light.color * sunlight;

    let mirrored = reflect_ambient(surface.f0, surface.roughness, saturate(dot(n, v)));
    let ambient = ambient_light(n) * surface.diffuse * (1.0 - mirrored)
        + ambient_light(reflect(-v, n)) * mirrored;

    return direct + ambient * open;
}

// A blade as the wind bends it right now, prepared for testing many rays. 64 bytes.
struct BentBlade {
    // The middle of the blade at 1/3, 2/3 and 3/3 of its length, seen from the root. See
    // `to_blade` for the directions.
    low: vec3f,
    // Together with `right_z`: the way from the middle to the right edge at the root.
    right_x: f32,
    high: vec3f,
    right_z: f32,
    tip: vec3f,
    tint: f32,
    // Position on the ground (x and z).
    root: vec2f,
    // See `bend_in_wind`.
    bend: vec2f,
}

// Turns a direction so that x goes along the flat side of a blade, and y stays up. Also
// stretches x and z by the length of `right`, because that saves a square root per blade.
fn to_blade(right: vec2f, direction: vec3f) -> vec3f {
    return vec3f(
        dot(direction.xz, right),
        direction.y,
        dot(direction.xz, vec2f(-right.y, right.x)),
    );
}

// The opposite: back to the directions of the world, without the stretching.
fn from_blade(right: vec2f, direction: vec3f) -> vec3f {
    let ground = right * direction.x + vec2f(-right.y, right.x) * direction.z;
    let unstretched = ground / dot(right, right);
    return vec3f(unstretched.x, direction.y, unstretched.y);
}
