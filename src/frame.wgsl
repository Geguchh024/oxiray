// What every shader of the scene needs to know about the current frame. Added to the
// end of the other shader files when they are compiled.

// Must match `FrameUniform` in renderer.rs. Mostly only xyz is used of each
// vec4f; they are vec4f because that is how a vec3f would be padded anyway.
struct Frame {
    view_projection: mat4x4f,
    inverse_view_projection: mat4x4f,
    camera_position: vec4f,
    // Direction from the scene to the light. w says how large the sun is: the radius of its disk
    // if it was 1 m away.
    to_light: vec4f,
    light_color: vec4f,
    // Ambient light from above and below.
    sky_color: vec4f,
    ground_color: vec4f,
    // World space to the shadow map. See `sun_projection` in shadow.rs.
    sun_projection: mat4x4f,
    // `view_projection` of the previous frame. All 0 if nothing is known about that one.
    previous_view_projection: mat4x4f,
    // Seconds since the start.
    time: f32,
    // The same for the previous frame.
    previous_time: f32,
    // Where the shadows come from. 0 is the shadow map. 1 is one ray for each pixel, and 2 is one
    // for every 2x2 pixels (see sunlight.wgsl).
    ray_spacing: u32,
    // Goes up by 1 with each frame. For changing the random numbers.
    number: u32,
    // At night, a campfire replaces the sun. xyz is the middle of its light, and w the radius of
    // the glowing ball that the light comes from. w is 0 if there is no fire.
    fire: vec4f,
    // The same for the previous frame.
    previous_fire: vec4f,
}

@group(0) @binding(0) var<uniform> frame: Frame;
// For every spot on the ground: how far the sunlight gets on its way there. Made by
// shadow.rs.
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

// The map is stretched: its pixels are small in the middle of the lawn, where the camera
// can get close, and larger towards the edges. All sizes are parts of half the map.
//
// Up to here from the middle, everything is enlarged equally. Only corners of triangles get
// stretched, so uneven stretching would bend large triangles. The model and its shadow
// should fit in here: 0.12 is 25 cm.
const MIDDLE = 0.12;
const ENLARGED = 2.3;
// Outside, the enlargement falls to half after about 0.4 times this distance. The value
// makes the edges of the lawn end up exactly at the edges of the map.
const FALL = (1.0 / ENLARGED - MIDDLE) * (1.0 - MIDDLE) / (1.0 - 1.0 / ENLARGED);

// Turns a world position into a place on the shadow map, in clip space.
fn shadow_map_place(world_position: vec3f) -> vec4f {
    let place = frame.sun_projection * vec4f(world_position, 1.0);
    let inside = min(abs(place.xy), vec2f(MIDDLE));
    let outside = abs(place.xy) - inside;
    let stretched = ENLARGED * (inside + outside * FALL / (outside + FALL));
    return vec4f(sign(place.xy) * stretched, place.zw);
}

// Which part of the map one meter of ground takes up at this place.
fn maps_per_meter(world_position: vec3f) -> vec2f {
    let place = (frame.sun_projection * vec4f(world_position, 1.0)).xy;
    let outside = max(abs(place) - MIDDLE, vec2f(0.0));
    // The slope of the stretching above.
    let slope = ENLARGED * pow(FALL / (outside + FALL), vec2f(2.0));
    return slope * frame.sun_projection[0].x * 0.5;
}

// How much of the sun can be seen from a place, from 0 (in shadow) to 1. For thin things
// like blades of grass, and for the ground.
fn sunlight(world_position: vec3f) -> f32 {
    // Pretend to be a little closer to the sun, or surfaces would cast shadows on
    // themselves: a pixel of the map covers a small area, but has only one depth.
    let closer = 0.002 + 2.0 * shadow_softness(world_position);
    return compare_with_shadow_map(world_position, frame.to_light.xyz * closer);
}

// The same for a solid object, which has a clear outside. `normal` must have length 1.
fn sunlight_on_surface(world_position: vec3f, normal: vec3f) -> f32 {
    // The map stores heights. So nothing goes wrong on a horizontal surface, but on a steep
    // one, the neighboring places in the map are higher. Looking from outside of it makes up
    // for that. This is just enough, because more would skip the shadows of small details.
    let steepness = length(normal.xz);
    let outside = 0.0003 + 2.0 * shadow_softness(world_position) * steepness;
    return compare_with_shadow_map(world_position, normal * outside);
}

// How far apart to look at the map, as a part of the map. At least 1.5 pixels of it, which
// makes the edge of the shadow soft. Far away it is about one pixel of the screen, because
// thinner shadows than that would flicker.
fn shadow_step(world_position: vec3f) -> vec2f {
    let distance = distance(world_position, frame.camera_position.xyz);
    let map_size = vec2f(textureDimensions(shadow_map));
    return max(1.5 / map_size, 0.0008 * distance * maps_per_meter(world_position));
}

// The same in meters.
fn shadow_softness(world_position: vec3f) -> f32 {
    let step = shadow_step(world_position) / maps_per_meter(world_position);
    return max(step.x, step.y);
}

// `sunlight` for a place that is moved by `offset` first.
fn compare_with_shadow_map(world_position: vec3f, offset: vec3f) -> f32 {
    let place = shadow_map_place(world_position + offset);
    // The map only shows the lawn. Nothing casts a shadow outside.
    if any(abs(place.xy) >= vec2f(1.0)) {
        return 1.0;
    }
    // From -1..1 with y up to 0..1 with y down.
    let uv = place.xy * vec2f(0.5, -0.5) + 0.5;
    let step = shadow_step(world_position);

    // The average of 9 places close together.
    var light = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let corner = uv + vec2f(f32(x), f32(y)) * step;
            light += textureSampleCompareLevel(shadow_map, shadow_sampler, corner, place.z);
        }
    }
    return light / 9.0;
}

// The light that shines directly on a place, if nothing is in the way.
struct Light {
    // Where it comes from. Has length 1.
    direction: vec3f,
    // How far away that is, in meters. The sun counts as infinitely far.
    distance: f32,
    color: vec3f,
}

fn light_at(position: vec3f) -> Light {
    if frame.fire.w == 0.0 {
        return Light(frame.to_light.xyz, 1e30, frame.light_color.rgb);
    }
    let way = frame.fire.xyz - position;
    let distance = max(length(way), 1e-4);
    // Twice as far away, the same light spreads over 4 times the area. The small number keeps it
    // from getting infinitely bright.
    return Light(way / distance, distance, frame.light_color.rgb / (distance * distance + 0.02));
}

// The last step for every color. Close to the fire, everything is far brighter than a screen can
// show. This squeezes it into 0 to 1 at night, so that bright places keep some color.
fn to_screen(color: vec3f) -> vec3f {
    if frame.fire.w == 0.0 {
        return color;
    }
    return 1.0 - exp(-color);
}

// Light from everywhere else, simplified to a sky above and a ground below.
fn ambient_light(direction: vec3f) -> vec3f {
    return mix(frame.ground_color.rgb, frame.sky_color.rgb, direction.y * 0.5 + 0.5);
}
