// What the prepass stores about the surface in each pixel, and how to read it back. See
// prepass.rs. Needs frame.wgsl.

// What kind of thing a surface belongs to.
const KIND_MESH = 1u;
const KIND_GRASS = 2u;
const KIND_GROUND = 3u;

// What the prepass writes, besides the depth.
struct Found {
    // Which way the surface faces, and what kind it is.
    @location(0) normal_and_kind: vec4f,
    // How far it has moved since the previous frame, see `decode_movement`. The camera doesn't
    // count.
    @location(1) movement: vec4f,
}

// Colors in a texture go from 0 to 1, but the parts of a direction from -1 to 1. `normal` must
// have length 1. Alpha only has 2 bits, which is just enough for the kind.
fn encode_surface(normal: vec3f, kind: u32, movement: vec3f) -> Found {
    return Found(vec4f(normal * 0.5 + 0.5, f32(kind) / 3.0), encode_movement(movement));
}

// Steps of 1/16 mm, up to 3 cm in each direction. That fits into 10 bits, and the movement during
// a single frame is much smaller. 512 stands for 0, so that is exact.
fn encode_movement(movement: vec3f) -> vec4f {
    return vec4f((movement * 16000.0 + 512.0) / 1023.0, 0.0);
}

// In meters.
fn decode_movement(color: vec4f) -> vec3f {
    return (color.xyz * 1023.0 - 512.0) / 16000.0;
}

fn decode_kind(color: vec4f) -> u32 {
    return u32(round(color.a * 3.0));
}

fn decode_normal(color: vec4f) -> vec3f {
    // Rounding has changed the length a little.
    return normalize(color.xyz * 2.0 - 1.0);
}

// Where in the world the middle of a pixel is. `depth` comes from the prepass, and must not be
// 0, which means that there is nothing. `size` is the size of the image in pixels.
fn position_from_depth(pixel: vec2u, size: vec2u, depth: f32) -> vec3f {
    // From pixels with y down to -1..1 with y up.
    let place = (vec2f(pixel) + 0.5) / vec2f(size) * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    // The opposite of what the vertex shaders do, including the division by w.
    let position = frame.inverse_view_projection * vec4f(place, depth, 1.0);
    return position.xyz / position.w;
}

// The pixel that a ray to the sun starts at. `index` is its place in the image of sun_rays.wgsl.
// If there is only one ray for 2x2 pixels, they take turns, so each one gets a ray every 4 frames.
fn pixel_of_ray(index: vec2i, size: vec2i) -> vec2i {
    var pixel = index * i32(frame.ray_spacing);
    if frame.ray_spacing == 2 {
        // Top left, bottom right, top right, bottom left.
        let turn = i32(frame.number % 4);
        pixel += vec2i((turn ^ (turn >> 1)) & 1, turn & 1);
    }
    // If the width or height is odd, the last rays could start outside. The nearest pixel is fine.
    return min(pixel, size - 1);
}

// Stores two numbers in one: how much of the sun reaches a surface, from 0 to 1, and how many rays
// this is based on, in steps of 1/64.
fn pack_average(light: f32, weight: f32) -> f32 {
    return floor(weight * 64.0) + light * 0.5;
}

fn unpack_light(packed: f32) -> f32 {
    return fract(packed) * 2.0;
}

fn unpack_weight(packed: f32) -> f32 {
    return floor(packed) / 64.0;
}
