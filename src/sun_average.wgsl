// A single ray only says whether one spot of the sun can be seen. This averages the rays of many
// frames, which makes shadows soft and fills the gaps between the rays. Everything moves, so each
// pixel first finds out where its surface was in the previous frame, and goes on with the average
// from there. surface.wgsl and frame.wgsl are added to the end of this file when it is compiled.

// What the prepass has found.
@group(1) @binding(0) var depth_image: texture_depth_2d;
@group(1) @binding(1) var surface_image: texture_2d<f32>;
@group(1) @binding(2) var movement_image: texture_2d<f32>;
// What the rays of this frame have found, see sun_rays.wgsl.
@group(2) @binding(0) var ray_image: texture_2d<f32>;
// The averages of the previous frame, and those of this one. One for each pixel. Red comes from
// `pack_average`, and green is the depth of the surface.
@group(2) @binding(1) var previous_image: texture_2d<f32>;
@group(2) @binding(2) var average_image: texture_storage_2d<rg32float, write>;

// How many rays count at most. More would be smoother, but shadows that move would leave a trail.
const MAX_WEIGHT = 8.0;
// The same for the light of the campfire. Its shadows have wide soft edges, which need more rays.
const MAX_WEIGHT_FIRE = 20.0;
// And while it is moving, because then all shadows move.
const MAX_WEIGHT_MOVING = 3.0;
// How much the rays of the neighbors count, compared to one from the pixel itself. Not much, or
// everything would get blurry.
const NEIGHBOR_WEIGHT = 0.05;

// How much less the old light counts if it had to be mixed from 4 pixels equally.
const BLUR_PENALTY = 0.75;

// Works on tiles of 8x8 pixels. Must match `TILE_SIZE` in sun_rays.rs.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(depth_image);
    if any(id.xy >= size) {
        return; // The last tiles can stick out of the image.
    }
    let depth = textureLoad(depth_image, id.xy, 0);
    if depth == 0.0 {
        textureStore(average_image, id.xy, vec4f(0.0)); // Only the sky.
        return;
    }
    let place = position_from_depth(id.xy, size, depth);
    let normal = decode_normal(textureLoad(surface_image, id.xy, 0));
    let slope = depth_slope(place, normal, depth, vec2f(size));

    let fresh = fresh_light(vec2i(id.xy), depth, slope);
    let movement = decode_movement(textureLoad(movement_image, id.xy, 0));
    let old = previous_light(place - movement, slope, vec2f(size));

    var light = fresh.light;
    let weight = old.weight + fresh.weight;
    if weight > 0.0 {
        light = (old.light * old.weight + fresh.light * fresh.weight) / weight;
    }
    let packed = pack_average(light, min(weight, max_weight()));
    textureStore(average_image, id.xy, vec4f(packed, depth, 0.0, 0.0));
}

fn max_weight() -> f32 {
    if frame.fire.w == 0.0 {
        return MAX_WEIGHT;
    }
    let moving = any(frame.fire.xyz != frame.previous_fire.xyz);
    return select(MAX_WEIGHT_FIRE, MAX_WEIGHT_MOVING, moving);
}

// Some light on a surface, and how many rays it is based on.
struct Average {
    light: f32,
    weight: f32,
}

// What the rays of this frame have found on this surface.
fn fresh_light(pixel: vec2i, depth: f32, slope: vec2f) -> Average {
    let size = vec2i(textureDimensions(depth_image));
    let rays = vec2i(textureDimensions(ray_image));
    let middle = pixel / i32(frame.ray_spacing);
    var sum = 0.0;
    var weights = 0.0;
    var smallest = 1e30;
    var most_similar = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let index = middle + vec2i(x, y);
            if any(index < vec2i(0)) || any(index >= rays) {
                continue;
            }
            let start = pixel_of_ray(index, size);
            let light = textureLoad(ray_image, index, 0).x;
            if all(start == pixel) {
                return Average(light, 1.0);
            }
            let offset = vec2f(start - pixel);
            let difference = depth_difference(textureLoad(depth_image, start, 0), depth, slope);
            if difference <= 1.0 {
                let weight = exp2(-0.5 * dot(offset, offset));
                sum += light * weight;
                weights += weight;
            }
            if difference < smallest {
                smallest = difference;
                most_similar = light;
            }
        }
    }
    if weights == 0.0 {
        return Average(most_similar, 0.0);
    }
    return Average(sum / weights, NEIGHBOR_WEIGHT);
}

// The average from the previous frame. `place` is where the surface was at that time.
fn previous_light(place: vec3f, slope: vec2f, size: vec2f) -> Average {
    let position = frame.previous_view_projection * vec4f(place, 1.0);
    if position.w <= 0.0 {
        return Average(0.0, 0.0); // Behind the camera, or there was no previous frame.
    }
    let depth = position.z / position.w;
    // From -1..1 with y up to pixels with y down. Whole numbers are in the middle of a pixel.
    let pixel = (position.xy / position.w * vec2f(0.5, -0.5) + 0.5) * size - 0.5;
    let corner = floor(pixel);
    // Usually between 4 pixels. The nearer ones count more, and other surfaces don't count.
    var sum = 0.0;
    var weights = 0.0;
    var rays = 0.0;
    for (var i = 0; i < 4; i++) {
        let neighbor = corner + vec2f(f32(i & 1), f32(i >> 1));
        if any(neighbor < vec2f(0.0)) || any(neighbor >= size) {
            continue;
        }
        let offset = neighbor - pixel;
        let average = textureLoad(previous_image, vec2i(neighbor), 0).xy;
        if depth_difference(average.y, depth, slope) <= 1.0 {
            let weight = (1.0 - abs(offset.x)) * (1.0 - abs(offset.y));
            sum += unpack_light(average.x) * weight;
            rays += unpack_weight(average.x) * weight;
            weights += weight;
        }
    }
    if weights < 0.01 {
        return Average(0.0, 0.0);
    }
    // Mixing pixels blurs a little, and it adds up if that happens in every frame. So in between
    // pixels, trust the old light less.
    let part = pixel - corner;
    let blur = part * (1.0 - part) * 4.0;
    let trust = 1.0 - BLUR_PENALTY * max(blur.x, blur.y);
    return Average(sum / weights, rays / weights * trust);
}

// How much the depth of a flat surface changes from one pixel to the next one.
fn depth_slope(place: vec3f, normal: vec3f, depth: f32, size: vec2f) -> vec2f {
    // All places on the surface have dot(plane, place) = 0. Multiplying by the matrix turns that
    // into the same for places on the screen, and that can be solved for the depth.
    let plane = vec4f(normal, -dot(normal, place)) * frame.inverse_view_projection;
    let slope = -plane.xy / plane.z * vec2f(2.0, -2.0) / size;
    // Can be infinite if the surface is seen from the side.
    let limit = depth * 0.02;
    return clamp(slope, vec2f(-limit), vec2f(limit));
}

// Compares the depths of two neighbors. Up to 1 is close enough for being the same surface.
fn depth_difference(neighbor: f32, depth: f32, slope: vec2f) -> f32 {
    let tolerance = abs(slope.x) + abs(slope.y) + depth * 0.0005;
    return abs(neighbor - depth) / tolerance;
}
