// Tells the scene (mesh.wgsl, grass.wgsl and ground.wgsl) how much of the sun the rays have found.
// Needs surface.wgsl.

// Made by sun_average.wgsl. One average for each pixel, and the depth of the surface it is about.
@group(1) @binding(0) var average_image: texture_2d<f32>;

// How much of the sun reaches the surface that is being drawn, from 0 to 1. `position` is the
// @builtin(position) of the fragment shader.
//
// The averages are about what is in the middle of each pixel. But at an edge, a pixel shows
// several surfaces. Taking the light of the wrong one would draw bright or dark lines around
// everything. So look for the neighbor that shows this surface. The depth tells which one: seen
// on the screen, it changes evenly along a flat surface, so it is known for the neighbors as well.
fn sunlight_from_rays(position: vec4f) -> f32 {
    let slope = vec2f(dpdx(position.z), dpdy(position.z));
    let tolerance = abs(slope.x) + abs(slope.y) + position.z * 0.0005;
    let pixel = vec2i(position.xy);
    let own = textureLoad(average_image, pixel, 0).xy;
    if abs(own.y - position.z) <= tolerance {
        return unpack_light(own.x); // The usual case.
    }

    var sum = 0.0;
    var weights = 0.0;
    // For small things that are in the middle of no pixel: the one that fits best.
    var smallest = 1e30;
    var most_similar = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            // Outside of the image, the depth is 0 or that of the nearest pixel. Both are
            // harmless.
            let offset = vec2i(x, y);
            let average = textureLoad(average_image, pixel + offset, 0).xy;
            let light = unpack_light(average.x);
            let difference = abs(average.y - (position.z + dot(slope, vec2f(offset))));
            if difference <= tolerance {
                let weight = exp2(-0.5 * f32(x * x + y * y));
                sum += light * weight;
                weights += weight;
            }
            if difference < smallest {
                smallest = difference;
                most_similar = light;
            }
        }
    }
    return select(most_similar, sum / weights, weights > 0.0);
}
