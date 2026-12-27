// Finds out what the sun reaches: sends rays from what the pixels show to the sun. Either one from
// each pixel, or one from every 2x2 pixels.
// trace.wgsl, blade.wgsl, surface.wgsl, frame.wgsl, noise.wgsl and pbr.wgsl are added to the end
// of this file when it is compiled.

// What the prepass has found.
@group(2) @binding(0) var depth_image: texture_depth_2d;
@group(2) @binding(1) var surface_image: texture_2d<f32>;
// One pixel for each ray. 1 if it has found the sun, otherwise 0.
@group(3) @binding(0) var ray_image: texture_storage_2d<r32float, write>;

// Blades that are at least this far away can be simplified, see grass_culling.wgsl. That starts
// at 1.5 m, but counts from the root, and a blade can be up to 9 cm long.
const SIMPLE_BLADES = 1.4;

// Works on tiles of 8x8 rays. Must match `TILE_SIZE` in sun_rays.rs.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(ray_image)) {
        return; // The last tiles can stick out of the image.
    }
    let size = textureDimensions(depth_image);
    let pixel = vec2u(pixel_of_ray(vec2i(id.xy), vec2i(size)));
    let depth = textureLoad(depth_image, pixel, 0);
    var sunlight = 1.0;
    if depth > 0.0 {
        let place = position_from_depth(pixel, size, depth);
        sunlight = trace_sunlight(place, textureLoad(surface_image, pixel, 0), to_sun(pixel));
    }
    textureStore(ray_image, id.xy, vec4f(sunlight));
}

// The direction to a random spot on the sun's disk. A different one for each pixel and frame.
fn to_sun(pixel: vec2u) -> vec3f {
    // How many rays this pixel has had. Adding these two fractions again and again spreads the
    // spots evenly, while random ones would leave gaps. It starts elsewhere for every pixel.
    let count = (frame.number / (frame.ray_spacing * frame.ray_spacing)) % 1024;
    let start = vec2f(random(vec2i(pixel)), random(vec2i(pixel) + 5000));
    let spot = fract(start + f32(count) * vec2f(0.7548777, 0.5698403));
    // The root makes up for the outer rings being larger.
    let radius = sqrt(spot.x) * frame.to_light.w;
    let angle = spot.y * 2.0 * PI;

    // Two directions along the disk. The sun is never exactly in the direction of x.
    let to_light = frame.to_light.xyz;
    let right = normalize(cross(to_light, vec3f(1.0, 0.0, 0.0)));
    let up = cross(right, to_light);
    return normalize(to_light + (right * cos(angle) + up * sin(angle)) * radius);
}

// 1 if the sun can be seen from this place, otherwise 0. `surface` is from the prepass.
fn trace_sunlight(place: vec3f, surface: vec4f, to_light: vec3f) -> f32 {
    let kind = decode_kind(surface);
    if kind == KIND_GROUND {
        return traced_sunlight_on_ground(vec3f(place.x, 0.0, place.z), to_light);
    }
    let distance = distance(place, frame.camera_position.xyz);
    if kind == KIND_GRASS {
        let start = select(ON_BLADE, ON_SIMPLE_BLADE, distance > SIMPLE_BLADES);
        return select(1.0, 0.0, is_blocked(place, to_light, start));
    }
    let normal = decode_normal(surface);
    if dot(normal, to_light) <= 0.0 {
        return 0.0; // Faces away from the sun, so the object itself is in the way.
    }
    // The mesh is made of flat triangles, but is lit as if it was round. Starting a little
    // outside keeps triangles from being in the shadow of their neighbors. It also makes up for
    // rounding errors, which grow with the distance.
    let outside = 0.0003 + 0.0002 * distance;
    return select(1.0, 0.0, is_blocked(place + normal * outside, to_light, ON_SOLID));
}
