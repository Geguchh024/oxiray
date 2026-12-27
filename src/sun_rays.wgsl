// Finds out what the sun reaches: sends rays from what the pixels show to the sun. Either one from
// each pixel, or one from every 2x2 pixels. At night, the campfire takes the place of the sun.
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
// Shadows of the campfire end this far away, in meters.
const FIRE_REACH = 15.0;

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
        let surface = textureLoad(surface_image, pixel, 0);
        sunlight = trace_sunlight(place, surface, to_light(place, pixel));
    }
    textureStore(ray_image, id.xy, vec4f(sunlight));
}

// The direction to a random spot on the sun or in the fire, and in w how far away it is. A
// different one for each pixel and frame.
fn to_light(place: vec3f, pixel: vec2u) -> vec4f {
    // How many rays this pixel has had. Adding these two fractions again and again spreads the
    // spots evenly, while random ones would leave gaps. It starts elsewhere for every pixel.
    let count = (frame.number / (frame.ray_spacing * frame.ray_spacing)) % 1024;
    let start = vec2f(random(vec2i(pixel)), random(vec2i(pixel) + 5000));
    let spot = fract(start + f32(count) * vec2f(0.7548777, 0.5698403));
    let angle = spot.y * 2.0 * PI;

    // Two directions along the disk. Any would do, but not the direction of the light itself.
    let light = light_at(place);
    let other = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(light.direction.x) > 0.8);
    let right = normalize(cross(light.direction, other));
    let up = cross(right, light.direction);
    // The root makes up for the outer rings being larger.
    let on_disk = (right * cos(angle) + up * sin(angle)) * sqrt(spot.x);
    if frame.fire.w == 0.0 {
        return vec4f(normalize(light.direction + on_disk * frame.to_light.w), light.distance);
    }
    let way = light.direction * light.distance + on_disk * frame.fire.w;
    return vec4f(normalize(way), length(way));
}

// 1 if the light can be seen from this place, otherwise 0. `surface` is from the prepass.
fn trace_sunlight(place: vec3f, surface: vec4f, to_light: vec4f) -> f32 {
    let kind = decode_kind(surface);
    let distance = distance(place, frame.camera_position.xyz);
    if kind == KIND_GROUND {
        if frame.fire.w == 0.0 {
            return traced_sunlight_on_ground(vec3f(place.x, 0.0, place.z), to_light);
        }
        if to_light.w > FIRE_REACH {
            return 1.0; // Hardly any light gets this far, so save the ray.
        }
        // The island isn't flat, so its height isn't known exactly.
        let above = place + vec3f(0.0, 0.0003 + 0.0002 * distance, 0.0);
        return traced_sunlight_on_ground(above, to_light);
    }
    if kind == KIND_GRASS {
        let start = select(ON_BLADE, ON_SIMPLE_BLADE, distance > SIMPLE_BLADES);
        return select(1.0, 0.0, is_blocked(place, to_light, start));
    }
    let normal = decode_normal(surface);
    if dot(normal, to_light.xyz) <= 0.0 {
        return 0.0; // Faces away from the sun, so the object itself is in the way.
    }
    // The mesh is made of flat triangles, but is lit as if it was round. Starting a little
    // outside keeps triangles from being in the shadow of their neighbors. It also makes up for
    // rounding errors, which grow with the distance.
    let outside = 0.0003 + 0.0002 * distance;
    return select(1.0, 0.0, is_blocked(place + normal * outside, to_light, ON_SOLID));
}
