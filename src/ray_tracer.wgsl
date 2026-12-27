// Sends rays through every pixel, and lights what they hit. First one per pixel (`main`),
// then more where there is an edge (`find_edges` and `smooth_edges`). Works together with
// trace.wgsl, lighting.wgsl, soil.wgsl, island.wgsl, night_sky.wgsl, flame.wgsl, blade.wgsl,
// noise.wgsl, frame.wgsl and pbr.wgsl.

@group(2) @binding(0) var image: texture_storage_2d<rgba16float, write>;
// The next three are for `find_edges`, which reads the same image.
@group(2) @binding(1) var first_image: texture_2d<f32>;
@group(2) @binding(2) var<storage, read_write> edges: Edges;
// How many groups of 64 pixels `smooth_edges` has to work on, along x, y and z.
@group(2) @binding(3) var<storage, read_write> groups: array<atomic<u32>, 3>;
// Which blade of grass each pixel shows. `main` writes it, and `smooth_edges` reads it.
@group(2) @binding(4) var new_blades: texture_storage_2d<r32uint, write>;
@group(2) @binding(5) var first_blades: texture_2d<u32>;
const NO_BLADE = 0xffffffffu;

// The pixels next to an edge.
struct Edges {
    count: atomic<u32>,
    // x in the lower 16 bits, y in the upper ones.
    pixels: array<u32>,
}

// Must match `RayMaterial` in ray_tracer.rs.
struct RayMaterial {
    factors: Material,
    // Layers of `color_maps` or `data_maps`, or NO_TEXTURE.
    base_color: u32,
    metallic_roughness: u32,
    normal: u32,
    occlusion: u32,
    emissive: u32,
}
const NO_TEXTURE = 0xffffffffu;

// A ray can hit anything, so the shader needs the materials of all meshes at once.
@group(3) @binding(0) var<storage, read> materials: array<RayMaterial>;
@group(3) @binding(1) var material_sampler: sampler;
@group(3) @binding(2) var color_maps: texture_2d_array<f32>;
@group(3) @binding(3) var data_maps: texture_2d_array<f32>;

// The GPU works on tiles of 8x8 pixels. Neighboring rays mostly look at the same boxes. Must
// match `TILE_SIZE` in ray_tracer.rs.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(image)) {
        return; // The last tiles can stick out of the image.
    }
    let pixel = vec2f(id.xy) + 0.5;
    let origin = frame.camera_position.xyz;
    let direction = ray_through(pixel);
    var hit = trace_solid_or_island(origin, direction);
    trace_grass(origin, direction, &hit);
    textureStore(image, id.xy, light_hit(hit, pixel, origin, direction));

    let blade = select(NO_BLADE, hit.item, hit.instance == GRASS);
    textureStore(new_blades, id.xy, vec4u(blade, 0, 0, 0));
}

// Neighboring pixels that differ by more than this form an edge. 1 is the difference between
// black and white.
const EDGE = 0.05;

// Places inside a pixel, seen from its middle. No two are in the same row or column, so edges
// of any direction get smooth. The same as in the normal view.
const SAMPLES = array(
    vec2f(-0.125, -0.375),
    vec2f(0.375, -0.125),
    vec2f(-0.375, 0.125),
    vec2f(0.125, 0.375),
);

// Makes a list of all pixels next to an edge.
@compute @workgroup_size(8, 8)
fn find_edges(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(first_image)) || !is_edge(vec2i(id.xy)) {
        return;
    }
    // Every pixel gets its own number, even if many ask at the same time.
    let index = atomicAdd(&edges.count, 1);
    if index < arrayLength(&edges.pixels) {
        edges.pixels[index] = id.x | (id.y << 16);
        if index % 64 == 0 {
            atomicAdd(&groups[0], 1);
        }
    }
}

// Sends several rays through each pixel of the list, and replaces its color with the average.
// The GPU always works on 64 pixels together, and has to wait for the slowest one. Without the
// list, most of them would have nothing to do.
@compute @workgroup_size(64)
fn smooth_edges(@builtin(global_invocation_id) id: vec3u) {
    // The last group is rarely full.
    if id.x >= min(atomicLoad(&edges.count), arrayLength(&edges.pixels)) {
        return;
    }
    let packed = edges.pixels[id.x];
    let pixel = vec2u(packed & 0xffff, packed >> 16);
    let origin = frame.camera_position.xyz;
    var color = vec4f(0.0);
    for (var i = 0; i < 4; i++) {
        let place = vec2f(pixel) + 0.5 + SAMPLES[i];
        let direction = ray_through(place);
        let hit = trace_at_edge(pixel, origin, direction);
        color += light_hit(hit, place, origin, direction) / 4.0;
    }
    textureStore(image, pixel, color);
}

// What a ray through any place in this pixel hits. In the grass, almost every pixel is next to
// an edge, so looking for blades like `main` does would take several times as long as the rest
// of the image. But what is on both sides of an edge is already known: the blades that this
// pixel and the ones around it have seen. So only test those.
fn trace_at_edge(pixel: vec2u, origin: vec3f, direction: vec3f) -> Hit {
    var hit = trace_solid_or_island(origin, direction);
    for (var i = 0; i < 9; i++) {
        // Outside of the image, this returns 0 or the nearest pixel. Both are harmless.
        let neighbor = vec2i(pixel) + vec2i(i % 3 - 1, i / 3 - 1);
        let blade = textureLoad(first_blades, neighbor, 0).r;
        if blade == NO_BLADE {
            continue;
        }
        let distance = cross_blade(blade, origin, direction).distance;
        if distance < hit.distance {
            hit = Hit(distance, blade, GRASS);
        }
    }
    return hit;
}

// `trace_solid` only knows flat ground. At night, there is the island instead.
fn trace_solid_or_island(origin: vec3f, direction: vec3f) -> Hit {
    if frame.fire.w == 0.0 {
        return trace_solid(origin, direction, LAWN_SIZE);
    }
    let hit = trace_solid(origin, direction, 0.0);
    let to_island = distance_to_island(origin, direction);
    if to_island < hit.distance {
        return Hit(to_island, 0, GROUND);
    }
    return hit;
}

// Whether a pixel looks different from one of its four neighbors. This finds every edge that
// can be seen: outlines, shadows and details on a surface.
fn is_edge(pixel: vec2i) -> bool {
    let color = textureLoad(first_image, pixel, 0);
    let last = vec2i(textureDimensions(first_image)) - 1;
    let steps = array(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
    for (var i = 0; i < 4; i++) {
        let neighbor = textureLoad(first_image, clamp(pixel + steps[i], vec2i(0), last), 0);
        // Eyes notice small differences better in the dark. The square root makes up for that.
        let difference = abs(sqrt(color) - sqrt(neighbor));
        if any(difference > vec4f(EDGE)) {
            return true;
        }
    }
    return false;
}

// The color of what a ray through this place in the image hits. Transparent if that is
// nothing.
fn light_hit(hit: Hit, pixel: vec2f, origin: vec3f, direction: vec3f) -> vec4f {
    let night = frame.fire.w > 0.0;
    var color = vec3f(0.0);
    if hit.distance == NOTHING {
        if !night {
            return vec4f(0.0);
        }
        color = night_sky(direction, true);
    } else if hit.instance == GROUND {
        if night {
            color = light_island_hit(hit, pixel, origin, direction);
        } else {
            color = light_ground(pixel, origin);
        }
    } else if hit.instance == GRASS {
        color = light_grass(hit, origin, direction);
    } else {
        color = light_model(hit, pixel, origin, direction);
    }
    // The screen can't show more than 1. Without this limit, a single ray that hits a bright
    // highlight would make the average white, and its edge would look jagged again.
    color = min(to_screen(color), vec3f(1.0));
    if night {
        // The same way of adding the flames as in the normal view.
        let fire = flame(origin, direction, hit.distance);
        color = color * (1.0 - fire) + fire;
    }
    return vec4f(color, 1.0);
}

// The color of the model where a ray hits it.
fn light_model(hit: Hit, pixel: vec2f, origin: vec3f, direction: vec3f) -> vec3f {
    let weights = corner_weights(hit, origin, direction);
    let uv = interpolate_uv(hit, weights);
    // How far apart the neighboring pixels are on the texture. That decides which of its
    // smaller copies to use. Normal drawing gets this from the GPU.
    let right = corner_weights(hit, origin, ray_through(pixel + vec2f(1.0, 0.0)));
    let below = corner_weights(hit, origin, ray_through(pixel + vec2f(0.0, 1.0)));
    let to_right = interpolate_uv(hit, right) - uv;
    let to_below = interpolate_uv(hit, below) - uv;

    let material = materials[instances[hit.instance].material];
    var texels: Texels;
    texels.base_color =
        read_map(color_maps, material.base_color, uv, to_right, to_below, vec3f(1.0));
    texels.metallic_roughness =
        read_map(data_maps, material.metallic_roughness, uv, to_right, to_below, vec3f(1.0));
    texels.normal =
        read_map(data_maps, material.normal, uv, to_right, to_below, vec3f(0.5, 0.5, 1.0));
    texels.occlusion =
        read_map(data_maps, material.occlusion, uv, to_right, to_below, vec3f(1.0)).r;
    texels.emissive =
        read_map(color_maps, material.emissive, uv, to_right, to_below, vec3f(1.0));

    var spot: Spot;
    spot.position = origin + direction * hit.distance;
    spot.normal = smooth_normal(hit, weights);
    spot.tangent = smooth_tangent(hit, weights);
    let sunlight = traced_sunlight(hit, weights, to_light(spot.position));
    return light_spot(spot, material.factors, texels, sunlight);
}

// The color of the blade that a ray hits.
fn light_grass(hit: Hit, origin: vec3f, direction: vec3f) -> vec3f {
    let crossing = cross_blade(hit.item, origin, direction);
    let blade = bent_blades[hit.item];
    let right = normalize(vec3f(blade.right_x, 0.0, blade.right_z));

    var spot: BladeSpot;
    spot.position = origin + direction * hit.distance;
    spot.normal = cross(blade_tangent(blade.bend, crossing.along), right);
    spot.outward = right * crossing.across;
    spot.along = crossing.along;
    spot.color = blade_color(blade.root, blade.tint, crossing.along);
    let blocked = is_blocked(spot.position, to_light(spot.position), ON_BLADE);
    return light_blade(spot, select(1.0, 0.0, blocked));
}

// The direction from a place to the middle of the light, and in w how far away it is.
fn to_light(place: vec3f) -> vec4f {
    let light = light_at(place);
    return vec4f(light.direction, light.distance);
}

// The color of the island or the sea where a ray hits it.
fn light_island_hit(hit: Hit, pixel: vec2f, origin: vec3f, direction: vec3f) -> vec3f {
    let place = origin + direction * hit.distance;
    // How much of the ground a pixel covers. More, if it is seen from the side.
    let to_side = distance(direction, ray_through(pixel + vec2f(1.0, 0.0)));
    let pixel_size = hit.distance * to_side / max(-direction.y, 0.001);
    let above = place + vec3f(0.0, 0.0002, 0.0);
    return light_island(place, pixel_size, traced_sunlight_on_ground(above, to_light(above)));
}

// The color of the ground where the ray through a pixel hits it.
fn light_ground(pixel: vec2f, origin: vec3f) -> vec3f {
    let place = place_on_ground(pixel, origin);
    // How far apart the neighboring pixels are, to fade details that are smaller than that.
    let right = place_on_ground(pixel + vec2f(1.0, 0.0), origin);
    let below = place_on_ground(pixel + vec2f(0.0, 1.0), origin);
    let pixel_size = max(distance(place, right), distance(place, below));

    let sunlight = traced_sunlight_on_ground(place, to_light(place));
    return light_soil(place, pixel_size, sunlight);
}

// Where the ray through a pixel reaches height 0, even outside of the lawn.
fn place_on_ground(pixel: vec2f, origin: vec3f) -> vec3f {
    let direction = ray_through(pixel);
    let place = origin.xz - direction.xz * (origin.y / direction.y);
    return vec3f(place.x, 0.0, place.y);
}

// The direction from the camera through a place in the image, given in pixels.
fn ray_through(pixel: vec2f) -> vec3f {
    // From pixels with y down to -1..1 with y up.
    let size = vec2f(textureDimensions(image));
    let place = pixel / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    // Depth 0 is infinitely far away. A point there is just a direction, with w = 0.
    return normalize((frame.inverse_view_projection * vec4f(place, 0.0, 1.0)).xyz);
}

// Reads one texture map, or returns `fallback` if the material doesn't have it.
fn read_map(
    maps: texture_2d_array<f32>,
    layer: u32,
    uv: vec2f,
    to_right: vec2f,
    to_below: vec2f,
    fallback: vec3f,
) -> vec3f {
    if layer == NO_TEXTURE {
        return fallback;
    }
    return textureSampleGrad(maps, material_sampler, uv, layer, to_right, to_below).rgb;
}
