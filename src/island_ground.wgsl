// Draws the island and the sea around it as one surface. island.wgsl (its shape and look),
// soil.wgsl, night_sky.wgsl, surface.wgsl, sunlight.wgsl, frame.wgsl, noise.wgsl and pbr.wgsl are
// added to the end when it is compiled.

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) world_position: vec3f,
}

// Many rings around the middle, cut like a cake. Must match island.rs.
const RINGS = 80u;
const SLICES = 128u;

// Each piece consists of two triangles.
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    // The 6 corners of the two triangles: does it lie on the outer ring, and on the next slice?
    const OUTER = array(0u, 0u, 1u, 1u, 0u, 1u);
    const NEXT = array(0u, 1u, 0u, 0u, 1u, 1u);
    let piece = index / 6;
    let corner = index % 6;
    let ring = piece / SLICES + OUTER[corner];
    let slice = piece % SLICES + NEXT[corner];

    let angle = f32(slice) / f32(SLICES) * 2.0 * PI;
    let place = vec2f(cos(angle), sin(angle)) * ring_radius(ring);
    var out: VertexOutput;
    out.world_position = vec3f(place.x, surface_height(place), place.y);
    out.clip_position = frame.view_projection * vec4f(out.world_position, 1.0);
    return out;
}

// Close together on the island. On the open sea, each one is farther away than the last, up to
// 3 km. There the surface is flat.
fn ring_radius(ring: u32) -> f32 {
    let near = f32(min(ring, 64u)) / 64.0 * 2.6;
    return near * pow(1.555, f32(max(ring, 64u) - 64u));
}

// Only stores that this is the ground and which way it faces, see prepass.rs.
@fragment
fn fs_prepass(in: VertexOutput) -> Found {
    return encode_surface(surface_normal(in.world_position.xz), KIND_GROUND, vec3f(0.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let place = in.world_position.xz;
    let pixel = max(length(dpdx(place)), length(dpdy(place)));
    let light = sunlight_from_rays(in.clip_position);
    return vec4f(to_screen(light_island(in.world_position, pixel, light)), 1.0);
}
