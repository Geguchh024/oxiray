// Draws blades of grass. There is no blade mesh: the vertex shader works out every
// corner from its number and the data of its blade. blade.wgsl, frame.wgsl, noise.wgsl
// and pbr.wgsl are added to the end of this file when it is compiled.

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) world_normal: vec3f,
    // Points from the middle of the blade to its nearest edge.
    @location(2) outward: vec3f,
    // 0 at the root, 1 at the tip.
    @location(3) along: f32,
    @location(4) color: vec3f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32, blade: Blade) -> VertexOutput {
    let corner = blade_corner(index, blade);
    var out: VertexOutput;
    out.clip_position = frame.view_projection * vec4f(corner.position, 1.0);
    out.world_position = corner.position;
    out.world_normal = corner.normal;
    out.along = corner.along;
    out.outward = corner.outward;
    out.color = blade_color(blade.root.xz, blade.tint, corner.along);
    return out;
}

// Draws the same blades into the shadow map.
@vertex
fn vs_shadow(@builtin(vertex_index) index: u32, blade: Blade) -> @builtin(position) vec4f {
    return shadow_map_place(blade_corner(index, blade).position);
}

struct Corner {
    position: vec3f,
    normal: vec3f,
    // See `VertexOutput`.
    outward: vec3f,
    along: f32,
}

// Pairs of corners, and one at the tip. The numbers must match grass_culling.rs.
//
//   near:  6     far:  12
//         4 5
//         2 3         10 11
//         0 1          8 9
fn blade_corner(index: u32, blade: Blade) -> Corner {
    let number = index % 8u;
    let segments = select(3.0, 2.0, index >= 8u);
    let along = f32(number / 2u) / segments;
    let side = f32(number % 2u) - 0.5;
    let width = blade.width * blade_width(along);
    let bend = bend_in_wind(blade, frame.time);
    let right = blade_right(blade.facing);

    var out: Corner;
    out.position = blade.root
        + point_on_blade(blade.length, bend, along)
        + right * side * width;
    out.normal = cross(blade_tangent(bend, along), right);
    out.outward = right * side * 2.0;
    out.along = along;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    var spot: BladeSpot;
    spot.position = in.world_position;
    spot.normal = in.world_normal;
    spot.outward = in.outward;
    spot.along = in.along;
    spot.color = in.color;
    return vec4f(light_blade(spot, sunlight(in.world_position)), 1.0);
}
