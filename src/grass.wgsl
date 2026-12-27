// Draws blades of grass. There is no blade mesh: the vertex shader works out every
// corner from its number and the data of its blade. blade.wgsl, surface.wgsl,
// sunlight.wgsl, frame.wgsl, noise.wgsl and pbr.wgsl are added to the end of this file when it is
// compiled.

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
    let corner = blade_corner(index, blade, frame.time);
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
    return shadow_map_place(blade_corner(index, blade, frame.time).position);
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
fn blade_corner(index: u32, blade: Blade, time: f32) -> Corner {
    let number = index % 8u;
    let segments = select(3.0, 2.0, index >= 8u);
    let along = f32(number / 2u) / segments;
    let side = f32(number % 2u) - 0.5;
    let width = blade.width * blade_width(along);
    let bend = bend_in_wind(blade, time);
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

struct PrepassOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) movement: vec3f,
}

// Like `vs_main`, but only what `fs_prepass` needs.
@vertex
fn vs_prepass(@builtin(vertex_index) index: u32, blade: Blade) -> PrepassOutput {
    let corner = blade_corner(index, blade, frame.time);
    var out: PrepassOutput;
    out.clip_position = frame.view_projection * vec4f(corner.position, 1.0);
    out.world_position = corner.position;
    out.world_normal = corner.normal;
    // The wind only depends on the time, so nobody has to remember where the blade was.
    out.movement = corner.position - blade_corner(index, blade, frame.previous_time).position;
    return out;
}

// Only stores that this is grass, which way it faces and how it moves, see prepass.rs.
@fragment
fn fs_prepass(in: PrepassOutput) -> Found {
    // A blade is a single sheet, so take the side that the camera sees.
    let to_camera = frame.camera_position.xyz - in.world_position;
    let side = select(-1.0, 1.0, dot(in.world_normal, to_camera) >= 0.0);
    return encode_surface(normalize(in.world_normal) * side, KIND_GRASS, in.movement);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    var spot: BladeSpot;
    spot.position = in.world_position;
    spot.normal = in.world_normal;
    spot.outward = in.outward;
    spot.along = in.along;
    spot.color = in.color;
    var light: f32;
    if frame.ray_spacing != 0 {
        light = sunlight_from_rays(in.clip_position);
    } else {
        light = sunlight(in.world_position);
    }
    return vec4f(to_screen(light_blade(spot, light)), 1.0);
}
