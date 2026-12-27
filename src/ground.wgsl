// Draws the soil. soil.wgsl (its look), surface.wgsl, sunlight.wgsl, frame.wgsl, noise.wgsl and
// pbr.wgsl are added to the end when it is compiled.

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) world_position: vec3f,
}

// Four corners, which form two triangles.
@vertex
fn vs_main(@builtin(vertex_index) corner: u32) -> VertexOutput {
    let x = f32(corner / 2u) - 0.5;
    let z = f32(corner % 2u) - 0.5;
    var out: VertexOutput;
    out.world_position = vec3f(x, 0.0, z) * LAWN_SIZE;
    out.clip_position = frame.view_projection * vec4f(out.world_position, 1.0);
    return out;
}

// Only stores that this is soil and which way it faces, see prepass.rs. Its bumps are just
// painted on.
@fragment
fn fs_prepass(in: VertexOutput) -> Found {
    return encode_surface(vec3f(0.0, 1.0, 0.0), KIND_GROUND, vec3f(0.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let place = in.world_position.xz;
    let pixel = max(length(dpdx(place)), length(dpdy(place)));
    var light: f32;
    if frame.ray_spacing != 0 {
        light = sunlight_from_rays(in.clip_position);
    } else {
        light = sunlight(in.world_position);
    }
    return vec4f(light_soil(in.world_position, pixel, light), 1.0);
}
