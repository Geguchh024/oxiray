// Draws the night sky behind everything else. night_sky.wgsl, frame.wgsl and noise.wgsl are added
// to the end when it is compiled.

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) place: vec2f,
}

// One triangle that is large enough to cover the whole window.
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let corner = vec2f(f32(index & 1), f32(index >> 1)) * 4.0 - 1.0;
    // Almost infinitely far away. Exactly 0 would count as hidden.
    return VertexOutput(vec4f(corner, 1e-20, 1.0), corner);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    // Depth 0 is infinitely far away. A point there is just a direction, with w = 0.
    let direction = (frame.inverse_view_projection * vec4f(in.place, 0.0, 1.0)).xyz;
    return vec4f(to_screen(night_sky(normalize(direction), true)), 1.0);
}
