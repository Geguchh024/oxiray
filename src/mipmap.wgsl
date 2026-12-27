// Draws one mip level by shrinking the level above it to half size.

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

// One triangle, big enough to cover the whole target. It needs no vertex buffer:
// the corners are calculated from their number (0, 1 or 2).
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let uv = vec2f(vec2u((index << 1u) & 2u, index & 2u));
    var out: VertexOutput;
    out.position = vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0);
    out.uv = uv;
    return out;
}

// Every pixel lands exactly between four source texels, so one read with a linear
// sampler returns their average.
@fragment
fn fs_average(in: VertexOutput) -> @location(0) vec4f {
    return textureSampleLevel(source, source_sampler, in.uv, 0.0);
}

// The average of several directions is shorter than 1, so restore the length.
@fragment
fn fs_normal(in: VertexOutput) -> @location(0) vec4f {
    let texel = textureSampleLevel(source, source_sampler, in.uv, 0.0);
    let normal = texel.xyz * 2.0 - 1.0;
    // `max` avoids dividing by zero where opposite directions cancel out.
    let unit = normal / max(length(normal), 1e-4);
    return vec4f(unit * 0.5 + 0.5, texel.a);
}
