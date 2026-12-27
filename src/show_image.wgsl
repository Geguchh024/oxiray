// Copies an image to the window. Both must have the same size.

@group(0) @binding(0) var image: texture_2d<f32>;

// One triangle that is large enough to cover the whole window.
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32(index & 1), f32(index >> 1));
    return vec4f(corner * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    // Blended with the background where it is transparent.
    return textureLoad(image, vec2u(position.xy), 0);
}
