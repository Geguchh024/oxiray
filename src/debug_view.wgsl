// Shows what the prepass has stored, for checking it. surface.wgsl and frame.wgsl are added to
// the end of this file when it is compiled.

@group(1) @binding(0) var depth_image: texture_depth_2d;
@group(1) @binding(1) var normal_image: texture_2d<f32>;

// One triangle that is large enough to cover the whole window.
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32(index & 1), f32(index >> 1));
    return vec4f(corner * 4.0 - 1.0, 0.0, 1.0);
}

// The nearer, the brighter: half as bright for every meter. The stored numbers themselves would
// be almost black everywhere, because most of their range is used right in front of the camera.
@fragment
fn fs_depth(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2u(position.xy);
    let depth = textureLoad(depth_image, pixel, 0);
    if depth == 0.0 {
        return vec4f(0.0, 0.0, 0.0, 1.0); // Nothing there, only the sky.
    }
    let surface = position_from_depth(pixel, textureDimensions(depth_image), depth);
    let distance = distance(surface, frame.camera_position.xyz);
    return vec4f(vec3f(exp2(-distance)), 1.0);
}

// Red, green and blue say how far the surface faces towards x, y (up) and z. Medium gray would
// be 0, so what faces up is green.
@fragment
fn fs_normals(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2u(position.xy);
    if textureLoad(depth_image, pixel, 0) == 0.0 {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let normal = decode_normal(textureLoad(normal_image, pixel, 0));
    // The GPU makes everything brighter when it converts to sRGB. This makes up for that, so
    // that the colors look like those of a normal map.
    return vec4f(pow(normal * 0.5 + 0.5, vec3f(2.2)), 1.0);
}
