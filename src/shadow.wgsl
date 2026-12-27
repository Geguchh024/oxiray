// Draws meshes into the shadow map. There is no fragment shader: only
// the depth is stored. frame.wgsl is added to the end of this file when it is compiled.

// The @location numbers must match renderer.rs.
struct VertexInput {
    @location(0) position: vec3f,
    // One matrix per copy of the mesh, as four columns.
    @location(8) model_0: vec4f,
    @location(9) model_1: vec4f,
    @location(10) model_2: vec4f,
    @location(11) model_3: vec4f,
}

@vertex
fn vs_shadow(in: VertexInput) -> @builtin(position) vec4f {
    let model = mat4x4f(in.model_0, in.model_1, in.model_2, in.model_3);
    return shadow_map_place((model * vec4f(in.position, 1.0)).xyz);
}
