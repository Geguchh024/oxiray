// Draws meshes. surface.wgsl, sunlight.wgsl, lighting.wgsl, frame.wgsl (camera and light) and
// pbr.wgsl (lighting formulas) are added to the end of this file when it is compiled.

// Groups are ordered by how often they change: 0 and 1 once per frame (in frame.wgsl and
// sunlight.wgsl), 2 once per mesh.
@group(2) @binding(0) var<uniform> material: Material;
@group(2) @binding(1) var material_sampler: sampler;
@group(2) @binding(2) var base_color_map: texture_2d<f32>;
@group(2) @binding(3) var metallic_roughness_map: texture_2d<f32>;
@group(2) @binding(4) var normal_map: texture_2d<f32>;
@group(2) @binding(5) var occlusion_map: texture_2d<f32>;
@group(2) @binding(6) var emissive_map: texture_2d<f32>;

// One per corner. The @location numbers must match renderer.rs.
struct VertexInput {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) tangent: vec4f,
}

// One per copy of the mesh. A matrix is too big for a single location, so it
// arrives as four columns.
struct InstanceInput {
    @location(8) model_0: vec4f,
    @location(9) model_1: vec4f,
    @location(10) model_2: vec4f,
    @location(11) model_3: vec4f,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) world_tangent: vec4f,
    @location(3) uv: vec2f,
}

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model = mat4x4f(
        instance.model_0,
        instance.model_1,
        instance.model_2,
        instance.model_3,
    );
    let world_position = model * vec4f(vertex.position, 1.0);
    let tangent = (model * vec4f(vertex.tangent.xyz, 0.0)).xyz;

    var out: VertexOutput;
    out.clip_position = frame.view_projection * world_position;
    out.world_position = world_position.xyz;
    out.world_normal = normalize(normal_matrix(model) * vertex.normal);
    // `max` keeps the zero tangent of meshes without tangents at zero.
    out.world_tangent = vec4f(tangent / max(length(tangent), 1e-20), vertex.tangent.w);
    out.uv = vertex.uv;
    return out;
}

// Stretching a mesh tilts its surfaces, so multiplying a normal by the model
// matrix would leave it no longer perpendicular. This matrix keeps it so. The
// result still needs normalizing.
fn normal_matrix(model: mat4x4f) -> mat3x3f {
    let x = model[0].xyz;
    let y = model[1].xyz;
    let z = model[2].xyz;
    return mat3x3f(cross(y, z), cross(z, x), cross(x, y));
}

// Only stores what kind of surface this is and which way it faces, see prepass.rs.
@fragment
fn fs_prepass(in: VertexOutput) -> Found {
    return encode_surface(normalize(in.world_normal), KIND_MESH, vec3f(0.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    var texels: Texels;
    texels.base_color = textureSample(base_color_map, material_sampler, in.uv).rgb;
    texels.metallic_roughness = textureSample(metallic_roughness_map, material_sampler, in.uv).rgb;
    texels.normal = textureSample(normal_map, material_sampler, in.uv).rgb;
    texels.occlusion = textureSample(occlusion_map, material_sampler, in.uv).r;
    texels.emissive = textureSample(emissive_map, material_sampler, in.uv).rgb;

    let spot = Spot(in.world_position, in.world_normal, in.world_tangent);
    var light: f32;
    if frame.ray_spacing != 0 {
        light = sunlight_from_rays(in.clip_position);
    } else {
        // The shadow map doesn't know the fine detail of the normal map, only the mesh.
        light = sunlight_on_surface(in.world_position, normalize(in.world_normal));
    }
    return vec4f(to_screen(light_spot(spot, material, texels, light)), 1.0);
}
