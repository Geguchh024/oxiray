// Turns a material and the light around it into a color. Shared by the normal view
// (mesh.wgsl) and the ray tracer (ray_tracer.wgsl), so that both look the same. Needs
// frame.wgsl and pbr.wgsl.

// Must match `MaterialFactors` in model.rs.
struct Material {
    base_color: vec4f,
    emissive: vec3f,
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    occlusion_strength: f32,
}

// What the five texture maps say about one spot.
struct Texels {
    base_color: vec3f,
    // Green is roughness, blue is metallic.
    metallic_roughness: vec3f,
    normal: vec3f,
    occlusion: f32,
    emissive: vec3f,
}

// A spot on a surface, in world space.
struct Spot {
    position: vec3f,
    // The smooth normal of the mesh.
    normal: vec3f,
    // See `Vertex` in model.rs.
    tangent: vec4f,
}

// The color of a spot as the camera sees it. `sunlight` is how much of the sun reaches it,
// from 0 to 1. Everything here is linear light. The GPU converts it to sRGB when writing.
fn light_spot(spot: Spot, material: Material, texels: Texels, sunlight: f32) -> vec3f {
    let surface = make_surface(
        texels.base_color * material.base_color.rgb,
        texels.metallic_roughness.b * material.metallic,
        texels.metallic_roughness.g * material.roughness,
    );
    let n = detailed_normal(spot, texels.normal, material.normal_scale);
    let v = normalize(frame.camera_position.xyz - spot.position);

    let light = light_at(spot.position);
    let direct = reflect_light(surface, n, v, light.direction) * light.color * sunlight;

    // A mirror-like surface shows what lies in the reflected direction. Without
    // this part metals would be almost black, as they have no diffuse color.
    let mirrored = reflect_ambient(surface.f0, surface.roughness, saturate(dot(n, v)));
    let ambient = ambient_light(n) * surface.diffuse * (1.0 - mirrored)
        + ambient_light(reflect(-v, n)) * mirrored;
    // Occlusion marks creases that surrounding light hardly reaches. It says
    // nothing about the direct light, which has real shadows.
    let occlusion = 1.0 + (texels.occlusion - 1.0) * material.occlusion_strength;

    return direct + ambient * occlusion + texels.emissive * material.emissive;
}

// Adds the fine detail of the normal map to the smooth normal of the mesh. The map
// stores directions relative to the surface: x along the tangent, y along the
// bitangent, z straight out.
fn detailed_normal(spot: Spot, texel: vec3f, scale: f32) -> vec3f {
    let detail = (texel * 2.0 - 1.0) * vec3f(vec2f(scale), 1.0);
    let tangent = spot.tangent.xyz;
    let bitangent = cross(spot.normal, tangent) * spot.tangent.w;
    return normalize(tangent * detail.x + bitangent * detail.y + spot.normal * detail.z);
}
