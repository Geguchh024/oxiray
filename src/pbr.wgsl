// Physically based lighting formulas (GGX). Pure math without any bindings, so
// other shaders and the tests can use it too.
//
// n: surface normal, v: direction to the viewer, l: direction to the light,
// h: halfway between v and l. All have length 1.

const PI = 3.14159265;

struct Surface {
    // Color of light that enters the material and scatters back out. Metals have
    // none: they absorb everything that enters.
    diffuse: vec3f,
    // Fraction of light mirrored when looking straight at the surface.
    f0: vec3f,
    // 0 is a mirror, 1 is completely matte.
    roughness: f32,
}

fn make_surface(base_color: vec3f, metallic: f32, roughness: f32) -> Surface {
    var surface: Surface;
    surface.diffuse = base_color * (1.0 - metallic);
    // Nearly all non-metals mirror about 4%. Metals mirror much more, and tint it.
    surface.f0 = mix(vec3f(0.04), base_color, metallic);
    // At 0 the highlight of a point-like light would be infinitely small.
    surface.roughness = clamp(roughness, 0.045, 1.0);
    return surface;
}

// Think of the surface as many tiny mirrors. This is the share of them that face
// `h`, and so reflect the light to the viewer. Rougher means more spread out.
fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// The share of those mirrors not hidden behind others (Smith). It already includes
// the division by 4 * n_dot_l * n_dot_v from the full formula.
fn visibility_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let view = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let light = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(view + light, 1e-5);
}

// Every surface becomes a better mirror at shallow angles (Schlick).
fn fresnel_schlick(v_dot_h: f32, f0: vec3f) -> vec3f {
    return f0 + (1.0 - f0) * pow(1.0 - v_dot_h, 5.0);
}

// How much of the light arriving from `l` leaves towards `v`.
fn reflect_light(surface: Surface, n: vec3f, v: vec3f, l: vec3f) -> vec3f {
    let n_dot_l = saturate(dot(n, l));
    if n_dot_l == 0.0 {
        return vec3f(0.0); // the light is behind the surface
    }
    let h = normalize(v + l);
    let n_dot_v = max(dot(n, v), 1e-4);
    let fresnel = fresnel_schlick(saturate(dot(v, h)), surface.f0);
    let specular = fresnel
        * distribution_ggx(saturate(dot(n, h)), surface.roughness)
        * visibility_smith(n_dot_v, n_dot_l, surface.roughness);
    // Only light that wasn't mirrored can enter the material and scatter.
    let diffuse = (1.0 - fresnel) * surface.diffuse / PI;
    // The same light spreads over a larger area at a shallow angle: n_dot_l.
    return (diffuse + specular) * n_dot_l;
}

// The share of evenly spread surrounding light that is mirrored to the viewer. The
// exact answer needs a sum over all directions; this is Karis' fitted curve. It is
// cheap but rough: metals can come out up to 0.19 too dark (see the test).
fn reflect_ambient(f0: vec3f, roughness: f32, n_dot_v: f32) -> vec3f {
    let r = roughness * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
    let a = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    return f0 * (-1.04 * a + r.z) + (1.04 * a + r.w);
}
