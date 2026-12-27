// Runs the formulas of pbr.wgsl for the tests in renderer.rs.

@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;

const STEPS = 512u;

// Adds up light from every direction above the surface, all of brightness 1. For
// each roughness and view angle it returns:
// x: the light a perfect mirror material (f0 = 1) sends to the viewer
// y: the same for a white non-metal
// z: the area of the tiny mirrors, seen from above
// w: the approximation in `reflect_ambient`
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let roughness = f32(id.x + 1u) * 0.2;
    let n = vec3f(0.0, 0.0, 1.0);
    let n_dot_v = f32(id.y + 1u) * 0.25;
    let v = vec3f(sqrt(1.0 - n_dot_v * n_dot_v), 0.0, n_dot_v);
    let mirror = make_surface(vec3f(1.0), 1.0, roughness);
    let white = make_surface(vec3f(1.0), 0.0, roughness);

    // Highlights can be tiny, so evenly spread samples would miss them. Instead, pick
    // the tiny mirror `h` first, with most samples close to the normal, and work out
    // which light direction it reflects to the viewer.
    var sum = vec3f(0.0);
    for (var i = 0u; i < STEPS; i++) {
        let t = (f32(i) + 0.5) / f32(STEPS);
        let z = 1.0 - t * t * t * t;
        let size = 4.0 * t * t * t * 2.0 * PI / f32(STEPS * STEPS);
        for (var j = 0u; j < STEPS; j++) {
            let phi = (f32(j) + 0.5) / f32(STEPS) * 2.0 * PI;
            let r = sqrt(1.0 - z * z);
            let h = vec3f(r * cos(phi), r * sin(phi), z);
            sum.z += distribution_ggx(z, roughness) * z * size;
            // Mirroring stretches the area around `h` by this much.
            let stretch = 4.0 * dot(v, h);
            if stretch > 0.0 {
                let l = reflect(-v, h);
                sum.x += reflect_light(mirror, n, v, l).x * stretch * size;
                sum.y += reflect_light(white, n, v, l).x * stretch * size;
            }
        }
    }
    results[id.y * 5u + id.x] = vec4f(sum, reflect_ambient(vec3f(1.0), roughness, n_dot_v).x);
}
