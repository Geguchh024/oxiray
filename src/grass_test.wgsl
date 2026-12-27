// Runs the wind of blade.wgsl for the test in grass.rs.

@group(0) @binding(0) var<storage, read_write> tips: array<vec4f>;

const BLADES = 64u;

// Writes the tip of 64 different blades (x) at 256 moments, 1/60 s apart (y). They
// all grow at height 0. w is the length of the blade, measured along its curve.
@compute @workgroup_size(8, 8)
fn test_main(@builtin(global_invocation_id) id: vec3u) {
    let number = f32(id.x);
    var blade: Blade;
    blade.root = vec3f(fract(number * 0.37) * 4.0 - 2.0, 0.0, fract(number * 0.71) * 4.0 - 2.0);
    blade.facing = number * 0.61;
    blade.length = 0.03 + 0.06 * fract(number * 0.23);
    blade.bend = 0.3 + 1.2 * fract(number * 0.47);

    let bend = bend_in_wind(blade, f32(id.y) / 60.0);
    var measured = 0.0;
    var previous = blade.root;
    for (var i = 1u; i <= 100u; i++) {
        let point = blade.root + point_on_blade(blade.length, bend, f32(i) / 100.0);
        measured += distance(previous, point);
        previous = point;
    }
    tips[id.y * BLADES + id.x] = vec4f(previous, measured / blade.length);
}
