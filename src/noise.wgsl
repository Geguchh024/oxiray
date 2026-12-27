// Smooth random numbers from 0 to 1: every whole coordinate has its own random
// value, and the places in between are blended.
fn noise(position: vec2f) -> f32 {
    let corner = floor(position);
    let cell = vec2i(corner);
    let blend = smoothstep(vec2f(0.0), vec2f(1.0), position - corner);
    return mix(
        mix(random(cell), random(cell + vec2i(1, 0)), blend.x),
        mix(random(cell + vec2i(0, 1)), random(cell + vec2i(1, 1)), blend.x),
        blend.y,
    );
}

// Always the same number for the same cell. Whole-number math, because it gives
// exactly the same result on every GPU.
fn random(cell: vec2i) -> f32 {
    var bits = (u32(cell.x) * 0x9e3779b1u) ^ (u32(cell.y) * 0x85ebca77u);
    bits = (bits ^ (bits >> 15u)) * 0x2c1b3c6du;
    bits = (bits ^ (bits >> 12u)) * 0x297a2d39u;
    return f32(bits ^ (bits >> 15u)) / 4294967295.0;
}
