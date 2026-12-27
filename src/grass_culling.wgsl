// Finds the blades that can be seen, and simplifies distant ones (LOD, "level of
// detail"). frame.wgsl and noise.wgsl are added to the end of this file when it is
// compiled.

// Must match `Blade` in grass.rs.
struct Blade {
    root: vec3f,
    facing: f32,
    width: f32,
    length: f32,
    bend: f32,
    tint: f32,
}

// Tells the GPU what to draw. The order is fixed by WebGPU.
struct DrawArgs {
    corner_count: u32,
    // Atomic, because many blades are counted at the same time.
    blade_count: atomic<u32>,
    first_corner: u32,
    first_blade: u32,
}

@group(1) @binding(0) var<storage, read> blades: array<Blade>;
// Near blades in the first half, distant ones in the second.
@group(1) @binding(1) var<storage, read_write> visible_blades: array<Blade>;
@group(1) @binding(2) var<storage, read_write> draw_args: array<DrawArgs, 2>;

// All distances are in meters. Up to here, every blade is drawn...
const FULL_DETAIL = 1.0;
// ...and from here on, only this part of them, plus those that are fading out.
const LEAST_DETAIL = 4.0;
const LEAST_PART = 0.5;
// From here on, blades have fewer corners.
const FEWER_CORNERS = 1.5;
// Blades that are about to disappear get thinner first. This part of all blades is
// doing that at any distance.
const FADING = 0.1;

// Runs once per blade. The GPU works in groups of 64. Must match `GROUP_SIZE` in
// grass_culling.rs.
@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3u) {
    let blade_count = arrayLength(&blades);
    // The last group is usually not full.
    if id.x >= blade_count {
        return;
    }
    var blade = blades[id.x];
    let distance = distance(blade.root, frame.camera_position.xyz);

    // A random number from 0 to 1, always the same for the same blade. So the blades below
    // 0.5, for example, are half of them, spread evenly over the lawn.
    let rank = random(vec2i(vec2u(id.x, 0u)));
    let far = saturate((distance - FULL_DETAIL) / (LEAST_DETAIL - FULL_DETAIL));
    let part = mix(1.0 + FADING, LEAST_PART + FADING, far);
    if rank >= part {
        return;
    }
    blade.width *= saturate((part - rank) / FADING) / remaining_width(part);

    // However the wind bends a blade, it never gets longer. So it always stays inside a
    // ball around its root. A larger ball also contains its shadow on the ground: the
    // lower the sun, the larger. Shadows can be in view when their blade is not.
    if is_in_view(blade.root, blade.length / frame.to_light.y + blade.width) {
        // Returns the old count, so every blade gets a place of its own.
        let lod = select(0u, 1u, distance > FEWER_CORNERS);
        let place = atomicAdd(&draw_args[lod].blade_count, 1u);
        visible_blades[lod * blade_count + place] = blade;
    }
}

// How much of the width of all blades together is left when only this part is drawn, and
// the last ones are thinner. Dividing by it makes the lawn look equally dense everywhere.
fn remaining_width(part: f32) -> f32 {
    // Near the camera, some of the thinner places are not in use.
    let unused = max(part - 1.0, 0.0);
    return part - FADING / 2.0 - unused * unused / (2.0 * FADING);
}

// Whether any part of a ball may be on the screen. Can be wrong for a ball just outside
// a corner of the screen, but only by keeping it, which is harmless.
fn is_in_view(center: vec3f, radius: f32) -> bool {
    // A point is on the screen if -w <= x <= w and -w <= y <= w in clip space, and it is
    // not too close if z <= w. Each of these is a plane in the world. There is nothing to
    // check at the far end, because the view has none.
    let rows = transpose(frame.view_projection);
    let planes = array(
        rows[3] + rows[0],
        rows[3] - rows[0],
        rows[3] + rows[1],
        rows[3] - rows[1],
        rows[3] - rows[2],
    );
    for (var i = 0; i < 5; i++) {
        let plane = planes[i];
        // Positive on the visible side. Dividing by the length of xyz gives meters.
        let distance = dot(plane, vec4f(center, 1.0)) / length(plane.xyz);
        if distance < -radius {
            return false;
        }
    }
    return true;
}
