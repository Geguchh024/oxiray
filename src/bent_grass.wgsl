// Works out once per frame how the wind bends every blade, and fits the boxes of the tree to
// them. Each ray tests many blades, and each blade is tested by many rays, so doing it there
// would be a lot of repeated work. blade.wgsl, frame.wgsl, noise.wgsl and pbr.wgsl are added to
// the end of this file when it is compiled.

@group(1) @binding(0) var<storage, read> blades: array<Blade>;
@group(1) @binding(1) var<storage, read_write> bent_blades: array<BentBlade>;

// One box of the tree. Must match `Node` in bvh.rs, where it is explained.
struct Node {
    min: vec3f,
    first: u32,
    max: vec3f,
    count_and_next: u32,
}

// Some neighbors in the list of boxes.
struct Level {
    first: u32,
    count: u32,
}

// The boxes around the grass come first. See `Scene` in ray_scene.rs.
@group(2) @binding(0) var<storage, read_write> nodes: array<Node>;
@group(2) @binding(1) var<uniform> level: Level;

// Must match `GROUP_SIZE` in bent_grass.rs, like the one below.
@compute @workgroup_size(64)
fn bend_blades(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&blades) {
        return; // The last group is usually not full.
    }
    let blade = blades[id.x];
    let bend = bend_in_wind(blade, frame.time);
    let right = blade_right(blade.facing).xz * blade.width * 0.5;

    var bent: BentBlade;
    bent.low = to_blade(right, point_on_blade(blade.length, bend, 1.0 / 3.0));
    bent.high = to_blade(right, point_on_blade(blade.length, bend, 2.0 / 3.0));
    bent.tip = to_blade(right, point_on_blade(blade.length, bend, 1.0));
    bent.right_x = right.x;
    bent.right_z = right.y;
    bent.tint = blade.tint;
    bent.root = blade.root.xz;
    bent.bend = bend;
    bent_blades[id.x] = bent;
}

// Makes some boxes as small as possible. What is inside of them must be ready. So this runs
// once for each level of the tree, starting with the innermost boxes.
@compute @workgroup_size(64)
fn fit_boxes(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= level.count {
        return;
    }
    let index = level.first + id.x;
    let first = nodes[index].first;
    let blade_count = nodes[index].count_and_next & 7;
    var bounds: Bounds;
    if blade_count == 0 {
        bounds.min = min(nodes[first].min, nodes[first + 1].min);
        bounds.max = max(nodes[first].max, nodes[first + 1].max);
    } else {
        bounds = blade_bounds(first);
        for (var i = 1u; i < blade_count; i++) {
            let next = blade_bounds(first + i);
            bounds.min = min(bounds.min, next.min);
            bounds.max = max(bounds.max, next.max);
        }
    }
    nodes[index].min = bounds.min;
    nodes[index].max = bounds.max;
}

struct Bounds {
    min: vec3f,
    max: vec3f,
}

// The smallest box around a blade. Between its joints a blade is straight, so nothing else can
// stick out.
fn blade_bounds(index: u32) -> Bounds {
    let blade = bent_blades[index];
    let right = vec2f(blade.right_x, blade.right_z);
    let joints = array(vec3f(0.0), blade.low, blade.high, blade.tip);
    var bounds = Bounds(vec3f(1e30), vec3f(-1e30));
    for (var i = 0; i < 4; i++) {
        let middle = from_blade(right, joints[i]);
        let to_edge = abs(vec3f(right.x, 0.0, right.y)) * blade_width(f32(i) / 3.0);
        bounds.min = min(bounds.min, middle - to_edge);
        bounds.max = max(bounds.max, middle + to_edge);
    }
    // 0.01 mm more, for rounding errors.
    let root = vec3f(blade.root.x, 0.0, blade.root.y);
    return Bounds(root + bounds.min - 1e-5, root + bounds.max + 1e-5);
}
