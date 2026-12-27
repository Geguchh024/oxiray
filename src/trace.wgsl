// Finds what a ray hits. Made for being added to the end of other shader files. Needs
// blade.wgsl.

// One box of the tree. Must match `Node` in bvh.rs, where it is explained.
struct Node {
    min: vec3f,
    first: u32,
    max: vec3f,
    item_count: u32,
}

// One corner, and the way from there to the other two. The numbers of the corners are
// indices into `vertices`.
struct Triangle {
    a: vec3f,
    corner_a: u32,
    ab: vec3f,
    corner_b: u32,
    ac: vec3f,
    corner_c: u32,
}

// Must match `Vertex` in model.rs. A vec3f would have to start at a multiple of 16 bytes, so
// the first two are arrays.
struct Vertex {
    position: array<f32, 3>,
    normal: array<f32, 3>,
    uv: vec2f,
    tangent: vec4f,
}

// One copy of a mesh.
struct Instance {
    // Mesh space to world space, and back.
    to_world: mat4x4f,
    to_mesh: mat4x4f,
    // The box around the whole mesh, as an index into `nodes`.
    root: u32,
    // Index into the list of materials.
    material: u32,
}

// Everything a ray can hit. See `Scene` in ray_tracer.rs. First come the boxes around the
// grass, then those of all meshes, one mesh after the other.
@group(1) @binding(0) var<storage, read> nodes: array<Node>;
@group(1) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(1) @binding(2) var<storage, read> instances: array<Instance>;
@group(1) @binding(3) var<storage, read> vertices: array<Vertex>;
@group(1) @binding(4) var<storage, read> bent_blades: array<BentBlade>;

// The distance if nothing was hit.
const NOTHING = 1e30;
// Must match bvh.rs.
const MAX_DEPTH = 32;

struct Hit {
    // In units of the length of the ray's direction.
    distance: f32,
    // The number of the triangle or the blade.
    item: u32,
    // Or one of these two. With a distance of NOTHING, the rest means nothing.
    instance: u32,
}
const GRASS = 0xffffffffu;
const GROUND = 0xfffffffeu;

// The closest thing a ray hits, but without the grass. All in world space. `ground_size` is
// explained at `distance_to_ground`.
fn trace_solid(origin: vec3f, direction: vec3f, ground_size: f32) -> Hit {
    var hit = Hit(distance_to_ground(origin, direction, ground_size), 0, GROUND);
    for (var i = 0u; i < arrayLength(&instances); i++) {
        // Moving the ray is much less work than moving the whole mesh. The direction may
        // change its length, which keeps the distances the same as in world space.
        let to_mesh = instances[i].to_mesh;
        let distance = trace_tree(
            false,
            instances[i].root,
            (to_mesh * vec4f(origin, 1.0)).xyz,
            (to_mesh * vec4f(direction, 0.0)).xyz,
            &hit,
        );
        if distance < hit.distance {
            hit.distance = distance;
            hit.instance = i;
        }
    }
    return hit;
}

// Replaces `hit` if there is a blade in front of it. Much more work than `trace_solid`, so
// it is good to know already where the ray ends.
fn trace_grass(origin: vec3f, direction: vec3f, hit: ptr<function, Hit>) {
    let distance = trace_tree(true, 0, origin, direction, hit);
    if distance < (*hit).distance {
        (*hit).distance = distance;
        (*hit).instance = GRASS;
    }
}

// The distance to a flat square at height 0, around the middle of the world. `size` is the
// length of its sides. NOTHING if the ray misses it.
fn distance_to_ground(origin: vec3f, direction: vec3f, size: f32) -> f32 {
    if direction.y == 0.0 {
        return NOTHING; // Parallel to the ground.
    }
    let distance = -origin.y / direction.y;
    let place = abs(origin.xz + direction.xz * distance);
    if distance > 0.0 && max(place.x, place.y) < size * 0.5 {
        return distance;
    }
    return NOTHING;
}

// Like `traced_sunlight`, but for a place on the ground.
fn traced_sunlight_on_ground(position: vec3f, to_light: vec3f) -> f32 {
    // 0.1 mm up, like there. The ground itself is never in the way of the sun.
    let blocked = is_blocked(position + vec3f(0.0, 0.0001, 0.0), to_light);
    return select(1.0, 0.0, blocked);
}

// Whether a ray hits a mesh at all. Doesn't know the grass yet. Faster than `trace`, because it can stop at the first
// triangle it finds.
fn is_blocked(origin: vec3f, direction: vec3f) -> bool {
    for (var i = 0u; i < arrayLength(&instances); i++) {
        let to_mesh = instances[i].to_mesh;
        if is_blocked_by_mesh(
            instances[i].root,
            (to_mesh * vec4f(origin, 1.0)).xyz,
            (to_mesh * vec4f(direction, 0.0)).xyz,
        ) {
            return true;
        }
    }
    return false;
}

// 1 if the sun can be seen from the place that was hit, otherwise 0. Follows a second ray
// from there to the sun.
fn traced_sunlight(hit: Hit, weights: vec3f, to_light: vec3f) -> f32 {
    if dot(smooth_normal(hit, weights), to_light) <= 0.0 {
        return 0.0; // Faces away from the sun, so the object itself is in the way.
    }
    // The mesh is made of flat triangles, but is lit as if it was round. Where the sun only
    // grazes it, whole triangles would be in the shadow of their neighbors. So start on the
    // round surface: go up to the plane that touches it at each corner, and take the average.
    // This is Hanika's method from "Hacking the Shadow Terminator".
    let triangle = triangles[hit.item];
    let place = triangle.a + triangle.ab * weights.y + triangle.ac * weights.z;
    let corners = array(triangle.corner_a, triangle.corner_b, triangle.corner_c);
    var start = vec3f(0.0);
    for (var i = 0; i < 3; i++) {
        let vertex = vertices[corners[i]];
        let normal = normalize(to_vec3f(vertex.normal));
        let below = min(dot(place - to_vec3f(vertex.position), normal), 0.0);
        start += (place - normal * below) * weights[i];
    }
    let world = (instances[hit.instance].to_world * vec4f(start, 1.0)).xyz;
    // 0.1 mm more, or rounding errors could make the ray hit the triangle it starts on.
    let blocked = is_blocked(world + flat_normal(hit) * 0.0001, to_light);
    return select(1.0, 0.0, blocked);
}

// Where the ray hit the triangle: how much each corner counts there, adding up to 1. Also
// works for other rays that would only hit the triangle if it was larger.
fn corner_weights(hit: Hit, origin: vec3f, direction: vec3f) -> vec3f {
    let to_mesh = instances[hit.instance].to_mesh;
    let mesh_direction = (to_mesh * vec4f(direction, 0.0)).xyz;
    let triangle = triangles[hit.item];
    let from_a = (to_mesh * vec4f(origin, 1.0)).xyz - triangle.a;
    // The same as in `distance_to_triangle`.
    let p = cross(mesh_direction, triangle.ac);
    let determinant = dot(triangle.ab, p);
    let u = dot(from_a, p) / determinant;
    let v = dot(mesh_direction, cross(from_a, triangle.ab)) / determinant;
    return vec3f(1.0 - u - v, u, v);
}

fn interpolate_uv(hit: Hit, weights: vec3f) -> vec2f {
    let triangle = triangles[hit.item];
    return vertices[triangle.corner_a].uv * weights.x
        + vertices[triangle.corner_b].uv * weights.y
        + vertices[triangle.corner_c].uv * weights.z;
}

// The normal of the round surface that the triangles stand for, in world space.
fn smooth_normal(hit: Hit, weights: vec3f) -> vec3f {
    let triangle = triangles[hit.item];
    let normal = to_vec3f(vertices[triangle.corner_a].normal) * weights.x
        + to_vec3f(vertices[triangle.corner_b].normal) * weights.y
        + to_vec3f(vertices[triangle.corner_c].normal) * weights.z;
    return normal_to_world(hit, normal);
}

// The direction the triangle itself faces, in world space.
fn flat_normal(hit: Hit) -> vec3f {
    let triangle = triangles[hit.item];
    return normal_to_world(hit, cross(triangle.ab, triangle.ac));
}

// Stretching a mesh tilts its surfaces. This keeps the normal perpendicular.
fn normal_to_world(hit: Hit, normal: vec3f) -> vec3f {
    let to_mesh = instances[hit.instance].to_mesh;
    let to_mesh_3x3 = mat3x3f(to_mesh[0].xyz, to_mesh[1].xyz, to_mesh[2].xyz);
    return normalize(transpose(to_mesh_3x3) * normal);
}

// See `Vertex` in model.rs. In world space.
fn smooth_tangent(hit: Hit, weights: vec3f) -> vec4f {
    let triangle = triangles[hit.item];
    let a = vertices[triangle.corner_a].tangent;
    let tangent = a.xyz * weights.x
        + vertices[triangle.corner_b].tangent.xyz * weights.y
        + vertices[triangle.corner_c].tangent.xyz * weights.z;
    let world = (instances[hit.instance].to_world * vec4f(tangent, 0.0)).xyz;
    // `max` keeps the zero tangent of meshes without tangents at zero.
    return vec4f(world / max(length(world), 1e-20), a.w);
}

fn to_vec3f(numbers: array<f32, 3>) -> vec3f {
    return vec3f(numbers[0], numbers[1], numbers[2]);
}

// Returns the distance to the closest item in a tree that is closer than `hit`, and stores its
// number there. With `grass`, the items are blades, and everything is in world space.
// Otherwise they are triangles, and everything is in mesh space.
fn trace_tree(
    grass: bool,
    root: u32,
    origin: vec3f,
    direction: vec3f,
    hit: ptr<function, Hit>,
) -> f32 {
    let inverse = invert(direction);
    var closest = (*hit).distance;
    // Shaders have no recursion and no growing lists. This is enough, because at most one
    // box per level of the tree has to wait. Storing the distances here as well would save a
    // little work, but then the list gets too big for the fast memory of some GPUs. On an AMD
    // Radeon 780M, that made the desktop version two to four times slower.
    var stack: array<u32, MAX_DEPTH>;
    stack[0] = root;
    var waiting = 1u;
    while waiting > 0 {
        waiting--;
        var index = stack[waiting];
        // Something closer may have been found since this box was put on the stack.
        if distance_to_box(index, origin, inverse) >= closest {
            continue;
        }
        // Go down to the items, always into the closer box. A hit in there often makes
        // the other one unnecessary.
        var missed = false;
        while nodes[index].item_count == 0 {
            let first = nodes[index].first;
            let to_first = distance_to_box(first, origin, inverse);
            let to_second = distance_to_box(first + 1, origin, inverse);
            if min(to_first, to_second) >= closest {
                missed = true;
                break;
            }
            let first_is_closer = to_first <= to_second;
            if max(to_first, to_second) < closest {
                stack[waiting] = select(first, first + 1, first_is_closer);
                waiting++;
            }
            index = select(first + 1, first, first_is_closer);
        }
        if missed {
            continue;
        }
        let first = nodes[index].first;
        for (var i = first; i < first + nodes[index].item_count; i++) {
            var distance = NOTHING;
            if grass {
                distance = cross_blade(i, origin, direction).distance;
            } else {
                distance = distance_to_triangle(i, origin, direction);
            }
            if distance < closest {
                closest = distance;
                (*hit).item = i;
            }
        }
    }
    return closest;
}

// Whether there is any triangle in the way, in mesh space. Simpler than `trace_tree`, because
// no distances have to be compared.
fn is_blocked_by_mesh(root: u32, origin: vec3f, direction: vec3f) -> bool {
    let inverse = invert(direction);
    if distance_to_box(root, origin, inverse) == NOTHING {
        return false;
    }
    // Only boxes that the ray hits get in here.
    var stack: array<u32, MAX_DEPTH>;
    var waiting = 0u;
    var index = root;
    loop {
        let first = nodes[index].first;
        let count = nodes[index].item_count;
        for (var i = first; i < first + count; i++) {
            if distance_to_triangle(i, origin, direction) < NOTHING {
                return true;
            }
        }
        if count == 0 {
            let hits_first = distance_to_box(first, origin, inverse) < NOTHING;
            let hits_second = distance_to_box(first + 1, origin, inverse) < NOTHING;
            if hits_first && hits_second {
                stack[waiting] = first + 1;
                waiting++;
            }
            if hits_first || hits_second {
                index = select(first + 1, first, hits_first);
                continue;
            }
        }
        if waiting == 0 {
            break;
        }
        waiting--;
        index = stack[waiting];
    }
    return false;
}

// 1 / direction, for `distance_to_box`.
fn invert(direction: vec3f) -> vec3f {
    // 0 / 0 has no useful answer, and that happens if a ray runs exactly along the side of
    // a box. So avoid 0.
    return 1.0 / select(direction, vec3f(1e-20), abs(direction) < vec3f(1e-20));
}

// Between the two planes of each axis the ray is inside a part of space. It hits the box if
// it is inside all three at the same time. The distance is 0 if it starts inside. `inverse`
// is 1 / direction.
fn distance_to_box(node: u32, origin: vec3f, inverse: vec3f) -> f32 {
    let to_min = (nodes[node].min - origin) * inverse;
    let to_max = (nodes[node].max - origin) * inverse;
    let nearer = min(to_min, to_max);
    let farther = max(to_min, to_max);
    let enter = max(max(nearer.x, nearer.y), max(nearer.z, 0.0));
    // A little farther, or rounding errors could make a ray miss the box when it hits a
    // triangle right at the edge.
    let leave = min(min(farther.x, farther.y), farther.z) * 1.0000005;
    return select(NOTHING, enter, enter <= leave);
}

// The Möller-Trumbore method. Hits both sides of the triangle.
fn distance_to_triangle(index: u32, origin: vec3f, direction: vec3f) -> f32 {
    let triangle = triangles[index];
    let p = cross(direction, triangle.ac);
    let determinant = dot(triangle.ab, p);
    if determinant == 0.0 {
        return NOTHING; // The ray runs along the triangle.
    }
    let from_a = origin - triangle.a;
    let u = dot(from_a, p) / determinant;
    let q = cross(from_a, triangle.ab);
    let v = dot(direction, q) / determinant;
    let distance = dot(triangle.ac, q) / determinant;
    let inside = u >= 0.0 && v >= 0.0 && u + v <= 1.0;
    return select(NOTHING, distance, inside && distance > 0.0);
}

// Where a ray goes through a blade.
struct Crossing {
    distance: f32,
    // From 0 (root) to 1 (tip).
    along: f32,
    // From -1 (left edge) to 1 (right edge).
    across: f32,
}

// A blade consists of three flat pieces, one behind the other, that all contain the direction
// of its flat side. Seen along that direction, the ray and the pieces are just lines. So it is
// enough to find out where these cross, and then whether the ray is too far left or right. That
// is less work than testing the 5 triangles that the normal view draws, with the same result.
fn cross_blade(index: u32, origin: vec3f, direction: vec3f) -> Crossing {
    let blade = bent_blades[index];
    let right = vec2f(blade.right_x, blade.right_z);
    let start = to_blade(right, origin - vec3f(blade.root.x, 0.0, blade.root.y));
    let ray = to_blade(right, direction);

    // The joints between the pieces, seen from the start of the ray. Which side of the ray
    // each one is on is the sign of `sides`.
    let joints = array(-start, blade.low - start, blade.high - start, blade.tip - start);
    let sides = vec4f(
        ray.y * joints[0].z - ray.z * joints[0].y,
        ray.y * joints[1].z - ray.z * joints[1].y,
        ray.y * joints[2].z - ray.z * joints[2].y,
        ray.y * joints[3].z - ray.z * joints[3].y,
    );
    var closest = Crossing(NOTHING, 0.0, 0.0);
    for (var i = 0; i < 3; i++) {
        if (sides[i] >= 0.0) == (sides[i + 1] >= 0.0) {
            continue;
        }
        let part = sides[i] / (sides[i] - sides[i + 1]);
        let place = mix(joints[i], joints[i + 1], part);
        let distance = dot(place.yz, ray.yz) / dot(ray.yz, ray.yz);
        // `to_blade` stretches by the length of `right`, so this has it twice.
        let width = dot(right, right) * mix(
            blade_width(f32(i) / 3.0),
            blade_width(f32(i + 1) / 3.0),
            part,
        );
        let sideways = ray.x * distance - place.x;
        if distance > 0.0 && distance < closest.distance && abs(sideways) <= width {
            closest = Crossing(distance, (f32(i) + part) / 3.0, sideways / width);
        }
    }
    return closest;
}
