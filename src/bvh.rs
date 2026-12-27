//! A tree of boxes ("bounding volume hierarchy") around many items, such as the triangles of
//! a mesh. A ray that misses a box also misses everything inside, so it only has to look at a
//! few items.

use std::collections::VecDeque;

use glam::Vec3;

use crate::model::Mesh;

/// A box with more items than this is always divided.
const MAX_LEAF_ITEMS: usize = 4;
/// The most boxes that may be inside each other. The ray tracer has to reserve memory for
/// this many. Must match trace.wgsl.
const MAX_DEPTH: usize = 32;
/// How many slices to cut a box into when looking for the best place to divide it.
const BINS: usize = 16;
/// How long testing a triangle takes, compared to looking into a box and testing the two
/// inside. A guess: only the balance between more boxes and more triangles depends on it.
const TRIANGLE_COST: f32 = 1.0;

/// One box, exactly as it will be laid out in GPU memory.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Node {
    pub min: Vec3,
    /// With items: the index of the first one. Otherwise: the index of the first of the two
    /// boxes inside. The second comes right after it.
    pub first: u32,
    pub max: Vec3,
    /// Two numbers in one, to keep the box small: `item_count` in the lowest 3 bits, and `next` in
    /// the others.
    pub count_and_next: u32,
}

impl Node {
    /// `next` is where a ray goes on when it is done with this box and everything inside: the
    /// index of another box, or 0 if there is nothing left. That way it needs no list of the
    /// boxes that still have to wait.
    pub fn new(bounds: Bounds, first: u32, item_count: u32, next: u32) -> Self {
        assert!(item_count < 8 && next < 1 << 29);
        Self {
            min: bounds.min,
            first,
            max: bounds.max,
            count_and_next: next << 3 | item_count,
        }
    }

    /// 0 if there are boxes inside instead of items.
    pub fn item_count(&self) -> u32 {
        self.count_and_next & 7
    }

    pub fn next(&self) -> u32 {
        self.count_and_next >> 3
    }

    pub fn bounds(&self) -> Bounds {
        Bounds {
            min: self.min,
            max: self.max,
        }
    }
}

pub struct Bvh {
    /// The first one contains the whole mesh. Empty if the mesh is.
    pub nodes: Vec<Node>,
    /// The corners of each triangle, as indices into `Mesh::vertices`. Sorted so that the
    /// triangles in a box are next to each other.
    pub triangles: Vec<[u32; 3]>,
}

impl Bvh {
    /// Uses the space of the mesh, not of the world, so that all its instances can share
    /// the tree, and moving one doesn't change it.
    pub fn new(mesh: &Mesh) -> Self {
        let (triangles, _) = mesh.indices.as_chunks::<3>();
        let boxes = triangles.iter().map(|corners| {
            Bounds::around(corners.map(|corner| mesh.vertices[corner as usize].position))
        });
        let (nodes, order) = build_tree(boxes, TRIANGLE_COST);
        Self {
            nodes,
            triangles: order.into_iter().map(|i| triangles[i as usize]).collect(),
        }
    }
}

/// Builds a tree around items that are inside the given boxes. The first node contains
/// everything. There is none if there are no items. The nodes are sorted by their depth, so
/// everything inside a box comes later in the list.
///
/// The nodes expect the items in a new order, which is returned as well: a list of their old
/// indices. `item_cost` is explained at `TRIANGLE_COST`.
pub fn build_tree(boxes: impl Iterator<Item = Bounds>, item_cost: f32) -> (Vec<Node>, Vec<u32>) {
    let mut items: Vec<Item> = (0..)
        .zip(boxes)
        .map(|(index, bounds)| Item {
            index,
            bounds,
            center: (bounds.min + bounds.max) * 0.5,
        })
        .collect();

    let mut nodes = Vec::new();
    // Boxes that may still have to be divided: their index, their depth and their items.
    let mut todo = VecDeque::new();
    if !items.is_empty() {
        nodes.push(leaf(&items, 0, 0));
        todo.push_back((0, 1, 0..items.len()));
    }
    while let Some((index, depth, range)) = todo.pop_front() {
        let levels_left = MAX_DEPTH - depth;
        if levels_left == 0 {
            continue;
        }
        let first = range.start;
        let inside = &mut items[range.clone()];
        // Unusual items could make the tree very deep. If it is about to get too deep, cut the
        // list in the middle, which takes the fewest levels.
        let must_halve = inside.len().div_ceil(MAX_LEAF_ITEMS) > 1 << (levels_left - 1);
        let left_count = if must_halve {
            inside.len() / 2
        } else if let Some(left_count) = divide(inside, item_cost) {
            left_count
        } else {
            continue;
        };
        let (left, right) = inside.split_at(left_count);
        let children = nodes.len();
        let node: Node = nodes[index];
        // After the first box comes the second, and then whatever comes after both.
        nodes.push(leaf(left, first, children as u32 + 1));
        nodes.push(leaf(right, first + left_count, node.next()));
        nodes[index] = Node::new(node.bounds(), children as u32, 0, node.next());
        let middle = first + left_count;
        todo.push_back((children, depth + 1, first..middle));
        todo.push_back((children + 1, depth + 1, middle..range.end));
    }
    (nodes, items.iter().map(|item| item.index).collect())
}

struct Item {
    index: u32,
    bounds: Bounds,
    /// The middle of `bounds`. Decides on which side of a cut the item belongs.
    center: Vec3,
}

/// A box around some items that is not divided (yet). If there are too many of them, it will be, so
/// their number doesn't matter.
fn leaf(items: &[Item], first: usize, next: u32) -> Node {
    let bounds = items
        .iter()
        .fold(Bounds::EMPTY, |bounds, item| bounds.union(item.bounds));
    let item_count = items.len().min(MAX_LEAF_ITEMS + 1);
    Node::new(bounds, first as u32, item_count as u32, next)
}

/// Finds the best way to divide a box in two, and sorts its items accordingly. Returns
/// how many belong to the first half, or `None` if it is better not to divide the box.
///
/// The chance that a ray hits a box is proportional to the surface area of the box. So the
/// best cut is the one with the smallest sum of area x items on both sides. This is
/// called the surface area heuristic.
fn divide(items: &mut [Item], item_cost: f32) -> Option<usize> {
    let mut bounds = Bounds::EMPTY;
    let mut centers = Bounds::EMPTY;
    for item in items.iter() {
        bounds = bounds.union(item.bounds);
        centers.min = centers.min.min(item.center);
        centers.max = centers.max.max(item.center);
    }

    // Trying a cut at every item would be slow. So cut the box into equal slices along
    // each axis, and only try the places between them.
    let slice_of = |item: &Item, axis: usize| {
        let scale = BINS as f32 / (centers.max[axis] - centers.min[axis]);
        (((item.center[axis] - centers.min[axis]) * scale) as usize).min(BINS - 1)
    };
    let mut best_cost = f32::INFINITY;
    let mut best_cut = None;
    for axis in 0..3 {
        if centers.max[axis] <= centers.min[axis] {
            continue; // Everything would be in the same slice.
        }
        let mut slices = [(Bounds::EMPTY, 0_usize); BINS];
        for item in items.iter() {
            let (bounds, count) = &mut slices[slice_of(item, axis)];
            *bounds = bounds.union(item.bounds);
            *count += 1;
        }
        // The cost of everything from slice `i` to the last one, for each `i`.
        let mut costs_after = [0.0; BINS];
        let mut after = (Bounds::EMPTY, 0);
        for i in (1..BINS).rev() {
            after = (after.0.union(slices[i].0), after.1 + slices[i].1);
            costs_after[i] = after.0.area() * after.1 as f32;
        }
        let mut before = (Bounds::EMPTY, 0);
        for i in 1..BINS {
            before = (before.0.union(slices[i - 1].0), before.1 + slices[i - 1].1);
            let cost = before.0.area() * before.1 as f32 + costs_after[i];
            let both_sides_used = before.1 > 0 && before.1 < items.len();
            if both_sides_used && cost < best_cost {
                best_cost = cost;
                best_cut = Some((axis, i));
            }
        }
    }

    let cost_undivided = bounds.area() * items.len() as f32 * item_cost;
    let cost_divided = bounds.area() + best_cost * item_cost;
    if items.len() <= MAX_LEAF_ITEMS && cost_undivided <= cost_divided {
        return None;
    }
    let Some((axis, cut)) = best_cut else {
        // All centers are at the same place, so no cut is better than another.
        return Some(items.len() / 2);
    };
    items.sort_unstable_by_key(|item| slice_of(item, axis) >= cut);
    Some(items.partition_point(|item| slice_of(item, axis) < cut))
}

/// A box whose sides are parallel to the axes.
#[derive(Clone, Copy)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    /// Contains nothing, so its union with another box is the other box.
    pub const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };

    /// The smallest box that contains all these points.
    pub fn around(points: impl IntoIterator<Item = Vec3>) -> Self {
        points.into_iter().fold(Self::EMPTY, |bounds, point| Self {
            min: bounds.min.min(point),
            max: bounds.max.max(point),
        })
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Half of the surface area, which is enough for comparing.
    pub fn area(self) -> f32 {
        let size = (self.max - self.min).max(Vec3::ZERO);
        size.x * size.y + size.y * size.z + size.z * size.x
    }
}

#[cfg(test)]
pub mod tests {
    use std::time::Instant;

    use super::*;
    use crate::{assets, model::Vertex};

    /// Follows a ray through the tree of a mesh. Returns the same as `trace_tree`.
    pub fn trace(bvh: &Bvh, mesh: &Mesh, origin: Vec3, direction: Vec3) -> (f32, usize, usize) {
        trace_tree(&bvh.nodes, origin, direction, |triangle| {
            distance_to_triangle(corners(mesh, &bvh.triangles[triangle]), origin, direction)
        })
    }

    fn corners(mesh: &Mesh, triangle: &[u32; 3]) -> [Vec3; 3] {
        triangle.map(|corner| mesh.vertices[corner as usize].position)
    }

    /// Follows the steps the ray tracer takes on the GPU. `distance_to_item` tests one item.
    /// Returns the distance to the closest one, and how many boxes and items it had to test.
    pub fn trace_tree(
        nodes: &[Node],
        origin: Vec3,
        direction: Vec3,
        mut distance_to_item: impl FnMut(usize) -> Option<f32>,
    ) -> (f32, usize, usize) {
        // 0 / 0 has no useful answer, and that happens if a ray runs exactly along the side of
        // a box. So avoid 0. Dividing once per ray is also faster than once per box.
        let nonzero = |x: f32| if x.abs() < 1e-20 { 1e-20 } else { x };
        let inverse = 1.0 / Vec3::from(direction.to_array().map(nonzero));

        let mut closest = f32::INFINITY;
        let (mut box_tests, mut item_tests) = (0, 0);
        let mut stack = Vec::new();
        if let Some(root) = nodes.first() {
            box_tests += 1;
            let distance = distance_to_box(root, origin, inverse);
            stack.extend(distance.map(|distance| (distance, 0)));
        }
        while let Some((distance, index)) = stack.pop() {
            // Something closer may have been found since this box was put on the stack.
            if distance > closest {
                continue;
            }
            let node = &nodes[index];
            let first = node.first as usize;
            if node.item_count() > 0 {
                for item in first..first + node.item_count() as usize {
                    item_tests += 1;
                    if let Some(t) = distance_to_item(item) {
                        closest = closest.min(t);
                    }
                }
                continue;
            }
            box_tests += 2;
            let [a, b] = [first, first + 1]
                .map(|child| distance_to_box(&nodes[child], origin, inverse).map(|t| (t, child)));
            // The closer box goes on top, so it comes next. A hit in there often makes the
            // other one unnecessary.
            let b_first = matches!((a, b), (Some(a), Some(b)) if b.0 < a.0);
            stack.extend(if b_first { [a, b] } else { [b, a] }.into_iter().flatten());
        }
        (closest, box_tests, item_tests)
    }

    /// Between the two planes of each axis the ray is inside a part of space. It hits the box
    /// if it is inside all three at the same time. The distance is 0 if it starts inside.
    /// `inverse` is 1 / direction.
    fn distance_to_box(node: &Node, origin: Vec3, inverse: Vec3) -> Option<f32> {
        let to_min = (node.min - origin) * inverse;
        let to_max = (node.max - origin) * inverse;
        let enter = to_min.min(to_max).max_element().max(0.0);
        // A little farther, or rounding errors could make a ray miss the box when it hits a
        // triangle right at the edge.
        let leave = to_min.max(to_max).min_element() * (1.0 + 4.0 * f32::EPSILON);
        (enter <= leave).then_some(enter)
    }

    /// The Möller-Trumbore method. Hits both sides of the triangle.
    pub fn distance_to_triangle(
        [a, b, c]: [Vec3; 3],
        origin: Vec3,
        direction: Vec3,
    ) -> Option<f32> {
        let (ab, ac) = (b - a, c - a);
        let p = direction.cross(ac);
        let determinant = ab.dot(p);
        if determinant == 0.0 {
            return None; // The ray runs along the triangle.
        }
        let u = (origin - a).dot(p) / determinant;
        let q = (origin - a).cross(ab);
        let v = direction.dot(q) / determinant;
        let t = ac.dot(q) / determinant;
        (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0).then_some(t)
    }

    /// The slow, simple way: tests every triangle.
    fn trace_without_tree(mesh: &Mesh, origin: Vec3, direction: Vec3) -> f32 {
        mesh.indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|triangle| distance_to_triangle(corners(mesh, triangle), origin, direction))
            .fold(f32::INFINITY, f32::min)
    }

    /// Repeatable random numbers from 0 to 1 (the xorshift method).
    pub struct Random(pub u32);

    impl Random {
        pub fn number(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }

        /// A point in a cube from -1 to 1.
        pub fn point(&mut self) -> Vec3 {
            Vec3::new(self.number(), self.number(), self.number()) * 2.0 - 1.0
        }
    }

    pub fn mesh(corners: &[Vec3]) -> Mesh {
        Mesh {
            vertices: corners
                .iter()
                .map(|&position| Vertex {
                    position,
                    ..bytemuck::Zeroable::zeroed()
                })
                .collect(),
            indices: (0..corners.len() as u32).collect(),
            instances: Vec::new(),
            material: 0,
        }
    }

    pub fn water_bottle() -> Mesh {
        let model = pollster::block_on(assets::load_model("assets/WaterBottle.glb"));
        model.unwrap().meshes.remove(0)
    }

    /// Checks that every triangle is in the tree exactly once, and `check_nodes`.
    fn check_tree(bvh: &Bvh, mesh: &Mesh) {
        let mut expected = mesh.indices.as_chunks::<3>().0.to_vec();
        let mut found = bvh.triangles.clone();
        expected.sort_unstable();
        found.sort_unstable();
        assert!(expected == found);
        let boxes: Vec<Bounds> = bvh
            .triangles
            .iter()
            .map(|triangle| Bounds::around(corners(mesh, triangle)))
            .collect();
        check_nodes(&bvh.nodes, &boxes);
    }

    /// Checks the rules that make it safe to skip a box: every item is in exactly one of the
    /// innermost boxes, and nothing sticks out of its box. `items` are in the tree's order.
    /// Returns the depth of the tree.
    pub fn check_nodes(nodes: &[Node], items: &[Bounds]) -> usize {
        let mut found = vec![0; items.len()];
        let (mut visited, mut deepest) = (0, 0);
        let mut todo = Vec::from_iter((!nodes.is_empty()).then_some((0, 1)));
        while let Some((index, depth)) = todo.pop() {
            visited += 1;
            deepest = deepest.max(depth);
            let node = &nodes[index];
            let contains = |min: Vec3, max: Vec3| {
                assert!(node.min.cmple(min).all() && node.max.cmpge(max).all());
            };
            let first = node.first as usize;
            if node.item_count() == 0 {
                for child in [first, first + 1] {
                    contains(nodes[child].min, nodes[child].max);
                    todo.push((child, depth + 1));
                }
                continue;
            }
            assert!(node.item_count() as usize <= MAX_LEAF_ITEMS);
            for item in first..first + node.item_count() as usize {
                found[item] += 1;
                contains(items[item].min, items[item].max);
            }
        }
        assert!(deepest <= MAX_DEPTH);
        assert_eq!(visited, nodes.len());
        assert!(found.iter().all(|&count| count == 1));

        // A ray that hits every box, and one that misses all of those inside of the first two
        // levels. Both must get to the end, without visiting anything twice.
        for go_inside in [|_: usize| true, |index| index == 0] {
            let mut visits = vec![0; nodes.len()];
            let mut index = 0;
            while let Some(node) = nodes.get(index) {
                visits[index] += 1;
                assert_eq!(visits[index], 1);
                index = match (node.item_count(), node.next()) {
                    (0, _) if go_inside(index) => node.first as usize,
                    (_, 0) => break,
                    (_, next) => next as usize,
                };
            }
            let expected = if go_inside(1) {
                nodes.len()
            } else {
                nodes.len().min(3)
            };
            assert_eq!(visits.iter().sum::<usize>(), expected);
        }
        deepest
    }

    /// Shoots rays from around the mesh and from within at places in and near it. Returns
    /// how many hit it, and the average number of tested boxes and triangles.
    fn compare_with_every_triangle(mesh: &Mesh, rays: usize) -> (usize, f32, f32) {
        let bvh = Bvh::new(mesh);
        check_tree(&bvh, mesh);
        let (min, max) = (bvh.nodes[0].min, bvh.nodes[0].max);
        let (middle, radius) = ((min + max) * 0.5, (max - min).length() * 0.5);
        let mut random = Random(1);
        let (mut hits, mut box_tests, mut triangle_tests) = (0, 0, 0);
        for i in 0..rays {
            let distance = if i % 4 == 0 { 0.3 } else { 3.0 };
            let origin = middle + random.point() * radius * distance;
            let target = middle + random.point() * (max - min) * 0.6;
            let direction = (target - origin).normalize();
            let (closest, boxes, triangles) = trace(&bvh, mesh, origin, direction);
            assert_eq!(closest, trace_without_tree(mesh, origin, direction));
            hits += usize::from(closest.is_finite());
            box_tests += boxes;
            triangle_tests += triangles;
        }
        let average = |sum: usize| sum as f32 / rays as f32;
        (hits, average(box_tests), average(triangle_tests))
    }

    #[test]
    fn bottle_gives_the_same_hits_as_testing_every_triangle() {
        let mesh = water_bottle();
        let start = Instant::now();
        let bvh = Bvh::new(&mesh);
        println!(
            "{} triangles, {} boxes, built in {:?}",
            bvh.triangles.len(),
            bvh.nodes.len(),
            start.elapsed(),
        );
        let (hits, boxes, triangles) = compare_with_every_triangle(&mesh, 2000);
        println!("{hits} of 2000 rays hit; on average {boxes} boxes, {triangles} triangles");
        assert!((500..1900).contains(&hits), "{hits}");
        // Without a good tree, a ray would have to test far more.
        assert!(boxes < 60.0 && triangles < 15.0, "{boxes}, {triangles}");
    }

    #[test]
    fn random_triangles_give_the_same_hits_as_testing_every_triangle() {
        let mut random = Random(7);
        let mut corners = Vec::new();
        for i in 0..500 {
            let center = random.point();
            // Mostly small ones, and some that reach through half of the scene.
            let size = if i % 20 == 0 { 1.0 } else { 0.1 };
            corners.extend([(); 3].map(|()| center + random.point() * size));
        }
        let (hits, ..) = compare_with_every_triangle(&mesh(&corners), 4000);
        assert!((1000..3900).contains(&hits), "{hits}");
    }

    /// Corners and edges lie on the sides of their box, where rounding errors matter most.
    #[test]
    fn corners_and_edges_are_not_missed() {
        let mut random = Random(5);
        let corners: Vec<Vec3> = (0..500)
            .flat_map(|_| {
                let center = random.point();
                [(); 3].map(|()| center + random.point() * 0.1)
            })
            .collect();
        for mesh in [mesh(&corners), water_bottle()] {
            let bvh = Bvh::new(&mesh);
            let size = (bvh.nodes[0].max - bvh.nodes[0].min).max_element();
            for i in 0..1500 {
                let triangle = random.number() * bvh.triangles.len() as f32;
                let [a, b, _] = bvh.triangles[triangle as usize]
                    .map(|corner| mesh.vertices[corner as usize].position);
                let target = a.lerp(b, if i % 2 == 0 { 0.0 } else { random.number() });
                let origin = target + random.point() * size * 2.0;
                let direction = (target - origin).normalize();
                let found = trace(&bvh, &mesh, origin, direction).0;
                let expected = trace_without_tree(&mesh, origin, direction);
                // Distances to triangles seen from the side are not exact. So the tree may
                // skip one that only seems to be a tiny bit closer.
                let same = found == expected || (found - expected).abs() < size * 0.002;
                assert!(same, "{found} instead of {expected}");
            }
        }
    }

    /// A box around a flat, axis-aligned floor has no height.
    #[test]
    fn flat_floor_is_hit_everywhere() {
        let mut corners = Vec::new();
        for i in 0..100 {
            let corner = Vec3::new((i % 10) as f32, 0.7, (i / 10) as f32);
            let (x, z) = (Vec3::X, Vec3::Z);
            corners.extend([corner, corner + x, corner + z]);
            corners.extend([corner + x, corner + x + z, corner + z]);
        }
        let floor = mesh(&corners);
        let bvh = Bvh::new(&floor);
        check_tree(&bvh, &floor);
        let mut random = Random(3);
        for _ in 0..2000 {
            let target = Vec3::new(random.number() * 10.0, 0.7, random.number() * 10.0);
            let origin = target + Vec3::Y + random.point() * 0.9;
            let direction = (target - origin).normalize();
            let expected = trace_without_tree(&floor, origin, direction);
            assert_eq!(trace(&bvh, &floor, origin, direction).0, expected);
        }
        // Straight down, so that two parts of the direction are 0. Many of these rays run
        // exactly along the sides of boxes.
        for i in 0..81 {
            let origin = Vec3::new((1 + i % 9) as f32, 2.7, (1 + i / 9) as f32);
            for origin in [origin, origin - 0.3] {
                let expected = origin.y - 0.7;
                let (distance, ..) = trace(&bvh, &floor, origin, Vec3::NEG_Y);
                assert!((distance - expected).abs() < 1e-5, "{distance} at {origin}");
            }
        }
    }

    #[test]
    fn unusual_meshes_work() {
        let empty = mesh(&[]);
        let bvh = Bvh::new(&empty);
        check_tree(&bvh, &empty);
        assert_eq!(trace(&bvh, &empty, Vec3::ZERO, Vec3::X).0, f32::INFINITY);

        // No cut can separate triangles that are all at the same place.
        let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
        for count in [1, 100] {
            let same = mesh(&triangle.repeat(count));
            let bvh = Bvh::new(&same);
            check_tree(&bvh, &same);
            let origin = Vec3::new(0.2, 0.2, 1.0);
            assert_eq!(trace(&bvh, &same, origin, Vec3::NEG_Z).0, 1.0);
        }

        // Every triangle is half as large as the one before, and closer to 0. The best cut
        // only separates a few at a time, which would make the tree too deep.
        let shrinking: Vec<Vec3> = (0..125)
            .flat_map(|i| triangle.map(|corner| (corner + 1.0) * 0.5_f32.powi(i)))
            .collect();
        check_tree(&Bvh::new(&mesh(&shrinking)), &mesh(&shrinking));

        // Triangles without any area, because all corners are the same.
        let points: Vec<Vec3> = (0..100).flat_map(|i| [Vec3::X * i as f32; 3]).collect();
        check_tree(&Bvh::new(&mesh(&points)), &mesh(&points));
    }
}
