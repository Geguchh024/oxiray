//! A tree of boxes around all blades of grass, for tracing rays. It is built only once, but the
//! wind bends the blades all the time. So bent_grass.wgsl fits the boxes to them in every frame.
//! Which blades are together in a box always stays the same.

use std::ops::Range;

use glam::{Vec2, Vec3};

use crate::{
    bvh::{Bounds, Node, build_tree},
    grass::Blade,
};

/// See `TRIANGLE_COST` in bvh.rs. A blade consists of 5 triangles.
const BLADE_COST: f32 = 8.0;

/// Must match blade.wgsl, like the two functions below.
pub const WIND_DIRECTION: Vec2 = Vec2::new(0.8, 0.6);
/// How far a normal wind bends a blade of 6 cm, in radians. It can be from 0.035 to 1.2. The
/// tree is best for this wind, but works with any.
pub const NORMAL_WIND: f32 = 0.3;

pub struct GrassTree {
    /// The first one contains the whole lawn. The boxes are only right in a normal wind.
    pub nodes: Vec<Node>,
    /// The nodes of the same depth, from the outermost to the innermost ones.
    pub levels: Vec<Range<u32>>,
    /// Sorted so that the blades in a box are next to each other.
    pub blades: Vec<Blade>,
}

impl GrassTree {
    pub fn new(blades: &[Blade]) -> Self {
        Self::with_cost(blades, BLADE_COST)
    }

    /// The lower the cost, the more blades share a box.
    pub fn with_cost(blades: &[Blade], blade_cost: f32) -> Self {
        let boxes = blades.iter().map(|blade| bounds(blade, NORMAL_WIND));
        let (nodes, order) = build_tree(boxes, blade_cost);
        Self {
            levels: find_levels(&nodes),
            nodes,
            blades: order.into_iter().map(|i| blades[i as usize]).collect(),
        }
    }
}

/// The nodes are sorted by depth, so each level starts where the one before ends. It has two
/// nodes for each one up there that has boxes inside.
fn find_levels(nodes: &[Node]) -> Vec<Range<u32>> {
    let mut levels = Vec::new();
    let mut level = 0..nodes.len().min(1);
    while !level.is_empty() {
        let inside = &nodes[level.clone()];
        let divided = inside.iter().filter(|node| node.item_count() == 0).count();
        levels.push(level.start as u32..level.end as u32);
        level = level.end..level.end + 2 * divided;
    }
    levels
}

/// The smallest box around a blade. `wind` is explained at `corners`.
pub fn bounds(blade: &Blade, wind: f32) -> Bounds {
    let places = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    Bounds::around(
        places
            .into_iter()
            .flat_map(|along| corners(blade, wind, along)),
    )
}

/// The left and the right corner of a blade at one place along its length, from 0 (root) to 1
/// (tip). `wind` says how far the wind bends a blade of 6 cm. The same as `blade_corner` in
/// grass.wgsl.
pub fn corners(blade: &Blade, wind: f32, along: f32) -> [Vec3; 2] {
    let (sin, cos) = blade.facing.sin_cos();
    let bend = Vec2::new(sin, cos) * blade.bend + WIND_DIRECTION * wind * blade.length / 0.06;
    let middle = blade.root + point_on_blade(blade.length, bend, along);
    let right = Vec3::new(cos, 0.0, -sin) * blade.width * (1.0 - along * along) / 2.0;
    [middle - right, middle + right]
}

/// Explained in blade.wgsl.
fn point_on_blade(length: f32, bend: Vec2, along: f32) -> Vec3 {
    let total_angle = bend.length().max(1e-3);
    let radius = length / total_angle;
    let angle = total_angle * along;
    let sideways = radius * 2.0 * (angle * 0.5).sin().powi(2);
    let direction = bend / total_angle;
    Vec3::new(
        direction.x * sideways,
        radius * angle.sin(),
        direction.y * sideways,
    )
}

#[cfg(test)]
pub mod tests {
    use std::time::Instant;

    use super::*;
    use crate::{
        bvh::tests::{Random, check_nodes, distance_to_triangle, trace_tree},
        camera::OrbitCamera,
        grass::{BLADE_COUNT, scatter_blades},
    };

    /// The distance to a blade. Its 7 corners form 5 triangles, as in grass.wgsl.
    pub fn distance_to_blade(
        blade: &Blade,
        wind: f32,
        origin: Vec3,
        direction: Vec3,
    ) -> Option<f32> {
        let [a, b] = corners(blade, wind, 0.0);
        let [c, d] = corners(blade, wind, 1.0 / 3.0);
        let [e, f] = corners(blade, wind, 2.0 / 3.0);
        let [tip, _] = corners(blade, wind, 1.0);
        [[a, b, c], [b, c, d], [c, d, e], [d, e, f], [e, f, tip]]
            .into_iter()
            .filter_map(|triangle| distance_to_triangle(triangle, origin, direction))
            .min_by(f32::total_cmp)
    }

    #[test]
    fn tree_gives_the_same_hits_as_testing_every_blade() {
        // Neighbors in this list stand close together.
        let tree = GrassTree::new(&scatter_blades(BLADE_COUNT)[..1000]);
        let mut random = Random(4);
        let mut hits = 0;
        for _ in 0..2000 {
            let target = tree.blades[(random.number() * 1000.0) as usize].root
                + (random.point() + Vec3::Y) * 0.03;
            let origin = target + (random.point() + Vec3::Y * 1.1) * 0.5;
            let direction = (target - origin).normalize();
            let test =
                |i: usize| distance_to_blade(&tree.blades[i], NORMAL_WIND, origin, direction);
            let (found, ..) = trace_tree(&tree.nodes, origin, direction, test);
            let expected = (0..tree.blades.len())
                .filter_map(test)
                .fold(f32::INFINITY, f32::min);
            assert_eq!(found, expected);
            hits += usize::from(expected.is_finite());
        }
        assert!((500..1900).contains(&hits), "{hits}");
    }

    #[test]
    fn whole_lawn_is_in_the_tree() {
        let blades = scatter_blades(BLADE_COUNT);
        let start = Instant::now();
        let tree = GrassTree::new(&blades);
        let time = start.elapsed();
        let boxes: Vec<Bounds> = tree.blades.iter().map(|b| bounds(b, NORMAL_WIND)).collect();
        let depth = check_nodes(&tree.nodes, &boxes);
        assert_eq!(depth, tree.levels.len());
        println!(
            "{} blades, {} boxes, {depth} deep, built in {time:?}",
            tree.blades.len(),
            tree.nodes.len(),
        );
        // The same blades as before, only in another order.
        let sorted = |blades: &[Blade]| {
            let mut bytes: Vec<[u8; 32]> = blades.iter().map(|b| bytemuck::cast(*b)).collect();
            bytes.sort_unstable();
            bytes
        };
        assert!(sorted(&blades) == sorted(&tree.blades));

        // How much work is it to find what the camera sees?
        let mut random = Random(2);
        let bottle = Vec3::new(0.05, 0.13, 0.05);
        for (view, notches) in [("start", 0.0), ("close", 40.0), ("far", -14.0)] {
            let mut camera = OrbitCamera::framing(Vec3::Y * 0.13 - bottle, Vec3::Y * 0.13 + bottle);
            camera.zoom(notches);
            let to_world = camera.view_projection(16.0 / 9.0).inverse();
            const RAYS: usize = 1000;
            let (mut hits, mut box_tests, mut blade_tests) = (0, 0, 0);
            for _ in 0..RAYS {
                let place = random.point();
                let direction = to_world * place.with_z(0.0).extend(1.0);
                let direction = direction.truncate().normalize();
                let origin = camera.position();
                let (distance, boxes, tests) = trace_tree(&tree.nodes, origin, direction, |i| {
                    distance_to_blade(&tree.blades[i], NORMAL_WIND, origin, direction)
                });
                hits += usize::from(distance.is_finite());
                box_tests += boxes;
                blade_tests += tests;
            }
            let boxes = box_tests as f32 / RAYS as f32;
            let tests = blade_tests as f32 / RAYS as f32;
            println!("{view}: {hits} of {RAYS} rays hit; on average {boxes} boxes, {tests} blades");
        }
    }
}
