//! Meshes made by code instead of loaded from a file: a palm tree and a campfire.

use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3, Vec4};

use crate::{
    grass::Random,
    model::{Mesh, Vertex},
};

/// The trunk, the leaves and the coconuts, because each needs its own material. The palm stands at
/// height 0 and is about 1.8 m high.
pub fn palm() -> [Mesh; 3] {
    let mut trunk = Shape::default();
    // A little deeper, so that no gap shows if the ground falls off.
    let path: Vec<(Vec3, f32)> = (0..=48)
        .map(|i| {
            let along = i as f32 / 48.0;
            let place = Vec3::new(0.38 * along * along, 1.62 * along - 0.06, 0.0);
            // Each old leaf has left a ring, which is wider at its top.
            let ring = (along * 24.0).fract() * 0.13;
            (place, (0.05 - 0.02 * along) * (1.0 + ring))
        })
        .collect();
    trunk.tube(&path, 12);
    let (top, _) = path[path.len() - 1];

    let mut random = Random::new(7);
    let mut leaves = Shape::default();
    for i in 0..13 {
        // This angle never repeats, so the leaves spread evenly.
        let around = i as f32 * 2.4 + random.between(-0.2, 0.2);
        let rise = 1.1 - 0.1 * i as f32 + random.between(-0.1, 0.1);
        palm_leaf(&mut leaves, top, around, rise, random.between(0.62, 0.8));
    }

    let mut coconuts = Shape::default();
    for i in 0..4 {
        let around = i as f32 * TAU / 4.0;
        let place = top + Vec3::new(around.cos() * 0.04, -0.035, around.sin() * 0.04);
        coconuts.ball(place, Vec3::new(0.03, 0.034, 0.03), 0.0, &mut random);
    }
    [trunk.mesh(), leaves.mesh(), coconuts.mesh()]
}

/// One leaf: a bent stem with many narrow leaflets on both sides. `rise` is the angle at which it
/// starts, above the horizon.
fn palm_leaf(leaves: &mut Shape, start: Vec3, around: f32, rise: f32, length: f32) {
    const STEPS: usize = 34;
    let outwards = Vec3::new(around.cos(), 0.0, around.sin());
    let sideways = outwards.cross(Vec3::Y);
    let mut place = start;
    let mut stem = vec![(place, 0.006)];
    for i in 0..STEPS {
        let along = (i + 1) as f32 / STEPS as f32;
        // It bends down more and more.
        let angle = rise - 1.9 * along.powf(1.3);
        let forward = outwards * angle.cos() + Vec3::Y * angle.sin();
        let up = sideways.cross(forward);
        place += forward * length / STEPS as f32;
        stem.push((place, 0.006 * (1.0 - 0.8 * along)));
        if along < 0.12 {
            continue;
        }
        // Longest in the middle of the leaf.
        let size = 0.05 + 0.2 * (along * PI).sin().max(0.0).powf(0.7);
        for side in [-1.0, 1.0] {
            let direction = (sideways * side + forward * 0.75 - up * 0.45).normalize();
            let half_width = forward * 0.0085;
            leaves.leaflet(
                place - half_width,
                place + half_width,
                place + direction * size,
            );
        }
    }
    leaves.tube(&stem, 4);
}

/// The stones, the logs and the embers between them. The fire stands at height 0.
pub fn campfire() -> [Mesh; 3] {
    let mut random = Random::new(11);
    let mut stones = Shape::default();
    for i in 0..11 {
        let around = i as f32 / 11.0 * TAU + random.between(-0.08, 0.08);
        let place = Vec3::new(around.cos(), 0.0, around.sin()) * random.between(0.15, 0.165);
        let mut size = || random.between(0.027, 0.042);
        let size = Vec3::new(size(), size(), size());
        stones.ball(place + Vec3::Y * 0.012, size, 0.35, &mut random);
    }

    // They lean against each other.
    let mut logs = Shape::default();
    for i in 0..7 {
        let around = i as f32 / 7.0 * TAU + random.between(-0.2, 0.2);
        let outwards = Vec3::new(around.cos(), 0.0, around.sin());
        let bottom = outwards * 0.115 + Vec3::Y * 0.005;
        let top = outwards * -0.022 + Vec3::Y * random.between(0.115, 0.15);
        let radius = random.between(0.011, 0.016);
        let path: Vec<(Vec3, f32)> = (0..=6)
            .map(|step| {
                let bent = radius * random.between(0.85, 1.1);
                (bottom.lerp(top, step as f32 / 6.0), bent)
            })
            .collect();
        logs.tube(&path, 8);
    }

    let mut embers = Shape::default();
    embers.ball(Vec3::ZERO, Vec3::new(0.08, 0.028, 0.08), 0.3, &mut random);
    [stones.mesh(), logs.mesh(), embers.mesh()]
}

/// A mesh that is being built. Seen from outside, the corners of each triangle go counterclockwise.
#[derive(Default)]
struct Shape {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Shape {
    fn mesh(self) -> Mesh {
        Mesh {
            vertices: self.vertices,
            indices: self.indices,
            instances: Vec::new(),
            material: 0,
        }
    }

    fn corner(&mut self, position: Vec3, normal: Vec3) -> u32 {
        self.vertices.push(Vertex {
            position,
            normal,
            uv: Vec2::ZERO,
            tangent: Vec4::ZERO,
        });
        self.vertices.len() as u32 - 1
    }

    /// A round tube along some places, each with its own radius. Closed at both ends.
    fn tube(&mut self, path: &[(Vec3, f32)], sides: u32) {
        let last = path.len() - 1;
        let first_corner = self.vertices.len() as u32;
        for (i, &(place, radius)) in path.iter().enumerate() {
            let forward = (path[(i + 1).min(last)].0 - path[i.saturating_sub(1)].0).normalize();
            let right = forward.any_orthonormal_vector();
            let up = forward.cross(right);
            for side in 0..sides {
                let (sin, cos) = (side as f32 / sides as f32 * TAU).sin_cos();
                let normal = right * cos + up * sin;
                self.corner(place + normal * radius, normal);
            }
        }
        for ring in 0..last as u32 {
            for side in 0..sides {
                let next = (side + 1) % sides;
                let [a, b] = [side, next].map(|side| first_corner + ring * sides + side);
                self.indices
                    .extend([a, b, a + sides, b, b + sides, a + sides]);
            }
        }
        for (i, neighbor) in [(0, 1), (last, last - 1)] {
            let normal = (path[i].0 - path[neighbor].0).normalize();
            let middle = self.corner(path[i].0, normal);
            let ring = first_corner + i as u32 * sides;
            for side in 0..sides {
                let corners = [side, (side + 1) % sides]
                    .map(|side| self.vertices[(ring + side) as usize].position);
                let [a, b] = corners.map(|place| self.corner(place, normal));
                let edge = if i == 0 { [b, a] } else { [a, b] };
                self.indices.extend([middle, edge[0], edge[1]]);
            }
        }
    }

    /// A ball with a different radius along each axis. `rough` says how uneven it is.
    fn ball(&mut self, middle: Vec3, radius: Vec3, rough: f32, random: &mut Random) {
        const RINGS: u32 = 8;
        const SIDES: u32 = 12;
        let first_corner = self.vertices.len() as u32;
        // A few random bumps, instead of a random height for each corner, look more like a stone.
        let bumps: Vec<(Vec3, f32)> = (0..5)
            .map(|_| {
                let mut number = || random.between(-1.0, 1.0);
                let direction = Vec3::new(number(), number(), number());
                (
                    direction.normalize_or(Vec3::Y),
                    random.between(-rough, rough),
                )
            })
            .collect();
        for ring in 0..=RINGS {
            let (ring_radius, height) = (ring as f32 / RINGS as f32 * PI).sin_cos();
            for side in 0..SIDES {
                let (sin, cos) = (side as f32 / SIDES as f32 * TAU).sin_cos();
                let direction = Vec3::new(cos * ring_radius, height, sin * ring_radius);
                let bump =
                    |(place, size): &(Vec3, f32)| place.dot(direction).max(0.0).powi(3) * size;
                let size = 1.0 + bumps.iter().map(bump).sum::<f32>();
                self.corner(
                    middle + direction * radius * size,
                    (direction / radius).normalize(),
                );
            }
        }
        for ring in 0..RINGS {
            for side in 0..SIDES {
                let next = (side + 1) % SIDES;
                let [a, b] = [side, next].map(|side| first_corner + ring * SIDES + side);
                if ring > 0 {
                    self.indices.extend([a, b, b + SIDES]);
                }
                if ring < RINGS - 1 {
                    self.indices.extend([a, b + SIDES, a + SIDES]);
                }
            }
        }
    }

    /// A thin triangle that can be seen from both sides.
    fn leaflet(&mut self, a: Vec3, b: Vec3, tip: Vec3) {
        let normal = (b - a).cross(tip - a).normalize();
        for (corners, normal) in [([a, b, tip], normal), ([b, a, tip], -normal)] {
            let corners = corners.map(|place| self.corner(place, normal));
            self.indices.extend(corners);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Otherwise, a surface would be invisible, or black although the fire shines on it.
    #[test]
    fn triangles_face_the_same_way_as_their_normals() {
        for (i, mesh) in palm().into_iter().chain(campfire()).enumerate() {
            assert!(!mesh.indices.is_empty());
            for (j, corners) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
                let [a, b, c] = corners.map(|corner| mesh.vertices[corner as usize]);
                let front = (b.position - a.position).cross(c.position - a.position);
                assert!(front.length() > 0.0, "mesh {i}, triangle {j} is empty");
                for corner in [a, b, c] {
                    assert!((corner.normal.length() - 1.0).abs() < 1e-4);
                    let same = front.normalize().dot(corner.normal);
                    assert!(same > 0.0, "mesh {i}, triangle {j}: {same}");
                }
            }
        }
    }

    #[test]
    fn shapes_have_the_expected_size() {
        let bounds = |meshes: [Mesh; 3]| {
            let places = meshes.iter().flat_map(|mesh| &mesh.vertices);
            places.fold((Vec3::MAX, Vec3::MIN), |(min, max), vertex| {
                (min.min(vertex.position), max.max(vertex.position))
            })
        };
        let (min, max) = bounds(palm());
        assert!(min.y < 0.0 && (1.6..2.4).contains(&max.y), "{min} {max}");
        let (min, max) = bounds(campfire());
        // The light is higher up, and must not be inside of anything.
        assert!(min.y > -0.08 && max.y < 0.2, "{min} {max}");
        assert!(max.x < 0.25 && min.x > -0.25, "{min} {max}");
    }
}
