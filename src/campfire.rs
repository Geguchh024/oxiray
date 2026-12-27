//! The campfire on the island: where it is, its light, and moving it with the mouse.

use glam::{Vec2, Vec3, Vec4};

use crate::island;

/// How far the middle of the light is above the ground, in meters. Must match flame.wgsl.
const LIGHT_HEIGHT: f32 = 0.32;
/// The light comes from a glowing ball of this size. Larger makes the shadows softer.
const LIGHT_RADIUS: f32 = 0.045;
/// Linear RGB, 1 m away.
const LIGHT_COLOR: Vec3 = Vec3::new(8.0, 3.3, 1.0);
/// How close to the middle of the flames the mouse has to be for grabbing them, in meters.
const GRAB_RADIUS: f32 = 0.34;
/// The fire always stays this far above the sea, in meters.
const DRY: f32 = 0.022;

pub struct Campfire {
    /// Where it stands on the ground.
    position: Vec3,
    /// While it is being dragged: the way from the place on the ground that the mouse points at to
    /// the fire. Without it, the fire would jump to the mouse at first.
    grabbed: Option<Vec2>,
}

impl Campfire {
    pub fn new() -> Self {
        Self {
            position: Vec3::ZERO,
            grabbed: None,
        }
    }

    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// For `FrameUniform::fire`.
    pub fn light(&self) -> Vec4 {
        (self.position + Vec3::Y * LIGHT_HEIGHT).extend(LIGHT_RADIUS)
    }

    /// The light flickers. Only its strength, because a light that jumps around would need new
    /// shadows all the time.
    pub fn light_color(time: f32) -> Vec3 {
        let flicker = 0.08 * (time * 11.0).sin() * (time * 7.3).sin()
            + 0.05 * (time * 23.0).sin()
            + 0.06 * (time * 3.1).sin();
        LIGHT_COLOR * (1.0 + flicker)
    }

    /// Starts dragging the fire if it is under the mouse. The ray goes from the camera through the
    /// mouse. Returns whether it is.
    pub fn grab(&mut self, origin: Vec3, direction: Vec3) -> bool {
        self.grabbed = None;
        if self.is_at(origin, direction)
            && let Some(place) = place_on_ground(origin, direction)
        {
            self.grabbed = Some(Vec2::new(self.position.x, self.position.z) - place);
        }
        self.grabbed.is_some()
    }

    pub fn is_at(&self, origin: Vec3, direction: Vec3) -> bool {
        let to_flames = self.position + Vec3::Y * LIGHT_HEIGHT - origin;
        let closest = origin + direction * to_flames.dot(direction).max(0.0);
        closest.distance(origin + to_flames) < GRAB_RADIUS
    }

    /// Moves the fire along with the mouse, but never into the sea.
    pub fn drag(&mut self, origin: Vec3, direction: Vec3) {
        let (Some(offset), Some(place)) = (self.grabbed, place_on_ground(origin, direction)) else {
            return;
        };
        let mut place = place + offset;
        // Go back towards the middle of the island until it is dry.
        while island::height(place) < island::SEA_LEVEL + DRY {
            place *= 0.99;
        }
        self.position = Vec3::new(place.x, island::height(place), place.y);
    }

    pub fn release(&mut self) {
        self.grabbed = None;
    }

    pub fn is_grabbed(&self) -> bool {
        self.grabbed.is_some()
    }
}

/// Where a ray reaches height 0. `None` if it goes up, or hits the ground too far away.
fn place_on_ground(origin: Vec3, direction: Vec3) -> Option<Vec2> {
    let distance = -origin.y / direction.y;
    let place = origin + direction * distance;
    (distance > 0.0 && distance < 100.0).then_some(Vec2::new(place.x, place.z))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAMERA: Vec3 = Vec3::new(1.0, 2.0, 3.0);

    fn look_at(place: Vec3) -> Vec3 {
        (place - CAMERA).normalize()
    }

    #[test]
    fn fire_follows_the_mouse_without_jumping() {
        let mut fire = Campfire::new();
        assert!(!fire.grab(CAMERA, look_at(Vec3::new(1.0, 0.0, 0.0))));
        fire.drag(CAMERA, look_at(Vec3::X));
        assert_eq!(fire.position(), Vec3::ZERO, "moved without being grabbed");

        // The top of the flames is far from the ground behind it.
        let top = look_at(Vec3::new(0.0, 0.35, 0.0));
        assert!(fire.grab(CAMERA, top));
        fire.drag(CAMERA, top);
        assert!(fire.position().length() < 1e-5, "{}", fire.position());

        let start = place_on_ground(CAMERA, top).unwrap();
        fire.drag(
            CAMERA,
            look_at(Vec3::new(start.x + 0.5, 0.0, start.y - 0.3)),
        );
        let expected = Vec3::new(0.5, 0.0, -0.3);
        assert!(fire.position().distance(expected) < 1e-4);

        fire.release();
        fire.drag(CAMERA, top);
        assert!(fire.position().distance(expected) < 1e-4);
    }

    #[test]
    fn fire_stays_on_the_dry_island() {
        let mut fire = Campfire::new();
        assert!(fire.grab(CAMERA, look_at(Vec3::ZERO)));
        for i in 0..100 {
            let (sin, cos) = (i as f32 * 0.1).sin_cos();
            fire.drag(CAMERA, look_at(Vec3::new(cos, 0.0, sin) * 20.0));
            let place = fire.position();
            assert!(place.y > island::SEA_LEVEL + 0.02, "{place}");
            let ground = island::height(Vec2::new(place.x, place.z));
            assert!((place.y - ground).abs() < 1e-5, "{place}");
            assert!(place.length() > 1.5, "{place} is not at the beach");
        }
        // Looking at the sky changes nothing.
        let before = fire.position();
        fire.drag(CAMERA, Vec3::Y);
        assert_eq!(fire.position(), before);
    }
}
