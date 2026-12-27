//! An orbit camera: it circles a target point and always looks at it.

use std::f32::consts::{FRAC_PI_2, PI};

use glam::{
    Mat4, Vec3, Vec4,
    camera::rh::{proj::directx::perspective_infinite_reverse, view::look_at_mat4},
};

const FIELD_OF_VIEW: f32 = 45.0 * PI / 180.0;
/// Looking straight up or down would leave "up" undefined, so stop just short.
const MAX_PITCH: f32 = FRAC_PI_2 - 0.01;

pub struct OrbitCamera {
    target: Vec3,
    /// Radius of a sphere around everything we want to see.
    radius: f32,
    distance: f32,
    /// Rotation around the vertical axis, in radians.
    yaw: f32,
    /// Height angle above the horizon, in radians.
    pitch: f32,
    /// The camera never goes below this height.
    floor: f32,
}

impl OrbitCamera {
    /// Places the camera so that the box from `min` to `max` fits in view.
    pub fn framing(min: Vec3, max: Vec3) -> Self {
        // `max` avoids a zero distance if the box is a single point.
        let radius = (min.distance(max) / 2.0).max(1e-4);
        Self {
            target: (min + max) / 2.0,
            radius,
            // The distance at which the sphere exactly touches the edges of the
            // view, plus a 10% margin.
            distance: radius / (FIELD_OF_VIEW / 2.0).sin() * 1.1,
            yaw: 0.6,
            pitch: 0.4,
            // Whatever we look at stands on the ground, so stay just above it.
            floor: min.y + radius * 0.1,
        }
    }

    /// Places the camera on another side, given as angles in radians: around the vertical axis, and
    /// above the horizon.
    pub fn looking_from(self, yaw: f32, pitch: f32) -> Self {
        Self { yaw, pitch, ..self }
    }

    /// The direction from the camera through a place in the window, given as a part of its width
    /// and height from the top left.
    pub fn direction_through(&self, aspect: f32, right: f32, down: f32) -> Vec3 {
        // Depth 0 is infinitely far away. A point there is just a direction, with w = 0.
        let place = Vec4::new(right * 2.0 - 1.0, 1.0 - down * 2.0, 0.0, 1.0);
        let direction = self.view_projection(aspect).inverse() * place;
        direction.truncate().normalize()
    }

    /// Follows a mouse drag, given as a fraction of the window height. The object
    /// should seem stuck to the cursor, so the camera moves the opposite way.
    pub fn drag(&mut self, right: f32, down: f32) {
        self.yaw = (self.yaw - right * PI) % (2.0 * PI);
        self.pitch = (self.pitch + down * PI).clamp(-MAX_PITCH, MAX_PITCH);
        self.stay_above_floor();
    }

    /// One notch is one click of the mouse wheel; positive zooms in. Scaling by a
    /// factor makes a notch feel the same near and far.
    pub fn zoom(&mut self, notches: f32) {
        let distance = self.distance * 0.9_f32.powf(notches);
        self.distance = distance.clamp(self.radius * 1.05, self.radius * 20.0);
        // Zooming out while looking up would otherwise end below the ground.
        self.stay_above_floor();
    }

    fn stay_above_floor(&mut self) {
        let lowest = ((self.floor - self.target.y) / self.distance).clamp(-1.0, 1.0);
        self.pitch = self.pitch.max(lowest.asin());
    }

    pub fn position(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        let direction = Vec3::new(cos_pitch * sin_yaw, sin_pitch, cos_pitch * cos_yaw);
        self.target + direction * self.distance
    }

    /// Turns world positions into clip space. `aspect` is width / height.
    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        // The field of view is vertical. In a window that is taller than wide the
        // sides would be cut off, so widen it until the width fits instead.
        let half_height = (FIELD_OF_VIEW / 2.0).tan() / aspect.min(1.0);
        let vertical_fov = 2.0 * half_height.atan();

        // "directx" is the convention WebGPU uses: y up, depth from 0 to 1.
        // "reverse" puts depth 1 at the near plane and 0 at infinity. Floats are
        // most precise near 0, which makes up for perspective squeezing distant
        // depths together. "infinite" means there is no far plane to choose.
        let near = self.radius * 0.01;
        let projection = perspective_infinite_reverse(vertical_fov, aspect, near);
        projection * look_at_mat4(self.position(), self.target, Vec3::Y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: Vec3 = Vec3::new(2.0, -1.0, 5.0);
    const MAX: Vec3 = Vec3::new(3.0, 4.0, 7.0);

    #[test]
    fn whole_box_is_visible_in_any_window_shape() {
        for aspect in [0.3, 1.0, 3.0] {
            for turn in 0..8 {
                let mut camera = OrbitCamera::framing(MIN, MAX);
                camera.drag(turn as f32 / 4.0, turn as f32 / 8.0 - 0.5);
                let view_projection = camera.view_projection(aspect);
                for corner in 0..8 {
                    let pick = |bit, min, max| if corner >> bit & 1 == 0 { min } else { max };
                    let point = Vec3::new(
                        pick(0, MIN.x, MAX.x),
                        pick(1, MIN.y, MAX.y),
                        pick(2, MIN.z, MAX.z),
                    );
                    let ndc = view_projection.project_point3(point);
                    assert!(ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0, "{aspect} {ndc}");
                    assert!(ndc.z > 0.0 && ndc.z < 1.0, "{aspect} {ndc}");
                }
            }
        }
    }

    #[test]
    fn directions_lead_to_what_is_at_that_place() {
        for aspect in [0.5, 1.8] {
            let camera = OrbitCamera::framing(MIN, MAX).looking_from(2.0, 0.3);
            for point in [MIN, MAX, Vec3::new(2.2, 3.0, 6.0)] {
                let ndc = camera.view_projection(aspect).project_point3(point);
                let (right, down) = (ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                let direction = camera.direction_through(aspect, right, down);
                let expected = (point - camera.position()).normalize();
                assert!(
                    direction.distance(expected) < 1e-4,
                    "{direction}, {expected}"
                );
            }
        }
    }

    #[test]
    fn nearer_points_have_larger_depth() {
        let camera = OrbitCamera::framing(MIN, MAX);
        let view_projection = camera.view_projection(1.5);
        let center = (MIN + MAX) / 2.0;
        let nearer = center.lerp(camera.position(), 0.5);
        assert!(
            view_projection.project_point3(nearer).z > view_projection.project_point3(center).z
        );
    }

    #[test]
    fn camera_stays_above_the_ground() {
        let mut camera = OrbitCamera::framing(MIN, MAX);
        camera.zoom(100.0);
        camera.drag(0.0, -10.0);
        assert!(camera.position().y > MIN.y);
        camera.zoom(-100.0);
        assert!(camera.position().y > MIN.y);
    }

    #[test]
    fn extreme_input_keeps_the_matrix_valid() {
        let mut camera = OrbitCamera::framing(MIN, MAX);
        for amount in [1e4, -1e4] {
            camera.drag(amount, amount);
            camera.zoom(amount);
            assert!(camera.view_projection(1.0).is_finite());
        }
    }
}
