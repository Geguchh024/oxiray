//! Model data on the CPU side. Knows nothing about file formats.

use glam::{Mat4, Vec2, Vec3, Vec4};

use crate::platform::DecodedImage;

/// One corner of a triangle, exactly as it is laid out in GPU memory.
///
/// `repr(C)` keeps the fields in this order (Rust may otherwise reorder them).
/// `Pod` promises the type is plain bytes with no padding, which lets bytemuck
/// view it as `&[u8]` without copying or `unsafe`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: Vec3,
    /// The direction the surface faces here. Lighting needs it.
    pub normal: Vec3,
    /// Where in the textures this corner lies: (0, 0) is the top left.
    pub uv: Vec2,
    /// The direction in which `uv.x` grows, along the surface. `w` is 1 or -1 and
    /// says which way `uv.y` goes. All zero if the mesh has no tangents.
    pub tangent: Vec4,
}

/// Triangles that are drawn together, and where to draw them.
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    /// Three per triangle. Indices let triangles share corners, so each corner is
    /// stored, and usually processed, only once.
    pub indices: Vec<u32>,
    /// One mesh-to-world transform per copy.
    pub instances: Vec<Mat4>,
    /// Index into `Model::materials`.
    pub material: usize,
}

/// What a surface is made of. The textures are indices into `Model::textures`;
/// `None` means the factor alone decides.
#[derive(Default)]
pub struct Material {
    pub factors: MaterialFactors,
    pub base_color: Option<usize>,
    /// Green is roughness, blue is metallic.
    pub metallic_roughness: Option<usize>,
    pub normal: Option<usize>,
    /// Red is how much ambient light reaches the surface.
    pub occlusion: Option<usize>,
    pub emissive: Option<usize>,
}

/// Values the textures are multiplied by. Uploaded as it is, so it must match
/// `Material` in lighting.wgsl, including the padding to a multiple of 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialFactors {
    pub base_color: Vec4,
    pub emissive: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub padding: f32,
}

impl Default for MaterialFactors {
    /// The values glTF prescribes for anything a file leaves out.
    fn default() -> Self {
        Self {
            base_color: Vec4::ONE,
            emissive: Vec3::ZERO,
            metallic: 1.0,
            roughness: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            padding: 0.0,
        }
    }
}

/// What the pixels of a texture mean, which decides how they may be averaged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureKind {
    /// Colors for the eye, stored as sRGB.
    Color,
    /// Plain numbers, such as roughness, stored as they are.
    Data,
    /// Directions, stored as numbers.
    Normal,
}

pub struct Texture {
    /// Index into `Model::images`.
    pub image: usize,
    pub kind: TextureKind,
}

pub struct Model {
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub images: Vec<DecodedImage>,
}

impl Model {
    /// Moves the model up or down so that its lowest point is at height 0.
    pub fn stand_on_ground(&mut self) {
        let lift = Mat4::from_translation(Vec3::Y * -self.bounds().0.y);
        for mesh in &mut self.meshes {
            for instance in &mut mesh.instances {
                *instance = lift * *instance;
            }
        }
    }

    /// The smallest axis-aligned box around everything in the model, in world
    /// space, as (min, max).
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut min = Vec3::INFINITY;
        let mut max = Vec3::NEG_INFINITY;
        for mesh in &self.meshes {
            for instance in &mesh.instances {
                for vertex in &mesh.vertices {
                    let position = instance.transform_point3(vertex.position);
                    min = min.min(position);
                    max = max.max(position);
                }
            }
        }
        (min, max)
    }
}
