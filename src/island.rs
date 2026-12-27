//! A small island at night: its shape, what stands on it, and drawing the ground, the sea, the sky
//! and the flames. The colors are in island.wgsl, night_sky.wgsl and flame.wgsl.

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::{
    grass::{Blade, Random, scatter_blades},
    model::{Material, MaterialFactors, Mesh, Model},
    pipeline::ScenePipeline,
    prepass::Prepass,
    shapes,
};

/// Height of the sea. The middle of the island is at 0. Must match island.wgsl, like the next
/// three functions.
pub const SEA_LEVEL: f32 = -0.06;

/// The distance from the middle, but changed a little, so that the island isn't perfectly round.
fn from_middle(place: Vec2) -> f32 {
    let angle = place.y.atan2(place.x);
    place.length() + 0.07 * (3.0 * angle + 1.0).sin() + 0.05 * (5.0 * angle + 4.0).sin()
}

/// How high the ground is at a place (x and z), also below the sea.
pub fn height(place: Vec2) -> f32 {
    let beach = (from_middle(place) - 1.5).max(0.0);
    -0.08 * beach * beach
}

/// How much of the ground is covered by grass, from 0 to 1.
fn grass_part(place: Vec2) -> f32 {
    let smoothstep = |from: f32, to: f32, x: f32| {
        let part = ((x - from) / (to - from)).clamp(0.0, 1.0);
        part * part * (3.0 - 2.0 * part)
    };
    let distance = from_middle(place);
    smoothstep(0.3, 0.55, distance) * (1.0 - smoothstep(1.1, 1.4, distance))
}

/// As dense as on the lawn, but only where the island is flat.
pub fn blades() -> Vec<Blade> {
    let mut random = Random::new(3);
    let mut blades = scatter_blades(crate::grass::BLADE_COUNT);
    blades.retain_mut(|blade| {
        let part = grass_part(Vec2::new(blade.root.x, blade.root.z));
        // Shorter at the edge.
        blade.length *= 0.5 + 0.5 * part;
        random.between(0.0, 1.0) < part
    });
    blades
}

/// Everything that stands on the island. The last `FIRE_MESHES` meshes are the campfire, with one
/// copy each.
pub fn model() -> Model {
    // Where each palm stands, how far it is turned, and how large it is.
    const PALMS: [(f32, f32, f32, f32); 5] = [
        (-0.95, -0.55, 2.6, 1.0),
        (-0.72, -0.85, 4.4, 0.78),
        (0.95, -0.75, 5.6, 0.92),
        (1.2, 0.35, 0.3, 0.66),
        (-1.15, 0.65, 3.4, 0.7),
    ];
    let palms = PALMS.map(|(x, z, turn, scale)| {
        Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(turn),
            Vec3::new(x, height(Vec2::new(x, z)), z),
        )
    });

    let color = |r, g, b, roughness| Material {
        factors: MaterialFactors {
            base_color: Vec3::new(r, g, b).extend(1.0),
            metallic: 0.0,
            roughness,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut embers = color(0.05, 0.02, 0.01, 1.0);
    embers.factors.emissive = Vec3::new(2.6, 0.5, 0.06);
    let materials = vec![
        color(0.2, 0.13, 0.075, 0.9), // trunk
        color(0.07, 0.17, 0.03, 0.5), // leaves
        color(0.13, 0.07, 0.03, 0.7), // coconuts
        color(0.2, 0.19, 0.18, 0.85), // stones
        color(0.1, 0.055, 0.03, 1.0), // logs
        embers,
    ];

    let palm = shapes::palm().map(|mesh| (mesh, palms.to_vec()));
    let fire = shapes::campfire().map(|mesh| (mesh, vec![Mat4::IDENTITY]));
    let meshes = palm
        .into_iter()
        .chain(fire)
        .enumerate()
        .map(|(material, (mesh, instances))| Mesh {
            instances,
            material,
            ..mesh
        })
        .collect();
    Model {
        meshes,
        materials,
        textures: Vec::new(),
        images: Vec::new(),
    }
}

/// The stones, the logs and the embers.
pub const FIRE_MESHES: usize = 3;

/// Corners for the ground: 6 for each piece of a ring. Must match island_ground.wgsl.
const GROUND_CORNERS: u32 = 80 * 128 * 6;
/// The flames, and the sparks above them.
const FIRE_SQUARES: u32 = 1 + 60;

const GROUND_SHADER: &str = concat!(
    include_str!("island_ground.wgsl"),
    include_str!("island.wgsl"),
    include_str!("soil.wgsl"),
    include_str!("night_sky.wgsl"),
    include_str!("surface.wgsl"),
    include_str!("sunlight.wgsl"),
    include_str!("frame.wgsl"),
    include_str!("noise.wgsl"),
    include_str!("pbr.wgsl")
);

/// Draws what is not a mesh.
pub struct Island {
    ground: wgpu::RenderPipeline,
    ground_prepass: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    fire: wgpu::RenderPipeline,
}

impl Island {
    /// `format` is the format of the image to draw to. `frame_layout` describes the data in
    /// frame.wgsl, and `sunlight_layout` that in sunlight.wgsl.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        frame_layout: &wgpu::BindGroupLayout,
        sunlight_layout: &wgpu::BindGroupLayout,
        prepass: &Prepass,
    ) -> Self {
        let strip = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        };
        let pipeline = |label, shader, primitive, blend| {
            ScenePipeline {
                label,
                shader,
                bind_group_layouts: &[Some(frame_layout), Some(sunlight_layout)],
                vertex_buffers: &[],
                primitive,
                blend,
            }
            .create(device, format)
        };
        // Flames add their light to what is behind them. The brighter that is already, the less it
        // changes, so nothing gets brighter than white.
        let part = |src_factor, dst_factor| wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        let shine = wgpu::BlendState {
            color: part(wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrc),
            alpha: part(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One),
        };
        Self {
            ground: pipeline("island", GROUND_SHADER, Default::default(), None),
            ground_prepass: prepass.create_pipeline(
                device,
                "island prepass",
                GROUND_SHADER,
                "vs_main",
                &[],
                Default::default(),
            ),
            sky: pipeline(
                "night sky",
                concat!(
                    include_str!("sky.wgsl"),
                    include_str!("night_sky.wgsl"),
                    include_str!("frame.wgsl"),
                    include_str!("noise.wgsl")
                ),
                strip,
                None,
            ),
            fire: pipeline(
                "fire",
                concat!(
                    include_str!("fire.wgsl"),
                    include_str!("flame.wgsl"),
                    include_str!("frame.wgsl"),
                    include_str!("noise.wgsl"),
                    include_str!("surface.wgsl"),
                    include_str!("sunlight.wgsl")
                ),
                strip,
                Some(shine),
            ),
        }
    }

    /// Bind groups 0 and 1 must already hold the data for this frame. Must come after everything
    /// else, because flames shine on top of what is already there.
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.ground);
        pass.draw(0..GROUND_CORNERS, 0..1);
        pass.set_pipeline(&self.sky);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.fire);
        pass.draw(0..4, 0..FIRE_SQUARES);
    }

    /// `pass` must come from `Prepass::begin`.
    pub fn draw_prepass(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.ground_prepass);
        pass.draw(0..GROUND_CORNERS, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec4;
    use wgpu::util::DeviceExt;

    use super::*;
    use crate::gpu::{read_buffer, test_device};

    /// Runs `body` on the GPU for each number, which it can change. It can use the functions of
    /// island.wgsl.
    fn on_gpu(body: &str, numbers: &[Vec4]) -> Vec<Vec4> {
        let (device, queue) = test_device();
        let shader = format!(
            "@group(0) @binding(3) var<storage, read_write> numbers: array<vec4f>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3u) {{
                if id.x >= arrayLength(&numbers) {{ return; }}
                let number = numbers[id.x];
                numbers[id.x] = {body};
            }}"
        ) + concat!(
            include_str!("island.wgsl"),
            include_str!("soil.wgsl"),
            include_str!("night_sky.wgsl"),
            include_str!("frame.wgsl"),
            include_str!("noise.wgsl"),
            include_str!("pbr.wgsl")
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(numbers),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 3,
                resource: buffer.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((numbers.len() as u32).div_ceil(64), 1, 1);
        }
        queue.submit([encoder.finish()]);
        bytemuck::pod_collect_to_vec(&read_buffer(&device, &queue, &buffer))
    }

    #[test]
    fn cpu_and_gpu_agree_about_the_shape() {
        let mut random = Random::new(5);
        let places: Vec<Vec4> = (0..2000)
            .map(|_| {
                Vec4::new(
                    random.between(-3.0, 3.0),
                    random.between(-3.0, 3.0),
                    0.0,
                    0.0,
                )
            })
            .collect();
        let body = "vec4f(island_height(number.xy), grass_part(number.xy), SEA_LEVEL, 0.0)";
        let (mut on_land, mut in_grass) = (0, 0);
        for (place, found) in places.iter().zip(on_gpu(body, &places)) {
            let place = Vec2::new(place.x, place.y);
            assert!((found.x - height(place)).abs() < 1e-4, "{place}: {found}");
            assert!(
                (found.y - grass_part(place)).abs() < 1e-3,
                "{place}: {found}"
            );
            assert_eq!(found.z, SEA_LEVEL);
            on_land += usize::from(height(place) > SEA_LEVEL);
            in_grass += usize::from(grass_part(place) > 0.5);
        }
        assert!(on_land > 700 && in_grass > 200, "{on_land} {in_grass}");
    }

    #[test]
    fn rays_end_exactly_on_the_ground_or_the_sea() {
        let origin = Vec3::new(2.0, 1.5, 4.0);
        let mut random = Random::new(6);
        let rays: Vec<Vec4> = (0..2000)
            .map(|_| {
                let target = Vec3::new(random.between(-3.0, 3.0), 0.0, random.between(-3.0, 3.0));
                (target - origin).normalize().extend(0.0)
            })
            .collect();
        let body = "vec4f(distance_to_island(vec3f(2.0, 1.5, 4.0), number.xyz), 0.0, 0.0, 0.0)";
        let mut on_land = 0;
        for (ray, found) in rays.iter().zip(on_gpu(body, &rays)) {
            let place = origin + ray.truncate() * found.x;
            let ground = height(Vec2::new(place.x, place.z)).max(SEA_LEVEL);
            assert!((place.y - ground).abs() < 1e-3, "{place}, but {ground}");
            on_land += usize::from(ground > SEA_LEVEL + 0.01);
            // Nothing may be in front of it.
            for i in 0..100 {
                let earlier = origin + ray.truncate() * found.x * i as f32 / 101.0;
                assert!(earlier.y > height(Vec2::new(earlier.x, earlier.z)) - 1e-3);
            }
        }
        assert!(on_land > 700, "{on_land}");
    }

    #[test]
    fn everything_stands_on_dry_land() {
        for blade in blades() {
            let root = Vec2::new(blade.root.x, blade.root.z);
            assert_eq!(height(root), 0.0, "{root} is on the slope");
        }
        let model = model();
        for mesh in &model.meshes {
            assert!(mesh.material < model.materials.len());
            for instance in &mesh.instances {
                let place = instance.w_axis;
                assert!(height(Vec2::new(place.x, place.z)) > SEA_LEVEL + 0.03);
            }
        }
        let fire = &model.meshes[model.meshes.len() - FIRE_MESHES..];
        assert!(fire.iter().all(|mesh| mesh.instances == [Mat4::IDENTITY]));
    }
}
