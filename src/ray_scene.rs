//! Everything that rays can hit, on the GPU. The ray tracer and the sun rays of the normal view
//! share it.

use glam::{Mat4, Vec3};
use web_time::Instant;
use wgpu::util::DeviceExt;

use crate::{
    bent_grass::BentGrass,
    bvh::{Bvh, Node},
    grass::Blade,
    grass_tree::GrassTree,
    model::{Model, Vertex},
};

pub struct RayScene {
    /// Describes what `update` returns. trace.wgsl knows how to read it.
    pub layout: wgpu::BindGroupLayout,
    /// The boxes around the grass. They are part of every scene.
    grass_nodes: Vec<Node>,
    grass: BentGrass,
    /// `None` until a model has been loaded.
    model: Option<GpuScene>,
}

struct GpuScene {
    /// The lists of a `Scene` and the bent blades.
    shapes: wgpu::BindGroup,
    /// The boxes once more, for changing those around the grass.
    grass_boxes: wgpu::BindGroup,
    /// Where all copies of the meshes are, for moving some of them.
    instances: wgpu::Buffer,
    instance_count: usize,
}

impl RayScene {
    /// `frame_layout` describes the data in frame.wgsl. There must be at least one blade.
    pub fn new(
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        blades: &[Blade],
    ) -> Self {
        let start = Instant::now();
        let tree = GrassTree::new(blades);
        log::info!(
            "Built the tree for the grass: {} blades in {} boxes, in {:.1} ms",
            tree.blades.len(),
            tree.nodes.len(),
            start.elapsed().as_secs_f64() * 1000.0,
        );
        Self {
            layout: create_scene_layout(device),
            grass: BentGrass::new(device, frame_layout, &tree),
            grass_nodes: tree.nodes,
            model: None,
        }
    }

    /// Uploads the shape of a model, replacing the current one.
    pub fn set_model(&mut self, device: &wgpu::Device, model: &Model) {
        let start = Instant::now();
        let scene = Scene::new(&self.grass_nodes, model);
        log::info!(
            "Built the ray tracing scene: {} triangles in {} boxes, in {:.1} ms",
            scene.triangles.len(),
            scene.nodes.len() - self.grass_nodes.len(),
            start.elapsed().as_secs_f64() * 1000.0,
        );
        self.model = scene.upload(device).map(|buffers| GpuScene {
            shapes: bind_scene(device, &self.layout, &buffers, &self.grass),
            grass_boxes: self.grass.create_boxes_group(device, &buffers[0]),
            instances: buffers[2].clone(),
            instance_count: scene.instances.len(),
        });
    }

    /// Moves the last `count` copies of the model's meshes to another place.
    pub fn move_last(&self, queue: &wgpu::Queue, count: usize, to_world: Mat4) {
        let Some(model) = &self.model else { return };
        for i in model.instance_count - count..model.instance_count {
            // Only the first two fields of `Instance` change.
            let offset = i * size_of::<Instance>();
            queue.write_buffer(
                &model.instances,
                offset as wgpu::BufferAddress,
                bytemuck::bytes_of(&[to_world, to_world.inverse()]),
            );
        }
    }

    /// Whether there is a model. Without one, no rays can be traced.
    pub fn is_ready(&self) -> bool {
        self.model.is_some()
    }

    /// Moves the grass to where it is in this frame. Must come before tracing any rays. Returns
    /// what they need, or `None` if the scene isn't ready.
    pub fn update(
        &self,
        pass: &mut wgpu::ComputePass,
        frame: &wgpu::BindGroup,
    ) -> Option<&wgpu::BindGroup> {
        let model = self.model.as_ref()?;
        self.grass.update(pass, frame, &model.grass_boxes);
        Some(&model.shapes)
    }
}

/// Everything a ray can hit, as it is laid out in GPU memory. The boxes around the grass come
/// first, and then all meshes, one after the other in the same lists, so that one shader can
/// reach all of them. The blades have a buffer of their own.
#[derive(Default)]
struct Scene {
    nodes: Vec<Node>,
    triangles: Vec<Triangle>,
    instances: Vec<Instance>,
    vertices: Vec<Vertex>,
}

/// Must match `Triangle` in trace.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Triangle {
    a: Vec3,
    corner_a: u32,
    ab: Vec3,
    corner_b: u32,
    ac: Vec3,
    corner_c: u32,
}

/// Must match `Instance` in trace.wgsl, including the padding to a multiple of 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    to_world: Mat4,
    to_mesh: Mat4,
    root: u32,
    material: u32,
    padding: [u32; 2],
}

impl Scene {
    fn new(grass_nodes: &[Node], model: &Model) -> Self {
        let mut scene = Self {
            nodes: grass_nodes.to_vec(),
            ..Default::default()
        };
        for mesh in &model.meshes {
            let bvh = Bvh::new(mesh);
            if bvh.nodes.is_empty() {
                continue;
            }
            // The numbers in the tree count from the start of the mesh. Make them count from
            // the start of the lists.
            let root = scene.nodes.len() as u32;
            let first_triangle = scene.triangles.len() as u32;
            let first_vertex = scene.vertices.len() as u32;
            scene.nodes.extend(bvh.nodes.iter().map(|node| {
                let start = if node.item_count() > 0 {
                    first_triangle
                } else {
                    root
                };
                let next = match node.next() {
                    0 => 0, // The end of the tree stays the end.
                    next => next + root,
                };
                Node::new(node.bounds(), node.first + start, node.item_count(), next)
            }));
            scene.vertices.extend(&mesh.vertices);
            scene.triangles.extend(bvh.triangles.iter().map(|corners| {
                let [a, b, c]: [Vec3; 3] =
                    corners.map(|corner| mesh.vertices[corner as usize].position);
                let [corner_a, corner_b, corner_c] = corners.map(|corner| corner + first_vertex);
                Triangle {
                    a,
                    corner_a,
                    ab: b - a,
                    corner_b,
                    ac: c - a,
                    corner_c,
                }
            }));
            scene
                .instances
                .extend(mesh.instances.iter().map(|to_world| Instance {
                    to_world: *to_world,
                    to_mesh: to_world.inverse(),
                    root,
                    material: mesh.material as u32,
                    padding: [0; 2],
                }));
        }
        scene
    }

    /// Copies each list into a buffer, the nodes first. `None` if the scene is empty, because
    /// the GPU doesn't allow empty buffers.
    fn upload(&self, device: &wgpu::Device) -> Option<[wgpu::Buffer; 4]> {
        if self.instances.is_empty() {
            return None;
        }
        let buffers = [
            ("ray tracing boxes", bytemuck::cast_slice(&self.nodes)),
            (
                "ray tracing triangles",
                bytemuck::cast_slice(&self.triangles),
            ),
            (
                "ray tracing instances",
                bytemuck::cast_slice(&self.instances),
            ),
            ("ray tracing vertices", bytemuck::cast_slice(&self.vertices)),
        ]
        .map(|(label, contents)| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                // COPY_DST is for `move_last`, and COPY_SRC for the test.
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
        });
        Some(buffers)
    }
}

/// `buffers` must come from `Scene::upload`.
fn bind_scene(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[wgpu::Buffer; 4],
    grass: &BentGrass,
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = (0..)
        .zip(buffers.iter().chain([&grass.bent_blades]))
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ray tracing scene"),
        layout,
        entries: &entries,
    })
}

/// Describes the lists of a `Scene` and the bent blades to the pipeline.
fn create_scene_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ray tracing scene"),
        entries: &[0, 1, 2, 3, 4].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    })
}

pub fn create_trace_module(device: &wgpu::Device, shader: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rays"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    })
}

pub fn create_trace_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rays"),
        bind_group_layouts: layouts,
        ..Default::default()
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("rays"),
        layout: Some(&layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[cfg(test)]
pub mod tests {
    use std::f32::consts::{PI, TAU};

    use glam::{Vec2, Vec4, Vec4Swizzles};

    use super::*;
    use crate::{
        bvh::{
            Bounds,
            tests::{Random, check_nodes, mesh, trace, water_bottle},
        },
        gpu::{read_buffer, test_device},
        grass::{BLADE_COUNT, LAWN_SIZE, scatter_blades},
        grass_tree::{WIND_DIRECTION, bounds, corners, tests::distance_to_blade},
        renderer::{FrameUniform, create_frame_layout, frame_entries},
        shadow::ShadowMap,
    };

    pub const TO_SUN: Vec3 = Vec3::new(0.5, 1.0, 0.8);

    /// What `trace_with_grass` found out.
    pub struct Traced {
        pub found: Vec<Found>,
        /// The wind that bends each blade, as `distance_to_blade` needs it.
        pub winds: Vec<f32>,
        nodes: Vec<Node>,
    }

    pub struct Found {
        /// 1e30 if the ray hit nothing.
        pub distance: f32,
        /// The direction the triangle faces. For grass, this is the direction of the ray.
        pub normal: Vec3,
        /// 1 if the sun can be seen from there, otherwise 0.
        pub sunlight: f32,
        /// Whether what the ray has hit is in the way of a light right behind it, but not in the
        /// way of one right in front of it.
        pub stops_at_light: bool,
    }

    /// A tiny blade where no ray of the other tests goes, because there must be one.
    pub const FAR_AWAY: Blade = Blade {
        root: Vec3::new(1000.0, 0.0, 1000.0),
        facing: 0.0,
        width: 0.001,
        length: 0.06,
        bend: 0.5,
        tint: 0.0,
    };

    /// Follows rays on the GPU, given as origin and direction. `ground_size` is the length of
    /// the sides of the ground, and 0 means that there is none.
    fn trace_on_gpu(model: &Model, ground_size: f32, rays: &[(Vec3, Vec3)]) -> Vec<Found> {
        let tree = GrassTree::new(&[FAR_AWAY]);
        trace_with_grass(model, &tree, 0.0, ground_size, rays).found
    }

    /// The same with grass. `time` decides about the wind.
    pub fn trace_with_grass(
        model: &Model,
        tree: &GrassTree,
        time: f32,
        ground_size: f32,
        rays: &[(Vec3, Vec3)],
    ) -> Traced {
        let (device, queue) = test_device();
        let frame_layout = create_frame_layout(&device);
        let frame = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&FrameUniform {
                time,
                ..bytemuck::Zeroable::zeroed()
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &frame_layout,
            entries: &frame_entries(&frame, &ShadowMap::new(&device, &frame)),
        });
        let grass = BentGrass::new(&device, &frame_layout, tree);
        let scene_layout = create_scene_layout(&device);
        let rays_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let constants = format!(
            "const GROUND_SIZE = {ground_size:?};
            const TO_SUN = vec4f(normalize(vec3f({:?}, {:?}, {:?})), NOTHING);",
            TO_SUN.x, TO_SUN.y, TO_SUN.z
        );
        let shader = concat!(
            "struct Ray { origin: vec4f, direction: vec4f }
            @group(0) @binding(0) var<storage, read_write> rays: array<Ray>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3u) {
                if id.x >= arrayLength(&rays) { return; }
                let ray = &rays[id.x];
                var hit = trace_solid(ray.origin.xyz, ray.direction.xyz, GROUND_SIZE);
                trace_grass(ray.origin.xyz, ray.direction.xyz, &hit);
                let start = ray.origin.xyz;
                let way = ray.direction.xyz;
                ray.origin.x = 1.0;
                if hit.distance < NOTHING && hit.instance != GROUND {
                    let behind = is_blocked(start, vec4f(way, hit.distance * 1.001), ON_SOLID);
                    let before = is_blocked(start, vec4f(way, hit.distance * 0.999), ON_SOLID);
                    ray.origin.x = select(0.0, 1.0, behind && !before);
                }
                if hit.instance == GRASS {
                    let place = start + way * hit.distance;
                    let blocked = is_blocked(place, TO_SUN, ON_BLADE);
                    ray.origin.w = hit.distance;
                    ray.direction.w = select(1.0, 0.0, blocked);
                    return;
                }
                if hit.instance == GROUND && hit.distance < NOTHING {
                    let place = start + way * hit.distance;
                    ray.origin.w = hit.distance;
                    ray.direction = vec4f(0.0, 1.0, 0.0, traced_sunlight_on_ground(place, TO_SUN));
                    return;
                }
                let weights = corner_weights(hit, start, way);
                let sunlight = traced_sunlight(hit, weights, TO_SUN);
                ray.origin.w = hit.distance;
                ray.direction = vec4f(flat_normal(hit), sunlight);
            }",
            include_str!("trace.wgsl"),
            include_str!("blade.wgsl"),
            include_str!("frame.wgsl"),
            include_str!("noise.wgsl"),
            include_str!("pbr.wgsl")
        );
        let module = create_trace_module(&device, &(constants + shader));
        let layouts = [Some(&rays_layout), Some(&scene_layout)];
        let pipeline = create_trace_pipeline(&device, &module, "main", &layouts);
        let input: Vec<[Vec4; 2]> = rays
            .iter()
            .map(|(origin, direction)| [origin.extend(0.0), direction.extend(0.0)])
            .collect();
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&input),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let rays_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &rays_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        let scene = Scene::new(&tree.nodes, model).upload(&device).unwrap();
        let shapes = bind_scene(&device, &scene_layout, &scene, &grass);
        let boxes = grass.create_boxes_group(&device, &scene[0]);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            grass.update(&mut pass, &frame_group, &boxes);
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &rays_group, &[]);
            pass.set_bind_group(1, &shapes, &[]);
            pass.dispatch_workgroups((rays.len() as u32).div_ceil(64), 1, 1);
        }
        queue.submit([encoder.finish()]);
        let results: Vec<[Vec4; 2]> =
            bytemuck::pod_collect_to_vec(&read_buffer(&device, &queue, &buffer));
        let found = results
            .iter()
            .map(|[origin, direction]| Found {
                distance: origin.w,
                normal: direction.truncate(),
                sunlight: direction.w,
                stops_at_light: origin.x == 1.0,
            })
            .collect();
        let bent_blades: Vec<[Vec4; 4]> =
            bytemuck::pod_collect_to_vec(&read_buffer(&device, &queue, &grass.bent_blades));
        let winds = tree.blades.iter().zip(bent_blades).map(|(blade, bent)| {
            // The opposite of `bend_in_wind` in blade.wgsl.
            let at_rest = Vec2::new(blade.facing.sin(), blade.facing.cos()) * blade.bend;
            (bent[3].zw() - at_rest).dot(WIND_DIRECTION) * 0.06 / blade.length
        });
        Traced {
            found,
            winds: winds.collect(),
            nodes: bytemuck::pod_collect_to_vec(&read_buffer(&device, &queue, &scene[0])),
        }
    }

    pub fn model(meshes: Vec<crate::model::Mesh>) -> Model {
        Model {
            meshes,
            materials: Vec::new(),
            textures: Vec::new(),
            images: Vec::new(),
        }
    }

    /// Two different meshes, one of them placed twice, moved, turned and stretched.
    #[test]
    fn gpu_finds_the_same_hits_as_the_cpu() {
        let mut random = Random(11);
        let mut corners = Vec::new();
        for _ in 0..300 {
            let center = random.point();
            corners.extend([(); 3].map(|()| center + random.point() * 0.2));
        }
        let mut cloud = mesh(&corners);
        cloud.instances = vec![Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0))];
        let mut bottle = water_bottle();
        bottle.instances = vec![
            Mat4::from_translation(Vec3::new(-2.0, 0.0, 0.0)) * Mat4::from_scale(Vec3::splat(6.0)),
            Mat4::from_translation(Vec3::new(0.5, 0.0, 2.0))
                * Mat4::from_rotation_x(1.0)
                * Mat4::from_scale(Vec3::new(4.0, 9.0, 6.0)),
        ];
        let model = model(vec![cloud, bottle]);

        let rays: Vec<(Vec3, Vec3)> = (0..6000)
            .map(|_| {
                let origin = random.point() * 5.0;
                let target = random.point() * Vec3::new(3.0, 1.0, 2.0);
                (origin, (target - origin).normalize())
            })
            .collect();
        let trees: Vec<Bvh> = model.meshes.iter().map(Bvh::new).collect();
        let (mut hits, mut different) = (0, 0);
        for (&(origin, direction), found) in rays.iter().zip(trace_on_gpu(&model, 0.0, &rays)) {
            let mut expected = f32::INFINITY;
            for (mesh, bvh) in model.meshes.iter().zip(&trees) {
                for instance in &mesh.instances {
                    let to_mesh = instance.inverse();
                    let origin = to_mesh.transform_point3(origin);
                    let direction = to_mesh.transform_vector3(direction);
                    expected = expected.min(trace(bvh, mesh, origin, direction).0);
                }
            }
            hits += usize::from(expected.is_finite());
            let same = if expected.is_finite() {
                (found.distance - expected).abs() < 1e-3
            } else {
                found.distance == 1e30
            };
            different += usize::from(!same);
        }
        println!("{hits} of {} rays hit, {different} differ", rays.len());
        assert!((1500..5500).contains(&hits), "{hits}");
        // The GPU rounds a little differently. That matters if a ray only just touches an
        // edge.
        assert!(different <= 6, "{different}");
    }

    /// A strip of grass on the ground, with the bottle in it. The CPU tests every blade, and
    /// builds it from triangles like the normal view.
    #[test]
    fn grass_on_the_gpu_is_where_the_normal_view_draws_it() {
        let tree = GrassTree::new(&scatter_blades(BLADE_COUNT)[..1000]);
        let mut bottle = water_bottle();
        let place = Mat4::from_translation(tree.blades[500].root + Vec3::Y * 0.13);
        bottle.instances = vec![place];
        let bottle_tree = Bvh::new(&bottle);
        let model = model(vec![bottle]);

        const TIME: f32 = 100.0;
        let any_ray = [(Vec3::Y, Vec3::X)];
        let winds = trace_with_grass(&model, &tree, TIME, LAWN_SIZE, &any_ray).winds;

        let mut random = Random(6);
        let mut rays: Vec<(Vec3, Vec3)> = (0..6000)
            .map(|i| {
                let blade = (random.number() * 1000.0) as usize;
                let target = tree.blades[blade].root + (random.point() + Vec3::Y) * 0.03;
                // Some start in the middle of the grass.
                let far = if i % 4 == 0 { 0.05 } else { 0.5 };
                let origin = target + (random.point() + Vec3::Y * 1.1) * far;
                (origin, (target - origin).normalize())
            })
            .collect();
        // Rays through two pieces of the same blade, in both directions. They start in front of
        // the first piece or right behind it.
        for (i, (blade, &wind)) in tree.blades.iter().zip(&winds).enumerate() {
            let joints = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0].map(|along| {
                let [left, right] = corners(blade, wind, along);
                (left + right) / 2.0
            });
            let low = joints[0].lerp(joints[1], 0.6);
            let high = joints[2].lerp(joints[3], 0.4);
            let (from, to) = if i % 2 == 0 { (low, high) } else { (high, low) };
            let start = if i % 4 < 2 { -0.05 } else { 0.05 };
            rays.push((from.lerp(to, start), (to - from).normalize()));
        }
        let found = trace_with_grass(&model, &tree, TIME, LAWN_SIZE, &rays).found;

        let (mut on_grass, mut on_bottle, mut on_ground, mut different) = (0, 0, 0, 0);
        let mut wrong_reach = 0;
        for (&(origin, direction), found) in rays.iter().zip(found) {
            wrong_reach += usize::from(!found.stops_at_light);
            let to_grass = tree
                .blades
                .iter()
                .zip(&winds)
                .filter_map(|(blade, &wind)| distance_to_blade(blade, wind, origin, direction))
                .fold(f32::INFINITY, f32::min);
            let to_mesh = place.inverse().transform_point3(origin);
            let to_bottle = trace(&bottle_tree, &model.meshes[0], to_mesh, direction).0;
            let to_ground = -origin.y / direction.y;
            let on_lawn = (origin + direction * to_ground).abs().max_element() < LAWN_SIZE / 2.0;
            let to_ground = if to_ground > 0.0 && on_lawn {
                to_ground
            } else {
                f32::INFINITY
            };
            let expected = to_grass.min(to_bottle).min(to_ground);
            if expected.is_infinite() {
                different += usize::from(found.distance != 1e30);
                continue;
            }
            on_grass += usize::from(expected == to_grass);
            on_bottle += usize::from(expected == to_bottle);
            on_ground += usize::from(expected == to_ground);
            different += usize::from((found.distance - expected).abs() > 1e-4);
        }
        println!("{on_grass} grass, {on_bottle} bottle, {on_ground} ground, {different} differ");
        assert!(on_grass > 1000 && on_bottle > 100 && on_ground > 500);
        // The GPU rounds a little differently. That matters if a ray only just touches an
        // edge.
        assert!(different <= 12, "{different}");
        assert!(wrong_reach <= 12, "{wrong_reach}");
    }

    /// Everything can cast a shadow on everything here. The CPU looks for something between each
    /// place and the sun by testing all blades, except for the one that the place is on.
    #[test]
    fn grass_casts_its_exact_shadow() {
        let tree = GrassTree::new(&scatter_blades(BLADE_COUNT)[..1000]);
        let mut bottle = water_bottle();
        // Its shadow falls on blade 500.
        let middle = tree.blades[500].root + TO_SUN * 0.13;
        let place = Mat4::from_translation(middle);
        bottle.instances = vec![place];
        let bottle_tree = Bvh::new(&bottle);
        let model = model(vec![bottle]);

        let mut random = Random(17);
        let rays: Vec<(Vec3, Vec3)> = (0..6000)
            .map(|i| {
                let blade = match i % 3 {
                    0 => 500,
                    _ => (random.number() * 1000.0) as usize,
                };
                let target = tree.blades[blade].root + (random.point() + Vec3::Y) * 0.03;
                let origin = target + (random.point() + Vec3::Y * 1.1) * 0.5;
                (origin, (target - origin).normalize())
            })
            .collect();
        let Traced { found, winds, .. } = trace_with_grass(&model, &tree, 100.0, LAWN_SIZE, &rays);

        let to_sun = TO_SUN.normalize();
        // The closest blade, and how far away it is.
        let hit_grass = |origin: Vec3, direction: Vec3, skip: Option<usize>| {
            (0..tree.blades.len())
                .filter(|&i| Some(i) != skip)
                .filter_map(|i| {
                    let distance = distance_to_blade(&tree.blades[i], winds[i], origin, direction);
                    distance.map(|distance| (distance, i))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
        };
        let hits_bottle = |origin: Vec3| {
            let origin = place.inverse().transform_point3(origin);
            trace(&bottle_tree, &model.meshes[0], origin, to_sun)
                .0
                .is_finite()
        };
        // [lit, in the shadow of grass, in the shadow of the bottle], on the ground and on grass.
        let mut counts = [[0; 3]; 2];
        let mut different = 0;
        for (&(origin, direction), found) in rays.iter().zip(&found) {
            let place = origin + direction * found.distance;
            let grass = hit_grass(origin, direction, None);
            let on_grass = grass.filter(|(distance, _)| (distance - found.distance).abs() < 1e-4);
            let start = if on_grass.is_some() {
                place
            } else if place.y.abs() < 1e-4 && found.distance < 1e30 {
                place + Vec3::Y * 1e-4
            } else {
                continue; // The bottle or nothing. Other tests look at its own shadow.
            };
            let result = if hits_bottle(start) {
                2
            } else {
                let own = on_grass.map(|(_, blade)| blade);
                usize::from(hit_grass(start, to_sun, own).is_some())
            };
            counts[usize::from(on_grass.is_some())][result] += 1;
            different += usize::from(found.sunlight != if result == 0 { 1.0 } else { 0.0 });
        }
        println!("{counts:?}, {different} differ");
        assert!(counts.as_flattened().iter().all(|&n| n > 50), "{counts:?}");
        // Another blade can be so close to a place that it seems to be the same one, and rays
        // that only just touch an edge can be rounded either way.
        assert!(different <= 15, "{different}");
    }

    #[test]
    fn boxes_fit_the_bent_grass() {
        let blades = scatter_blades(BLADE_COUNT);
        check_fitted_boxes(&GrassTree::new(&blades));

        // In the real lawn, almost every blade has a box of its own. So also try larger ones.
        let tree = GrassTree::with_cost(&blades[..1000], 0.5);
        let shared = tree
            .nodes
            .iter()
            .filter(|node| node.item_count() > 1)
            .count();
        assert!(shared > 100, "{shared}");
        check_fitted_boxes(&tree);
    }

    /// Looks at some moment in the wind. If a box is too small, parts of blades disappear. If it
    /// is too large, everything gets slower.
    fn check_fitted_boxes(tree: &GrassTree) {
        let mut bottle = water_bottle();
        bottle.instances = vec![Mat4::IDENTITY];
        let model = model(vec![bottle]);
        let any_ray = [(Vec3::Y, Vec3::X)];
        let traced = trace_with_grass(&model, tree, 1234.5, 0.0, &any_ray);
        let boxes: Vec<Bounds> = tree
            .blades
            .iter()
            .zip(&traced.winds)
            .map(|(blade, &wind)| bounds(blade, wind))
            .collect();
        let (grass, rest) = traced.nodes.split_at(tree.nodes.len());
        check_nodes(grass, &boxes);

        // Which blades are inside of which box? The ones inside a box come later in the list.
        let mut expected = vec![Bounds::EMPTY; grass.len()];
        let mut largest_gap = 0.0_f32;
        for (i, node) in grass.iter().enumerate().rev() {
            let first = node.first as usize;
            let inside = match node.item_count() as usize {
                0 => &expected[first..first + 2],
                count => &boxes[first..first + count],
            };
            let all = inside.iter().fold(Bounds::EMPTY, |a, &b| a.union(b));
            let gap = (all.min - node.min).max(node.max - all.max);
            largest_gap = largest_gap.max(gap.max_element());
            expected[i] = all;
        }
        println!("boxes are at most {largest_gap} m too large");
        assert!(largest_gap < 2e-5, "{largest_gap}");

        // The boxes of the bottle must not change.
        let before = Scene::new(&tree.nodes, &model).nodes;
        let before = &before[tree.nodes.len()..];
        assert!(bytemuck::cast_slice::<_, u8>(rest) == bytemuck::cast_slice::<_, u8>(before));
    }

    /// Compares with the corners of the triangle in world space, where nothing is stretched
    /// any more.
    #[test]
    fn normals_stay_perpendicular_when_stretched_and_turned() {
        let corners = [
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, -1.0),
        ];
        let mut slope = mesh(&corners);
        let stretch = Mat4::from_scale(Vec3::new(1.0, 2.0, 0.5));
        slope.instances = vec![
            Mat4::from_rotation_z(0.5) * stretch,
            Mat4::from_translation(Vec3::new(20.0, 0.0, 0.0))
                * Mat4::from_rotation_x(2.0)
                * stretch,
        ];
        // Straight at the middle of each copy, from 3 m in front of it.
        let expected: Vec<(Vec3, Vec3)> = slope
            .instances
            .iter()
            .map(|to_world| {
                let [a, b, c] = corners.map(|corner| to_world.transform_point3(corner));
                ((a + b + c) / 3.0, (b - a).cross(c - a).normalize())
            })
            .collect();
        let rays: Vec<(Vec3, Vec3)> = expected
            .iter()
            .map(|&(middle, normal)| (middle + normal * 3.0, -normal))
            .collect();
        let found = trace_on_gpu(&model(vec![slope]), 0.0, &rays);
        for (found, (_, expected)) in found.iter().zip(expected) {
            let (distance, normal) = (found.distance, found.normal);
            assert!((distance - 3.0).abs() < 1e-4, "{distance}");
            assert!(
                normal.abs_diff_eq(expected, 1e-4),
                "{normal}, not {expected}"
            );
        }
    }

    /// A ball made of large, flat triangles, with a small plate between it and the sun, and a
    /// floor below.
    #[test]
    fn sunlight_is_blocked_where_it_should_be() {
        const ROWS: u32 = 12;
        const COLUMNS: u32 = 24;
        let mut normals = Vec::new();
        let mut indices = Vec::new();
        for row in 0..=ROWS {
            for column in 0..=COLUMNS {
                let (sin_pitch, cos_pitch) = (PI * row as f32 / ROWS as f32).sin_cos();
                let (sin_yaw, cos_yaw) = (TAU * column as f32 / COLUMNS as f32).sin_cos();
                normals.push(Vec3::new(
                    sin_pitch * cos_yaw,
                    cos_pitch,
                    sin_pitch * sin_yaw,
                ));
                if row < ROWS && column < COLUMNS {
                    let corner = row * (COLUMNS + 1) + column;
                    let below = corner + COLUMNS + 1;
                    indices.extend([corner, corner + 1, below, corner + 1, below + 1, below]);
                }
            }
        }
        let mut ball = mesh(&normals); // The radius is 1 m.
        for (vertex, normal) in ball.vertices.iter_mut().zip(&normals) {
            vertex.normal = *normal;
        }
        ball.indices = indices;
        ball.instances = vec![Mat4::IDENTITY];

        let to_sun = TO_SUN.normalize();
        let middle = to_sun * (3.0 / to_sun.y); // 3 m above the ground
        let half_size = 0.3;
        let floor_height = -2.0;
        let square = |place: Vec3, half_size: f32| {
            let corners = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
            let mut square = mesh(&corners.map(|(x, z)| Vec3::new(x, 0.0, z)));
            for vertex in &mut square.vertices {
                vertex.normal = Vec3::Y;
            }
            square.indices = vec![0, 2, 1, 1, 2, 3];
            square.instances =
                vec![Mat4::from_translation(place) * Mat4::from_scale(Vec3::splat(half_size))];
            square
        };
        let floor = square(Vec3::Y * floor_height, 9.0);
        let model = model(vec![floor, ball, square(middle, half_size)]);

        // From all around straight at the middle of the ball, so that the ray hits it where its
        // normal points back along the ray. Then from just above the floor down to it.
        let mut random = Random(21);
        let mut rays: Vec<(Vec3, Vec3)> = (0..4000)
            .map(|_| -random.point().normalize())
            .map(|direction| (direction * -1.5, direction))
            .collect();
        rays.extend((0..4000).map(|_| {
            let origin = random.point() * Vec3::new(4.0, 0.0, 4.0) + Vec3::Y * (floor_height + 0.5);
            (origin, (random.point() + Vec3::NEG_Y * 1.5).normalize())
        }));

        // [lit, dark] on the ball, and on the floor.
        let mut counts = [[0; 2]; 2];
        for (i, (&(origin, direction), found)) in rays
            .iter()
            .zip(trace_on_gpu(&model, 0.0, &rays))
            .enumerate()
        {
            let on_floor = i >= 4000;
            let place = origin + direction * found.distance;
            // How far from the middle of the plate the ray to the sun passes, along x or z.
            let from_plate = place + to_sun * ((middle.y - place.y) / to_sun.y) - middle;
            let from_plate = from_plate.abs().max_element() - half_size;
            // The same for the ball, or for the ball itself: how much it faces the sun.
            let from_ball = if on_floor {
                place.cross(to_sun).length() - 0.98
            } else {
                to_sun.dot(-direction)
            };
            // Too close to the edge to say. The ball is not perfectly round.
            if from_plate.abs() < 0.02 || from_ball.abs() < if on_floor { 0.03 } else { 0.01 } {
                continue;
            }
            let dark = from_plate < 0.0 || from_ball < 0.0;
            let expected = if dark { 0.0 } else { 1.0 };
            assert_eq!(found.sunlight, expected, "{place}, on floor: {on_floor}");
            counts[usize::from(on_floor)][usize::from(dark)] += 1;
        }
        assert!(counts.as_flattened().iter().all(|&n| n > 200), "{counts:?}");
    }

    /// Rounding errors put some starting points a tiny bit below the surface.
    #[test]
    fn flat_surface_does_not_block_its_own_sunlight() {
        let mut slope = mesh(&[
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(-1.0, 0.0, 3.0),
            Vec3::new(3.0, 0.0, -1.0),
        ]);
        for vertex in &mut slope.vertices {
            vertex.normal = Vec3::Y;
        }
        let to_world =
            Mat4::from_translation(Vec3::new(3.1, 0.7, -2.3)) * Mat4::from_rotation_x(0.4);
        slope.instances = vec![to_world];
        let mut random = Random(5);
        let rays: Vec<(Vec3, Vec3)> = (0..2000)
            .map(|_| {
                let target = to_world.transform_point3(random.point() * Vec3::new(0.9, 0.0, 0.9));
                let origin = target + Vec3::Y * 2.0 + random.point();
                (origin, (target - origin).normalize())
            })
            .collect();
        for found in trace_on_gpu(&model(vec![slope]), 0.0, &rays) {
            assert!(found.distance < 5.0);
            assert_eq!(found.sunlight, 1.0);
        }
    }

    /// Compares every ray with the CPU: does it reach the ground, and is the bottle between
    /// that place and the sun?
    #[test]
    fn bottle_casts_its_exact_shadow_on_the_ground() {
        let mut model = model(vec![water_bottle()]);
        model.stand_on_ground();
        let ground_size = 0.8;
        let mut random = Random(33);
        let mut rays: Vec<(Vec3, Vec3)> = (0..6000)
            .map(|i| {
                // Half of them close to the bottle, where its shadow is.
                let reach = if i % 2 == 0 { 0.5 } else { 0.2 };
                let target = random.point() * Vec3::new(reach, 0.0, reach);
                let origin = target + Vec3::Y * 0.6 + random.point() * 0.5;
                (origin, (target - origin).normalize())
            })
            .collect();
        // These never reach it: away from it, and parallel to it.
        rays.extend((0..100).map(|_| {
            let origin = random.point() * 0.3 + Vec3::Y;
            (origin, (random.point() + Vec3::Y * 1.1).normalize())
        }));
        rays.extend([Vec3::X, Vec3::NEG_Z].map(|direction| (Vec3::Y, direction)));

        let mesh = &model.meshes[0];
        let bvh = Bvh::new(mesh);
        let to_mesh = mesh.instances[0].inverse();
        let distance_to_bottle = |origin: Vec3, direction: Vec3| {
            let origin = to_mesh.transform_point3(origin);
            trace(&bvh, mesh, origin, to_mesh.transform_vector3(direction)).0
        };
        let (mut lit, mut dark, mut bottle, mut nothing, mut different) = (0, 0, 0, 0, 0);
        for (&(origin, direction), found) in
            rays.iter().zip(trace_on_gpu(&model, ground_size, &rays))
        {
            let to_bottle = distance_to_bottle(origin, direction);
            let place = origin - direction * (origin.y / direction.y);
            let on_ground =
                direction.y < 0.0 && place.x.abs().max(place.z.abs()) < ground_size / 2.0;
            if on_ground && to_bottle > origin.distance(place) {
                let start = place + Vec3::Y * 0.0001;
                let blocked = distance_to_bottle(start, TO_SUN.normalize()).is_finite();
                *(if blocked { &mut dark } else { &mut lit }) += 1;
                let same = (found.distance - origin.distance(place)).abs() < 1e-3
                    && found.normal == Vec3::Y
                    && found.sunlight == if blocked { 0.0 } else { 1.0 };
                different += usize::from(!same);
            } else if to_bottle.is_finite() {
                bottle += 1;
                different += usize::from((found.distance - to_bottle).abs() > 1e-3);
            } else {
                nothing += 1;
                different += usize::from(found.distance != 1e30);
            }
        }
        println!("{lit} lit, {dark} dark, {bottle} bottle, {nothing} nothing, {different} differ");
        assert!([lit, dark, bottle, nothing].iter().all(|&n| n > 300));
        // Rounding matters if a ray only just touches an edge.
        assert!(different <= 6, "{different}");
    }
}
