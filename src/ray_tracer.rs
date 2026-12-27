//! Draws the scene by following rays from the camera through each pixel, instead
//! of drawing triangles one by one. A compute shader makes an image, which is then copied to
//! the window.

use glam::{Mat4, Vec3};
use web_time::Instant;
use wgpu::util::DeviceExt;

use crate::{
    bent_grass::BentGrass,
    bvh::{Bvh, Node},
    gpu_timer::{GpuTimer, Pass},
    grass::Blade,
    grass_tree::GrassTree,
    model::{MaterialFactors, Model, Vertex},
    renderer::CLEAR_COLOR,
    texture::ModelTextures,
};

/// Must match `@workgroup_size` in ray_tracer.wgsl.
const TILE_SIZE: u32 = 8;
/// 16-bit float numbers. With 8 bits, dark colors would show visible steps, because the
/// numbers are linear. Must match ray_tracer.wgsl.
const IMAGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// For the number of the blade that each pixel shows. Must match ray_tracer.wgsl.
const BLADES_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

pub struct RayTracer {
    trace_pipeline: wgpu::ComputePipeline,
    find_edges_pipeline: wgpu::ComputePipeline,
    smooth_pipeline: wgpu::ComputePipeline,
    show_pipeline: wgpu::RenderPipeline,
    scene_layout: wgpu::BindGroupLayout,
    materials_layout: wgpu::BindGroupLayout,
    /// The boxes around the grass. They are part of every scene.
    grass_nodes: Vec<Node>,
    grass: BentGrass,
    /// `None` until there is something to hit.
    scene: Option<GpuScene>,
    /// Created when the first image is drawn, and again when the window changes its size.
    image: Option<Image>,
}

/// What the shaders need to know about the scene.
struct GpuScene {
    /// The lists of a `Scene` and the bent blades.
    shapes: wgpu::BindGroup,
    materials: wgpu::BindGroup,
    /// The boxes once more, for changing those around the grass.
    grass_boxes: wgpu::BindGroup,
}

struct Image {
    size: (u32, u32),
    /// The list of pixels next to an edge. It starts with their number.
    edges: wgpu::Buffer,
    /// How many groups of them there are, for starting the last step.
    edge_groups: wgpu::Buffer,
    /// What each of the three steps needs.
    trace: wgpu::BindGroup,
    find_edges: wgpu::BindGroup,
    smooth: wgpu::BindGroup,
    /// For copying the image to the window.
    show: wgpu::BindGroup,
}

impl RayTracer {
    /// `format` is the one of the window image. `frame_layout` describes the data in
    /// frame.wgsl. There must be at least one blade.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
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
        let scene_layout = create_scene_layout(device);
        let materials_layout = create_materials_layout(device);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let written = |binding, format| {
            entry(
                binding,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            )
        };
        let read = |binding, sample_type| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        };
        let written_image = written(0, IMAGE_FORMAT);
        let first_image = read(1, wgpu::TextureSampleType::Float { filterable: false });
        let new_blades = written(4, BLADES_FORMAT);
        let first_blades = read(5, wgpu::TextureSampleType::Uint);
        let shader = concat!(
            include_str!("ray_tracer.wgsl"),
            include_str!("trace.wgsl"),
            include_str!("lighting.wgsl"),
            include_str!("soil.wgsl"),
            include_str!("blade.wgsl"),
            include_str!("noise.wgsl"),
            include_str!("frame.wgsl"),
            include_str!("pbr.wgsl")
        );
        let storage_buffer = |binding| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let (edges, edge_groups) = (storage_buffer(2), storage_buffer(3));
        let module = create_trace_module(device, shader);
        let pipeline = |entry_point, image_entries| {
            let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("traced image"),
                entries: image_entries,
            });
            let layouts = [
                Some(frame_layout),
                Some(&scene_layout),
                Some(&image_layout),
                Some(&materials_layout),
            ];
            create_trace_pipeline(device, &module, entry_point, &layouts)
        };
        Self {
            trace_pipeline: pipeline("main", &[written_image, new_blades]),
            find_edges_pipeline: pipeline("find_edges", &[first_image, edges, edge_groups]),
            smooth_pipeline: pipeline("smooth_edges", &[written_image, edges, first_blades]),
            show_pipeline: create_show_pipeline(device, format),
            grass: BentGrass::new(device, frame_layout, &tree),
            grass_nodes: tree.nodes,
            scene_layout,
            materials_layout,
            scene: None,
            image: None,
        }
    }

    /// Uploads a model, replacing the current one. `sampler` is for its textures.
    pub fn set_model(
        &mut self,
        device: &wgpu::Device,
        model: &Model,
        textures: &ModelTextures,
        sampler: &wgpu::Sampler,
    ) {
        let start = Instant::now();
        let scene = Scene::new(&self.grass_nodes, model);
        log::info!(
            "Built the ray tracing scene: {} triangles in {} boxes, in {:.1} ms",
            scene.triangles.len(),
            scene.nodes.len() - self.grass_nodes.len(),
            start.elapsed().as_secs_f64() * 1000.0,
        );
        let buffers = scene.upload(device);
        self.scene = buffers.map(|buffers| GpuScene {
            shapes: bind_scene(device, &self.scene_layout, &buffers, &self.grass),
            materials: self.upload_materials(device, model, textures, sampler),
            grass_boxes: self.grass.create_boxes_group(device, &buffers[0]),
        });
    }

    /// The binding numbers must match `create_materials_layout` and ray_tracer.wgsl.
    fn upload_materials(
        &self,
        device: &wgpu::Device,
        model: &Model,
        textures: &ModelTextures,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let layer = |index: Option<usize>| index.map_or(NO_TEXTURE, |i| textures.layer(i));
        let materials: Vec<RayMaterial> = model
            .materials
            .iter()
            .map(|material| RayMaterial {
                factors: material.factors,
                base_color: layer(material.base_color),
                metallic_roughness: layer(material.metallic_roughness),
                normal: layer(material.normal),
                occlusion: layer(material.occlusion),
                emissive: layer(material.emissive),
                padding: [0; 3],
            })
            .collect();
        let materials = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ray tracing materials"),
            contents: bytemuck::cast_slice(&materials),
            usage: wgpu::BufferUsages::STORAGE,
        });
        // Must be asked for, because a texture with a single layer isn't seen as a list.
        let all_layers = |texture: &wgpu::Texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ray tracing materials"),
            layout: &self.materials_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: materials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&all_layers(&textures.colors)),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&all_layers(&textures.data)),
                },
            ],
        })
    }

    /// Records the commands that trace an image and draw it to `target`, which has the given
    /// size in pixels.
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame_bind_group: &wgpu::BindGroup,
        target: &wgpu::TextureView,
        size: (u32, u32),
        timer: Option<&GpuTimer>,
    ) {
        let image = match self.image.take() {
            Some(image) if image.size == size => image,
            _ => self.create_image(device, size),
        };
        // Empty the list. Only the first number of groups is counted, the others stay 1.
        encoder.clear_buffer(&image.edges, 0, Some(4));
        encoder.clear_buffer(&image.edge_groups, 0, Some(4));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rays"),
                timestamp_writes: timer.map(|timer| timer.measure_compute(Pass::Rays)),
            });
            // Without a scene, the image stays transparent, as new textures are.
            if let Some(scene) = &self.scene {
                self.grass
                    .update(&mut pass, frame_bind_group, &scene.grass_boxes);
                pass.set_bind_group(1, &scene.shapes, &[]);
                pass.set_bind_group(3, &scene.materials, &[]);
                // Each step waits for the one before, because it reads what that wrote.
                for (pipeline, bind_group) in [
                    (&self.trace_pipeline, &image.trace),
                    (&self.find_edges_pipeline, &image.find_edges),
                ] {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(2, bind_group, &[]);
                    pass.dispatch_workgroups(
                        size.0.div_ceil(TILE_SIZE),
                        size.1.div_ceil(TILE_SIZE),
                        1,
                    );
                }
                pass.set_pipeline(&self.smooth_pipeline);
                pass.set_bind_group(2, &image.smooth, &[]);
                pass.dispatch_workgroups_indirect(&image.edge_groups, 0);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("show traced image"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                timestamp_writes: timer.map(|timer| timer.measure_render(Pass::Scene)),
                ..Default::default()
            });
            pass.set_pipeline(&self.show_pipeline);
            pass.set_bind_group(0, &image.show, &[]);
            pass.draw(0..3, 0..1);
        }
        self.image = Some(image);
    }

    fn create_image(&self, device: &wgpu::Device, size: (u32, u32)) -> Image {
        let texture = |label, format| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let image = texture("traced image", IMAGE_FORMAT);
        let blades = texture("seen blades", BLADES_FORMAT);

        // Every pixel could be next to an edge. But a GPU may refuse to work on more groups.
        let max_groups = device.limits().max_compute_workgroups_per_dimension;
        let max_edges = (size.0 * size.1).min(64 * max_groups);
        let edges = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("edges"),
            size: 4 * (1 + u64::from(max_edges)),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let edge_groups = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("edge groups"),
            contents: bytemuck::bytes_of(&[0_u32, 1, 1]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = |layout: wgpu::BindGroupLayout,
                          resources: &[(u32, wgpu::BindingResource)]| {
            let entries: Vec<wgpu::BindGroupEntry> = resources
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("traced image"),
                layout: &layout,
                entries: &entries,
            })
        };
        let image = wgpu::BindingResource::TextureView(&image);
        let blades = wgpu::BindingResource::TextureView(&blades);
        let list = edges.as_entire_binding();
        let groups = edge_groups.as_entire_binding();
        Image {
            size,
            trace: bind_group(
                self.trace_pipeline.get_bind_group_layout(2),
                &[(0, image.clone()), (4, blades.clone())],
            ),
            find_edges: bind_group(
                self.find_edges_pipeline.get_bind_group_layout(2),
                &[(1, image.clone()), (2, list.clone()), (3, groups)],
            ),
            smooth: bind_group(
                self.smooth_pipeline.get_bind_group_layout(2),
                &[(0, image.clone()), (2, list), (5, blades)],
            ),
            show: bind_group(self.show_pipeline.get_bind_group_layout(0), &[(0, image)]),
            edges,
            edge_groups,
        }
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

/// Must match `RayMaterial` in ray_tracer.wgsl. All but the factors are layers of the
/// `ModelTextures`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RayMaterial {
    factors: MaterialFactors,
    base_color: u32,
    metallic_roughness: u32,
    normal: u32,
    occlusion: u32,
    emissive: u32,
    padding: [u32; 3],
}

/// Stands for a texture that a material doesn't have. Must match ray_tracer.wgsl.
const NO_TEXTURE: u32 = u32::MAX;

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
                let has_triangles = node.item_count > 0;
                Node {
                    first: node.first + if has_triangles { first_triangle } else { root },
                    ..*node
                }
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
                // COPY_SRC is for the test.
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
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

/// Describes a list of materials, a sampler, and the two sets of texture layers.
fn create_materials_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let textures = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2Array,
        multisampled: false,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ray tracing materials"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(
                1,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(2, textures), // colors
            entry(3, textures), // data
        ],
    })
}

fn create_trace_module(device: &wgpu::Device, shader: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rays"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    })
}

fn create_trace_pipeline(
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

fn create_show_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("show_image.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("show traced image"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                // At an outline, some rays of a pixel hit nothing. That share of it shows
                // the background.
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{PI, TAU};

    use glam::{
        Vec2, Vec4, Vec4Swizzles,
        camera::rh::{proj::directx::perspective_infinite_reverse, view::look_at_mat4},
    };

    use super::*;
    use crate::{
        bvh::{
            Bounds,
            tests::{Random, check_nodes, distance_to_triangle, mesh, trace, water_bottle},
        },
        gpu::{read_buffer, test_device},
        grass::{BLADE_COUNT, LAWN_SIZE, scatter_blades},
        grass_tree::{WIND_DIRECTION, bounds, corners, tests::distance_to_blade},
        model::Material,
        renderer::{FrameUniform, create_frame_layout, frame_entries},
        shadow::ShadowMap,
        texture::TextureLoader,
    };

    const TO_SUN: Vec3 = Vec3::new(0.5, 1.0, 0.8);

    /// What `trace_with_grass` found out.
    struct Traced {
        found: Vec<Found>,
        /// The wind that bends each blade, as `distance_to_blade` needs it.
        winds: Vec<f32>,
        nodes: Vec<Node>,
    }

    struct Found {
        distance: f32,
        /// The direction the triangle faces.
        normal: Vec3,
        sunlight: f32,
    }

    /// A tiny blade where no ray of the other tests goes, because there must be one.
    const FAR_AWAY: Blade = Blade {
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
    fn trace_with_grass(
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
            const TO_SUN = normalize(vec3f({:?}, {:?}, {:?}));",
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
                if hit.instance == GRASS {
                    ray.origin.w = hit.distance;
                    return;
                }
                if hit.instance == GROUND && hit.distance < NOTHING {
                    let place = ray.origin.xyz + ray.direction.xyz * hit.distance;
                    ray.origin.w = hit.distance;
                    ray.direction = vec4f(0.0, 1.0, 0.0, traced_sunlight_on_ground(place, TO_SUN));
                    return;
                }
                let weights = corner_weights(hit, ray.origin.xyz, ray.direction.xyz);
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

    fn model(meshes: Vec<crate::model::Mesh>) -> Model {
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
        for (&(origin, direction), found) in rays.iter().zip(found) {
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
    }

    #[test]
    fn boxes_fit_the_bent_grass() {
        let blades = scatter_blades(BLADE_COUNT);
        check_fitted_boxes(&GrassTree::new(&blades));

        // In the real lawn, almost every blade has a box of its own. So also try larger ones.
        let tree = GrassTree::with_cost(&blades[..1000], 0.5);
        let shared = tree.nodes.iter().filter(|node| node.item_count > 1).count();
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
            let inside = match node.item_count as usize {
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

    /// A model with one very bright triangle.
    fn bright_triangle(corners: [Vec3; 3]) -> Model {
        let mut triangle = mesh(&corners);
        for vertex in &mut triangle.vertices {
            vertex.normal = Vec3::Z;
        }
        triangle.instances = vec![Mat4::IDENTITY];
        let mut model = model(vec![triangle]);
        model.materials = vec![Material {
            factors: MaterialFactors {
                emissive: Vec3::splat(5.0),
                ..Default::default()
            },
            base_color: None,
            metallic_roughness: None,
            normal: None,
            occlusion: None,
            emissive: None,
        }];
        model
    }

    #[test]
    fn outlines_of_the_model_are_smooth() {
        let corners = [
            Vec3::new(-1.0, 8.3, 0.0),
            Vec3::new(1.1, 8.6, 0.0),
            Vec3::new(-0.1, 9.8, 0.0),
        ];
        // Looks slightly up at the triangle, so that it doesn't see the ground.
        let camera = Vec3::new(0.2, 8.5, 2.5);
        let is_hit = |direction| distance_to_triangle(corners, camera, direction).is_some();
        let model = bright_triangle(corners);
        check_outlines(&model, FAR_AWAY, camera, Vec3::Y * 9.0, is_hit);
    }

    #[test]
    fn outlines_of_grass_are_smooth() {
        let blade = Blade {
            root: Vec3::ZERO,
            facing: 0.4,
            width: 0.02,
            length: 0.09,
            bend: 0.6,
            tint: 0.0,
        };
        // Behind the camera.
        let model = bright_triangle([Vec3::X, Vec3::Y, Vec3::ZERO].map(|corner| corner + 50.0));
        // Looks up from close to the ground, so that it doesn't see it.
        let camera = Vec3::new(0.03, 0.01, 0.1);
        let tree = GrassTree::new(&[blade]);
        let any_ray = [(camera, Vec3::Y)];
        let wind = trace_with_grass(&model, &tree, 0.0, 0.0, &any_ray).winds[0];
        let is_hit = |direction| distance_to_blade(&blade, wind, camera, direction).is_some();
        check_outlines(&model, blade, camera, Vec3::Y * 0.06, is_hit);
    }

    /// Draws a very bright thing in front of the background. Each pixel must show as much of it
    /// as the four places in the pixel say. `is_hit` tells whether a ray from the camera in this
    /// direction hits it.
    fn check_outlines(
        model: &Model,
        blade: Blade,
        camera: Vec3,
        look_at: Vec3,
        is_hit: impl Fn(Vec3) -> bool,
    ) {
        const SIZE: (u32, u32) = (64, 48); // Rows of 256 bytes, which copying needs.
        const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
        let (device, queue) = test_device();

        let aspect = SIZE.0 as f32 / SIZE.1 as f32;
        let view_projection = |camera: Vec3| {
            perspective_infinite_reverse(0.8, aspect, 0.01) * look_at_mat4(camera, look_at, Vec3::Y)
        };
        let frame_layout = create_frame_layout(&device);
        let frame_group = |camera: Vec3| {
            let frame = FrameUniform {
                view_projection: view_projection(camera),
                inverse_view_projection: view_projection(camera).inverse(),
                camera_position: camera.extend(1.0),
                to_light: TO_SUN.normalize().extend(0.0),
                // Bright enough to make any blade white.
                sky_color: Vec4::splat(1000.0),
                ground_color: Vec4::splat(1000.0),
                ..bytemuck::Zeroable::zeroed()
            };
            let frame = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&frame),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &frame_layout,
                entries: &frame_entries(&frame, &ShadowMap::new(&device, &frame)),
            })
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE.0,
                height: SIZE.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(4 * SIZE.0 * SIZE.1),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut ray_tracer = RayTracer::new(&device, FORMAT, &frame_layout, &[blade]);
        let textures = TextureLoader::new(&device).load(&device, &queue, &[], &[]);
        let sampler = device.create_sampler(&Default::default());
        ray_tracer.set_model(&device, model, &textures, &sampler);
        let mut encoder = device.create_command_encoder(&Default::default());
        let view = target.create_view(&Default::default());
        // First many images from elsewhere, which must not leave anything behind.
        let elsewhere = frame_group(camera.lerp(look_at, 0.2) + Vec3::X * 0.02);
        for _ in 0..40 {
            ray_tracer.draw(&device, &mut encoder, &elsewhere, &view, SIZE, None);
        }
        ray_tracer.draw(
            &device,
            &mut encoder,
            &frame_group(camera),
            &view,
            SIZE,
            None,
        );
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * SIZE.0),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        queue.submit([encoder.finish()]);
        let pixels = read_buffer(&device, &queue, &buffer);

        let to_world = view_projection(camera).inverse();
        let is_inside = |pixel: Vec2| {
            let place = pixel / Vec2::new(SIZE.0 as f32, SIZE.1 as f32);
            let place = place * Vec2::new(2.0, -2.0) + Vec2::new(-1.0, 1.0);
            is_hit(
                (to_world * place.extend(0.0).extend(1.0))
                    .truncate()
                    .normalize(),
            )
        };
        let samples = [
            (-0.125, -0.375),
            (0.375, -0.125),
            (-0.375, 0.125),
            (0.125, 0.375),
        ];
        let mut counts = [0; 5];
        for (i, pixel) in pixels.chunks(4).enumerate() {
            let i = i as u32;
            let middle = Vec2::new((i % SIZE.0) as f32, (i / SIZE.0) as f32) + 0.5;
            let inside = samples
                .iter()
                .filter(|&&(x, y)| is_inside(middle + Vec2::new(x, y)))
                .count();
            // Rays only know about something if it is in the middle of this pixel or the next.
            let around = [Vec2::ZERO, Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y];
            let is_known = around.iter().any(|step| is_inside(middle + step));
            let inside = if is_known { inside } else { 0 };
            counts[inside] += 1;
            let share = inside as f64 / 4.0;
            let background = [CLEAR_COLOR.r, CLEAR_COLOR.g, CLEAR_COLOR.b];
            for (found, background) in pixel.iter().zip(background) {
                let linear = background + (1.0 - background) * share;
                let expected = 255.0 * (1.055 * linear.powf(1.0 / 2.4) - 0.055);
                assert!(
                    (f64::from(*found) - expected).abs() < 2.0,
                    "{found}, not {expected} at {middle}, {inside} of 4 inside"
                );
            }
        }
        println!("pixels with 0 to 4 rays inside: {counts:?}");
        assert!(counts.iter().all(|&n| n > 10), "{counts:?}");
    }
}
