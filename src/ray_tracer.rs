//! Draws the scene by following rays from the camera through each pixel, instead
//! of drawing triangles one by one. A compute shader makes an image, which is then copied to
//! the window.

use wgpu::util::DeviceExt;

use crate::{
    gpu_timer::{GpuTimer, Pass},
    model::{MaterialFactors, Model},
    ray_scene::{RayScene, create_trace_module, create_trace_pipeline},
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
    materials_layout: wgpu::BindGroupLayout,
    /// `None` until a model has been loaded.
    materials: Option<wgpu::BindGroup>,
    /// Created when the first image is drawn, and again when the window changes its size.
    image: Option<Image>,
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
    /// frame.wgsl.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        frame_layout: &wgpu::BindGroupLayout,
        scene: &RayScene,
    ) -> Self {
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
            include_str!("island.wgsl"),
            include_str!("night_sky.wgsl"),
            include_str!("flame.wgsl"),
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
                Some(&scene.layout),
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
            materials_layout,
            materials: None,
            image: None,
        }
    }

    /// Uploads the materials of a model, replacing the current ones. `sampler` is for its
    /// textures.
    pub fn set_model(
        &mut self,
        device: &wgpu::Device,
        model: &Model,
        textures: &ModelTextures,
        sampler: &wgpu::Sampler,
    ) {
        self.materials = Some(self.upload_materials(device, model, textures, sampler));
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

    /// Records the commands that trace an image of `scene` and draw it to `target`, which has
    /// the given size in pixels.
    #[expect(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame_bind_group: &wgpu::BindGroup,
        scene: &RayScene,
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
            if let Some(shapes) = scene.update(&mut pass, frame_bind_group)
                && let Some(materials) = &self.materials
            {
                pass.set_bind_group(1, shapes, &[]);
                pass.set_bind_group(3, materials, &[]);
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
    use glam::{
        Mat4, Vec2, Vec3, Vec4,
        camera::rh::{proj::directx::perspective_infinite_reverse, view::look_at_mat4},
    };

    use super::*;
    use crate::{
        bvh::tests::{distance_to_triangle, mesh},
        gpu::{read_buffer, test_device},
        grass::Blade,
        grass_tree::{GrassTree, tests::distance_to_blade},
        model::Material,
        ray_scene::tests::{FAR_AWAY, TO_SUN, model, trace_with_grass},
        renderer::{FrameUniform, create_frame_layout, frame_entries},
        shadow::ShadowMap,
        texture::TextureLoader,
    };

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

        let mut scene = RayScene::new(&device, &frame_layout, &[blade]);
        scene.set_model(&device, model);
        let mut ray_tracer = RayTracer::new(&device, FORMAT, &frame_layout, &scene);
        let textures = TextureLoader::new(&device).load(&device, &queue, &[], &[]);
        let sampler = device.create_sampler(&Default::default());
        ray_tracer.set_model(&device, model, &textures, &sampler);
        let mut encoder = device.create_command_encoder(&Default::default());
        let view = target.create_view(&Default::default());
        // First many images from elsewhere, which must not leave anything behind.
        let elsewhere = frame_group(camera.lerp(look_at, 0.2) + Vec3::X * 0.02);
        for _ in 0..40 {
            ray_tracer.draw(&device, &mut encoder, &elsewhere, &scene, &view, SIZE, None);
        }
        ray_tracer.draw(
            &device,
            &mut encoder,
            &frame_group(camera),
            &scene,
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
