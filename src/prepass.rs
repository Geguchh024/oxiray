//! Draws the scene without any light, only to find out what is in each pixel: how far away it
//! is, which way it faces, how it moves, and what kind of thing it is. Other passes need that
//! before the scene itself is drawn.
//!
//! The scene has 4 samples per pixel, but this only has one, in the middle. Averaging the depth
//! of the 4 would be wrong at every edge: halfway between a blade and the soil is nothing.

use crate::{pipeline::DEPTH_FORMAT, renderer::MESH_BUFFERS};

/// 10 bits for each part of a direction. With 8, the steps on smooth surfaces would be about
/// half a degree.
const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;
/// See `encode_movement` in surface.wgsl. More bits would take noticeably longer to write.
const MOVEMENT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;

pub struct Prepass {
    mesh_pipeline: wgpu::RenderPipeline,
    frame_layout: wgpu::BindGroupLayout,
    /// Describes `Images::bind_group`.
    pub images_layout: wgpu::BindGroupLayout,
    pub images: Images,
}

/// What the prepass has found. `surface.wgsl` knows how to read it.
pub struct Images {
    pub size: (u32, u32),
    /// Reversed, like in the scene: 0 means that there is nothing.
    pub depth: wgpu::TextureView,
    /// Which way each surface faces, in world space, and what kind it is.
    pub normals: wgpu::TextureView,
    /// How far each surface has moved since the previous frame, in world space.
    movement: wgpu::TextureView,
    /// All of them, for shaders that read them.
    pub bind_group: wgpu::BindGroup,
}

impl Prepass {
    /// `frame_layout` describes the data in frame.wgsl.
    pub fn new(device: &wgpu::Device, frame_layout: &wgpu::BindGroupLayout) -> Self {
        let entry = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let images_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prepass images"),
            entries: &[
                entry(0, wgpu::TextureSampleType::Depth),
                entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                entry(2, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        Self {
            mesh_pipeline: create_pipeline(
                device,
                frame_layout,
                "mesh prepass",
                concat!(
                    include_str!("mesh.wgsl"),
                    include_str!("surface.wgsl"),
                    include_str!("sunlight.wgsl"),
                    include_str!("lighting.wgsl"),
                    include_str!("frame.wgsl"),
                    include_str!("pbr.wgsl")
                ),
                "vs_main",
                &MESH_BUFFERS,
                wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
            ),
            // Replaced by ones of the right size when the first frame is drawn.
            images: Images::new(device, &images_layout, (1, 1)),
            images_layout,
            frame_layout: frame_layout.clone(),
        }
    }

    /// Creates a pipeline that draws into the images. `shader` is WGSL with the functions
    /// `vertex_entry` and `fs_prepass`. It may only use the data in frame.wgsl.
    pub fn create_pipeline(
        &self,
        device: &wgpu::Device,
        label: &str,
        shader: &str,
        vertex_entry: &str,
        vertex_buffers: &[Option<wgpu::VertexBufferLayout>],
        primitive: wgpu::PrimitiveState,
    ) -> wgpu::RenderPipeline {
        create_pipeline(
            device,
            &self.frame_layout,
            label,
            shader,
            vertex_entry,
            vertex_buffers,
            primitive,
        )
    }

    /// Starts with empty images of this size. Draw everything that can be seen with the
    /// returned pass. It is ready for meshes; anything else needs its own pipeline.
    pub fn begin<'a>(
        &mut self,
        device: &wgpu::Device,
        encoder: &'a mut wgpu::CommandEncoder,
        frame: &wgpu::BindGroup,
        size: (u32, u32),
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites>,
    ) -> wgpu::RenderPass<'a> {
        if self.images.size != size {
            self.images = Images::new(device, &self.images_layout, size);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("prepass"),
            color_attachments: &[&self.images.normals, &self.images.movement].map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Default::default(),
                })
            }),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.images.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0), // infinitely far away
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes,
            ..Default::default()
        });
        pass.set_pipeline(&self.mesh_pipeline);
        pass.set_bind_group(0, frame, &[]);
        pass
    }
}

impl Images {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, size: (u32, u32)) -> Self {
        let view = |label, format| {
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
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let depth = view("prepass depth", DEPTH_FORMAT);
        let normals = view("prepass normals", NORMAL_FORMAT);
        let movement = view("prepass movement", MOVEMENT_FORMAT);
        let entry = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        Self {
            size,
            bind_group: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prepass images"),
                layout,
                entries: &[entry(0, &depth), entry(1, &normals), entry(2, &movement)],
            }),
            depth,
            normals,
            movement,
        }
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    frame_layout: &wgpu::BindGroupLayout,
    label: &str,
    shader: &str,
    vertex_entry: &str,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout>],
    primitive: wgpu::PrimitiveState,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(frame_layout)],
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some(vertex_entry),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_prepass"),
            compilation_options: Default::default(),
            targets: &[Some(NORMAL_FORMAT.into()), Some(MOVEMENT_FORMAT.into())],
        }),
        primitive,
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            // Reversed, like in the scene.
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
pub mod tests {
    use glam::{
        Mat4, Vec3, Vec4,
        camera::rh::{proj::directx::perspective_infinite_reverse, view::look_at_mat4},
    };
    use wgpu::util::DeviceExt;

    use super::*;
    use crate::{
        bvh::tests::water_bottle,
        gpu::{read_buffer, test_device},
        grass::{BLADE_COUNT, Blade, Grass, LAWN_SIZE, scatter_blades},
        grass_tree::GrassTree,
        ground::Ground,
        model::Model,
        pipeline::SAMPLES,
        ray_scene::{
            RayScene,
            tests::{Traced, trace_with_grass},
        },
        renderer::{FrameUniform, create_frame_layout, frame_entries},
        shadow::ShadowMap,
        sun_rays::SunRays,
    };

    pub const SIZE: (u32, u32) = (768, 480);

    /// The bottle, some grass and the ground, ready for drawing any number of frames.
    pub struct Stage {
        device: wgpu::Device,
        queue: wgpu::Queue,
        frame: wgpu::Buffer,
        shadow_map: ShadowMap,
        frame_group: wgpu::BindGroup,
        prepass: Prepass,
        scene: RayScene,
        sun_rays: SunRays,
        ground: Ground,
        grass: Grass,
        vertices: wgpu::Buffer,
        indices: wgpu::Buffer,
        instances: wgpu::Buffer,
        /// Copies what the prepass and the sun rays have found.
        reader: wgpu::ComputePipeline,
    }

    const PICTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    impl Stage {
        pub fn new(model: &Model, blades: &[Blade]) -> Self {
            let (device, queue) = test_device();
            let frame = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size_of::<FrameUniform>() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let buffer = |contents: &[u8], usage| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage,
                })
            };
            let shadow_map = ShadowMap::new(&device, &frame);
            let layout = create_frame_layout(&device);
            let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &frame_entries(&frame, &shadow_map),
            });
            let format = PICTURE_FORMAT;
            let prepass = Prepass::new(&device, &layout);
            let mut scene = RayScene::new(&device, &layout, blades);
            scene.set_model(&device, model);
            let sun_rays = SunRays::new(&device, &layout, &scene, &prepass);
            let sunlight = sun_rays.layout();
            let ground = Ground::new(&device, format, &layout, sunlight, &prepass);
            let grass = Grass::new(
                &device,
                format,
                &layout,
                sunlight,
                &shadow_map,
                &prepass,
                blades,
            );
            let mesh = &model.meshes[0];
            let vertices = buffer(
                bytemuck::cast_slice(&mesh.vertices),
                wgpu::BufferUsages::VERTEX,
            );
            let indices = buffer(
                bytemuck::cast_slice(&mesh.indices),
                wgpu::BufferUsages::INDEX,
            );
            let instances = buffer(
                bytemuck::cast_slice(&mesh.instances),
                wgpu::BufferUsages::VERTEX,
            );
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        "@group(1) @binding(0) var depth_image: texture_depth_2d;
                    @group(1) @binding(1) var normal_image: texture_2d<f32>;
                    @group(1) @binding(2) var<storage, read_write> surfaces: array<array<vec4f, 3>>;
                    @group(1) @binding(3) var sunlight_image: texture_2d<f32>;
                    @group(1) @binding(4) var movement_image: texture_2d<f32>;
                    @compute @workgroup_size(1, 8)
                    fn test_main(@builtin(global_invocation_id) id: vec3u) {
                        let size = textureDimensions(depth_image);
                        let depth = textureLoad(depth_image, id.xy, 0);
                        let normal = decode_normal(textureLoad(normal_image, id.xy, 0));
                        let sunlight = textureLoad(sunlight_image, id.xy, 0);
                        let movement = textureLoad(movement_image, id.xy, 0);
                        if depth > 0.0 {
                            let position = position_from_depth(id.xy, size, depth);
                            let index = id.y * size.x + id.x;
                            surfaces[index] = array(
                                vec4f(position, 1.0),
                                vec4f(normal, unpack_light(sunlight.x)),
                                vec4f(decode_movement(movement), unpack_weight(sunlight.x)),
                            );
                        }
                    }",
                        include_str!("surface.wgsl"),
                        include_str!("frame.wgsl")
                    )
                    .into(),
                ),
            });
            let reader = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &shader,
                entry_point: Some("test_main"),
                compilation_options: Default::default(),
                cache: None,
            });
            Self {
                vertices,
                indices,
                instances,
                reader,
                frame,
                shadow_map,
                frame_group,
                prepass,
                scene,
                sun_rays,
                ground,
                grass,
                device,
                queue,
            }
        }

        /// Runs the prepass and the sun rays.
        pub fn trace(&mut self, frame: &FrameUniform) {
            self.queue
                .write_buffer(&self.frame, 0, bytemuck::bytes_of(frame));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.grass.cull(&mut encoder, &self.frame_group, None);
            {
                let mut pass =
                    self.prepass
                        .begin(&self.device, &mut encoder, &self.frame_group, SIZE, None);
                pass.set_vertex_buffer(0, self.vertices.slice(..));
                pass.set_vertex_buffer(1, self.instances.slice(..));
                pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.indices.size() as u32 / 4, 0, 0..1);
                self.grass.draw_prepass(&mut pass);
                self.ground.draw_prepass(&mut pass);
            }
            self.sun_rays.trace(
                &self.device,
                &mut encoder,
                &self.frame_group,
                &self.scene,
                &self.prepass,
                frame.ray_spacing,
                None,
            );
            self.queue.submit([encoder.finish()]);
        }

        /// Draws what `trace` has prepared, but without the bottle. Returns 4 bytes per pixel.
        pub fn picture(&self) -> Vec<u8> {
            let device = &self.device;
            let mut encoder = device.create_command_encoder(&Default::default());
            let target = |format, sample_count| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: SIZE.0,
                        height: SIZE.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
            };
            let picture = target(PICTURE_FORMAT, 1);
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target(PICTURE_FORMAT, SAMPLES).create_view(&Default::default()),
                        depth_slice: None,
                        resolve_target: Some(&picture.create_view(&Default::default())),
                        ops: Default::default(),
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &target(DEPTH_FORMAT, SAMPLES).create_view(&Default::default()),
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(0, &self.frame_group, &[]);
                pass.set_bind_group(1, self.sun_rays.bind_group(), &[]);
                self.grass.draw(&mut pass);
                self.ground.draw(&mut pass);
            }
            let pixels = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(4 * SIZE.0 * SIZE.1),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                picture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &pixels,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * SIZE.0),
                        rows_per_image: None,
                    },
                },
                picture.size(),
            );

            self.queue.submit([encoder.finish()]);
            read_buffer(device, &self.queue, &pixels)
        }

        /// Returns for each pixel where the surface is, and w = 1. All 0 if there is none. Then
        /// which way it faces, and how much of the sun reaches it. Then how far it has moved, and
        /// how many rays its light is based on.
        pub fn surfaces(&self) -> Vec<[Vec4; 3]> {
            let device = &self.device;
            let surfaces = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(SIZE.0 * SIZE.1) * size_of::<[Vec4; 3]>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let group = |index, entries: &[wgpu::BindGroupEntry]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.reader.get_bind_group_layout(index),
                    entries,
                })
            };
            let frame_group = group(0, &frame_entries(&self.frame, &self.shadow_map)[..1]);
            let images = &self.prepass.images;
            let view = wgpu::BindingResource::TextureView;
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let images_group = group(
                1,
                &[
                    entry(0, view(&images.depth)),
                    entry(1, view(&images.normals)),
                    entry(2, surfaces.as_entire_binding()),
                    entry(3, view(self.sun_rays.image())),
                    entry(4, view(&images.movement)),
                ],
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.reader);
                pass.set_bind_group(0, &frame_group, &[]);
                pass.set_bind_group(1, &images_group, &[]);
                pass.dispatch_workgroups(SIZE.0, SIZE.1.div_ceil(8), 1);
            }
            self.queue.submit([encoder.finish()]);
            bytemuck::pod_collect_to_vec(&read_buffer(device, &self.queue, &surfaces))
        }
    }

    pub struct Compared {
        /// One ray from the camera through the middle of each pixel.
        pub rays: Vec<(Vec3, Vec3)>,
        /// What the ray tracer finds there.
        pub traced: Traced,
        /// What `Stage` finds with one ray for each pixel.
        pub surfaces: Vec<[Vec4; 3]>,
        /// The pictures with one ray for each pixel, and with one for every 2x2 pixels.
        pub pictures: [Vec<u8>; 2],
    }

    pub const TIME: f32 = 100.0;

    /// The bottle in the middle of a small lawn.
    pub fn small_scene() -> (Model, Vec<Blade>) {
        let mut bottle = water_bottle();
        bottle.instances = vec![Mat4::from_translation(Vec3::Y * 0.13)];
        let model = Model {
            meshes: vec![bottle],
            materials: Vec::new(),
            textures: Vec::new(),
            images: Vec::new(),
        };
        // Only near blades: the normal view simplifies distant ones, but the ray tracer doesn't.
        let mut blades = scatter_blades(BLADE_COUNT);
        blades.retain(|blade| blade.root.length() < 0.4);
        (model, blades)
    }

    /// Looks at it from `camera`. There is no previous frame, and the sun is only a point.
    pub fn frame_from(camera: Vec3) -> FrameUniform {
        let aspect = SIZE.0 as f32 / SIZE.1 as f32;
        // Wide enough to see the sky as well.
        let view_projection = perspective_infinite_reverse(1.2, aspect, 0.001)
            * look_at_mat4(camera, Vec3::new(0.0, 0.2, 0.0), Vec3::Y);
        FrameUniform {
            view_projection,
            inverse_view_projection: view_projection.inverse(),
            camera_position: camera.extend(1.0),
            to_light: Vec3::new(0.5, 1.0, 0.8).normalize().extend(0.0),
            // Only the sun shines, so all shadows are black.
            light_color: Vec4::splat(3.0),
            time: TIME,
            previous_time: TIME,
            ray_spacing: 1,
            ..bytemuck::Zeroable::zeroed()
        }
    }

    /// Looks at a scene in two completely different ways.
    pub fn compare_with_ray_tracer() -> Compared {
        let (model, blades) = small_scene();
        let camera = Vec3::new(0.3, 0.35, 0.4);
        let frame = frame_from(camera);
        let to_world = frame.inverse_view_projection;

        let rays: Vec<(Vec3, Vec3)> = (0..SIZE.1)
            .flat_map(|y| (0..SIZE.0).map(move |x| (x, y)))
            .map(|(x, y)| {
                let right = (x as f32 + 0.5) / SIZE.0 as f32 * 2.0 - 1.0;
                let up = 1.0 - (y as f32 + 0.5) / SIZE.1 as f32 * 2.0;
                let direction = to_world * Vec4::new(right, up, 0.0, 1.0);
                (camera, direction.truncate().normalize())
            })
            .collect();
        let tree = GrassTree::new(&blades);
        let traced = trace_with_grass(&model, &tree, TIME, LAWN_SIZE, &rays);
        let mut stage = Stage::new(&model, &blades);
        stage.trace(&frame);
        let (surfaces, full) = (stage.surfaces(), stage.picture());
        stage.trace(&FrameUniform {
            ray_spacing: 2,
            ..frame
        });
        let half = stage.picture();
        Compared {
            rays,
            traced,
            surfaces,
            pictures: [full, half],
        }
    }

    #[test]
    fn prepass_knows_what_is_in_each_pixel() {
        let Compared {
            rays,
            traced,
            surfaces,
            ..
        } = compare_with_ray_tracer();
        let camera = rays[0].0;
        let [mut grass, mut bottle, mut ground, mut sky, mut different] = [0; 5];
        let mut largest_error = 0.0_f32;
        let mut rims = 0;
        for ((&(_, direction), found), &[position, normal, _]) in
            rays.iter().zip(&traced.found).zip(&surfaces)
        {
            let normal = normal.truncate();
            if found.distance == 1e30 || position.w == 0.0 {
                sky += 1;
                different += usize::from((found.distance == 1e30) != (position.w == 0.0));
                continue;
            }
            let error = position
                .truncate()
                .distance(camera + direction * found.distance);
            // Rounding errors grow with the distance.
            if error > 1e-4 * found.distance.max(1.0) {
                different += 1;
                continue;
            }
            largest_error = largest_error.max(error);
            assert!((normal.length() - 1.0).abs() < 1e-3, "{normal}");
            if found.normal.abs_diff_eq(direction, 1e-6) {
                grass += 1;
                assert!(normal.dot(direction) < 0.01, "{normal} faces away");
            } else if position.y.abs() < 1e-4 {
                ground += 1;
                assert!(normal.abs_diff_eq(Vec3::Y, 0.002), "{normal}");
            } else {
                bottle += 1;
                // The stored one is smooth, and the other one belongs to a flat triangle. At
                // the narrow rims of the bottle they can be 45 degrees apart.
                rims += usize::from(normal.dot(found.normal) < 0.9);
                assert!(normal.dot(found.normal) > 0.6, "{normal}, {}", found.normal);
            }
        }
        println!(
            "{grass} grass, {bottle} bottle, {ground} ground, {sky} sky, {different} differ, \
             error up to {largest_error} m, {rims} on rims"
        );
        assert!(grass > 40_000 && bottle > 5000 && ground > 50_000 && sky > 50_000);
        assert!(rims * 10 < bottle, "{rims}");
        // The GPU rounds a little differently at the edge of a triangle.
        assert!(different * 1000 < rays.len(), "{different}");

        // Two neighbors on the same blade also tell which way it faces.
        let (mut checked, mut wrong) = (0, 0);
        let width = SIZE.0 as usize;
        for (i, found) in traced.found.iter().enumerate() {
            let is_grass = |i: usize| traced.found[i].normal.abs_diff_eq(rays[i].1, 1e-6);
            if i % width == width - 1 || i + width >= rays.len() || found.distance == 1e30 {
                continue;
            }
            if ![i, i + 1, i + width].into_iter().all(is_grass) {
                continue;
            }
            let [here, right, below] = [i, i + 1, i + width].map(|i| surfaces[i][0].truncate());
            if here.distance(right) > 0.002 || here.distance(below) > 0.002 {
                continue;
            }
            let expected = (below - here).cross(right - here).normalize();
            checked += 1;
            wrong += usize::from(surfaces[i][1].truncate().dot(expected) < 0.8);
        }
        println!("{wrong} of {checked} blades face somewhere else");
        assert!(
            checked > 5000 && wrong * 20 < checked,
            "{wrong} of {checked}"
        );
    }
}
