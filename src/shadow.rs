//! The shadow map. Each of its pixels belongs to one spot on the ground, and stores how
//! far the sunlight gets on its way to that spot. Whatever is farther along is in shadow.
//! The other half of the work, reading the map, is `sunlight` in frame.wgsl.

use glam::{Mat4, Vec3, Vec4};

use crate::{grass::LAWN_SIZE, renderer::MESH_BUFFERS};

/// Width and height in pixels. frame.wgsl stretches the map, so that a pixel covers less
/// than 1 mm in the middle of the lawn: blades of grass are only a few mm wide. A larger
/// map would be sharper everywhere, but much slower on GPUs without memory of their own.
const SIZE: u32 = 2048;
/// The distance from the middle of the map to its edges, in meters. It covers the lawn,
/// plus a margin for blades that lean over the edge.
const HALF_SIZE: f32 = LAWN_SIZE / 2.0 + 0.1;
/// The tallest blade of grass stays below this, in meters.
const GRASS_HEIGHT: f32 = 0.1;
/// 16 bits are plenty: the depth only covers the height of the scene.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;

pub struct ShadowMap {
    mesh_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    /// Only the uniform data of the frame. The usual bind group also contains the map
    /// itself, which can't be read while we draw to it.
    frame: wgpu::BindGroup,
    pub view: wgpu::TextureView,
    /// Compares a depth with the map, instead of returning what is in the map.
    pub sampler: wgpu::Sampler,
}

impl ShadowMap {
    /// `frame_buffer` holds the uniform data described in frame.wgsl.
    pub fn new(device: &wgpu::Device, frame_buffer: &wgpu::Buffer) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow map"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow map"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            mesh_pipeline: create_pipeline(
                device,
                &layout,
                "mesh shadows",
                concat!(include_str!("shadow.wgsl"), include_str!("frame.wgsl")),
                &MESH_BUFFERS,
                wgpu::PrimitiveTopology::TriangleList,
            ),
            frame: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow map"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buffer.as_entire_binding(),
                }],
            }),
            view: texture.create_view(&Default::default()),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("shadow map"),
                // Compares with 4 pixels and blends the results.
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                // Lit, if the place is not farther from the sun than the map says.
                compare: Some(wgpu::CompareFunction::LessEqual),
                ..Default::default()
            }),
            layout,
        }
    }

    /// Creates a pipeline that draws into the map. `shader` is WGSL with the function
    /// `vs_shadow`. Of the data in frame.wgsl, it may only use `frame`.
    pub fn create_pipeline(
        &self,
        device: &wgpu::Device,
        label: &str,
        shader: &str,
        vertex_buffers: &[Option<wgpu::VertexBufferLayout>],
        topology: wgpu::PrimitiveTopology,
    ) -> wgpu::RenderPipeline {
        create_pipeline(
            device,
            &self.layout,
            label,
            shader,
            vertex_buffers,
            topology,
        )
    }

    /// Starts an empty map. Draw everything that casts a shadow with the returned pass. It
    /// is ready for meshes; anything else needs its own pipeline.
    pub fn begin<'a>(
        &self,
        encoder: &'a mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites>,
    ) -> wgpu::RenderPass<'a> {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow map"),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0), // nothing stops the light
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes,
            ..Default::default()
        });
        pass.set_pipeline(&self.mesh_pipeline);
        pass.set_bind_group(0, &self.frame, &[]);
        pass
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    shader: &str,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout>],
    topology: wgpu::PrimitiveTopology,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_shadow"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        // Only depth is stored, so there is no color to calculate.
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology,
            // Light is blocked by both sides of a surface.
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: FORMAT,
            depth_write_enabled: Some(true),
            // Keep what is nearest to the sun. Unlike in the scene, depth is not
            // reversed here: without perspective it is equally precise everywhere.
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Turns world positions into places on the shadow map, before it is stretched. The sun is so far away that its
/// rays are parallel. So every point slides along its ray until it hits the ground, and
/// that spot is its place on the map. Its depth comes from its height: 1 on the ground, 0
/// at the top of the scene. `to_sun` must have length 1.
pub fn sun_projection(to_sun: Vec3, model_height: f32) -> Mat4 {
    // A little higher than needed, because what is above the top gets cut off.
    let top = model_height.max(GRASS_HEIGHT) * 1.01;
    // How far a point slides sideways for each meter of height.
    let slide = -to_sun / to_sun.y;
    // Each line says where one meter along that axis leads on the map. The y axis of the
    // map points up in clip space, and towards -z in the world.
    Mat4::from_cols(
        Vec4::new(1.0 / HALF_SIZE, 0.0, 0.0, 0.0),
        Vec4::new(slide.x / HALF_SIZE, -slide.z / HALF_SIZE, -1.0 / top, 0.0),
        Vec4::new(0.0, -1.0 / HALF_SIZE, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 1.0),
    )
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{PI, TAU};

    use glam::Vec4;
    use wgpu::util::DeviceExt;

    use super::*;
    use crate::{
        gpu::{read_buffer, test_device},
        model::Vertex,
        renderer::{FrameUniform, frame_entries},
    };

    #[test]
    fn points_on_one_ray_share_a_place_on_the_map() {
        let to_sun = TO_SUN.normalize();
        let matrix = sun_projection(to_sun, 0.3);
        for ground in [
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, -2.0),
            Vec3::new(-1.5, 0.0, 0.7),
        ] {
            let place = matrix.project_point3(ground);
            assert!((place.x - ground.x / HALF_SIZE).abs() < 1e-6, "{place}");
            assert!((place.y + ground.z / HALF_SIZE).abs() < 1e-6, "{place}");
            assert_eq!(place.z, 1.0);

            // 0.3 m higher on the same ray, which is the top of the scene.
            let top = matrix.project_point3(ground + to_sun * (0.3 / to_sun.y));
            assert!(top.truncate().distance(place.truncate()) < 1e-6, "{top}");
            assert!((0.0..0.02).contains(&top.z), "{top}");
        }
    }

    const TO_SUN: Vec3 = Vec3::new(0.5, 1.0, 0.8);

    /// Lets a mesh cast a shadow, and asks `sunlight_on_surface` in frame.wgsl how bright
    /// it is at some places, given with their normal.
    fn measure_sunlight(
        corners: &[Vec3],
        indices: &[u32],
        camera: Vec3,
        places: &[(Vec3, Vec3)],
    ) -> Vec<f32> {
        let (device, queue) = test_device();
        let to_sun = TO_SUN.normalize();
        let top = corners.iter().map(|corner| corner.y).fold(0.0, f32::max);
        let frame = FrameUniform {
            camera_position: camera.extend(1.0),
            to_light: to_sun.extend(0.0),
            sun_projection: sun_projection(to_sun, top),
            ..bytemuck::Zeroable::zeroed()
        };
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let frame = buffer(bytemuck::bytes_of(&frame), wgpu::BufferUsages::UNIFORM);
        let vertices: Vec<Vertex> = corners
            .iter()
            .map(|&position| Vertex {
                position,
                ..bytemuck::Zeroable::zeroed()
            })
            .collect();
        let vertices = buffer(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX);
        let instance = buffer(
            bytemuck::bytes_of(&Mat4::IDENTITY),
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = buffer(bytemuck::cast_slice(indices), wgpu::BufferUsages::INDEX);

        let shadow_map = ShadowMap::new(&device, &frame);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = shadow_map.begin(&mut encoder, None);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_vertex_buffer(1, instance.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    "struct Place { position: vec3f, light: f32, normal: vec3f }
                    @group(1) @binding(0) var<storage, read_write> places: array<Place>;
                    @compute @workgroup_size(1)
                    fn test_main(@builtin(global_invocation_id) id: vec3u) {
                        let place = &places[id.x];
                        place.light = sunlight_on_surface(place.position, place.normal);
                    }",
                    include_str!("frame.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("test_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let input: Vec<[Vec4; 2]> = places
            .iter()
            .map(|(position, normal)| [position.extend(0.0), normal.extend(0.0)])
            .collect();
        let results = buffer(
            bytemuck::cast_slice(&input),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &frame_entries(&frame, &shadow_map),
        });
        let results_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: results.as_entire_binding(),
            }],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &frame_group, &[]);
            pass.set_bind_group(1, &results_group, &[]);
            pass.dispatch_workgroups(places.len() as u32, 1, 1);
        }
        queue.submit([encoder.finish()]);

        let results: Vec<[Vec4; 2]> =
            bytemuck::pod_collect_to_vec(&read_buffer(&device, &queue, &results));
        results.iter().map(|[place, _]| place.w).collect()
    }

    /// A square plate of 1 x 1 m, 1 m above the ground.
    #[test]
    fn plate_casts_a_shadow_in_the_right_place() {
        let middle = Vec3::new(-0.5, 0.0, -0.8); // where the shadow must be
        let expected = [
            (middle, 0.0..0.01),
            (middle + Vec3::new(0.45, 0.0, -0.45), 0.0..0.01),
            (middle + Vec3::new(0.5, 0.0, 0.0), 0.2..0.8), // right on the edge
            (middle + Vec3::new(0.55, 0.0, 0.0), 0.99..1.01),
            (middle + Vec3::new(0.0, 0.0, -0.55), 0.99..1.01),
            (Vec3::new(0.0, 1.0, 0.0), 0.99..1.01), // the plate itself
            (Vec3::new(0.0, 0.9, 0.0), 0.0..0.01),  // just below it
            (Vec3::new(0.0, 1.2, 0.0), 0.99..1.01), // above it
            (Vec3::new(10.0, 0.0, 10.0), 0.99..1.01), // not on the map
        ];
        let plate =
            [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)].map(|(x, z)| Vec3::new(x, 1.0, z));
        // Without a normal, `sunlight_on_surface` does the same as `sunlight`.
        let places = expected.clone().map(|(place, _)| (place, Vec3::ZERO));
        let light = measure_sunlight(&plate, &[0, 1, 2, 2, 1, 3], Vec3::ZERO, &places);
        for ((place, expected), light) in expected.iter().zip(light) {
            assert!(expected.contains(&light), "{light} at {place}");
        }
    }

    /// A ball as thick as a bottle. Its surface has every possible angle to the sun.
    #[test]
    fn ball_shades_only_its_far_side() {
        const ROWS: u32 = 48;
        const COLUMNS: u32 = 96;
        const RADIUS: f32 = 0.05;
        let center = Vec3::new(0.02, 0.15, -0.01);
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
                    indices.extend([corner, below, corner + 1, corner + 1, below, below + 1]);
                }
            }
        }
        let corners: Vec<Vec3> = normals.iter().map(|n| center + n * RADIUS).collect();
        let places: Vec<(Vec3, Vec3)> = corners.iter().copied().zip(normals).collect();
        for camera in [Vec3::new(0.0, 0.2, 0.3), Vec3::new(0.0, 1.0, 3.0)] {
            let light = measure_sunlight(&corners, &indices, camera, &places);
            for ((_, normal), light) in places.iter().zip(light) {
                let facing = normal.dot(TO_SUN.normalize());
                let case = format!("{light} where the surface faces the sun by {facing}");
                // From a few mm outside, the sun is visible a bit past the edge. That does
                // no harm: a surface that faces away from the sun gets no light from it.
                assert!(facing < 0.05 || light > 0.99, "{case}, camera {camera}");
                assert!(facing > -0.6 || light < 0.01, "{case}, camera {camera}");
            }
        }
    }
}
