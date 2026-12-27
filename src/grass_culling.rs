//! Lets the GPU pick the blades that can be seen, so it doesn't draw the others. Far away
//! it picks fewer, but makes them wider and simpler.

use wgpu::util::{DeviceExt, DrawIndirectArgs};

use crate::grass::Blade;

/// Corners per blade, near and far. Must match grass.wgsl.
const CORNERS: [u32; 2] = [7, 5];
/// The vertex shader gets the corner number plus this for distant blades. That is how it
/// knows which kind it is drawing. Must match grass.wgsl.
const FIRST_DISTANT_CORNER: u32 = 8;

/// Must match `@workgroup_size` in grass_culling.wgsl.
const GROUP_SIZE: u32 = 64;

pub struct Culling {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    /// The first half is for near blades, the second for distant ones. The blades in view
    /// are at the start of each half.
    visible_blades: wgpu::Buffer,
    /// Two `DrawIndirectArgs`, one for each half.
    pub draw_args: wgpu::Buffer,
    group_count: u32,
}

impl Culling {
    /// `frame_layout` describes the data in frame.wgsl.
    pub fn new(
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        blades: &[Blade],
    ) -> Self {
        let all_blades = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("all blades"),
            contents: bytemuck::cast_slice(blades),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let visible_blades = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visible blades"),
            // All blades may be visible, and all in the same half.
            size: all_blades.size() * 2,
            // COPY_SRC is for the test.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let draw_args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grass draw args"),
            contents: bytemuck::bytes_of(&[
                DrawIndirectArgs {
                    vertex_count: CORNERS[0],
                    ..Default::default()
                },
                DrawIndirectArgs {
                    vertex_count: CORNERS[1],
                    first_vertex: FIRST_DISTANT_CORNER,
                    ..Default::default()
                },
            ]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass culling"),
            entries: &[storage(0, true), storage(1, false), storage(2, false)],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grass culling"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: all_blades.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: visible_blades.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: draw_args.as_entire_binding(),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grass culling"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("grass_culling.wgsl"),
                    include_str!("frame.wgsl"),
                    include_str!("noise.wgsl")
                )
                .into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grass culling"),
            bind_group_layouts: &[Some(frame_layout), Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("grass culling"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group,
            visible_blades,
            draw_args,
            group_count: (blades.len() as u32).div_ceil(GROUP_SIZE),
        }
    }

    /// Fills `visible_blades` and `draw_args` for the camera in `frame`.
    pub fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::BindGroup,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        // Start counting from 0 again.
        let count = std::mem::offset_of!(DrawIndirectArgs, instance_count);
        for lod in 0..2 {
            let offset = lod * size_of::<DrawIndirectArgs>() + count;
            encoder.clear_buffer(&self.draw_args, offset as wgpu::BufferAddress, Some(4));
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("grass culling"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.group_count, 1, 1);
    }

    /// Draws what `run` has picked. The grass pipeline must already be set.
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        // "Indirect" means that the GPU reads the number of blades from a buffer. The
        // CPU doesn't know it, and doesn't have to wait for it.
        let half = self.visible_blades.size() / 2;
        pass.set_vertex_buffer(0, self.visible_blades.slice(..half));
        pass.draw_indirect(&self.draw_args, 0);
        pass.set_vertex_buffer(0, self.visible_blades.slice(half..));
        pass.draw_indirect(&self.draw_args, size_of::<DrawIndirectArgs>() as u64);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use glam::{
        Mat4, Vec3,
        camera::rh::{proj::directx::perspective_infinite_reverse, view::look_at_mat4},
    };

    use super::*;
    use crate::{
        gpu::{read_buffer, test_device},
        grass::scatter_blades,
        renderer::{FrameUniform, create_frame_layout, frame_entries},
        shadow::ShadowMap,
    };

    // The same as in grass_culling.wgsl.
    const FULL_DETAIL: f32 = 1.0;
    const FEWER_CORNERS: f32 = 1.5;

    /// Whether a point is on the screen, straight from the definition of clip space.
    fn is_on_screen(view_projection: Mat4, point: Vec3) -> bool {
        let clip = view_projection * point.extend(1.0);
        clip.x.abs() <= clip.w && clip.y.abs() <= clip.w && (0.0..=clip.w).contains(&clip.z)
    }

    fn key(blade: &Blade) -> [u32; 3] {
        blade.root.to_array().map(f32::to_bits)
    }

    #[test]
    fn visible_blades_are_kept_and_distant_ones_thinned_out() {
        let (device, queue) = test_device();
        // Not a multiple of 64, so the last group is not full.
        let blades = scatter_blades(50_001);
        let layout = create_frame_layout(&device);
        let culling = Culling::new(&device, &layout, &blades);
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size_of::<FrameUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &frame_entries(&frame, &ShadowMap::new(&device, &frame)),
        });

        let to_sun = Vec3::new(0.5, 1.0, 0.8).normalize();
        // Camera, what it looks at, and which part of all blades it should keep.
        let views = [
            (Vec3::new(0.2, 0.2, 0.3), Vec3::ZERO, 0.01..0.5),
            (Vec3::new(-1.5, 0.03, 1.0), Vec3::ZERO, 0.01..0.5),
            (Vec3::new(1.5, 1.2, 1.5), Vec3::ZERO, 0.1..0.8),
            (Vec3::new(0.0, 9.0, 0.1), Vec3::ZERO, 0.5..0.65),
            (
                Vec3::new(0.0, 1.0, 3.0),
                Vec3::new(0.0, 1.0, 9.0),
                0.0..1e-9,
            ),
        ];
        for (eye, target, expected) in views {
            let view_projection =
                perspective_infinite_reverse(0.8, 1.5, 0.01) * look_at_mat4(eye, target, Vec3::Y);
            let uniform = FrameUniform {
                view_projection,
                camera_position: eye.extend(1.0),
                to_light: to_sun.extend(0.0),
                ..bytemuck::Zeroable::zeroed()
            };
            queue.write_buffer(&frame, 0, bytemuck::bytes_of(&uniform));
            let mut encoder = device.create_command_encoder(&Default::default());
            culling.run(&mut encoder, &frame_group, None);
            queue.submit([encoder.finish()]);

            let args = read_buffer(&device, &queue, &culling.draw_args);
            let args: Vec<DrawIndirectArgs> = bytemuck::pod_collect_to_vec(&args);
            let picked = read_buffer(&device, &queue, &culling.visible_blades);
            let picked: Vec<Blade> = bytemuck::pod_collect_to_vec(&picked);

            let mut kept = HashMap::new();
            for (lod, half) in picked.chunks_exact(blades.len()).enumerate() {
                assert_eq!(args[lod].vertex_count, CORNERS[lod]);
                for blade in &half[..args[lod].instance_count as usize] {
                    let distance = blade.root.distance(eye);
                    let limit = FEWER_CORNERS + if lod == 0 { 1e-4 } else { -1e-4 };
                    assert_eq!(distance < limit, lod == 0, "{distance} m in list {lod}");
                    assert!(kept.insert(key(blade), *blade).is_none(), "drawn twice");
                }
            }
            let part = kept.len() as f64 / blades.len() as f64;
            assert!(expected.contains(&part), "{part} of all blades from {eye}");

            // The total width of the blades on the screen, before and after.
            let (mut before, mut after, mut count) = (0.0_f32, 0.0_f32, 0);
            let mut found = 0;
            for blade in &blades {
                let near = blade.root.distance(eye) < FULL_DETAIL;
                let on_screen = is_on_screen(view_projection, blade.root);
                if on_screen {
                    before += blade.width;
                    count += 1;
                }
                if let Some(kept) = kept.get(&key(blade)) {
                    found += 1;
                    if on_screen {
                        after += kept.width;
                    }
                    // Only the width may change, and only far away.
                    let width = if near { blade.width } else { kept.width };
                    let expected = Blade { width, ..*blade };
                    assert!((kept.width - width).abs() < 1e-6);
                    let kept = Blade { width, ..*kept };
                    assert_eq!(bytemuck::bytes_of(&kept), bytemuck::bytes_of(&expected));
                } else if near {
                    // Whatever the blade may reach must not be on the screen, and neither
                    // may its shadow.
                    for direction in [
                        Vec3::ZERO,
                        Vec3::X,
                        Vec3::NEG_X,
                        Vec3::Y,
                        Vec3::Z,
                        Vec3::NEG_Z,
                        Vec3::new(0.6, 0.8, 0.0),
                        Vec3::new(-0.6, 0.8, 0.0),
                        Vec3::new(0.0, 0.8, 0.6),
                        Vec3::new(0.0, 0.8, -0.6),
                    ] {
                        let point = blade.root + direction * blade.length;
                        let shadow = point - to_sun * (point.y / to_sun.y);
                        for point in [point, shadow] {
                            assert!(
                                !is_on_screen(view_projection, point),
                                "{point} is visible from {eye}"
                            );
                        }
                    }
                }
            }
            assert_eq!(found, kept.len(), "a blade that doesn't exist was drawn");
            if count > 0 {
                let change = after / before;
                println!("{part:.3} of all blades, total width x {change:.3} from {eye}");
                assert!((change - 1.0).abs() < 0.04, "width x {change} from {eye}");
            }
        }
    }
}
