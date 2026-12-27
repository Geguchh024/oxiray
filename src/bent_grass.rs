//! Works out on the GPU how the wind bends every blade, once per frame, for the ray tracer. Also
//! fits the boxes of the tree to them.

use wgpu::util::DeviceExt;

use crate::grass_tree::GrassTree;

/// Must match `@workgroup_size` in bent_grass.wgsl.
const GROUP_SIZE: u32 = 64;
/// Size of `BentBlade` in blade.wgsl, in bytes.
const BENT_BLADE_SIZE: wgpu::BufferAddress = 64;
/// Size of `Level` in bent_grass.wgsl, in bytes.
const LEVEL_SIZE: wgpu::BufferAddress = 8;

pub struct BentGrass {
    bend_pipeline: wgpu::ComputePipeline,
    fit_pipeline: wgpu::ComputePipeline,
    blades_group: wgpu::BindGroup,
    /// One `BentBlade` per blade, in the same order.
    pub bent_blades: wgpu::Buffer,
    blade_count: u32,
    boxes_layout: wgpu::BindGroupLayout,
    /// One `Level` for each level of the tree, from the outermost to the innermost boxes.
    levels: wgpu::Buffer,
    /// How many bytes after each other these start.
    level_stride: u32,
    /// How many boxes each one has.
    level_counts: Vec<u32>,
}

impl BentGrass {
    /// `frame_layout` describes the data in frame.wgsl.
    pub fn new(
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        tree: &GrassTree,
    ) -> Self {
        let straight_blades = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ray tracing blades"),
            contents: bytemuck::cast_slice(&tree.blades),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bent_blades = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bent blades"),
            size: BENT_BLADE_SIZE * tree.blades.len() as wgpu::BufferAddress,
            // COPY_SRC is for the test.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // The GPU only accepts certain places in a buffer as the start of a uniform.
        let level_stride = device.limits().min_uniform_buffer_offset_alignment;
        let mut levels = vec![0_u32; tree.levels.len() * level_stride as usize / 4];
        for (level, data) in tree
            .levels
            .iter()
            .zip(levels.chunks_mut(level_stride as usize / 4))
        {
            data[..2].copy_from_slice(&[level.start, level.len() as u32]);
        }
        let levels = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("levels of the grass tree"),
            contents: bytemuck::cast_slice(&levels),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let entry = |binding, ty, has_dynamic_offset| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size: None,
            },
            count: None,
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let blades_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bent grass"),
            entries: &[entry(0, read, false), entry(1, write, false)],
        });
        let boxes_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass boxes"),
            entries: &[
                entry(0, write, false),
                entry(1, wgpu::BufferBindingType::Uniform, true),
            ],
        });
        let blades_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bent grass"),
            layout: &blades_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: straight_blades.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bent_blades.as_entire_binding(),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bent grass"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("bent_grass.wgsl"),
                    include_str!("blade.wgsl"),
                    include_str!("frame.wgsl"),
                    include_str!("noise.wgsl"),
                    include_str!("pbr.wgsl")
                )
                .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bent grass"),
            bind_group_layouts: &[
                Some(frame_layout),
                Some(&blades_layout),
                Some(&boxes_layout),
            ],
            ..Default::default()
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            bend_pipeline: pipeline("bend_blades"),
            fit_pipeline: pipeline("fit_boxes"),
            blades_group,
            bent_blades,
            blade_count: tree.blades.len() as u32,
            boxes_layout,
            levels,
            level_stride,
            level_counts: tree.levels.iter().map(|l| l.len() as u32).collect(),
        }
    }

    /// Prepares a list of boxes for `update`. It must start with the nodes of the tree.
    pub fn create_boxes_group(
        &self,
        device: &wgpu::Device,
        nodes: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grass boxes"),
            layout: &self.boxes_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.levels,
                        offset: 0,
                        size: wgpu::BufferSize::new(LEVEL_SIZE),
                    }),
                },
            ],
        })
    }

    /// Fills `bent_blades` for the time in `frame`, and fits the boxes to them.
    pub fn update(
        &self,
        pass: &mut wgpu::ComputePass,
        frame: &wgpu::BindGroup,
        boxes: &wgpu::BindGroup,
    ) {
        pass.set_pipeline(&self.bend_pipeline);
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, &self.blades_group, &[]);
        pass.set_bind_group(2, boxes, &[0]);
        pass.dispatch_workgroups(self.blade_count.div_ceil(GROUP_SIZE), 1, 1);

        // A box can only be fitted when those inside of it are done.
        pass.set_pipeline(&self.fit_pipeline);
        for (i, count) in self.level_counts.iter().enumerate().rev() {
            pass.set_bind_group(2, boxes, &[i as u32 * self.level_stride]);
            pass.dispatch_workgroups(count.div_ceil(GROUP_SIZE), 1, 1);
        }
    }
}
