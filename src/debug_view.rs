//! Shows the depth or the normals of the prepass instead of the scene.

use crate::prepass::Prepass;

pub struct DebugView {
    depth_pipeline: wgpu::RenderPipeline,
    normals_pipeline: wgpu::RenderPipeline,
}

impl DebugView {
    /// `format` is the format of the image to draw to. `frame_layout` describes the data in
    /// frame.wgsl.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        frame_layout: &wgpu::BindGroupLayout,
        prepass: &Prepass,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("debug view"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("debug_view.wgsl"),
                    include_str!("surface.wgsl"),
                    include_str!("frame.wgsl")
                )
                .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("debug view"),
            bind_group_layouts: &[Some(frame_layout), Some(&prepass.images_layout)],
            ..Default::default()
        });
        let pipeline = |entry_point| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            depth_pipeline: pipeline("fs_depth"),
            normals_pipeline: pipeline("fs_normals"),
        }
    }

    /// Fills `target`, which must have the same size as the images of the prepass. Shows the
    /// depth, or the normals if `normals` is set.
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::BindGroup,
        prepass: &Prepass,
        target: &wgpu::TextureView,
        normals: bool,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("debug view"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: Default::default(),
            })],
            timestamp_writes,
            ..Default::default()
        });
        pass.set_pipeline(if normals {
            &self.normals_pipeline
        } else {
            &self.depth_pipeline
        });
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, &prepass.images.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
