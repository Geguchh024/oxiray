//! The soil under the grass: a flat square at height 0. The shader knows its shape,
//! so there is no vertex data.

use crate::{gpu::Gpu, pipeline::ScenePipeline};

pub struct Ground {
    pipeline: wgpu::RenderPipeline,
}

impl Ground {
    /// `frame_layout` describes the data in frame.wgsl.
    pub fn new(gpu: &Gpu, frame_layout: &wgpu::BindGroupLayout) -> Self {
        let pipeline = ScenePipeline {
            label: "ground",
            shader: concat!(
                include_str!("ground.wgsl"),
                include_str!("soil.wgsl"),
                include_str!("frame.wgsl"),
                include_str!("noise.wgsl"),
                include_str!("pbr.wgsl")
            ),
            bind_group_layouts: &[Some(frame_layout)],
            vertex_buffers: &[],
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
        };
        Self {
            pipeline: pipeline.create(gpu),
        }
    }

    /// Bind group 0 must already hold the data for this frame.
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.pipeline);
        pass.draw(0..4, 0..1);
    }
}
