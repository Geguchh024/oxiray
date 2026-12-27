//! The soil under the grass: a flat square at height 0. The shader knows its shape,
//! so there is no vertex data.

use crate::{pipeline::ScenePipeline, prepass::Prepass};

pub struct Ground {
    pipeline: wgpu::RenderPipeline,
    prepass_pipeline: wgpu::RenderPipeline,
}

const SHADER: &str = concat!(
    include_str!("ground.wgsl"),
    include_str!("soil.wgsl"),
    include_str!("surface.wgsl"),
    include_str!("sunlight.wgsl"),
    include_str!("frame.wgsl"),
    include_str!("noise.wgsl"),
    include_str!("pbr.wgsl")
);

impl Ground {
    /// `format` is the format of the image to draw to. `frame_layout` describes the data in
    /// frame.wgsl, and `sunlight_layout` that in sunlight.wgsl.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        frame_layout: &wgpu::BindGroupLayout,
        sunlight_layout: &wgpu::BindGroupLayout,
        prepass: &Prepass,
    ) -> Self {
        let primitive = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        };
        let pipeline = ScenePipeline {
            label: "ground",
            shader: SHADER,
            bind_group_layouts: &[Some(frame_layout), Some(sunlight_layout)],
            vertex_buffers: &[],
            primitive,
            blend: None,
        };
        Self {
            pipeline: pipeline.create(device, format),
            prepass_pipeline: prepass.create_pipeline(
                device,
                "ground prepass",
                SHADER,
                "vs_main",
                &[],
                primitive,
            ),
        }
    }

    /// Bind groups 0 and 1 must already hold the data for this frame.
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.pipeline);
        pass.draw(0..4, 0..1);
    }

    /// `pass` must come from `Prepass::begin`.
    pub fn draw_prepass(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.prepass_pipeline);
        pass.draw(0..4, 0..1);
    }
}
