//! What all pipelines that draw the scene have in common.

/// 32-bit float, because reversed depth relies on float precision near 0.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Anti-aliasing (MSAA): every pixel checks at 4 points which triangle covers it,
/// and shows the average. Every WebGPU device supports exactly 1 and 4.
pub const SAMPLES: u32 = 4;

/// The parts that differ from one pipeline to the next.
pub struct ScenePipeline<'a> {
    pub label: &'a str,
    /// WGSL with the functions `vs_main` and `fs_main`.
    pub shader: &'a str,
    /// The bind groups the shader uses, in order.
    pub bind_group_layouts: &'a [Option<&'a wgpu::BindGroupLayout>],
    pub vertex_buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    pub primitive: wgpu::PrimitiveState,
    /// How to mix the color with what is already there. `None` replaces it. With `Some`, things
    /// don't hide what is drawn after them.
    pub blend: Option<wgpu::BlendState>,
}

impl ScenePipeline<'_> {
    /// `format` is the format of the image to draw to.
    pub fn create(
        self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(self.label),
            source: wgpu::ShaderSource::Wgsl(self.shader.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(self.label),
            bind_group_layouts: self.bind_group_layouts,
            ..Default::default()
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(self.label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: self.vertex_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                // Must be the format of the texture we draw to, or wgpu rejects
                // the draw call.
                targets: &[Some(wgpu::ColorTargetState {
                    blend: self.blend,
                    ..format.into()
                })],
            }),
            primitive: self.primitive,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(self.blend.is_none()),
                // Keep the pixel with the greatest depth value: the nearest
                // one, because depth is reversed.
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: SAMPLES,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        })
    }
}
