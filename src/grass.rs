//! A lawn: many blades of grass, drawn with two instanced draw calls: near and far.
//! The GPU itself decides which blades to draw.

use std::f32::consts::TAU;

use glam::Vec3;
use wgpu::util::DrawIndirectArgs;

use crate::{
    gpu::Gpu,
    gpu_timer::{GpuTimer, Pass},
    grass_culling::Culling,
    pipeline::ScenePipeline,
    prepass::Prepass,
    readback::Readback,
    shadow::ShadowMap,
};

pub const BLADE_COUNT: usize = 100_000;
/// Length of each side of the square lawn, in meters. Must match soil.wgsl.
pub const LAWN_SIZE: f32 = 4.0;

/// Everything that makes one blade different from the others. All sizes are in
/// meters. Must match `Blade` in blade.wgsl and grass_culling.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Blade {
    pub root: Vec3,
    /// Direction it bends towards, as an angle around the vertical axis.
    pub facing: f32,
    pub width: f32,
    pub length: f32,
    /// How far it curves from root to tip without wind, in radians.
    pub bend: f32,
    /// A random number from 0 to 1, for differences in color.
    pub tint: f32,
}

const BLADE_ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32, 2 => Float32, 3 => Float32, 4 => Float32, 5 => Float32
];

/// How the list of blades is laid out. There is only data per blade, nothing per corner.
const BLADE_BUFFERS: [Option<wgpu::VertexBufferLayout>; 1] = [Some(wgpu::VertexBufferLayout {
    array_stride: size_of::<Blade>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &BLADE_ATTRIBUTES,
})];

const SHADER: &str = concat!(
    include_str!("grass.wgsl"),
    include_str!("blade.wgsl"),
    include_str!("surface.wgsl"),
    include_str!("sunlight.wgsl"),
    include_str!("frame.wgsl"),
    include_str!("noise.wgsl"),
    include_str!("pbr.wgsl")
);

pub struct Grass {
    pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    prepass_pipeline: wgpu::RenderPipeline,
    culling: Culling,
    args_readback: Readback,
    /// How many blades there are.
    pub blade_count: usize,
    /// How many blades were drawn a few frames ago. `None` until that is known.
    pub visible_count: Option<u32>,
}

impl Grass {
    /// `format` is the format of the image to draw to. `frame_layout` describes the data in
    /// frame.wgsl, and `sunlight_layout` that in sunlight.wgsl.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        frame_layout: &wgpu::BindGroupLayout,
        sunlight_layout: &wgpu::BindGroupLayout,
        shadow_map: &ShadowMap,
        prepass: &Prepass,
        blades: &[Blade],
    ) -> Self {
        let primitive = wgpu::PrimitiveState {
            // Every corner after the first two adds a triangle.
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            // Blades are flat, so both sides must be visible.
            cull_mode: None,
            ..Default::default()
        };
        let pipeline = ScenePipeline {
            label: "grass",
            shader: SHADER,
            bind_group_layouts: &[Some(frame_layout), Some(sunlight_layout)],
            vertex_buffers: &BLADE_BUFFERS,
            primitive,
            blend: None,
        };
        Self {
            pipeline: pipeline.create(device, format),
            shadow_pipeline: shadow_map.create_pipeline(
                device,
                "grass shadows",
                SHADER,
                &BLADE_BUFFERS,
                primitive.topology,
            ),
            prepass_pipeline: prepass.create_pipeline(
                device,
                "grass prepass",
                SHADER,
                "vs_prepass",
                &BLADE_BUFFERS,
                primitive,
            ),
            culling: Culling::new(device, frame_layout, blades),
            args_readback: Readback::new(
                device,
                "readable grass draw args",
                size_of::<[DrawIndirectArgs; 2]>() as wgpu::BufferAddress,
            ),
            blade_count: blades.len(),
            visible_count: None,
        }
    }

    /// Replaces all blades.
    pub fn set_blades(
        &mut self,
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        blades: &[Blade],
    ) {
        self.culling = Culling::new(device, frame_layout, blades);
        self.blade_count = blades.len();
        self.visible_count = None;
    }

    /// Finds the blades that are in view, or whose shadow may be. Must come before the
    /// passes that draw them.
    pub fn cull(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::BindGroup,
        timer: Option<&GpuTimer>,
    ) {
        let timestamps = timer.map(|timer| timer.measure_compute(Pass::Culling));
        self.culling.run(encoder, frame, timestamps);
    }

    /// `pass` must come from `ShadowMap::begin`.
    pub fn draw_shadows(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.shadow_pipeline);
        self.culling.draw(pass);
    }

    /// `pass` must come from `Prepass::begin`.
    pub fn draw_prepass(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.prepass_pipeline);
        self.culling.draw(pass);
    }

    /// Bind groups 0 and 1 must already hold the data for this frame.
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.pipeline);
        self.culling.draw(pass);
    }

    /// Updates `visible_count`. Call once per frame, after submitting it.
    pub fn end_frame(&mut self, gpu: &Gpu) {
        let args = self
            .args_readback
            .update(&gpu.device, &gpu.queue, |encoder, target| {
                encoder.copy_buffer_to_buffer(&self.culling.draw_args, 0, target, 0, target.size());
            });
        if let Some(args) = args {
            let args: [DrawIndirectArgs; 2] = bytemuck::pod_read_unaligned(&args);
            self.visible_count = Some(args[0].instance_count + args[1].instance_count);
        }
    }
}

/// The list of blades goes through the lawn in squares of this size, in meters.
const SQUARE_SIZE: f32 = 1.0 / 16.0;

/// Puts blades at random places on the lawn. The result is the same every time.
///
/// Blades that stand next to each other are also close together in the list. So the GPU
/// draws them one after the other, and finds most of what it needs (that part of the image
/// and of the shadow map) still in its cache. In random order, drawing takes about twice as
/// long on a GPU without memory of its own.
pub fn scatter_blades(count: usize) -> Vec<Blade> {
    let mut random = Random::new(1);
    let half = LAWN_SIZE / 2.0;
    let mut blades: Vec<Blade> = (0..count)
        .map(|_| Blade {
            root: Vec3::new(
                random.between(-half, half),
                0.0,
                random.between(-half, half),
            ),
            facing: random.between(0.0, TAU),
            width: random.between(0.002, 0.005),
            length: random.between(0.03, 0.09),
            bend: random.between(0.3, 1.5),
            tint: random.between(0.0, 1.0),
        })
        .collect();
    let square = |x: f32| ((x + half) / SQUARE_SIZE) as u32;
    blades.sort_by_key(|blade| (square(blade.root.x), square(blade.root.z)));
    blades
}

/// A small random number generator (xorshift). Good enough for looks, and it gives
/// the same lawn on every platform. It must not start at 0.
pub struct Random(u32);

impl Random {
    pub fn new(start: u32) -> Self {
        Self(start)
    }

    pub fn between(&mut self, min: f32, max: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        min + (max - min) * (self.0 as f32 / u32::MAX as f32)
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec4;

    use super::*;
    use crate::gpu::{read_buffer, test_device};

    /// Runs grass_test.wgsl: 64 blades at 256 moments, 1/60 s apart.
    #[test]
    fn wind_moves_blades_smoothly_without_stretching_them() {
        const BLADES: usize = 64;
        const MOMENTS: usize = 256;

        let (device, queue) = test_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("grass_test.wgsl"),
                    include_str!("grass.wgsl"),
                    include_str!("blade.wgsl"),
                    include_str!("surface.wgsl"),
                    include_str!("sunlight.wgsl"),
                    include_str!("frame.wgsl"),
                    include_str!("noise.wgsl"),
                    include_str!("pbr.wgsl")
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
        let tips = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (BLADES * MOMENTS * size_of::<Vec4>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: tips.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(BLADES as u32 / 8, MOMENTS as u32 / 8, 1);
        }
        queue.submit([encoder.finish()]);
        let bytes = read_buffer(&device, &queue, &tips);
        let tips: Vec<Vec4> = bytemuck::pod_collect_to_vec(&bytes);

        for tip in &tips {
            assert!(tip.is_finite() && tip.y > 0.0, "below the ground: {tip}");
            assert!((tip.w - 1.0).abs() < 0.01, "stretched: {tip}");
        }
        for blade in 0..BLADES {
            let path: Vec<Vec3> = tips[blade..]
                .iter()
                .step_by(BLADES)
                .map(|tip| tip.truncate())
                .collect();
            let steps = path.windows(2).map(|pair| pair[0].distance(pair[1]));
            let fastest = steps.fold(0.0, f32::max);
            assert!(fastest < 0.005, "blade {blade} jumps {fastest} m");
            let moved = path.iter().map(|p| p.distance(path[0])).fold(0.0, f32::max);
            assert!(moved > 0.002, "blade {blade} only moves {moved} m");
        }
    }

    /// Nothing looks wrong if they don't, but drawing gets much slower.
    #[test]
    fn neighbors_in_the_list_stand_close_together() {
        let blades = scatter_blades(BLADE_COUNT);
        let steps = blades
            .windows(2)
            .map(|pair| pair[0].root.distance(pair[1].root));
        let average = steps.sum::<f32>() / (BLADE_COUNT - 1) as f32;
        assert!(average < SQUARE_SIZE, "{average} m");
    }

    #[test]
    fn blades_cover_the_whole_lawn_evenly() {
        let blades = scatter_blades(BLADE_COUNT);
        // Count the blades in each of 10 x 10 squares; 1000 are expected.
        let mut squares = [[0; 10]; 10];
        for blade in &blades {
            let square = |x: f32| ((x / LAWN_SIZE + 0.5) * 10.0).min(9.0) as usize;
            squares[square(blade.root.x)][square(blade.root.z)] += 1;
        }
        for count in squares.as_flattened() {
            assert!((850..1150).contains(count), "{squares:?}");
        }
    }
}
