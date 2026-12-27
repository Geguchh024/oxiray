//! Measures how long the GPU works on each pass.
//!
//! The GPU runs behind the CPU, so a clock on the CPU can't measure it. Instead, the
//! GPU writes down its own time at the start and end of a pass, and we read those
//! numbers a few frames later. Waiting for them would slow everything down.

use crate::readback::Readback;

/// The passes that are measured, in the order of their results.
#[derive(Clone, Copy)]
pub enum Pass {
    Culling,
    Shadows,
    Prepass,
    Rays,
    Scene,
    Overlay,
}

pub const PASSES: usize = 6;
/// A start and an end for each pass, 8 bytes each.
const TIMESTAMPS: u32 = PASSES as u32 * 2;
const BYTES: wgpu::BufferAddress = TIMESTAMPS as wgpu::BufferAddress * 8;

pub struct GpuTimer {
    timestamps: wgpu::QuerySet,
    /// The GPU can only copy timestamps into a buffer that the CPU can't read, so they
    /// need a second copy.
    resolved: wgpu::Buffer,
    readback: Readback,
    /// Milliseconds per step of the GPU's clock.
    period: f64,
    /// Total milliseconds per pass since the last `take_average`.
    sums: [f64; PASSES],
    count: u32,
}

impl GpuTimer {
    /// `None` if this GPU or browser can't measure time.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        Some(Self {
            timestamps: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: TIMESTAMPS,
            }),
            resolved: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resolved timestamps"),
                size: BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: Readback::new(device, "readable timestamps", BYTES),
            period: queue.get_timestamp_period() as f64 / 1e6,
            sums: [0.0; PASSES],
            count: 0,
        })
    }

    /// Give this to the render pass that should be measured.
    pub fn measure_render(&self, pass: Pass) -> wgpu::RenderPassTimestampWrites<'_> {
        let start = pass as u32 * 2;
        wgpu::RenderPassTimestampWrites {
            query_set: &self.timestamps,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(start + 1),
        }
    }

    /// The same for a compute pass.
    pub fn measure_compute(&self, pass: Pass) -> wgpu::ComputePassTimestampWrites<'_> {
        let start = pass as u32 * 2;
        wgpu::ComputePassTimestampWrites {
            query_set: &self.timestamps,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(start + 1),
        }
    }

    /// Call this for every pass that is left out in a frame. Otherwise its time would be
    /// missing, and the GPU would wait for it.
    pub fn skip(&self, encoder: &mut wgpu::CommandEncoder, pass: Pass) {
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("skipped"),
            timestamp_writes: Some(self.measure_compute(pass)),
        });
    }

    /// Call once per frame, after all measured passes have been submitted.
    pub fn end_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let bytes = self.readback.update(device, queue, |encoder, target| {
            encoder.resolve_query_set(&self.timestamps, 0..TIMESTAMPS, &self.resolved, 0);
            encoder.copy_buffer_to_buffer(&self.resolved, 0, target, 0, BYTES);
        });
        let Some(bytes) = bytes else { return };
        let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&bytes);
        if let Some(times) = pass_times(&ticks, self.period) {
            for (sum, time) in self.sums.iter_mut().zip(times) {
                *sum += time;
            }
            self.count += 1;
        }
    }

    /// Average milliseconds of each pass since the last call, in the order of `Pass`.
    /// `None` if there are no new results.
    pub fn take_average(&mut self) -> Option<[f64; PASSES]> {
        let count = std::mem::take(&mut self.count);
        let sums = std::mem::take(&mut self.sums);
        (count > 0).then(|| sums.map(|sum| sum / count as f64))
    }
}

/// Turns pairs of start and end into milliseconds. `None` if a pass ends before it
/// starts: GPUs may reset their clock, for example when they save power.
fn pass_times(ticks: &[u64], period: f64) -> Option<[f64; PASSES]> {
    let mut times = [0.0; PASSES];
    for (time, [start, end]) in times.iter_mut().zip(ticks.as_chunks::<2>().0) {
        *time = end.checked_sub(*start)? as f64 * period;
    }
    Some(times)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::gpu::test_device;

    #[test]
    fn ticks_become_milliseconds() {
        // One tick is 0.5 ms here.
        assert_eq!(
            pass_times(&[1, 1, 2, 3, 10, 14, 20, 21, 30, 33, 40, 45], 0.5),
            Some([0.0, 0.5, 2.0, 0.5, 1.5, 2.5])
        );
        let backwards = [1, 1, 2, 3, 14, 10, 20, 21, 30, 33, 40, 45];
        assert_eq!(pass_times(&backwards, 0.5), None);
    }

    /// Measures a pass with lots of work and an empty one on the real GPU.
    #[test]
    fn busy_pass_takes_longer_than_an_empty_one() {
        let (device, queue) = test_device();
        let Some(mut timer) = GpuTimer::new(&device, &queue) else {
            eprintln!("skipped: this GPU can't measure time");
            return;
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
                }
                @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
                    var x = p.x;
                    for (var i = 0; i < 200; i++) { x = sin(x + p.y); }
                    return vec4f(x);
                }"
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 1024,
                    height: 1024,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        const FRAMES: u32 = 20;
        let mut frames = Vec::new();
        let start = Instant::now();
        for _ in 0..FRAMES {
            let mut encoder = device.create_command_encoder(&Default::default());
            timer.skip(&mut encoder, Pass::Culling);
            timer.skip(&mut encoder, Pass::Prepass);
            timer.skip(&mut encoder, Pass::Rays);
            for (pass, copies) in [(Pass::Shadows, 0), (Pass::Scene, 10), (Pass::Overlay, 0)] {
                let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Default::default(),
                    })],
                    timestamp_writes: Some(timer.measure_render(pass)),
                    ..Default::default()
                });
                render_pass.set_pipeline(&pipeline);
                render_pass.draw(0..3, 0..copies);
            }
            queue.submit([encoder.finish()]);
            timer.end_frame(&device, &queue);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            frames.extend(timer.take_average());
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;

        // The result of the last frame has not been collected yet.
        assert_eq!(frames.len() as u32, FRAMES - 1);
        let total: f64 = frames.iter().flatten().sum();
        assert!(total <= elapsed, "{total} of {elapsed} ms");
        // Other tests use the GPU at the same time, which can make any pass look slow. So
        // compare the fastest ones.
        let fastest = |pass: Pass| {
            let times = frames.iter().map(|times| times[pass as usize]);
            times.fold(f64::INFINITY, f64::min)
        };
        let (busy, empty) = (fastest(Pass::Scene), fastest(Pass::Overlay));
        println!("busy {busy:.3} ms, empty {empty:.3} ms");
        assert!(busy > empty * 2.0, "busy {busy} ms, empty {empty} ms");

        // The average of several frames.
        timer.sums = [6.0; PASSES];
        timer.count = 3;
        assert_eq!(timer.take_average(), Some([2.0; PASSES]));
        assert!(timer.take_average().is_none());
    }
}
