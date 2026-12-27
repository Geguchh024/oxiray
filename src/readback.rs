//! Brings data from the GPU to the CPU without ever waiting for it.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub struct Readback {
    /// The CPU can only read buffers made for that, so results are copied here.
    buffer: wgpu::Buffer,
    /// Whether a copy is on its way to the CPU. A new one must wait until then.
    busy: bool,
    /// Set by wgpu when the copy has arrived.
    arrived: Arc<AtomicBool>,
}

impl Readback {
    pub fn new(device: &wgpu::Device, label: &str, size: wgpu::BufferAddress) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            busy: false,
            arrived: Arc::default(),
        }
    }

    /// Call once per frame, after submitting the work that produces the data. `copy`
    /// records commands that fill the given buffer. It is skipped while an earlier copy
    /// is on its way, so not every frame is read.
    ///
    /// Returns the data of an earlier frame, if it has just arrived.
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
    ) -> Option<Vec<u8>> {
        let mut data = None;
        if self.busy {
            if !self.arrived.swap(false, Ordering::Acquire) {
                return None;
            }
            data = self
                .buffer
                .get_mapped_range(..)
                .ok()
                .map(|bytes| bytes.to_vec());
            // The GPU may not write to a buffer while the CPU can read it.
            self.buffer.unmap();
        }

        let mut encoder = device.create_command_encoder(&Default::default());
        copy(&mut encoder, &self.buffer);
        queue.submit([encoder.finish()]);

        self.busy = true;
        let arrived = self.arrived.clone();
        self.buffer
            .map_async(wgpu::MapMode::Read, .., move |result| {
                // An error means the GPU was lost, which is reported elsewhere.
                if result.is_ok() {
                    arrived.store(true, Ordering::Release);
                }
            });
        data
    }
}
