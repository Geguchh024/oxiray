//! Owns the connection to the GPU and the surface (the window's or canvas's
//! images). It knows nothing about what gets drawn.

use std::sync::Arc;

use winit::{dpi::PhysicalSize, event_loop::OwnedDisplayHandle, window::Window};

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// The graphics card, as text for the user.
    pub name: String,
    pub backend: wgpu::Backend,
    instance: wgpu::Instance,
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    /// The surface still works but no longer matches the window exactly.
    needs_reconfigure: bool,
}

/// One surface image, ready to be drawn to.
pub struct Frame {
    /// Expects *linear* color; the GPU converts it to sRGB.
    pub scene_view: wgpu::TextureView,
    /// The same image, but colors are stored exactly as the shader writes them.
    /// egui wants this, because it does the sRGB conversion itself.
    pub ui_view: wgpu::TextureView,
    texture: wgpu::SurfaceTexture,
}

impl Frame {
    /// Width and height in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.texture.texture.width(), self.texture.texture.height())
    }
}

/// A GPU connection without a window.
#[cfg(test)]
pub fn test_device() -> (wgpu::Device, wgpu::Queue) {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
                ..Default::default()
            })
            .await
            .unwrap()
    })
}

/// Waits for the GPU and returns the contents of a `COPY_SRC` buffer.
#[cfg(test)]
pub fn read_buffer(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<u8> {
    let copy = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: source.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &copy, 0, source.size());
    queue.submit([encoder.finish()]);
    copy.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    copy.slice(..).get_mapped_range().unwrap().to_vec()
}

impl Gpu {
    /// The error is a message that can be shown to the user as it is.
    pub async fn new(window: Arc<Window>, display: OwnedDisplayHandle) -> Result<Self, String> {
        // Checked first because it is the most likely failure and deserves a
        // better message than "no adapter found".
        #[cfg(target_arch = "wasm32")]
        if !wgpu::util::is_browser_webgpu_supported().await {
            return Err("WebGPU is not available in this browser.\n\n\
                 Use a recent version of Chrome or Edge, and check that hardware \
                 acceleration is turned on in its settings. WebGPU also needs a \
                 secure page: https:// or localhost."
                .into());
        }

        // "from_env" allows e.g. `$env:WGPU_BACKEND = "dx12"` when debugging.
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(display)),
        );
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("Could not create a drawing surface: {e}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                // Prefer the fast GPU on laptops that have two. Chrome on Windows
                // ignores this and logs a warning, so don't ask there.
                power_preference: if cfg!(target_arch = "wasm32") {
                    wgpu::PowerPreference::None
                } else {
                    wgpu::PowerPreference::HighPerformance
                },
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("No suitable GPU was found: {e}"))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                // Lets `GpuTimer` measure. Asked for only where it exists, as asking
                // for a missing feature is an error.
                required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
                // The default limits are the ones every WebGPU browser supports,
                // so exceeding them fails natively too, not just on the web. Only
                // the texture size is raised, to allow very large windows.
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("Could not open the GPU: {e}"))?;
        let name = crate::platform::gpu_name(&device);
        let backend = adapter.get_info().backend;
        log::info!("GPU: {name} via {backend}");

        // Happens on a driver crash or reset. "Destroyed" is just us exiting.
        device.set_device_lost_callback(|reason, message| {
            if reason != wgpu::DeviceLostReason::Destroyed {
                crate::platform::show_fatal_error(&format!("The GPU was lost: {message}"));
            }
        });

        // Browsers only offer non-sRGB canvas formats, while native usually lists
        // an sRGB one first. Picking the non-sRGB format on both keeps them the
        // same. Gamma is handled by drawing through an sRGB *view* of the image:
        // see `begin_frame`.
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width, size.height)
            .ok_or("This GPU cannot draw to the window.")?;
        let plain_format = config.format.remove_srgb_suffix();
        if surface
            .get_capabilities(&adapter)
            .formats
            .contains(&plain_format)
        {
            config.format = plain_format;
        }
        config.view_formats = vec![config.format.add_srgb_suffix()];
        config.present_mode = wgpu::PresentMode::AutoVsync;

        // The surface isn't configured yet: the size may still be 0, which wgpu
        // rejects. The first `resize` with a real size does it.
        Ok(Self {
            device,
            queue,
            name,
            backend,
            instance,
            window,
            surface,
            config,
            needs_reconfigure: false,
        })
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        // A canvas can be larger than the largest texture the GPU supports.
        let max = self.device.limits().max_texture_dimension_2d;
        self.config.width = size.width.min(max);
        self.config.height = size.height.min(max);
        if self.is_drawable() {
            self.surface.configure(&self.device, &self.config);
        }
    }

    pub fn is_drawable(&self) -> bool {
        self.config.width > 0 && self.config.height > 0
    }

    /// The format of `Frame::scene_view`. Pipelines that draw to it need this.
    pub fn scene_format(&self) -> wgpu::TextureFormat {
        self.config.format.add_srgb_suffix()
    }

    /// The format of `Frame::ui_view`.
    pub fn ui_format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Gets the next image to draw to. `None` means "skip this frame": the
    /// surface was busy, or has just been repaired.
    pub fn begin_frame(&mut self) -> Option<Frame> {
        use wgpu::CurrentSurfaceTexture as Current;

        if std::mem::take(&mut self.needs_reconfigure) {
            self.surface.configure(&self.device, &self.config);
        }

        let texture = match self.surface.get_current_texture() {
            Current::Success(texture) => texture,
            Current::Suboptimal(texture) => {
                // Configuring while an image is in use panics, so do it next frame.
                self.needs_reconfigure = true;
                texture
            }
            Current::Timeout | Current::Occluded => return None,
            Current::Outdated => {
                self.needs_reconfigure = true;
                return None;
            }
            Current::Lost => {
                match self.instance.create_surface(self.window.clone()) {
                    Ok(surface) => self.surface = surface,
                    Err(e) => log::error!("Could not recreate the surface: {e}"),
                }
                self.needs_reconfigure = true;
                return None;
            }
            // wgpu has already reported the details.
            Current::Validation => return None,
        };

        let scene_view = texture.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("scene view"),
            format: Some(self.scene_format()),
            ..Default::default()
        });
        let ui_view = texture.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("ui view"),
            ..Default::default()
        });
        Some(Frame {
            scene_view,
            ui_view,
            texture,
        })
    }

    pub fn present(&self, frame: Frame) {
        self.queue.present(frame.texture);
    }
}
