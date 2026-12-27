//! The window and its events. Decides *when* to draw, not *what*.

use std::sync::Arc;

use glam::Vec3;
use web_time::Instant;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalPosition,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoopProxy},
    window::{Window, WindowId},
};

use crate::{
    assets,
    camera::OrbitCamera,
    gpu::Gpu,
    gpu_timer::GpuTimer,
    island,
    model::Model,
    platform,
    renderer::{Renderer, Scene},
    ui::Ui,
};

const MODEL_PATH: &str = "assets/WaterBottle.glb";

/// Messages sent to the event loop from outside it.
pub enum UserEvent {
    /// GPU setup finished. The error is text meant for the user.
    GpuReady(Result<Gpu, String>),
    ModelLoaded(Result<Model, String>),
}

pub struct App {
    proxy: EventLoopProxy<UserEvent>,
    window: Option<Arc<Window>>,
    /// `None` until the async GPU setup has finished.
    graphics: Option<Graphics>,
    camera: OrbitCamera,
    /// What stands on the lawn. `None` until it has been loaded.
    lawn_model: Option<Model>,
    start: Instant,
    cursor: PhysicalPosition<f64>,
    /// Whether the left mouse button is held down.
    dragging: bool,
}

struct Graphics {
    gpu: Gpu,
    /// `None` if this GPU or browser can't measure time.
    timer: Option<GpuTimer>,
    renderer: Renderer,
    ui: Ui,
}

impl App {
    pub fn new(proxy: EventLoopProxy<UserEvent>) -> Self {
        Self {
            proxy,
            window: None,
            graphics: None,
            // Replaced as soon as the size of the model is known.
            camera: camera_for(Scene::Lawn, None),
            lawn_model: None,
            start: Instant::now(),
            cursor: PhysicalPosition::default(),
            dragging: false,
        }
    }
}

impl ApplicationHandler<UserEvent> for App {
    /// winit only allows creating windows from here on, not in `main`.
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let window = match event_loop.create_window(platform::window_attributes()) {
            Ok(window) => Arc::new(window),
            Err(e) => {
                platform::show_fatal_error(&format!("Could not create a window: {e}"));
                event_loop.exit();
                return;
            }
        };
        self.window = Some(window.clone());

        // The future can't borrow `self` because in the browser it outlives this
        // call. It reports back through the proxy instead, on both platforms.
        let display = event_loop.owned_display_handle();
        let proxy = self.proxy.clone();
        platform::spawn(async move {
            let result = Gpu::new(window, display).await;
            // This only fails if the event loop has already closed.
            let _ = proxy.send_event(UserEvent::GpuReady(result));
        });
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::GpuReady(Ok(mut gpu)) => {
                let Some(window) = &self.window else { return };
                // The window may have been resized while setup was running.
                gpu.resize(window.inner_size());
                let renderer = Renderer::new(&gpu);
                let ui = Ui::new(&gpu, window);
                self.graphics = Some(Graphics {
                    timer: GpuTimer::new(&gpu.device, &gpu.queue),
                    gpu,
                    renderer,
                    ui,
                });
                window.request_redraw();

                // Started only now, so the renderer is sure to exist when the
                // model arrives. Until then the window shows the background.
                let proxy = self.proxy.clone();
                platform::spawn(async move {
                    let result = assets::load_model(MODEL_PATH).await;
                    let _ = proxy.send_event(UserEvent::ModelLoaded(result));
                });
            }
            UserEvent::ModelLoaded(Ok(mut model)) => {
                let Some(graphics) = &mut self.graphics else {
                    return;
                };
                model.stand_on_ground();
                // It may arrive while the island is shown. Then it is only kept for later.
                if graphics.renderer.scene() == Scene::Lawn {
                    graphics.renderer.set_model(&graphics.gpu, &model);
                    self.camera = camera_for(Scene::Lawn, Some(&model));
                }
                self.lawn_model = Some(model);
            }
            UserEvent::GpuReady(Err(message)) | UserEvent::ModelLoaded(Err(message)) => {
                platform::show_fatal_error(&message);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            event_loop.exit();
            return;
        }
        let (Some(window), Some(graphics)) = (&self.window, &mut self.graphics) else {
            return;
        };
        graphics.ui.on_window_event(window, &event);

        match event {
            // Sizes are in physical pixels, so high-DPI needs no extra work. A
            // DPI change is always followed by one of these events.
            WindowEvent::Resized(size) => {
                graphics.gpu.resize(size);
                window.request_redraw();
            }
            WindowEvent::Occluded(false) => window.request_redraw(),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                let pressed =
                    state == ElementState::Pressed && !graphics.ui.is_at(window, self.cursor);
                // Dragging the fire moves it, and dragging anywhere else turns the camera.
                let campfire = &mut graphics.renderer.campfire;
                campfire.release();
                let on_fire = pressed && graphics.ui.settings.scene == Scene::Island && {
                    let direction = direction_at(window, &self.camera, self.cursor);
                    campfire.grab(self.camera.position(), direction)
                };
                self.dragging = pressed && !on_fire;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging {
                    // Relative to the window height, so a drag turns the model by
                    // the same amount at any window size or DPI.
                    let height = window.inner_size().height.max(1) as f64;
                    let right = (position.x - self.cursor.x) / height;
                    let down = (position.y - self.cursor.y) / height;
                    self.camera.drag(right as f32, down as f32);
                }
                self.cursor = position;
                let campfire = &mut graphics.renderer.campfire;
                if campfire.is_grabbed() {
                    let direction = direction_at(window, &self.camera, position);
                    campfire.drag(self.camera.position(), direction);
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !graphics.ui.is_at(window, self.cursor) => {
                self.camera.zoom(match delta {
                    // Native mouse wheels count notches. Browsers and touchpads report
                    // pixels, where one notch is about 100 before DPI scaling.
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pixels) => {
                        (pixels.y / window.scale_factor() / 100.0) as f32
                    }
                })
            }
            WindowEvent::RedrawRequested => {
                // At size 0 (minimized, or a canvas without layout yet) the loop
                // stops here. The next `Resized` starts it again.
                if !graphics.gpu.is_drawable() {
                    return;
                }
                let scene = graphics.ui.settings.scene;
                if graphics.renderer.scene() != scene {
                    let island = (scene == Scene::Island).then(island::model);
                    let model = island.as_ref().or(self.lawn_model.as_ref());
                    graphics.renderer.set_scene(&graphics.gpu, scene, model);
                    self.camera = camera_for(scene, model);
                }
                if let Some(frame) = graphics.gpu.begin_frame() {
                    // An `f32` gets too coarse for smooth motion after many hours,
                    // so start over every hour. The grass jumps once when it does.
                    let time = (self.start.elapsed().as_secs_f64() % 3600.0) as f32;
                    graphics.renderer.render(
                        &graphics.gpu,
                        &frame,
                        &self.camera,
                        time,
                        graphics.timer.as_ref(),
                        graphics.ui.settings,
                    );
                    graphics.ui.render(
                        &graphics.gpu,
                        &frame,
                        window,
                        graphics.timer.as_mut(),
                        (
                            graphics.renderer.visible_blades(),
                            graphics.renderer.blade_count(),
                        ),
                    );
                    if let Some(timer) = &mut graphics.timer {
                        timer.end_frame(&graphics.gpu.device, &graphics.gpu.queue);
                    }
                    window.pre_present_notify();
                    graphics.gpu.present(frame);
                }
                // Draw continuously; vsync sets the pace.
                window.request_redraw();
            }
            _ => {}
        }
    }
}

/// Where the camera starts. `model` is what stands in the scene, if it is known already.
fn camera_for(scene: Scene, model: Option<&Model>) -> OrbitCamera {
    match (scene, model) {
        (Scene::Island, _) => {
            // The palms may stick out at the top, or everything else would be tiny.
            OrbitCamera::framing(Vec3::new(-0.95, 0.0, -0.95), Vec3::new(0.95, 0.9, 0.95))
                .looking_from(0.45, 0.24)
        }
        (Scene::Lawn, Some(model)) => {
            let (min, max) = model.bounds();
            OrbitCamera::framing(min, max)
        }
        // Until the model is loaded, look at a small part of the lawn.
        (Scene::Lawn, None) => {
            OrbitCamera::framing(Vec3::new(-0.1, 0.0, -0.1), Vec3::new(0.1, 0.2, 0.1))
        }
    }
}

/// The direction from the camera through the mouse.
fn direction_at(window: &Window, camera: &OrbitCamera, cursor: PhysicalPosition<f64>) -> Vec3 {
    let size = window.inner_size();
    let (width, height) = (size.width.max(1) as f32, size.height.max(1) as f32);
    camera.direction_through(
        width / height,
        cursor.x as f32 / width,
        cursor.y as f32 / height,
    )
}
