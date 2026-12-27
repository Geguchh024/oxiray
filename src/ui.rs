//! The debug overlay, drawn with egui on top of the finished scene.

use std::time::Duration;

use web_time::Instant;
use winit::{dpi::PhysicalPosition, event::WindowEvent, window::Window};

use crate::{
    gpu::{Frame, Gpu},
    gpu_timer::{GpuTimer, PASSES, Pass},
    renderer::{Scene, Settings, Shadows, View},
};

pub struct Ui {
    /// Turns window events into egui input.
    state: egui_winit::State,
    /// Draws egui's triangles.
    renderer: egui_wgpu::Renderer,
    timer: FrameTimer,
    /// How long the GPU worked on each `Pass`, as text.
    gpu_times: [String; PASSES],
    /// What the user wants to see.
    pub settings: Settings,
}

impl Ui {
    pub fn new(gpu: &Gpu, window: &Window) -> Self {
        let context = egui::Context::default();
        context.set_theme(egui::Theme::Dark);
        // Ctrl and +/- already zoom the whole page in a browser.
        context.options_mut(|options| options.zoom_with_keyboard = false);
        // Dragging the text should move the overlay, not select the text.
        context.all_styles_mut(|style| style.interaction.selectable_labels = false);

        Self {
            state: egui_winit::State::new(
                context,
                egui::ViewportId::ROOT,
                window,
                Some(window.scale_factor() as f32),
                None,
                Some(gpu.device.limits().max_texture_dimension_2d as usize),
            ),
            renderer: egui_wgpu::Renderer::new(&gpu.device, gpu.ui_format(), Default::default()),
            timer: FrameTimer::new(Instant::now()),
            gpu_times: std::array::from_fn(|_| "...".into()),
            settings: Settings {
                scene: Scene::Lawn,
                view: View::Scene,
                shadows: Shadows::Map,
            },
        }
    }

    pub fn on_window_event(&mut self, window: &Window, event: &WindowEvent) {
        // The result says whether egui wants the event, but it is based on where the
        // mouse was in the last frame. Use `is_at` instead.
        let _ = self.state.on_window_event(window, event);
    }

    /// Whether the overlay is at this position, so the camera should ignore clicks
    /// and scrolling there.
    pub fn is_at(&self, window: &Window, position: PhysicalPosition<f64>) -> bool {
        let context = self.state.egui_ctx();
        let scale = egui_winit::pixels_per_point(context, window);
        let position = egui::pos2(position.x as f32, position.y as f32) / scale;
        // The background layer always covers the whole window.
        context
            .layer_id_at(position)
            .is_some_and(|layer| layer.order != egui::Order::Background)
    }

    /// Draws on top of what is already in `frame`. Call this once per frame, as it
    /// also counts the frames. `blades` says how many blades of grass were drawn, and how many there
    /// are.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        frame: &Frame,
        window: &Window,
        mut gpu_timer: Option<&mut GpuTimer>,
        blades: (Option<u32>, usize),
    ) {
        if self.timer.tick(Instant::now()) {
            match &mut gpu_timer {
                Some(gpu_timer) => {
                    // Keep the old numbers if there are no new ones.
                    if let Some(times) = gpu_timer.take_average() {
                        self.gpu_times = times.map(|time| format!("{time:.2} ms"));
                    }
                }
                None => self.gpu_times = std::array::from_fn(|_| "not available".into()),
            }
        }

        // egui keeps no widgets between frames: the whole overlay is described
        // again every time, and egui turns it into triangles.
        let input = self.state.take_egui_input(window);
        let context = self.state.egui_ctx().clone();
        let mut output = context.run_ui(input, |ui| self.overlay(ui.ctx(), gpu, blades));
        // For example, a different mouse cursor.
        self.state
            .handle_platform_output(window, output.platform_output);
        let triangles = context.tessellate(output.shapes, output.pixels_per_point);

        let (width, height) = frame.size();
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: output.pixels_per_point,
        };
        // Mostly the font: letters are added to a texture when first used.
        for (id, changes) in output.textures_delta.set.drain() {
            for change in changes {
                self.renderer
                    .update_texture(&gpu.device, &gpu.queue, id, &change);
            }
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("overlay"),
            });
        let extra_commands = self.renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &triangles,
            &screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame.ui_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load, // keep the scene
                        store: wgpu::StoreOp::Store,
                    },
                })],
                timestamp_writes: gpu_timer
                    .as_ref()
                    .map(|timer| timer.measure_render(Pass::Overlay)),
                ..Default::default()
            });
            // egui asks for a pass that doesn't borrow the encoder.
            self.renderer
                .render(&mut pass.forget_lifetime(), &triangles, &screen);
        }
        gpu.queue
            .submit(extra_commands.into_iter().chain([encoder.finish()]));

        for id in output.textures_delta.free.drain() {
            self.renderer.free_texture(&id);
        }
    }

    /// What the overlay shows.
    fn overlay(
        &mut self,
        context: &egui::Context,
        gpu: &Gpu,
        (visible_blades, all_blades): (Option<u32>, usize),
    ) {
        let frame_time = self.timer.average.as_secs_f64();
        egui::Window::new("Debug")
            .default_pos([12.0, 12.0])
            .resizable(false)
            .show(context, |ui| {
                egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
                    let mut row = |name: &str, value: String| {
                        ui.label(name);
                        ui.monospace(value);
                        ui.end_row();
                    };
                    // Zero until the first average is ready.
                    if frame_time > 0.0 {
                        row("FPS", format!("{:.0}", 1.0 / frame_time));
                        row("Frame time", format!("{:.2} ms", frame_time * 1000.0));
                    } else {
                        row("FPS", "...".into());
                        row("Frame time", "...".into());
                    }
                    let [culling, shadows, prepass, rays, scene, overlay] = &self.gpu_times;
                    row("GPU culling", culling.clone());
                    row("GPU shadows", shadows.clone());
                    row("GPU prepass", prepass.clone());
                    row("GPU rays", rays.clone());
                    row("GPU scene", scene.clone());
                    row("GPU overlay", overlay.clone());
                    row(
                        "Blades drawn",
                        visible_blades
                            .map_or("...".into(), |count| format!("{count} of {all_blades}")),
                    );
                    row("GPU", gpu.name.clone());
                    row("Backend", gpu.backend.to_string());
                });
                let possible_shadows = self.settings.possible_shadows();
                let mut used_shadows = self.settings.used_shadows();
                let Settings {
                    scene,
                    view,
                    shadows,
                } = &mut self.settings;
                egui::ComboBox::from_label("Scene")
                    .selected_text(scene.name())
                    .show_ui(ui, |ui| {
                        for choice in Scene::ALL {
                            ui.selectable_value(scene, choice, choice.name());
                        }
                    });
                egui::ComboBox::from_label("View")
                    .selected_text(view.name())
                    .show_ui(ui, |ui| {
                        for choice in View::ALL {
                            ui.selectable_value(view, choice, choice.name());
                        }
                    });
                // The other views don't use this.
                ui.add_enabled_ui(*view == View::Scene, |ui| {
                    egui::ComboBox::from_label("Shadows")
                        .selected_text(used_shadows.name())
                        .show_ui(ui, |ui| {
                            for &choice in possible_shadows {
                                let name = choice.name();
                                if ui
                                    .selectable_value(&mut used_shadows, choice, name)
                                    .clicked()
                                {
                                    *shadows = choice;
                                }
                            }
                        });
                });
                if *scene == Scene::Island {
                    ui.label("Drag the fire with the mouse!");
                }
            });
    }
}

/// Measures the time from one frame to the next. With vsync this includes waiting
/// for the screen, so it says little about how hard the GPU is working.
struct FrameTimer {
    /// Average of the last finished period.
    average: Duration,
    period_start: Instant,
    frames: u32,
}

impl FrameTimer {
    /// Single frames vary too quickly to read, so show an average.
    const PERIOD: Duration = Duration::from_millis(500);

    fn new(now: Instant) -> Self {
        Self {
            average: Duration::ZERO,
            period_start: now,
            frames: 0,
        }
    }

    /// Call once per frame. Returns whether there is a new average.
    fn tick(&mut self, now: Instant) -> bool {
        self.frames += 1;
        let elapsed = now - self.period_start;
        let finished = elapsed >= Self::PERIOD;
        if finished {
            self.average = elapsed / self.frames;
            self.period_start = now;
            self.frames = 0;
        }
        finished
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_time_is_the_average_of_the_last_period() {
        let mut now = Instant::now();
        let mut timer = FrameTimer::new(now);
        let mut run = |frames: u32, frame_time: u64| {
            for _ in 0..frames {
                now += Duration::from_millis(frame_time);
                timer.tick(now);
            }
            timer.average.as_millis()
        };
        assert_eq!(run(49, 10), 0); // 490 ms: no average yet
        assert_eq!(run(1, 10), 10);
        assert_eq!(run(25, 20), 20); // older frames don't count any more
        assert_eq!(run(1, 2000), 2000); // slower than one update per period
    }
}
