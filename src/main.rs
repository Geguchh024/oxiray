//! Entry point. The same `main` runs natively and in the browser; everything
//! that differs between the two lives in `platform.rs`.

mod app;
mod assets;
mod bent_grass;
mod bvh;
mod camera;
mod campfire;
mod debug_view;
mod gpu;
mod gpu_timer;
mod grass;
mod grass_culling;
mod grass_tree;
mod ground;
mod island;
mod model;
mod pipeline;
mod platform;
mod prepass;
mod ray_scene;
mod ray_tracer;
mod readback;
mod renderer;
mod shadow;
mod shapes;
mod sun_rays;
mod texture;
mod ui;

use winit::event_loop::EventLoop;

fn main() {
    platform::init_logging();

    // `with_user_event` lets the async GPU setup send its result back to the
    // event loop as a message.
    let event_loop = EventLoop::with_user_event()
        .build()
        .expect("failed to create the event loop");
    let app = app::App::new(event_loop.create_proxy());
    platform::run(event_loop, app);
}
