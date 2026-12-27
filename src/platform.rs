//! The few places where native and browser builds must behave differently.
//! Both halves expose the same functions, so callers need no `cfg` of their own.

pub use imp::*;

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use winit::{event_loop::EventLoop, window::WindowAttributes};

    use crate::app::{App, UserEvent};

    pub fn init_logging() {
        // Override with e.g. `$env:RUST_LOG = "debug"`.
        let default = env_logger::Env::default().default_filter_or("warn,oxiray=info");
        env_logger::Builder::from_env(default).init();
    }

    pub fn run(event_loop: EventLoop<UserEvent>, mut app: App) {
        event_loop.run_app(&mut app).expect("event loop failed");
    }

    /// Blocking is fine here: a desktop thread may wait for the GPU.
    pub fn spawn(future: impl Future<Output = ()> + 'static) {
        pollster::block_on(future);
    }

    pub fn window_attributes() -> WindowAttributes {
        WindowAttributes::default()
            .with_title("Oxiray")
            .with_inner_size(winit::dpi::LogicalSize::new(1280, 720))
    }

    /// Not really async, but it has the same signature as the browser version.
    pub async fn read_file(path: &str) -> Result<Vec<u8>, String> {
        std::fs::read(path).map_err(|e| format!("Could not read {path}: {e}"))
    }

    pub struct DecodedImage(pub image::RgbaImage);

    /// `_mime_type` is only needed in the browser; here the format is detected.
    pub async fn decode_image(bytes: &[u8], _mime_type: &str) -> Result<DecodedImage, String> {
        let image = image::load_from_memory(bytes).map_err(|e| e.to_string())?;
        Ok(DecodedImage(image.into_rgba8()))
    }

    impl DecodedImage {
        pub fn size(&self) -> (u32, u32) {
            self.0.dimensions()
        }

        /// Copies the pixels to the largest mip level of one layer of `texture`, which must
        /// have the same size.
        pub fn upload(&self, queue: &wgpu::Queue, texture: &wgpu::Texture, layer: u32) {
            crate::texture::write_pixels(queue, texture, layer, &self.0);
        }
    }

    pub fn gpu_name(device: &wgpu::Device) -> String {
        device.adapter_info().name
    }

    /// Ends the program with a failure code, so scripts can tell it went wrong.
    pub fn show_fatal_error(message: &str) {
        log::error!("{message}");
        std::process::exit(1);
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use wasm_bindgen::{JsCast, JsValue};
    use wasm_bindgen_futures::JsFuture;
    use winit::{
        event_loop::EventLoop,
        platform::web::{EventLoopExtWebSys, WindowAttributesExtWebSys},
        window::WindowAttributes,
    };

    use crate::app::{App, UserEvent};

    pub fn init_logging() {
        // A panic in wasm is just "unreachable executed" by default. Print the
        // real message to the console and show it on the page.
        std::panic::set_hook(Box::new(|info| {
            console_error_panic_hook::hook(info);
            show_error_on_page(&info.to_string());
        }));
        console_log::init_with_level(log::Level::Info).expect("logger was already set");
    }

    /// `run_app` never returns, which the browser can't support: JavaScript has
    /// to get control back after every event. `spawn_app` registers the event
    /// handlers and returns immediately.
    pub fn run(event_loop: EventLoop<UserEvent>, app: App) {
        event_loop.spawn_app(app);
    }

    /// The browser's main thread must never block, so this only queues the
    /// future. It makes progress whenever the browser is idle.
    pub fn spawn(future: impl Future<Output = ()> + 'static) {
        wasm_bindgen_futures::spawn_local(future);
    }

    /// Uses the canvas from index.html. No size is set on purpose: that would
    /// write fixed inline styles and break the CSS layout.
    pub fn window_attributes() -> WindowAttributes {
        let canvas = element("canvas")
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("index.html must contain <canvas id=\"canvas\">");
        WindowAttributes::default().with_canvas(Some(canvas))
    }

    /// The browser has no file system, so this downloads the file instead.
    pub async fn read_file(path: &str) -> Result<Vec<u8>, String> {
        let failed = |e| format!("Could not download {path}: {}", error_message(e));

        let window = web_sys::window().ok_or("no browser window")?;
        let response: web_sys::Response = JsFuture::from(window.fetch_with_str(path))
            .await
            .map_err(failed)?
            .unchecked_into();
        // `fetch` only fails if there is no answer at all, so a 404 ends up here.
        if !response.ok() {
            let status = response.status();
            return Err(format!("Could not download {path}: HTTP {status}"));
        }
        let buffer = JsFuture::from(response.array_buffer().map_err(failed)?)
            .await
            .map_err(failed)?;
        Ok(js_sys::Uint8Array::new(&buffer).to_vec())
    }

    /// Browsers hide the exact model to make tracking people harder. They only give
    /// the maker and generation, such as "nvidia lovelace", which wgpu leaves out.
    pub fn gpu_name(device: &wgpu::Device) -> String {
        let name = device.as_webgpu().map(|device| {
            let info = device.adapter_info();
            format!("{} {}", info.vendor(), info.architecture())
        });
        match name.as_deref().map(str::trim) {
            None | Some("") => "hidden by the browser".into(),
            Some(name) => name.into(),
        }
    }

    pub struct DecodedImage(web_sys::ImageBitmap);

    /// Uses the browser's own decoder. It is faster than one compiled to wasm, and
    /// it works in the background instead of freezing the page.
    pub async fn decode_image(bytes: &[u8], mime_type: &str) -> Result<DecodedImage, String> {
        let decode = async || -> Result<web_sys::ImageBitmap, JsValue> {
            let blob_options = web_sys::BlobPropertyBag::new();
            blob_options.set_type(mime_type);
            let parts = js_sys::Array::of1(&js_sys::Uint8Array::from(bytes));
            let blob =
                web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &blob_options)?;

            // Browsers prepare images for display by default. We need the numbers
            // exactly as stored, or normal and roughness maps would be wrong.
            let options = web_sys::ImageBitmapOptions::new();
            options.set_color_space_conversion(web_sys::ColorSpaceConversion::None);
            options.set_premultiply_alpha(web_sys::PremultiplyAlpha::None);

            let window = web_sys::window().ok_or("no browser window")?;
            let promise =
                window.create_image_bitmap_with_blob_and_image_bitmap_options(&blob, &options)?;
            Ok(JsFuture::from(promise).await?.unchecked_into())
        };
        decode().await.map(DecodedImage).map_err(error_message)
    }

    impl DecodedImage {
        pub fn size(&self) -> (u32, u32) {
            (self.0.width(), self.0.height())
        }

        /// Copies the pixels to the largest mip level of one layer of `texture`, which must
        /// have the same size.
        pub fn upload(&self, queue: &wgpu::Queue, texture: &wgpu::Texture, layer: u32) {
            queue.copy_external_image_to_texture(
                &wgpu::CopyExternalImageSourceInfo {
                    source: wgpu::ExternalImageSource::ImageBitmap(self.0.clone()),
                    origin: wgpu::Origin2d::ZERO,
                    flip_y: false,
                },
                wgpu::CopyExternalImageDestInfo {
                    texture,
                    mip_level: 0,
                    origin: crate::texture::layer_origin(layer),
                    aspect: wgpu::TextureAspect::All,
                    color_space: wgpu::PredefinedColorSpace::Srgb,
                    premultiplied_alpha: false,
                },
                crate::texture::layer_size(texture),
            );
        }
    }

    impl Drop for DecodedImage {
        /// Frees the pixels now. JavaScript's garbage collector doesn't know how
        /// big they are, so it may keep them for a long time.
        fn drop(&mut self) {
            self.0.close();
        }
    }

    pub fn show_fatal_error(message: &str) {
        log::error!("{message}");
        show_error_on_page(message);
    }

    /// JavaScript can throw anything, but in practice it is an `Error`. Its debug
    /// output includes a stack trace, so take only the message.
    fn error_message(error: JsValue) -> String {
        error
            .dyn_ref::<js_sys::Error>()
            .map(|e| String::from(e.message()))
            .or_else(|| error.as_string())
            .unwrap_or_else(|| "unknown error".into())
    }

    fn show_error_on_page(message: &str) {
        if let (Some(panel), Some(text)) = (element("error"), element("error-message")) {
            text.set_text_content(Some(message));
            let _ = panel.remove_attribute("hidden");
        }
    }

    fn element(id: &str) -> Option<web_sys::Element> {
        web_sys::window()?.document()?.get_element_by_id(id)
    }
}
