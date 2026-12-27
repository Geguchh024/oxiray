//! Uploads images to the GPU and generates their mipmaps.
//!
//! Mipmaps are copies of a texture at 1/2, 1/4, 1/8... of its size. A distant
//! surface has many texels per pixel, and picking just one of them makes it
//! flicker when it moves. A smaller copy has the average ready.

use crate::{
    model::{Texture, TextureKind},
    platform::DecodedImage,
};

impl TextureKind {
    /// With an sRGB format the GPU converts to linear whenever a shader reads the
    /// texture, before any averaging. Only colors want that.
    fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::Color => wgpu::TextureFormat::Rgba8UnormSrgb,
            Self::Data | Self::Normal => wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

/// All textures of a model, as layers of only two GPU textures. The normal view uses single
/// layers. The ray tracer can hit any material, so it needs access to all of them at once.
pub struct ModelTextures {
    /// Those of kind `Color`.
    pub colors: wgpu::Texture,
    /// All others.
    pub data: wgpu::Texture,
    /// The kind and the layer of each of `Model::textures`.
    places: Vec<(TextureKind, u32)>,
}

impl ModelTextures {
    /// Where to find a texture in `colors` or `data`. `index` is the one in
    /// `Model::textures`.
    pub fn layer(&self, index: usize) -> u32 {
        self.places[index].1
    }

    /// Shows a single texture.
    pub fn view(&self, index: usize) -> wgpu::TextureView {
        let (kind, layer) = self.places[index];
        let texture = match kind {
            TextureKind::Color => &self.colors,
            TextureKind::Data | TextureKind::Normal => &self.data,
        };
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("model texture"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        })
    }
}

pub struct TextureLoader {
    color_pipeline: wgpu::RenderPipeline,
    data_pipeline: wgpu::RenderPipeline,
    normal_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl TextureLoader {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("mipmap.wgsl"));
        let pipeline = |kind: TextureKind, fragment_entry_point| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("mipmap"),
                // Derive the bind group layout from the shader.
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment_entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(kind.format().into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            color_pipeline: pipeline(TextureKind::Color, "fs_average"),
            data_pipeline: pipeline(TextureKind::Data, "fs_average"),
            normal_pipeline: pipeline(TextureKind::Normal, "fs_normal"),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("mipmap"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        }
    }

    pub fn load(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        images: &[DecodedImage],
        textures: &[Texture],
    ) -> ModelTextures {
        // All layers of a texture have the same size, so use the largest that is needed. A
        // texture can't have 0 layers, so there is always at least one.
        let create = |format: wgpu::TextureFormat| {
            let mut size = (1, 1);
            let mut layers = 0;
            for texture in textures.iter().filter(|t| t.kind.format() == format) {
                let (width, height) = images[texture.image].size();
                size = (size.0.max(width), size.1.max(height));
                layers += 1;
            }
            create_texture(device, size, layers.max(1), format)
        };
        let colors = create(TextureKind::Color.format());
        let data = create(TextureKind::Data.format());

        let mut used_layers = [0, 0];
        let places = textures
            .iter()
            .map(|texture| {
                let (target, used) = match texture.kind {
                    TextureKind::Color => (&colors, &mut used_layers[0]),
                    TextureKind::Data | TextureKind::Normal => (&data, &mut used_layers[1]),
                };
                let layer = *used;
                *used += 1;
                let image = &images[texture.image];
                self.fill_layer(device, queue, target, layer, image, texture.kind);
                (texture.kind, layer)
            })
            .collect();
        ModelTextures {
            colors,
            data,
            places,
        }
    }

    fn fill_layer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::Texture,
        layer: u32,
        image: &DecodedImage,
        kind: TextureKind,
    ) {
        if image.size() == (target.width(), target.height()) {
            image.upload(queue, target, layer);
        } else {
            // Enlarge it to the size of the layer.
            let small = create_texture(device, image.size(), 1, kind.format());
            image.upload(queue, &small, 0);
            let mut encoder = device.create_command_encoder(&Default::default());
            let views = [level_view(&small, 0, 0), level_view(target, layer, 0)];
            self.draw_scaled(device, &mut encoder, &views, kind);
            queue.submit([encoder.finish()]);
        }
        self.generate_mipmaps(device, queue, target, layer, kind);
    }

    /// Fills every level below the first, each from the one above it.
    fn generate_mipmaps(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        layer: u32,
        kind: TextureKind,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mipmaps"),
        });
        for level in 1..texture.mip_level_count() {
            let views = [level - 1, level].map(|level| level_view(texture, layer, level));
            self.draw_scaled(device, &mut encoder, &views, kind);
        }
        queue.submit([encoder.finish()]);
    }

    /// Draws one image into another one of a different size.
    fn draw_scaled(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        [source, target]: &[wgpu::TextureView; 2],
        kind: TextureKind,
    ) {
        let pipeline = match kind {
            TextureKind::Color => &self.color_pipeline,
            TextureKind::Data => &self.data_pipeline,
            TextureKind::Normal => &self.normal_pipeline,
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mipmap"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mipmap"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn level_view(texture: &wgpu::Texture, layer: u32, level: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("mip level"),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: level,
        mip_level_count: Some(1),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

/// A 1x1 texture. It fills in for a missing one, so a single shader fits all
/// materials.
pub fn solid_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pixel: [u8; 4],
    kind: TextureKind,
) -> wgpu::Texture {
    let texture = create_texture(device, (1, 1), 1, kind.format());
    write_pixels(queue, &texture, 0, &pixel);
    texture
}

/// Fills the largest mip level of a layer with RGBA pixels, 4 bytes each.
pub fn write_pixels(queue: &wgpu::Queue, texture: &wgpu::Texture, layer: u32, pixels: &[u8]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            origin: layer_origin(layer),
            ..texture.as_image_copy()
        },
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * texture.width()),
            rows_per_image: None,
        },
        layer_size(texture),
    );
}

/// Where a layer starts when copying.
pub fn layer_origin(layer: u32) -> wgpu::Origin3d {
    wgpu::Origin3d {
        z: layer,
        ..wgpu::Origin3d::ZERO
    }
}

/// The size of a single layer.
pub fn layer_size(texture: &wgpu::Texture) -> wgpu::Extent3d {
    wgpu::Extent3d {
        depth_or_array_layers: 1,
        ..texture.size()
    }
}

fn create_texture(
    device: &wgpu::Device,
    (width, height): (u32, u32),
    layers: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: layers,
    };
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("model texture"),
        size,
        mip_level_count: size.max_mips(wgpu::TextureDimension::D2),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        // RENDER_ATTACHMENT because mipmaps are drawn, and because browsers require
        // it for copying images. COPY_SRC lets the tests read the result.
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{read_buffer, test_device};

    /// Uploads a 2x2 image and returns the single pixel of its last mip level.
    fn averaged(pixels: [[u8; 4]; 4], kind: TextureKind) -> [u8; 4] {
        let (device, queue) = test_device();
        let texture = create_texture(&device, (2, 2), 1, kind.format());
        assert_eq!(texture.mip_level_count(), 2);
        write_pixels(&queue, &texture, 0, pixels.as_flattened());
        TextureLoader::new(&device).generate_mipmaps(&device, &queue, &texture, 0, kind);
        read_pixel(&device, &queue, &texture, 1, wgpu::Origin3d::ZERO)
    }

    /// The z of `origin` is the layer.
    fn read_pixel(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        mip_level: u32,
        origin: wgpu::Origin3d,
    ) -> [u8; 4] {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                mip_level,
                origin,
                ..texture.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: Default::default(),
            },
            wgpu::Extent3d::default(),
        );
        queue.submit([encoder.finish()]);
        read_buffer(device, queue, &buffer).try_into().unwrap()
    }

    fn assert_near(actual: [u8; 4], expected: [u8; 4]) {
        let close = actual.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1);
        assert!(close, "{actual:?} should be {expected:?}");
    }

    const BLACK: [u8; 4] = [0, 0, 0, 255];
    const WHITE: [u8; 4] = [255; 4];

    /// Textures of different sizes and kinds, some of them made from the same image.
    #[test]
    fn every_texture_gets_its_own_layer() {
        let image = |size, pixel: fn(u32) -> [u8; 4]| {
            DecodedImage(image::RgbaImage::from_fn(size, size, |x, _| {
                image::Rgba(pixel(x))
            }))
        };
        const RED: [u8; 4] = [255, 0, 0, 255];
        let images = [
            image(8, |_| RED),
            image(2, |x| if x == 0 { BLACK } else { WHITE }),
        ];
        let textures = [
            (0, TextureKind::Color),
            (1, TextureKind::Data),
            (1, TextureKind::Color),
        ]
        .map(|(image, kind)| Texture { image, kind });

        let (device, queue) = test_device();
        let loaded = TextureLoader::new(&device).load(&device, &queue, &images, &textures);
        assert_eq!([0, 1, 2].map(|i| loaded.layer(i)), [0, 0, 1]);
        assert_eq!(loaded.colors.size().depth_or_array_layers, 2);
        assert_eq!(loaded.colors.width(), 8);
        assert_eq!(loaded.data.width(), 2);
        let pixel = |texture, level, x, z| {
            read_pixel(
                &device,
                &queue,
                texture,
                level,
                wgpu::Origin3d { x, y: 0, z },
            )
        };
        assert_near(pixel(&loaded.colors, 0, 7, 0), RED);
        assert_near(pixel(&loaded.colors, 3, 0, 0), RED);
        // Enlarged from 2 to 8 pixels, and averaged as light in the smallest copy.
        assert_near(pixel(&loaded.colors, 0, 0, 1), BLACK);
        assert_near(pixel(&loaded.colors, 0, 7, 1), WHITE);
        assert_near(pixel(&loaded.colors, 3, 0, 1), [188, 188, 188, 255]);
        assert_near(pixel(&loaded.data, 1, 0, 0), [128, 128, 128, 255]);
    }

    #[test]
    fn colors_are_averaged_as_light() {
        // Half the light of white is 188 in sRGB, not 128.
        let result = averaged([BLACK, WHITE, WHITE, BLACK], TextureKind::Color);
        assert_near(result, [188, 188, 188, 255]);
    }

    #[test]
    fn data_is_averaged_as_plain_numbers() {
        let result = averaged([BLACK, WHITE, WHITE, BLACK], TextureKind::Data);
        assert_near(result, [128, 128, 128, 255]);
    }

    #[test]
    fn averaged_normals_keep_their_length() {
        // Half point along x, half along z. The average direction is (0.71, 0, 0.71).
        let x = [255, 128, 128, 255];
        let z = [128, 128, 255, 255];
        let result = averaged([x, z, z, x], TextureKind::Normal);
        assert_near(result, [218, 128, 218, 255]);
    }
}
