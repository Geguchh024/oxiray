//! Decides what a frame contains and records the GPU commands for it.

use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use crate::{
    camera::OrbitCamera,
    campfire::Campfire,
    debug_view::DebugView,
    gpu::{Frame, Gpu},
    gpu_timer::{GpuTimer, Pass},
    grass::{BLADE_COUNT, Grass, scatter_blades},
    ground::Ground,
    island::{self, Island},
    model::{Material, MaterialFactors, Mesh, Model, TextureKind, Vertex},
    pipeline::{DEPTH_FORMAT, SAMPLES, ScenePipeline},
    prepass::Prepass,
    ray_scene::RayScene,
    ray_tracer::RayTracer,
    shadow::{self, ShadowMap},
    sun_rays::SunRays,
    texture::{ModelTextures, TextureLoader, solid_texture},
};

/// Linear RGB. The GPU converts it to sRGB (89, 124, 149), or #597C95, when it
/// writes the pixel. A color picker should show that value on every platform.
pub const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.1,
    g: 0.2,
    b: 0.3,
    a: 1.0,
};

/// Where the sun is, seen from the scene.
const TO_LIGHT: Vec3 = Vec3::new(0.5, 1.0, 0.8);
/// How large the sun looks: the radius of its disk if it was 1 m away. This is the real size. Larger
/// makes shadows from rays softer. The shadow map ignores it.
pub const SUN_RADIUS: f32 = 0.00465;
/// Linear RGB. A white, matte surface facing the light reflects 1/pi of it, so a
/// value of pi would make that surface exactly white.
const LIGHT_COLOR: Vec3 = Vec3::new(3.0, 2.9, 2.7);
/// Light from the surroundings: bluish from above, brownish from below.
const SKY_COLOR: Vec3 = Vec3::new(0.45, 0.55, 0.7);
const GROUND_COLOR: Vec3 = Vec3::new(0.12, 0.1, 0.08);
/// The same at night, when only the moon and the stars shine.
const NIGHT_SKY_COLOR: Vec3 = Vec3::new(0.022, 0.034, 0.066);
const NIGHT_GROUND_COLOR: Vec3 = Vec3::new(0.012, 0.012, 0.014);

/// The place to show.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scene {
    /// A model on a lawn, in the sun.
    Lawn,
    /// An island at night, lit by a campfire.
    Island,
}

impl Scene {
    pub const ALL: [Scene; 2] = [Scene::Lawn, Scene::Island];

    /// For the user.
    pub fn name(self) -> &'static str {
        match self {
            Scene::Lawn => "Lawn in the sun",
            Scene::Island => "Island at night",
        }
    }
}

/// What to show on the screen.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum View {
    /// The normal way of drawing: triangle by triangle.
    Scene,
    /// What the ray tracer sees.
    RayTraced,
    /// How far away everything is, from the prepass.
    Depth,
    /// Which way everything faces, from the prepass.
    Normals,
}

impl View {
    pub const ALL: [View; 4] = [View::Scene, View::RayTraced, View::Depth, View::Normals];

    /// For the user.
    pub fn name(self) -> &'static str {
        match self {
            View::Scene => "Normal",
            View::RayTraced => "Ray traced",
            View::Depth => "Depth",
            View::Normals => "Surface directions",
        }
    }
}

/// Where the shadows in the normal view come from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Shadows {
    /// An image of the scene from the direction of the sun.
    Map,
    /// One ray to the sun for every 2x2 pixels.
    HalfRays,
    /// One ray to the sun for each pixel.
    FullRays,
}

impl Shadows {
    pub const ALL: [Shadows; 3] = [Shadows::Map, Shadows::HalfRays, Shadows::FullRays];

    /// For the user.
    pub fn name(self) -> &'static str {
        match self {
            Shadows::Map => "Shadow map",
            Shadows::HalfRays => "Rays, half resolution",
            Shadows::FullRays => "Rays, full resolution",
        }
    }

    /// How many pixels the rays are apart. 0 if there are none.
    fn ray_spacing(self) -> u32 {
        match self {
            Shadows::Map => 0,
            Shadows::HalfRays => 2,
            Shadows::FullRays => 1,
        }
    }
}

/// What the user can choose.
#[derive(Clone, Copy)]
pub struct Settings {
    pub scene: Scene,
    pub view: View,
    pub shadows: Shadows,
}

impl Settings {
    /// What there is to choose from in this scene. The shadow map only works for the sun, whose
    /// rays are all parallel. Those of a campfire go in all directions.
    pub fn possible_shadows(&self) -> &'static [Shadows] {
        match self.scene {
            Scene::Lawn => &Shadows::ALL,
            Scene::Island => &[Shadows::HalfRays, Shadows::FullRays],
        }
    }

    /// The choice of the user, or the first one if that isn't possible here.
    pub fn used_shadows(&self) -> Shadows {
        let possible = self.possible_shadows();
        if possible.contains(&self.shadows) {
            self.shadows
        } else {
            possible[0]
        }
    }
}

/// Data shared by everything in a frame. Must match `Frame` in frame.wgsl, where the
/// `Vec4`s are explained.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameUniform {
    pub view_projection: Mat4,
    pub inverse_view_projection: Mat4,
    pub camera_position: Vec4,
    pub to_light: Vec4,
    pub light_color: Vec4,
    pub sky_color: Vec4,
    pub ground_color: Vec4,
    pub sun_projection: Mat4,
    pub previous_view_projection: Mat4,
    /// Seconds since the start.
    pub time: f32,
    pub previous_time: f32,
    /// See `Shadows::ray_spacing`.
    pub ray_spacing: u32,
    /// Counts the frames. WGSL rounds the size of a struct with a matrix up to a multiple of 16,
    /// so after adding something here, fill it up.
    pub number: u32,
    pub fire: Vec4,
    pub previous_fire: Vec4,
}

/// Data for one copy of a mesh. Drawing 100,000 copies takes one draw call with
/// 100,000 of these in the instance buffer.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    /// Mesh space to world space.
    model: Mat4,
}

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4];

/// Starts at 8 to leave room for more vertex attributes.
const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![8 => Float32x4, 9 => Float32x4, 10 => Float32x4, 11 => Float32x4];

/// How the buffers of a mesh are laid out.
pub const MESH_BUFFERS: [Option<wgpu::VertexBufferLayout>; 2] = [
    // Slot 0 advances once per vertex...
    Some(wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRIBUTES,
    }),
    // ...and slot 1 once per copy of the mesh.
    Some(wgpu::VertexBufferLayout {
        array_stride: size_of::<Instance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    }),
];

pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    frame_buffer: wgpu::Buffer,
    frame_layout: wgpu::BindGroupLayout,
    frame_bind_group: wgpu::BindGroup,
    /// What the scene is drawn to, before it is averaged into the final image.
    color: wgpu::Texture,
    depth: wgpu::Texture,
    shadow_map: ShadowMap,
    /// Height of the model above the ground, in meters.
    model_height: f32,
    texture_loader: TextureLoader,
    material_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Stand-ins for textures a material doesn't have. White leaves the factor it
    /// is multiplied by unchanged; the flat normal points straight out.
    white: wgpu::Texture,
    flat_normal: wgpu::Texture,
    /// What is shown right now.
    scene: Scene,
    ground: Ground,
    island: Island,
    /// Only shown on the island.
    pub campfire: Campfire,
    grass: Grass,
    prepass: Prepass,
    debug_view: DebugView,
    ray_scene: RayScene,
    ray_tracer: RayTracer,
    sun_rays: SunRays,
    /// What the last frame showed.
    view: View,
    /// `view_projection`, `time` and `fire` of the last frame, if it had shadows from rays.
    previous: Option<(Mat4, f32, Vec4)>,
    /// How many frames there have been.
    frame_number: u32,
    /// Empty until a model has been loaded.
    meshes: Vec<GpuMesh>,
}

/// A `Mesh` that has been uploaded to the GPU.
struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    instances: wgpu::Buffer,
    instance_count: u32,
    material: wgpu::BindGroup,
}

impl Renderer {
    /// Creates everything that stays the same from frame to frame. Building
    /// pipelines is slow, so it must never happen while drawing.
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;

        // COPY_DST because `render` writes a new matrix into it every frame.
        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: size_of::<FrameUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_map = ShadowMap::new(device, &frame_buffer);
        let frame_layout = create_frame_layout(device);
        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &frame_layout,
            entries: &frame_entries(&frame_buffer, &shadow_map),
        });

        let material_layout = create_material_layout(device);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material"),
            // The glTF default. Files can ask for clamping, which we ignore.
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            // Blend between texels, and also between mip levels, so there is no
            // visible line where one level changes to the next.
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            // Takes extra samples on surfaces seen at a shallow angle, which would
            // otherwise look blurry.
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let blades = scatter_blades(BLADE_COUNT);
        let format = gpu.scene_format();
        let prepass = Prepass::new(device, &frame_layout);
        let ray_scene = RayScene::new(device, &frame_layout, &blades);
        let sun_rays = SunRays::new(device, &frame_layout, &ray_scene, &prepass);
        Self {
            pipeline: create_pipeline(
                gpu,
                &[
                    Some(&frame_layout),
                    Some(sun_rays.layout()),
                    Some(&material_layout),
                ],
            ),
            frame_buffer,
            frame_layout: frame_layout.clone(),
            frame_bind_group,
            // Replaced by ones of the right size when the first frame is drawn.
            color: create_target(device, (1, 1), format),
            depth: create_target(device, (1, 1), DEPTH_FORMAT),
            model_height: 0.0,
            texture_loader: TextureLoader::new(device),
            material_layout,
            sampler,
            white: solid_texture(device, &gpu.queue, [255; 4], TextureKind::Data),
            flat_normal: solid_texture(
                device,
                &gpu.queue,
                [128, 128, 255, 255],
                TextureKind::Normal,
            ),
            ground: Ground::new(device, format, &frame_layout, sun_rays.layout(), &prepass),
            scene: Scene::Lawn,
            island: Island::new(device, format, &frame_layout, sun_rays.layout(), &prepass),
            campfire: Campfire::new(),
            grass: Grass::new(
                device,
                format,
                &frame_layout,
                sun_rays.layout(),
                &shadow_map,
                &prepass,
                &blades,
            ),
            ray_tracer: RayTracer::new(device, format, &frame_layout, &ray_scene),
            ray_scene,
            sun_rays,
            debug_view: DebugView::new(device, format, &frame_layout, &prepass),
            prepass,
            view: View::Scene,
            previous: None,
            frame_number: 0,
            shadow_map,
            meshes: Vec::new(),
        }
    }

    pub fn scene(&self) -> Scene {
        self.scene
    }

    /// Switches to another scene. `model` is what stands there. Without it, the scene stays empty
    /// until `set_model` is called. Takes a moment, because the grass needs a new tree.
    pub fn set_scene(&mut self, gpu: &Gpu, scene: Scene, model: Option<&Model>) {
        let blades = match scene {
            Scene::Lawn => scatter_blades(BLADE_COUNT),
            Scene::Island => island::blades(),
        };
        self.scene = scene;
        self.grass
            .set_blades(&gpu.device, &self.frame_layout, &blades);
        self.ray_scene = RayScene::new(&gpu.device, &self.frame_layout, &blades);
        self.meshes.clear();
        self.previous = None;
        if let Some(model) = model {
            self.set_model(gpu, model);
        }
    }

    /// Uploads a model, replacing the current one.
    pub fn set_model(&mut self, gpu: &Gpu, model: &Model) {
        let textures =
            self.texture_loader
                .load(&gpu.device, &gpu.queue, &model.images, &model.textures);
        let materials: Vec<wgpu::BindGroup> = model
            .materials
            .iter()
            .map(|material| self.create_material(&gpu.device, material, &textures))
            .collect();
        self.meshes = model
            .meshes
            .iter()
            .map(|mesh| GpuMesh::upload(&gpu.device, mesh, materials[mesh.material].clone()))
            .collect();
        self.model_height = model.bounds().1.y;
        self.ray_scene.set_model(&gpu.device, model);
        self.ray_tracer
            .set_model(&gpu.device, model, &textures, &self.sampler);
    }

    /// The binding numbers must match `create_material_layout` and mesh.wgsl.
    fn create_material(
        &self,
        device: &wgpu::Device,
        material: &Material,
        textures: &ModelTextures,
    ) -> wgpu::BindGroup {
        let factors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material factors"),
            contents: bytemuck::bytes_of(&material.factors),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let view = |index: Option<usize>, fallback: &wgpu::Texture| match index {
            Some(index) => textures.view(index),
            None => fallback.create_view(&Default::default()),
        };
        let views = [
            view(material.base_color, &self.white),
            view(material.metallic_roughness, &self.white),
            view(material.normal, &self.flat_normal),
            view(material.occlusion, &self.white),
            view(material.emissive, &self.white),
        ];

        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: factors.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            },
        ];
        entries.extend(
            (2..)
                .zip(&views)
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout: &self.material_layout,
            entries: &entries,
        })
    }

    /// `time` is in seconds and drives everything that moves by itself.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        frame: &Frame,
        camera: &OrbitCamera,
        time: f32,
        timer: Option<&GpuTimer>,
        settings: Settings,
    ) {
        let view = settings.view;
        let night = self.scene == Scene::Island;
        if night {
            let to_world = Mat4::from_translation(self.campfire.position());
            let start = self.meshes.len().saturating_sub(island::FIRE_MESHES);
            for mesh in &self.meshes[start..] {
                gpu.queue
                    .write_buffer(&mesh.instances, 0, bytemuck::bytes_of(&to_world));
            }
            self.ray_scene
                .move_last(&gpu.queue, island::FIRE_MESHES, to_world);
        }
        // Until the model is loaded, rays have nothing to hit.
        let ray_spacing = if self.ray_scene.is_ready() {
            settings.used_shadows().ray_spacing()
        } else {
            0
        };
        let (width, height) = frame.size();
        let view_projection = camera.view_projection(width as f32 / height as f32);
        // Without a previous frame, the matrix is 0, and the shaders ignore old shadows.
        let fire = if night {
            self.campfire.light()
        } else {
            Vec4::ZERO
        };
        let (previous_view_projection, previous_time, previous_fire) =
            self.previous.take().unwrap_or((Mat4::ZERO, time, fire));
        // At night, "the direction to the light" is only used for the shadow map, which isn't drawn,
        // and for the size of shadows on the ground.
        let (to_light, light_color, sky_color, ground_color) = if night {
            (
                Vec3::Y,
                Campfire::light_color(time),
                NIGHT_SKY_COLOR,
                NIGHT_GROUND_COLOR,
            )
        } else {
            (TO_LIGHT.normalize(), LIGHT_COLOR, SKY_COLOR, GROUND_COLOR)
        };
        self.frame_number = self.frame_number.wrapping_add(1);
        let uniform = FrameUniform {
            view_projection,
            inverse_view_projection: view_projection.inverse(),
            camera_position: camera.position().extend(1.0),
            to_light: to_light.extend(SUN_RADIUS),
            light_color: light_color.extend(0.0),
            sky_color: sky_color.extend(0.0),
            ground_color: ground_color.extend(0.0),
            sun_projection: shadow::sun_projection(to_light, self.model_height),
            previous_view_projection,
            time,
            previous_time,
            ray_spacing,
            number: self.frame_number,
            fire,
            previous_fire,
        };
        gpu.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&uniform));

        // Commands are only recorded here. Nothing runs until `submit`.
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        let skipped: &[Pass] = match view {
            View::Scene => {
                self.grass.cull(&mut encoder, &self.frame_bind_group, timer);
                if ray_spacing > 0 {
                    self.draw_prepass(gpu, frame.size(), &mut encoder, timer);
                    self.sun_rays.trace(
                        &gpu.device,
                        &mut encoder,
                        &self.frame_bind_group,
                        &self.ray_scene,
                        &self.prepass,
                        ray_spacing,
                        timer.map(|timer| timer.measure_compute(Pass::Rays)),
                    );
                    self.previous = Some((view_projection, time, fire));
                } else {
                    self.draw_shadow_map(&mut encoder, timer);
                }
                self.draw_scene(gpu, frame, &mut encoder, timer);
                if ray_spacing > 0 {
                    &[Pass::Shadows]
                } else {
                    &[Pass::Prepass, Pass::Rays]
                }
            }
            View::RayTraced => {
                self.ray_tracer.draw(
                    &gpu.device,
                    &mut encoder,
                    &self.frame_bind_group,
                    &self.ray_scene,
                    &frame.scene_view,
                    frame.size(),
                    timer,
                );
                &[Pass::Culling, Pass::Shadows, Pass::Prepass]
            }
            View::Depth | View::Normals => {
                self.grass.cull(&mut encoder, &self.frame_bind_group, timer);
                self.draw_prepass(gpu, frame.size(), &mut encoder, timer);
                self.debug_view.draw(
                    &mut encoder,
                    &self.frame_bind_group,
                    &self.prepass,
                    &frame.scene_view,
                    view == View::Normals,
                    timer.map(|timer| timer.measure_render(Pass::Scene)),
                );
                &[Pass::Shadows, Pass::Rays]
            }
        };
        if let Some(timer) = timer {
            for &pass in skipped {
                timer.skip(&mut encoder, pass);
            }
        }
        gpu.queue.submit([encoder.finish()]);

        self.view = view;
        if view != View::RayTraced {
            self.grass.end_frame(gpu);
        }
    }

    /// Finds out what the sun sees. The blades in view must already be known.
    fn draw_shadow_map(&self, encoder: &mut wgpu::CommandEncoder, timer: Option<&GpuTimer>) {
        let timestamps = timer.map(|timer| timer.measure_render(Pass::Shadows));
        let mut pass = self.shadow_map.begin(encoder, timestamps);
        for mesh in &self.meshes {
            mesh.draw(&mut pass);
        }
        self.grass.draw_shadows(&mut pass);
    }

    /// The normal way of drawing: triangle by triangle. The shadows and the blades in view must
    /// already be known.
    fn draw_scene(
        &mut self,
        gpu: &Gpu,
        frame: &Frame,
        encoder: &mut wgpu::CommandEncoder,
        timer: Option<&GpuTimer>,
    ) {
        // These must match the image exactly. Comparing with the real image, instead
        // of listening for resize events, means they can't disagree.
        let size = frame.size();
        if (self.depth.width(), self.depth.height()) != size {
            self.color = create_target(&gpu.device, size, gpu.scene_format());
            self.depth = create_target(&gpu.device, size, DEPTH_FORMAT);
        }
        let color_view = self.color.create_view(&Default::default());
        let depth_view = self.depth.create_view(&Default::default());

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    // At the end of the pass, the average of the samples of each
                    // pixel is written here...
                    resolve_target: Some(&frame.scene_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        // ...and after that nobody needs the samples any more.
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        // Depth is reversed, so 0 means infinitely far away.
                        load: wgpu::LoadOp::Clear(0.0),
                        // Nothing reads it after this pass.
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.map(|timer| timer.measure_render(Pass::Scene)),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, self.sun_rays.bind_group(), &[]);
            for mesh in &self.meshes {
                pass.set_bind_group(2, &mesh.material, &[]);
                mesh.draw(&mut pass);
            }
            self.grass.draw(&mut pass);
            // Last, because most of it is hidden, and hidden pixels cost little.
            match self.scene {
                Scene::Lawn => self.ground.draw(&mut pass),
                Scene::Island => self.island.draw(&mut pass),
            }
        } // Dropping the pass ends it, which `encoder.finish()` requires.
    }

    /// Finds out what is in each pixel. The blades in view must already be known.
    fn draw_prepass(
        &mut self,
        gpu: &Gpu,
        size: (u32, u32),
        encoder: &mut wgpu::CommandEncoder,
        timer: Option<&GpuTimer>,
    ) {
        let timestamps = timer.map(|timer| timer.measure_render(Pass::Prepass));
        let mut pass = self.prepass.begin(
            &gpu.device,
            encoder,
            &self.frame_bind_group,
            size,
            timestamps,
        );
        for mesh in &self.meshes {
            mesh.draw(&mut pass);
        }
        self.grass.draw_prepass(&mut pass);
        match self.scene {
            Scene::Lawn => self.ground.draw_prepass(&mut pass),
            Scene::Island => self.island.draw_prepass(&mut pass),
        }
    }

    /// How many blades of grass were drawn a few frames ago, if known.
    pub fn visible_blades(&self) -> Option<u32> {
        if self.view == View::RayTraced {
            return Some(self.grass.blade_count as u32); // Any ray can hit any of them.
        }
        self.grass.visible_count
    }

    pub fn blade_count(&self) -> usize {
        self.grass.blade_count
    }
}

impl GpuMesh {
    fn upload(device: &wgpu::Device, mesh: &Mesh, material: wgpu::BindGroup) -> Self {
        let instances: Vec<Instance> = mesh
            .instances
            .iter()
            .map(|&model| Instance { model })
            .collect();
        let buffer = |label, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        Self {
            vertices: buffer(
                "vertices",
                bytemuck::cast_slice(&mesh.vertices),
                wgpu::BufferUsages::VERTEX,
            ),
            indices: buffer(
                "indices",
                bytemuck::cast_slice(&mesh.indices),
                wgpu::BufferUsages::INDEX,
            ),
            index_count: mesh.indices.len() as u32,
            instances: buffer(
                "instances",
                bytemuck::cast_slice(&instances),
                // COPY_DST because the campfire can be moved.
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            ),
            instance_count: instances.len() as u32,
            material,
        }
    }
}

impl GpuMesh {
    /// The pipeline and the bind groups must already be set.
    fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_vertex_buffer(1, self.instances.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..self.instance_count);
    }
}

/// Describes the data in frame.wgsl. A bind group layout says which resources a shader
/// expects; a bind group supplies the actual ones.
pub fn create_frame_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("frame"),
        entries: &[
            entry(
                0,
                wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(
                1,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(
                2,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            ),
        ],
    })
}

/// The resources for `create_frame_layout`.
pub fn frame_entries<'a>(
    buffer: &'a wgpu::Buffer,
    shadow_map: &'a ShadowMap,
) -> [wgpu::BindGroupEntry<'a>; 3] {
    [
        wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::TextureView(&shadow_map.view),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: wgpu::BindingResource::Sampler(&shadow_map.sampler),
        },
    ]
}

/// Describes a material to the pipeline: factors, a sampler and five textures.
fn create_material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    };
    let texture = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("material"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<MaterialFactors>() as u64),
                },
            ),
            entry(
                1,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(2, texture), // base color
            entry(3, texture), // metallic-roughness
            entry(4, texture), // normal
            entry(5, texture), // occlusion
            entry(6, texture), // emissive
        ],
    })
}

fn create_pipeline(gpu: &Gpu, layouts: &[Option<&wgpu::BindGroupLayout>]) -> wgpu::RenderPipeline {
    let pipeline = ScenePipeline {
        label: "mesh",
        // The shader text is compiled into the program, so there is no file to find
        // at runtime. WGSL has no `import`, so join the files. mesh.wgsl comes first
        // to keep the line numbers in its error messages right.
        shader: concat!(
            include_str!("mesh.wgsl"),
            include_str!("surface.wgsl"),
            include_str!("sunlight.wgsl"),
            include_str!("lighting.wgsl"),
            include_str!("frame.wgsl"),
            include_str!("pbr.wgsl")
        ),
        bind_group_layouts: layouts,
        vertex_buffers: &MESH_BUFFERS,
        primitive: wgpu::PrimitiveState {
            // Skip triangles facing away: a solid object hides them anyway.
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        blend: None,
    };
    pipeline.create(&gpu.device, gpu.scene_format())
}

/// A texture the scene is drawn to, with several samples per pixel.
fn create_target(
    device: &wgpu::Device,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use crate::gpu::{read_buffer, test_device};

    /// Runs pbr_test.wgsl for 5 roughnesses (0.2 to 1) and 4 view angles.
    #[test]
    fn lighting_formulas_match_reference_values() {
        // How much light a perfect mirror material returns, from a separate
        // program using another method. One row per view angle.
        const MIRROR: [[f32; 5]; 4] = [
            [0.983, 0.875, 0.809, 0.719, 0.600],
            [0.995, 0.926, 0.779, 0.620, 0.448],
            [0.998, 0.954, 0.800, 0.576, 0.366],
            [0.998, 0.967, 0.825, 0.559, 0.307],
        ];

        let (device, queue) = test_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("pbr_test.wgsl"), include_str!("pbr.wgsl")).into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let results = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 20 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: results.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(5, 4, 1);
        }
        queue.submit([encoder.finish()]);

        let bytes = read_buffer(&device, &queue, &results);
        for (i, result) in bytes.as_chunks::<16>().0.iter().enumerate() {
            let [mirror, white, mirror_area, approximation] =
                bytemuck::pod_read_unaligned::<[f32; 4]>(result);
            let (row, column) = (i / 5, i % 5);
            let case = format!("view angle {row}, roughness {column}");

            assert!((mirror_area - 1.0).abs() < 0.01, "{case}: {mirror_area}");
            let expected = MIRROR[row][column];
            assert!((mirror - expected).abs() < 0.01, "{case}: {mirror}");
            // The ambient curve is only a rough fit; it is off by up to 0.19.
            assert!(
                (approximation - expected).abs() < 0.2,
                "{case}: {approximation}"
            );
            // No surface may return more light than it receives. The glTF standard
            // breaks this at shallow angles (up to 1.2 for a glossy white surface),
            // so only the steeper half is checked.
            if row >= 2 {
                assert!(white < 1.005, "{case}: {white}");
            }
        }
    }
}
