//! Ray traced shadows for the normal view. A compute shader starts rays at the surfaces that the
//! pixels show, and follows them to the sun. The scene reads the result when it is drawn.

use crate::{
    prepass::Prepass,
    ray_scene::{RayScene, create_trace_module, create_trace_pipeline},
};

/// Must match `@workgroup_size` in sun_rays.wgsl.
const TILE_SIZE: u32 = 8;
/// These two must match the shaders.
const RAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const AVERAGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

pub struct SunRays {
    ray_pipeline: wgpu::ComputePipeline,
    average_pipeline: wgpu::ComputePipeline,
    layouts: Layouts,
    images: Images,
    /// Which of the two averages belongs to the current frame.
    current: usize,
}

struct Layouts {
    rays: wgpu::BindGroupLayout,
    averaging: wgpu::BindGroupLayout,
    result: wgpu::BindGroupLayout,
}

struct Images {
    /// Size of the averages in pixels, and how many pixels the rays are apart.
    size: (u32, u32),
    spacing: u32,
    /// For sun_rays.wgsl.
    rays: wgpu::BindGroup,
    /// For sun_average.wgsl. There are two images with averages: one for reading what the previous
    /// frame has written, and one for writing. In the next frame it is the other way around.
    averaging: [wgpu::BindGroup; 2],
    /// For sunlight.wgsl.
    results: [wgpu::BindGroup; 2],
    #[cfg(test)]
    averages: [wgpu::TextureView; 2],
}

impl SunRays {
    /// `frame_layout` describes the data in frame.wgsl.
    pub fn new(
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        scene: &RayScene,
        prepass: &Prepass,
    ) -> Self {
        let layouts = Layouts::new(device);
        let ray_shader = concat!(
            include_str!("sun_rays.wgsl"),
            include_str!("trace.wgsl"),
            include_str!("blade.wgsl"),
            include_str!("surface.wgsl"),
            include_str!("frame.wgsl"),
            include_str!("noise.wgsl"),
            include_str!("pbr.wgsl")
        );
        let average_shader = concat!(
            include_str!("sun_average.wgsl"),
            include_str!("surface.wgsl"),
            include_str!("frame.wgsl")
        );
        Self {
            ray_pipeline: create_trace_pipeline(
                device,
                &create_trace_module(device, ray_shader),
                "main",
                &[
                    Some(frame_layout),
                    Some(&scene.layout),
                    Some(&prepass.images_layout),
                    Some(&layouts.rays),
                ],
            ),
            average_pipeline: create_trace_pipeline(
                device,
                &create_trace_module(device, average_shader),
                "main",
                &[
                    Some(frame_layout),
                    Some(&prepass.images_layout),
                    Some(&layouts.averaging),
                ],
            ),
            // Replaced by ones of the right size when the first rays are traced.
            images: Images::new(device, &layouts, (1, 1), 1),
            layouts,
            current: 0,
        }
    }

    /// Describes `bind_group`.
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layouts.result
    }

    /// What the scene needs for reading the result of `trace`. sunlight.wgsl knows how. Always
    /// there, because the shaders expect it even when they don't use it.
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.images.results[self.current]
    }

    #[cfg(test)]
    pub fn image(&self) -> &wgpu::TextureView {
        &self.images.averages[self.current]
    }

    /// Sends rays to the sun from the surfaces in the prepass, which must be finished. One for
    /// each square of pixels with `spacing` on each side. `frame` must have the same number. Then
    /// averages them with those of the frames before.
    #[expect(clippy::too_many_arguments)]
    pub fn trace(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::BindGroup,
        scene: &RayScene,
        prepass: &Prepass,
        spacing: u32,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        let size = prepass.images.size;
        if (self.images.size, self.images.spacing) != (size, spacing) {
            // New images are full of zeros. That is the depth of the sky, so nothing will take
            // its old light from there.
            self.images = Images::new(device, &self.layouts, size, spacing);
        }
        self.current = 1 - self.current;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sun rays"),
            timestamp_writes,
        });
        if let Some(shapes) = scene.update(&mut pass, frame) {
            pass.set_pipeline(&self.ray_pipeline);
            pass.set_bind_group(1, shapes, &[]);
            pass.set_bind_group(2, &prepass.images.bind_group, &[]);
            pass.set_bind_group(3, &self.images.rays, &[]);
            let tiles = |pixels: u32| pixels.div_ceil(TILE_SIZE);
            let rays = ray_count(size, spacing);
            pass.dispatch_workgroups(tiles(rays.0), tiles(rays.1), 1);

            pass.set_pipeline(&self.average_pipeline);
            pass.set_bind_group(1, &prepass.images.bind_group, &[]);
            pass.set_bind_group(2, &self.images.averaging[self.current], &[]);
            pass.dispatch_workgroups(tiles(size.0), tiles(size.1), 1);
        }
    }
}

/// How many rays there are in each direction.
fn ray_count(size: (u32, u32), spacing: u32) -> (u32, u32) {
    (size.0.div_ceil(spacing), size.1.div_ceil(spacing))
}

impl Layouts {
    fn new(device: &wgpu::Device) -> Self {
        let read = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let write = |format| wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let create = |label, visibility, types: &[wgpu::BindingType]| {
            let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..)
                .zip(types)
                .map(|(binding, &ty)| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility,
                    ty,
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            })
        };
        let compute = wgpu::ShaderStages::COMPUTE;
        Self {
            rays: create("sun rays", compute, &[write(RAY_FORMAT)]),
            averaging: create("sun average", compute, &[read, read, write(AVERAGE_FORMAT)]),
            result: create("sunlight", wgpu::ShaderStages::FRAGMENT, &[read]),
        }
    }
}

impl Images {
    fn new(device: &wgpu::Device, layouts: &Layouts, size: (u32, u32), spacing: u32) -> Self {
        let image = |label, size: (u32, u32), format| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let rays = image("sun rays", ray_count(size, spacing), RAY_FORMAT);
        let averages = [0, 1].map(|_| image("sun average", size, AVERAGE_FORMAT));
        let bind_group = |layout, views: &[&wgpu::TextureView]| {
            let entries: Vec<wgpu::BindGroupEntry> = (0..)
                .zip(views)
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sun rays"),
                layout,
                entries: &entries,
            })
        };
        Self {
            size,
            spacing,
            averaging: [0, 1].map(|current| {
                let [previous, new] = [&averages[1 - current], &averages[current]];
                bind_group(&layouts.averaging, &[&rays, previous, new])
            }),
            results: [0, 1].map(|current| bind_group(&layouts.result, &[&averages[current]])),
            rays: bind_group(&layouts.rays, &[&rays]),
            #[cfg(test)]
            averages,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use glam::{Mat4, Quat, Vec3};

    use crate::{
        bvh::{Bvh, tests::trace},
        grass::Blade,
        prepass::tests::{
            Compared, SIZE, Stage, TIME, compare_with_ray_tracer, frame_from, small_scene,
        },
        renderer::{FrameUniform, SUN_RADIUS},
    };

    const PIXELS: usize = (SIZE.0 * SIZE.1) as usize;
    const CAMERA: Vec3 = Vec3::new(0.3, 0.35, 0.4);

    /// How much of the sun reaches each pixel. Many rays from each one, all at the same time.
    fn exact_light(stage: &mut Stage, frame: &FrameUniform, count: u32) -> Vec<f32> {
        let mut light = vec![0.0; PIXELS];
        for number in 0..count {
            stage.trace(&FrameUniform {
                number,
                ray_spacing: 1,
                // As if there was no previous frame.
                previous_view_projection: Mat4::ZERO,
                ..*frame
            });
            for (light, surface) in light.iter_mut().zip(stage.surfaces()) {
                *light += surface[1].w / count as f32;
            }
        }
        light
    }

    /// Calculates the soft edge of the bottle's shadow again, without the GPU.
    #[test]
    fn shadows_are_as_soft_as_the_sun_is_large() {
        let (model, blades) = small_scene();
        let mesh = &model.meshes[0];
        let bvh = Bvh::new(mesh);
        // Only one blade, which is nowhere near. There must be one.
        let distance = |blade: &Blade| blade.root.length();
        let far = blades
            .iter()
            .max_by(|a, b| distance(a).total_cmp(&distance(b)))
            .unwrap();
        let mut stage = Stage::new(&model, &[*far]);
        // 10 times the real size, or the edge would only be a few pixels wide.
        let radius = 10.0 * SUN_RADIUS;
        // From the side, because the bottle hides its shadow from the usual place.
        let mut frame = frame_from(Vec3::new(-0.5, 0.35, 0.0));
        frame.to_light.w = radius;
        let light = exact_light(&mut stage, &frame, 64);

        let to_light = frame.to_light.truncate();
        let right = to_light.any_orthonormal_vector();
        let up = to_light.cross(right);
        let (mut count, mut error, mut more) = (0, 0.0, 0.0);
        for (&light, [position, ..]) in light.iter().zip(stage.surfaces()).step_by(7) {
            if position.w == 0.0 || position.y > 1e-4 || !(0.05..0.95).contains(&light) {
                continue;
            }
            if position.truncate().distance(far.root) < 0.15 {
                continue; // The shadow of the blade.
            }
            // Spots on the sun's disk in a spiral, like the seeds of a sunflower.
            let lit = (0..400)
                .filter(|&i| {
                    let distance = ((i as f32 + 0.5) / 400.0).sqrt() * radius;
                    let angle = i as f32 * TAU * 0.618_034;
                    let spot = right * angle.cos() + up * angle.sin();
                    let direction = (to_light + spot * distance).normalize();
                    let to_mesh = mesh.instances[0].inverse();
                    let origin = to_mesh.transform_point3(position.truncate());
                    trace(&bvh, mesh, origin, direction).0 == f32::INFINITY
                })
                .count();
            let difference = light - lit as f32 / 400.0;
            count += 1;
            error += difference.abs();
            more += difference;
        }
        let (error, more) = (error / count as f32, more / count as f32);
        println!("{count} pixels in the soft edge, {error:.4} different, {more:.4} more light");
        assert!(count > 200, "{count}");
        assert!(error < 0.03 && more.abs() < 0.01, "{error}, {more}");
    }

    /// A moving blade must go on with its own old light, not start again or take that of others.
    #[test]
    fn blades_find_their_old_light() {
        let (model, blades) = small_scene();
        let mut stage = Stage::new(&model, &blades);
        // Long enough for blades to move by several pixels.
        let before = frame_from(CAMERA);
        let after = FrameUniform {
            time: TIME + 0.1,
            previous_time: TIME,
            previous_view_projection: before.view_projection,
            ..before
        };
        stage.trace(&before);
        stage.trace(&after);
        let (mut count, mut found, mut moved) = (0, 0, 0.0);
        for [position, _, movement] in stage.surfaces() {
            if position.w == 0.0 || movement.truncate().length() < 0.002 {
                continue;
            }
            count += 1;
            moved += movement.truncate().length();
            // Each frame has one ray. More than that means that there was something to go on with.
            found += usize::from(movement.w > 1.01);
        }
        let moved = 1000.0 * moved / count as f32;
        println!("{found} of {count} moving pixels go on, after moving {moved:.1} mm");
        // Some were hidden before, so they have nothing to go on with.
        assert!(count > 500 && found * 10 > count * 6, "{found} of {count}");
    }

    /// At half resolution, single frames miss a lot. Averaging must make up for that without
    /// leaving trails, even if the camera and the grass move.
    #[test]
    fn averages_follow_everything_that_moves() {
        const FRAMES: u32 = 40;
        let (model, blades) = small_scene();
        let mut stage = Stage::new(&model, &blades);
        // [soil, grass] for each kind of movement: how wrong the average may be, compared to a
        // single frame.
        for (name, wind, turn, limits) in [
            ("still", 0.0, 0.0, [0.25, 0.25]),
            ("wind", 1.0, 0.0, [0.55, 0.72]),
            ("camera", 0.0, 0.6, [0.95, 0.9]),
        ] {
            let at = |number: u32| {
                // Seconds before the last frame.
                let before = (FRAMES - number) as f32 / 60.0;
                let mut frame = frame_from(Quat::from_rotation_y(before * turn) * CAMERA);
                frame.to_light.w = SUN_RADIUS;
                frame.time = TIME - before * wind;
                frame.previous_time = frame.time;
                frame.ray_spacing = 2;
                frame.number = number;
                frame
            };
            let exact = exact_light(&mut stage, &at(FRAMES), 32);
            let mut light = |with_history| -> Vec<f32> {
                for number in 0..=FRAMES {
                    let mut frame = at(number);
                    if with_history && number > 0 {
                        frame.previous_view_projection = at(number - 1).view_projection;
                        frame.previous_time = at(number - 1).time;
                    }
                    stage.trace(&frame);
                }
                stage
                    .surfaces()
                    .iter()
                    .map(|surface| surface[1].w)
                    .collect()
            };
            let (single, average) = (light(false), light(true));
            let mut counts = [0; 2];
            let mut errors = [[0.0; 2]; 2];
            let mut more = [0.0; 2];
            for (i, [position, ..]) in stage.surfaces().iter().enumerate() {
                if position.w == 0.0 || position.truncate().with_y(0.0).length() < 0.05 {
                    continue; // The sky or the bottle.
                }
                let kind = usize::from(position.y > 1e-4);
                counts[kind] += 1;
                errors[kind][0] += (single[i] - exact[i]).abs();
                errors[kind][1] += (average[i] - exact[i]).abs();
                more[kind] += average[i] - exact[i];
            }
            for (kind, limit) in limits.into_iter().enumerate() {
                let ratio = errors[kind][1] / errors[kind][0];
                let more = more[kind] / counts[kind] as f32;
                println!(
                    "{name}, {}: {ratio:.3}, {more:.4} more",
                    ["soil", "grass"][kind]
                );
                assert!(ratio < limit, "{name}: {ratio}");
                assert!(more.abs() < 0.01, "{name}: {more} more light");
            }
        }
    }

    /// The ray tracer knows exactly where each ray starts. The sun rays only know what the
    /// prepass has stored.
    #[test]
    fn shadows_match_the_ray_tracer() {
        let Compared {
            rays,
            traced,
            surfaces,
            pictures,
        } = compare_with_ray_tracer();
        // [lit, dark, different] for grass, the bottle and the ground.
        let mut counts = [[0; 3]; 3];
        for ((&(origin, direction), found), [position, normal, _]) in
            rays.iter().zip(&traced.found).zip(&surfaces)
        {
            let place = origin + direction * found.distance;
            if position.w == 0.0 || position.truncate().distance(place) > 5e-4 {
                continue; // Nothing there, or an edge where the two see different things.
            }
            let kind = if found.normal.abs_diff_eq(direction, 1e-6) {
                0
            } else if place.y > 1e-3 {
                1
            } else {
                2
            };
            let result = if found.sunlight != normal.w {
                2
            } else {
                usize::from(found.sunlight == 0.0)
            };
            counts[kind][result] += 1;
        }
        println!("[lit, dark, different] for grass, bottle and ground: {counts:?}");
        for [lit, dark, different] in counts {
            assert!(lit > 5000 && dark > 200, "{lit} lit, {dark} dark");
            assert!(different * 100 < lit + dark, "{different} differ");
        }

        // Does the scene use the light of the right rays? Dark is exactly black in these pictures.
        // Look at soil and grass, either around edges or where the neighbors are the same kind.
        let width = SIZE.0 as usize;
        let kind = |i: usize| {
            let found = &traced.found[i];
            let on_grass = found.normal.abs_diff_eq(rays[i].1, 1e-6);
            let height = (rays[i].0 + rays[i].1 * found.distance).y;
            (found.distance < 1e30 && (on_grass || height < 1e-3)).then_some(on_grass)
        };
        let [full, half] = &pictures;
        let (mut soil, mut wrong) = (0, 0);
        let mut light = [[0.0; 2]; 2];
        let mut difference = [0.0; 2];
        for i in width + 1..rays.len() - width - 1 {
            let Some(on_grass) = kind(i) else { continue };
            let around = [i - 1, i + 1, i - width, i + width];
            if around.iter().any(|&i| kind(i).is_none()) {
                continue; // The bottle isn't in the pictures.
            }
            let at_edge = around.iter().any(|&i| kind(i) != Some(on_grass));
            // Green is the brightest part of both.
            let [full, half] = [full, half].map(|picture| f64::from(picture[4 * i + 1]));
            light[usize::from(at_edge)][0] += full;
            light[usize::from(at_edge)][1] += half;
            difference[usize::from(at_edge)] += (full - half).abs();
            if !on_grass && !at_edge {
                soil += 1;
                wrong += usize::from((full > 0.0) != (traced.found[i].sunlight == 1.0));
            }
        }
        println!("full: {wrong} of {soil} wrong");
        assert!(wrong * 200 < soil, "{wrong} of {soil}");
        // The limits are a little above what is normal, and below what mistakes lead to.
        for (name, light, difference, limit) in [
            ("inside", light[0], difference[0], 0.09),
            ("edges", light[1], difference[1], 0.165),
        ] {
            let change = light[1] / light[0] - 1.0;
            let difference = difference / light[0];
            println!("half, {name}: {change:.4} more light, {difference:.4} different");
            assert!(change.abs() < 0.012, "{name}: {change}");
            assert!(difference < limit, "{name}: {difference}");
        }
    }
}
