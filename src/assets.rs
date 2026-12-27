//! Loads models from binary glTF (.glb) files.

use std::collections::BTreeMap;

use glam::{Mat4, Vec2, Vec3, Vec4};

use crate::{
    model::{Material, MaterialFactors, Mesh, Model, Texture, TextureKind, Vertex},
    platform::{self, DecodedImage},
};

/// `path` is relative to the project folder natively, and to the page in the
/// browser. The error is text meant for the user.
pub async fn load_model(path: &str) -> Result<Model, String> {
    let bytes = platform::read_file(path).await?;
    let model = parse_glb(&bytes)
        .await
        .map_err(|e| format!("Could not load {path}: {e}"))?;
    log::info!(
        "Loaded {path}: {} mesh(es), {} triangles, {} image(s)",
        model.meshes.len(),
        model
            .meshes
            .iter()
            .map(|mesh| mesh.indices.len() / 3 * mesh.instances.len())
            .sum::<usize>(),
        model.images.len(),
    );
    Ok(model)
}

async fn parse_glb(bytes: &[u8]) -> Result<Model, String> {
    // Many web servers answer a request for a missing file with an HTML page.
    // Every .glb starts with these four bytes, so check them to give a clear error.
    if !bytes.starts_with(b"glTF") {
        return Err("this is not a .glb file (is the path right?)".into());
    }
    let gltf = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    let scene = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .ok_or("the file contains no scene")?;

    // A glTF scene is a tree of nodes, and several nodes can show the same mesh.
    // Grouping the transforms by mesh stores its triangles once and draws every
    // copy through the instance buffer.
    let mut placements = BTreeMap::new();
    for node in scene.nodes() {
        collect_placements(&node, Mat4::IDENTITY, &mut placements);
    }

    let blob = gltf.blob.as_deref();
    let mut materials = MaterialLoader::default();
    let mut meshes = Vec::new();
    for mesh in gltf.meshes() {
        let Some(instances) = placements.remove(&mesh.index()) else {
            continue; // in the file, but not placed in this scene
        };
        // A mesh is split into "primitives", one per material.
        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                log::warn!("Skipped a mesh made of {:?}", primitive.mode());
                continue;
            }
            let (vertices, indices) = read_primitive(&primitive, blob)?;
            if primitive.material().normal_texture().is_some()
                && primitive.get(&gltf::Semantic::Tangents).is_none()
            {
                log::warn!("A mesh has a normal map but no tangents, so the map has no effect");
            }
            meshes.push(Mesh {
                vertices,
                indices,
                instances: instances.clone(),
                material: materials.add(&primitive.material()),
            });
        }
    }
    if meshes.is_empty() {
        return Err("the scene contains no triangles".into());
    }

    let mut images = Vec::new();
    for image in &materials.images {
        let name = image.index();
        let decoded = decode_image(image, blob).await;
        images.push(decoded.map_err(|e| format!("image {name}: {e}"))?);
    }
    Ok(Model {
        meshes,
        materials: materials.materials,
        textures: materials.textures,
        images,
    })
}

/// Collects the materials that are really used, and the images they need, without
/// storing anything twice.
#[derive(Default)]
struct MaterialLoader<'a> {
    materials: Vec<Material>,
    /// From the material's index in the file to its index in `materials`. The key
    /// is `None` for the default material of meshes that don't have one.
    known: BTreeMap<Option<usize>, usize>,
    textures: Vec<Texture>,
    images: Vec<gltf::Image<'a>>,
}

impl<'a> MaterialLoader<'a> {
    /// Returns the material's index in `materials`.
    fn add(&mut self, material: &gltf::Material<'a>) -> usize {
        if let Some(&known) = self.known.get(&material.index()) {
            return known;
        }
        let pbr = material.pbr_metallic_roughness();
        let normal = material.normal_texture();
        let occlusion = material.occlusion_texture();
        let loaded = Material {
            factors: MaterialFactors {
                base_color: Vec4::from(pbr.base_color_factor()),
                emissive: Vec3::from(material.emissive_factor()),
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                normal_scale: normal.as_ref().map_or(1.0, |t| t.scale()),
                occlusion_strength: occlusion.as_ref().map_or(1.0, |t| t.strength()),
                ..Default::default()
            },
            // Colors are stored as sRGB, everything else as plain numbers.
            base_color: pbr
                .base_color_texture()
                .map(|t| self.add_texture(&t.texture(), t.tex_coord(), TextureKind::Color)),
            metallic_roughness: pbr
                .metallic_roughness_texture()
                .map(|t| self.add_texture(&t.texture(), t.tex_coord(), TextureKind::Data)),
            normal: normal
                .map(|t| self.add_texture(&t.texture(), t.tex_coord(), TextureKind::Normal)),
            occlusion: occlusion
                .map(|t| self.add_texture(&t.texture(), t.tex_coord(), TextureKind::Data)),
            emissive: material
                .emissive_texture()
                .map(|t| self.add_texture(&t.texture(), t.tex_coord(), TextureKind::Color)),
        };
        self.materials.push(loaded);
        let index = self.materials.len() - 1;
        self.known.insert(material.index(), index);
        index
    }

    /// Returns the texture's index in `textures`. Files often use one image twice,
    /// such as red for occlusion and green and blue for roughness and metallic.
    fn add_texture(
        &mut self,
        texture: &gltf::Texture<'a>,
        uv_set: u32,
        kind: TextureKind,
    ) -> usize {
        if uv_set != 0 {
            log::warn!("Only the first set of texture coordinates is supported");
        }
        let source = texture.source();
        let image = find_or_push(&mut self.images, source, |a, b| a.index() == b.index());
        find_or_push(&mut self.textures, Texture { image, kind }, |a, b| {
            (a.image, a.kind) == (b.image, b.kind)
        })
    }
}

fn find_or_push<T>(list: &mut Vec<T>, item: T, same: impl Fn(&T, &T) -> bool) -> usize {
    list.iter()
        .position(|existing| same(existing, &item))
        .unwrap_or_else(|| {
            list.push(item);
            list.len() - 1
        })
}

async fn decode_image(
    image: &gltf::Image<'_>,
    blob: Option<&[u8]>,
) -> Result<DecodedImage, String> {
    let gltf::image::Source::View { view, mime_type } = image.source() else {
        return Err("it is stored in a separate file, which is not supported".into());
    };
    let bytes = blob
        .and_then(|blob| blob.get(view.offset()..view.offset() + view.length()))
        .ok_or("its data is missing")?;
    platform::decode_image(bytes, mime_type).await
}

/// Walks the node tree. A node's transform is relative to its parent, so its
/// world transform is all of its ancestors' transforms multiplied together.
fn collect_placements(
    node: &gltf::Node,
    parent_to_world: Mat4,
    placements: &mut BTreeMap<usize, Vec<Mat4>>,
) {
    let to_parent = Mat4::from_cols_array_2d(&node.transform().matrix());
    let to_world = parent_to_world * to_parent;
    if let Some(mesh) = node.mesh() {
        if to_world.determinant() < 0.0 {
            log::warn!("A mirrored mesh will look inside out; this is not supported yet");
        }
        placements.entry(mesh.index()).or_default().push(to_world);
    }
    for child in node.children() {
        collect_placements(&child, to_world, placements);
    }
}

fn read_primitive(
    primitive: &gltf::Primitive,
    blob: Option<&[u8]>,
) -> Result<(Vec<Vertex>, Vec<u32>), String> {
    // The reader hides the many ways glTF can store numbers. In a .glb, all data
    // is in one block ("Bin") inside the file.
    let reader = primitive.reader(|buffer| match buffer.source() {
        gltf::buffer::Source::Bin => blob,
        gltf::buffer::Source::Uri(_) => None,
    });

    let positions = reader
        .read_positions()
        .ok_or("a mesh has no positions, or stores them in a separate file")?;
    let normals = reader
        .read_normals()
        .ok_or("a mesh has no normals; export it again with normals included")?;
    // A mesh without textures may leave out texture coordinates; use zeros then.
    let uvs = reader.read_tex_coords(0).map(|uvs| uvs.into_f32());
    let uvs = uvs.into_iter().flatten().chain(std::iter::repeat([0.0; 2]));
    let tangents = reader
        .read_tangents()
        .into_iter()
        .flatten()
        .chain(std::iter::repeat([0.0; 4]));
    let vertices: Vec<Vertex> = positions
        .zip(normals)
        .zip(uvs)
        .zip(tangents)
        .map(|(((position, normal), uv), tangent)| Vertex {
            position: Vec3::from(position),
            normal: Vec3::from(normal),
            uv: Vec2::from(uv),
            tangent: Vec4::from(tangent),
        })
        .collect();

    // Indices are optional. Without them, every three vertices form a triangle.
    let indices: Vec<u32> = match reader.read_indices() {
        Some(indices) => indices.into_u32().collect(),
        None => (0..vertices.len() as u32).collect(),
    };
    // The GPU would silently draw garbage, so catch broken files here.
    if indices.iter().any(|&i| i as usize >= vertices.len()) {
        return Err("a mesh refers to vertices that don't exist".into());
    }
    Ok((vertices, indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wraps JSON and binary data in the .glb container format.
    fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json = json.as_bytes().to_vec();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut bin = bin.to_vec();
        bin.resize(bin.len().next_multiple_of(4), 0);

        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut out = b"glTF".to_vec();
        out.extend(2_u32.to_le_bytes());
        out.extend((total as u32).to_le_bytes());
        for (kind, chunk) in [(b"JSON", &json), (b"BIN\0", &bin)] {
            out.extend((chunk.len() as u32).to_le_bytes());
            out.extend(kind);
            out.extend(chunk);
        }
        out
    }

    /// One triangle, shown by two nodes: a child of a moved, turned and scaled
    /// parent, and a node on its own.
    fn nested_glb(indices: [u16; 3]) -> Vec<u8> {
        let positions = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let normals = [[0.0_f32, 0.0, 1.0]; 3];
        let mut bin = bytemuck::cast_slice(&positions).to_vec();
        bin.extend_from_slice(bytemuck::cast_slice(&normals));
        bin.extend_from_slice(bytemuck::cast_slice(&indices));
        let json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 2]}],
            "nodes": [
                {"children": [1], "translation": [10, 0, 0], "scale": [2, 2, 2],
                 "rotation": [0, 0, 0.70710678, 0.70710678]},
                {"mesh": 0, "translation": [1, 0, 0]},
                {"mesh": 0, "translation": [0, 0, 5]}
            ],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}
            ]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 6}
            ],
            "buffers": [{"byteLength": 80}]
        }"#;
        glb(json, &bin)
    }

    #[test]
    fn child_transforms_include_their_parents() {
        let model = pollster::block_on(parse_glb(&nested_glb([0, 1, 2]))).unwrap();
        assert_eq!(model.meshes.len(), 1);
        let mesh = &model.meshes[0];
        assert_eq!(mesh.indices, [0, 1, 2]);
        assert_eq!(mesh.instances.len(), 2);

        // The child: (1,0,0) + (1,0,0) = (2,0,0), scaled to (4,0,0), turned 90
        // degrees around z to (0,4,0), and moved to (10,4,0).
        let point = mesh.instances[0].transform_point3(Vec3::X);
        assert!(
            point.abs_diff_eq(Vec3::new(10.0, 4.0, 0.0), 1e-5),
            "{point}"
        );
        let point = mesh.instances[1].transform_point3(Vec3::X);
        assert!(point.abs_diff_eq(Vec3::new(1.0, 0.0, 5.0), 1e-5), "{point}");

        let (min, max) = model.bounds();
        assert!(min.abs_diff_eq(Vec3::ZERO, 1e-5), "{min}");
        assert!(max.abs_diff_eq(Vec3::new(10.0, 4.0, 5.0), 1e-5), "{max}");
    }

    #[test]
    fn water_bottle_textures_have_the_right_kinds() {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/WaterBottle.glb"
        ))
        .unwrap();
        let model = pollster::block_on(parse_glb(&bytes)).unwrap();
        let material = &model.materials[model.meshes[0].material];
        let kind = |index: Option<usize>| model.textures[index.unwrap()].kind;
        assert_eq!(kind(material.base_color), TextureKind::Color);
        assert_eq!(kind(material.metallic_roughness), TextureKind::Data);
        assert_eq!(kind(material.normal), TextureKind::Normal);
        assert_eq!(kind(material.emissive), TextureKind::Color);
        // Occlusion shares its image with metallic-roughness: 5 uses, 4 textures.
        assert_eq!(material.occlusion, material.metallic_roughness);
        assert_eq!((model.textures.len(), model.images.len()), (4, 4));
        assert!(
            model
                .images
                .iter()
                .all(|image| image.size() == (2048, 2048))
        );
    }

    #[test]
    fn broken_files_give_an_error_instead_of_a_panic() {
        assert!(pollster::block_on(parse_glb(b"<!doctype html>")).is_err());
        assert!(pollster::block_on(parse_glb(&nested_glb([0, 1, 9]))).is_err());
    }
}
