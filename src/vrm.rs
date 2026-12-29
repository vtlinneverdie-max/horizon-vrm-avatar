//! Minimal pure-Rust VRM 0.x / 1.0 (GLB / glTF 2.0) parser and procedural test avatar generator.

use std::io::Cursor;

use crate::json::JsonValue;
use crate::math::{Mat4, Quat, Vec3};

pub const MAX_JOINTS: usize = 512;

/// GPU-ready skinned vertex layout (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VrmVersion {
    Vrm0,
    Vrm1,
    GenericGltf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

#[derive(Clone, Debug)]
pub struct VrmTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl VrmTexture {
    pub fn white_1x1() -> Self {
        Self {
            width: 1,
            height: 1,
            rgba: vec![255, 255, 255, 255],
        }
    }
}

#[derive(Clone, Debug)]
pub struct VrmMaterial {
    pub base_color_factor: [f32; 4],
    pub shade_color_factor: [f32; 4],
    pub base_color_texture: Option<usize>,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

impl Default for VrmMaterial {
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            shade_color_factor: [0.86, 0.78, 0.76, 1.0],
            base_color_texture: None,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VrmMesh {
    pub vertices: Vec<GpuVertex>,
    pub indices: Vec<u32>,
    pub material_index: usize,
    pub skin_index: Option<usize>,
    /// Node index when this mesh is unskinned (rigidly attached to a node).
    pub owner_node: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct VrmNode {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub rest_translation: Vec3,
    pub rest_rotation: Quat,
    pub rest_scale: Vec3,
}

impl VrmNode {
    pub fn rest_local_matrix(&self) -> Mat4 {
        Mat4::from_trs(self.rest_translation, self.rest_rotation, self.rest_scale)
    }
}

#[derive(Clone, Debug)]
pub struct VrmSkin {
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HumanoidBones {
    pub hips: Option<usize>,
    pub spine: Option<usize>,
    pub chest: Option<usize>,
    pub upper_chest: Option<usize>,
    pub neck: Option<usize>,
    pub head: Option<usize>,
    pub left_upper_arm: Option<usize>,
    pub left_lower_arm: Option<usize>,
    pub left_hand: Option<usize>,
    pub right_upper_arm: Option<usize>,
    pub right_lower_arm: Option<usize>,
    pub right_hand: Option<usize>,
    pub left_upper_leg: Option<usize>,
    pub left_lower_leg: Option<usize>,
    pub left_foot: Option<usize>,
    pub right_upper_leg: Option<usize>,
    pub right_lower_leg: Option<usize>,
    pub right_foot: Option<usize>,
}

impl HumanoidBones {
    pub fn set_by_name(&mut self, name: &str, node: usize) {
        match name {
            "hips" => self.hips = Some(node),
            "spine" => self.spine = Some(node),
            "chest" => self.chest = Some(node),
            "upperChest" => self.upper_chest = Some(node),
            "neck" => self.neck = Some(node),
            "head" => self.head = Some(node),
            "leftUpperArm" => self.left_upper_arm = Some(node),
            "leftLowerArm" => self.left_lower_arm = Some(node),
            "leftHand" => self.left_hand = Some(node),
            "rightUpperArm" => self.right_upper_arm = Some(node),
            "rightLowerArm" => self.right_lower_arm = Some(node),
            "rightHand" => self.right_hand = Some(node),
            "leftUpperLeg" => self.left_upper_leg = Some(node),
            "leftLowerLeg" => self.left_lower_leg = Some(node),
            "leftFoot" => self.left_foot = Some(node),
            "rightUpperLeg" => self.right_upper_leg = Some(node),
            "rightLowerLeg" => self.right_lower_leg = Some(node),
            "rightFoot" => self.right_foot = Some(node),
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
pub enum ColliderShape {
    Sphere { offset: Vec3, radius: f32 },
    Capsule { offset: Vec3, tail: Vec3, radius: f32 },
}

#[derive(Clone, Debug)]
pub struct SpringCollider {
    pub node: usize,
    pub shape: ColliderShape,
}

#[derive(Clone, Debug)]
pub struct SpringJoint {
    pub node: usize,
    pub stiffness: f32,
    pub gravity_power: f32,
    pub gravity_dir: Vec3,
    pub drag_force: f32,
    pub hit_radius: f32,
}

#[derive(Clone, Debug)]
pub struct SpringChain {
    pub name: String,
    pub joints: Vec<SpringJoint>,
    pub collider_indices: Vec<usize>,
    pub center_node: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct VrmModel {
    pub name: String,
    pub version: VrmVersion,
    pub nodes: Vec<VrmNode>,
    /// Topological order so parents always precede children.
    pub topo_order: Vec<usize>,
    pub skins: Vec<VrmSkin>,
    pub meshes: Vec<VrmMesh>,
    pub materials: Vec<VrmMaterial>,
    pub textures: Vec<VrmTexture>,
    pub humanoid: HumanoidBones,
    pub spring_colliders: Vec<SpringCollider>,
    pub spring_chains: Vec<SpringChain>,
    /// Estimated total model height in meters for auto-scaling against player height (~1.8m).
    pub height_meters: f32,
    /// Minimum Y in rest pose so feet touch the ground at `y = 0`.
    pub min_y: f32,
}

pub fn load_vrm_file(path: &std::path::Path) -> Result<VrmModel, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("avatar.vrm")
        .to_owned();
    parse_glb_vrm(&bytes, name)
}

pub fn parse_glb_vrm(bytes: &[u8], name: String) -> Result<VrmModel, String> {
    if bytes.len() < 20 {
        return Err("GLB too short".to_owned());
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != 0x4654_6C67 {
        return Err("invalid GLB magic (expected 'glTF')".to_owned());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len > bytes.len() {
        return Err("GLB declared length exceeds file size".to_owned());
    }

    let mut offset = 12usize;
    let mut json_bytes: Option<&[u8]> = None;
    let mut bin_bytes: &[u8] = &[];

    while offset + 8 <= total_len {
        let chunk_len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let chunk_type = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        offset += 8;
        let end = offset
            .checked_add(chunk_len)
            .ok_or_else(|| "GLB chunk overflow".to_owned())?;
        if end > total_len {
            return Err("GLB chunk exceeds total length".to_owned());
        }
        match chunk_type {
            0x4E4F_534A => json_bytes = Some(&bytes[offset..end]), // "JSON"
            0x004E_4942 => bin_bytes = &bytes[offset..end],       // "BIN\0"
            _ => {}
        }
        offset = end;
    }

    let json_raw = json_bytes.ok_or_else(|| "GLB missing JSON chunk".to_owned())?;
    let json_str = std::str::from_utf8(json_raw)
        .map_err(|_| "GLB JSON chunk is not valid UTF-8".to_owned())?
        .trim_end_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    let root = JsonValue::parse(json_str)?;

    let gltf = GltfReader {
        root: &root,
        bin: bin_bytes,
    };

    // Nodes
    let mut nodes = parse_nodes(&root);
    let topo_order = build_topo_order(&mut nodes);

    // Skins
    let skins = parse_skins(&gltf);

    // Textures & images
    let textures = parse_textures(&gltf);

    // Materials
    let materials = parse_materials(&root);

    // Meshes (walk nodes referencing meshes so we know skin & owner node)
    let mut meshes = Vec::new();
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    if let Some(json_nodes) = root.get("nodes").and_then(JsonValue::as_array) {
        for (node_idx, jn) in json_nodes.iter().enumerate() {
            let Some(mesh_idx) = jn.get("mesh").and_then(JsonValue::as_usize) else {
                continue;
            };
            let skin_idx = jn.get("skin").and_then(JsonValue::as_usize);
            let mut prims = parse_mesh_primitives(&gltf, mesh_idx, skin_idx, node_idx, materials.len());
            for m in &prims {
                for v in &m.vertices {
                    if v.pos[1].is_finite() {
                        min_y = min_y.min(v.pos[1]);
                        max_y = max_y.max(v.pos[1]);
                    }
                }
            }
            meshes.append(&mut prims);
        }
    }

    if meshes.is_empty() {
        return Err("GLB/VRM contains no renderable mesh primitives".to_owned());
    }
    if !min_y.is_finite() || !max_y.is_finite() || max_y <= min_y {
        min_y = 0.0;
        max_y = 1.8;
    }

    // VRM extensions (1.0 vs 0.x)
    let mut vrm_version = VrmVersion::GenericGltf;
    let mut humanoid = HumanoidBones::default();
    let mut spring_colliders = Vec::new();
    let mut spring_chains = Vec::new();

    if let Some(ext) = root.get("extensions") {
        if let Some(vrmc) = ext.get("VRMC_vrm") {
            vrm_version = VrmVersion::Vrm1;
            if let Some(hb) = vrmc
                .get("humanoid")
                .and_then(|h| h.get("humanBones"))
                .and_then(JsonValue::as_object)
            {
                for (bone_name, val) in hb {
                    if let Some(node) = val.get("node").and_then(JsonValue::as_usize)
                        && node < nodes.len()
                    {
                        humanoid.set_by_name(bone_name, node);
                    }
                }
            }
            if let Some(sb) = ext.get("VRMC_springBone") {
                parse_vrm1_spring_bones(sb, nodes.len(), &mut spring_colliders, &mut spring_chains);
            }
        } else if let Some(vrm0) = ext.get("VRM") {
            vrm_version = VrmVersion::Vrm0;
            if let Some(hb) = vrm0
                .get("humanoid")
                .and_then(|h| h.get("humanBones"))
                .and_then(JsonValue::as_array)
            {
                for item in hb {
                    if let (Some(bone_name), Some(node)) = (
                        item.get("bone").and_then(JsonValue::as_str),
                        item.get("node").and_then(JsonValue::as_usize),
                    ) && node < nodes.len()
                    {
                        humanoid.set_by_name(bone_name, node);
                    }
                }
            }
            if let Some(sec) = vrm0.get("secondaryAnimation") {
                parse_vrm0_spring_bones(sec, &nodes, &mut spring_colliders, &mut spring_chains);
            }
        }
    }

    let mut model = VrmModel {
        name,
        version: vrm_version,
        nodes,
        topo_order,
        skins,
        meshes,
        materials: if materials.is_empty() {
            vec![VrmMaterial::default()]
        } else {
            materials
        },
        textures: if textures.is_empty() {
            vec![VrmTexture::white_1x1()]
        } else {
            textures
        },
        humanoid,
        spring_colliders,
        spring_chains,
        height_meters: (max_y - min_y).max(0.25),
        min_y,
    };
    unify_skins(&mut model);
    Ok(model)
}

/// Merges multiple glTF skins and any unskinned rigid meshes into a single
/// unified GPU joint palette (capped at `MAX_JOINTS`), remapping vertex joint indices.
fn unify_skins(model: &mut VrmModel) {
    let mut unified_joints: Vec<usize> = Vec::new();
    let mut unified_ibms: Vec<Mat4> = Vec::new();
    let mut lookup: std::collections::HashMap<(usize, [u32; 16]), u32> =
        std::collections::HashMap::new();

    let mut intern = |node: usize, ibm: Mat4| -> u32 {
        let arr = ibm.to_cols_array();
        let bits: [u32; 16] = std::array::from_fn(|i| arr[i].to_bits());
        if let Some(&idx) = lookup.get(&(node, bits)) {
            return idx;
        }
        if unified_joints.len() >= MAX_JOINTS {
            return 0;
        }
        let idx = unified_joints.len() as u32;
        unified_joints.push(node);
        unified_ibms.push(ibm);
        lookup.insert((node, bits), idx);
        idx
    };

    // Build remap table per original skin
    let skin_remaps: Vec<Vec<u32>> = model
        .skins
        .iter()
        .map(|skin| {
            skin.joints
                .iter()
                .enumerate()
                .map(|(i, &node)| {
                    let ibm = skin
                        .inverse_bind_matrices
                        .get(i)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    intern(node, ibm)
                })
                .collect()
        })
        .collect();

    for mesh in &mut model.meshes {
        if let Some(skin_idx) = mesh.skin_index
            && let Some(remap) = skin_remaps.get(skin_idx)
        {
            for v in &mut mesh.vertices {
                for k in 0..4 {
                    let old = v.joints[k] as usize;
                    v.joints[k] = remap.get(old).copied().unwrap_or(0);
                }
            }
            mesh.skin_index = Some(0);
        } else if let Some(owner_node) = mesh.owner_node {
            let slot = intern(owner_node, Mat4::IDENTITY);
            for v in &mut mesh.vertices {
                v.joints = [slot, 0, 0, 0];
                v.weights = [1.0, 0.0, 0.0, 0.0];
            }
            mesh.skin_index = Some(0);
        }
    }

    if !unified_joints.is_empty() {
        model.skins = vec![VrmSkin {
            joints: unified_joints,
            inverse_bind_matrices: unified_ibms,
        }];
    }
}

fn parse_nodes(root: &JsonValue) -> Vec<VrmNode> {
    let Some(arr) = root.get("nodes").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut nodes = Vec::with_capacity(arr.len());
    for (i, jn) in arr.iter().enumerate() {
        let name = jn
            .get("name")
            .and_then(JsonValue::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("node_{i}"));
        let children = jn
            .get("children")
            .and_then(JsonValue::as_array)
            .map(|cs| cs.iter().filter_map(JsonValue::as_usize).collect())
            .unwrap_or_default();

        let (t, r, s) = if let Some(mat_arr) = jn.get("matrix").and_then(JsonValue::as_array)
            && mat_arr.len() == 16
        {
            let mut m = [0.0f32; 16];
            for (k, mv) in mat_arr.iter().enumerate() {
                m[k] = mv.as_f32().unwrap_or(0.0);
            }
            Mat4::from_cols_array(m).decompose_trs()
        } else {
            let t = read_vec3(jn.get("translation"), Vec3::ZERO);
            let r = read_quat(jn.get("rotation"), Quat::IDENTITY);
            let s = read_vec3(jn.get("scale"), Vec3::new(1.0, 1.0, 1.0));
            (t, r, s)
        };

        nodes.push(VrmNode {
            name,
            parent: None,
            children,
            rest_translation: t,
            rest_rotation: r,
            rest_scale: s,
        });
    }

    for parent in 0..nodes.len() {
        let children = nodes[parent].children.clone();
        for c in children {
            if let Some(child_node) = nodes.get_mut(c) {
                child_node.parent = Some(parent);
            }
        }
    }
    nodes
}

fn build_topo_order(nodes: &mut [VrmNode]) -> Vec<usize> {
    let mut order = Vec::with_capacity(nodes.len());
    let mut visited = vec![false; nodes.len()];
    let mut stack = Vec::new();
    for i in 0..nodes.len() {
        if nodes[i].parent.is_none() {
            stack.push(i);
        }
    }
    while let Some(idx) = stack.pop() {
        if idx >= nodes.len() || visited[idx] {
            continue;
        }
        visited[idx] = true;
        order.push(idx);
        for &child in nodes[idx].children.iter().rev() {
            if child < nodes.len() && !visited[child] {
                stack.push(child);
            }
        }
    }
    for i in 0..nodes.len() {
        if !visited[i] {
            order.push(i);
        }
    }
    order
}

fn parse_skins(gltf: &GltfReader<'_>) -> Vec<VrmSkin> {
    let Some(arr) = gltf.root.get("skins").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut skins = Vec::with_capacity(arr.len());
    for js in arr {
        let joints: Vec<usize> = js
            .get("joints")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(JsonValue::as_usize).collect())
            .unwrap_or_default();
        let mut ibm = if let Some(acc) = js.get("inverseBindMatrices").and_then(JsonValue::as_usize) {
            gltf.read_mat4_accessor(acc)
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()])
        } else {
            vec![Mat4::IDENTITY; joints.len()]
        };
        ibm.resize(joints.len(), Mat4::IDENTITY);
        skins.push(VrmSkin {
            joints,
            inverse_bind_matrices: ibm,
        });
    }
    skins
}

fn parse_textures(gltf: &GltfReader<'_>) -> Vec<VrmTexture> {
    let Some(tex_arr) = gltf.root.get("textures").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let images = gltf.root.get("images").and_then(JsonValue::as_array);
    let mut out = Vec::with_capacity(tex_arr.len());

    for tex in tex_arr {
        let img_idx = tex.get("source").and_then(JsonValue::as_usize);
        let decoded = img_idx
            .and_then(|idx| images.and_then(|a| a.get(idx)))
            .and_then(|img| {
                let bv_idx = img.get("bufferView").and_then(JsonValue::as_usize)?;
                let mime = img.get("mimeType").and_then(JsonValue::as_str).unwrap_or("");
                let raw = gltf.buffer_view_bytes(bv_idx)?;
                decode_image_bytes(raw, mime)
            });
        out.push(decoded.unwrap_or_else(VrmTexture::white_1x1));
    }
    out
}

fn decode_image_bytes(raw: &[u8], mime: &str) -> Option<VrmTexture> {
    let is_png = mime.contains("png") || raw.starts_with(b"\x89PNG\r\n\x1a\n");
    let is_jpeg = mime.contains("jpeg") || mime.contains("jpg") || raw.starts_with(&[0xFF, 0xD8]);

    if is_png {
        let mut decoder = png::Decoder::new(Cursor::new(raw));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info().ok()?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).ok()?;
        let src = &buf[..info.buffer_size()];
        let px_count = (info.width as usize).checked_mul(info.height as usize)?;
        let rgba = match info.color_type {
            png::ColorType::Rgba => src.to_vec(),
            png::ColorType::Rgb => {
                let mut out = Vec::with_capacity(px_count * 4);
                for chunk in src.chunks_exact(3) {
                    out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity(px_count * 4);
                for chunk in src.chunks_exact(2) {
                    out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity(px_count * 4);
                for &g in src {
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                out
            }
            _ => return None,
        };
        return Some(VrmTexture {
            width: info.width,
            height: info.height,
            rgba,
        });
    }

    if is_jpeg {
        let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(raw));
        let pixels = decoder.decode().ok()?;
        let info = decoder.info()?;
        let px_count = (info.width as usize).checked_mul(info.height as usize)?;
        let rgba = match info.pixel_format {
            jpeg_decoder::PixelFormat::RGB24 => {
                let mut out = Vec::with_capacity(px_count * 4);
                for chunk in pixels.chunks_exact(3) {
                    out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
                }
                out
            }
            jpeg_decoder::PixelFormat::L8 => {
                let mut out = Vec::with_capacity(px_count * 4);
                for &g in &pixels {
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                out
            }
            _ => return None,
        };
        return Some(VrmTexture {
            width: u32::from(info.width),
            height: u32::from(info.height),
            rgba,
        });
    }

    None
}

fn parse_materials(root: &JsonValue) -> Vec<VrmMaterial> {
    let Some(arr) = root.get("materials").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let vrm0_mat_props = root
        .get("extensions")
        .and_then(|e| e.get("VRM"))
        .and_then(|v| v.get("materialProperties"))
        .and_then(JsonValue::as_array);
    let mut out = Vec::with_capacity(arr.len());
    for (idx, jm) in arr.iter().enumerate() {
        let mut mat = VrmMaterial::default();
        if let Some(pbr) = jm.get("pbrMetallicRoughness") {
            if let Some(arr) = pbr.get("baseColorFactor").and_then(JsonValue::as_array)
                && arr.len() == 4
            {
                for i in 0..4 {
                    mat.base_color_factor[i] = arr[i].as_f32().unwrap_or(1.0);
                }
            }
            mat.base_color_texture = pbr
                .get("baseColorTexture")
                .and_then(|t| t.get("index"))
                .and_then(JsonValue::as_usize);
        }
        if let Some(sc) = jm
            .get("extensions")
            .and_then(|e| e.get("VRMC_materials_mtoon"))
            .and_then(|m| m.get("shadeColorFactor"))
            .and_then(JsonValue::as_array)
            && sc.len() >= 3
        {
            mat.shade_color_factor = [
                sc[0].as_f32().unwrap_or(0.86).clamp(0.0, 1.0),
                sc[1].as_f32().unwrap_or(0.78).clamp(0.0, 1.0),
                sc[2].as_f32().unwrap_or(0.76).clamp(0.0, 1.0),
                1.0,
            ];
        } else if let Some(sc) = vrm0_mat_props
            .and_then(|a| a.get(idx))
            .and_then(|mp| mp.get("vectorProperties"))
            .and_then(|vp| vp.get("_ShadeColor"))
            .and_then(JsonValue::as_array)
            && sc.len() >= 3
        {
            let r = sc[0].as_f32().unwrap_or(0.93).clamp(0.0, 1.0).powf(2.2);
            let g = sc[1].as_f32().unwrap_or(0.89).clamp(0.0, 1.0).powf(2.2);
            let b = sc[2].as_f32().unwrap_or(0.88).clamp(0.0, 1.0).powf(2.2);
            mat.shade_color_factor = [r, g, b, 1.0];
        }
        if let Some(mode) = jm.get("alphaMode").and_then(JsonValue::as_str) {
            mat.alpha_mode = match mode {
                "MASK" => AlphaMode::Mask,
                "BLEND" => AlphaMode::Blend,
                _ => AlphaMode::Opaque,
            };
        }
        if let Some(cutoff) = jm.get("alphaCutoff").and_then(JsonValue::as_f32) {
            mat.alpha_cutoff = cutoff;
        }
        if let Some(ds) = jm.get("doubleSided").and_then(JsonValue::as_bool) {
            mat.double_sided = ds;
        }
        out.push(mat);
    }
    out
}

fn parse_mesh_primitives(
    gltf: &GltfReader<'_>,
    mesh_idx: usize,
    skin_index: Option<usize>,
    owner_node: usize,
    material_count: usize,
) -> Vec<VrmMesh> {
    let Some(mesh) = gltf
        .root
        .get("meshes")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.get(mesh_idx))
    else {
        return Vec::new();
    };
    let Some(prims) = mesh.get("primitives").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for prim in prims {
        // Only triangles (mode 4 or omitted)
        let mode = prim.get("mode").and_then(JsonValue::as_u64).unwrap_or(4);
        if mode != 4 {
            continue;
        }
        let Some(attrs) = prim.get("attributes") else {
            continue;
        };
        let Some(pos_acc) = attrs.get("POSITION").and_then(JsonValue::as_usize) else {
            continue;
        };
        let Some(positions) = gltf.read_vec3_accessor(pos_acc) else {
            continue;
        };
        let vcount = positions.len();
        if vcount == 0 {
            continue;
        }
        let normals = attrs
            .get("NORMAL")
            .and_then(JsonValue::as_usize)
            .and_then(|acc| gltf.read_vec3_accessor(acc));
        let uvs = attrs
            .get("TEXCOORD_0")
            .and_then(JsonValue::as_usize)
            .and_then(|acc| gltf.read_vec2_accessor(acc));
        let joints = attrs
            .get("JOINTS_0")
            .and_then(JsonValue::as_usize)
            .and_then(|acc| gltf.read_joints_accessor(acc));
        let weights = attrs
            .get("WEIGHTS_0")
            .and_then(JsonValue::as_usize)
            .and_then(|acc| gltf.read_weights_accessor(acc));

        let mut vertices = Vec::with_capacity(vcount);
        for i in 0..vcount {
            let mut w = weights
                .as_ref()
                .and_then(|ws| ws.get(i).copied())
                .unwrap_or([1.0, 0.0, 0.0, 0.0]);
            let sum = w[0] + w[1] + w[2] + w[3];
            if sum > 1e-6 {
                let inv = 1.0 / sum;
                w = [w[0] * inv, w[1] * inv, w[2] * inv, w[3] * inv];
            } else {
                w = [1.0, 0.0, 0.0, 0.0];
            }
            let j = joints
                .as_ref()
                .and_then(|js| js.get(i).copied())
                .unwrap_or([0, 0, 0, 0]);
            vertices.push(GpuVertex {
                pos: positions[i],
                normal: normals
                    .as_ref()
                    .and_then(|ns| ns.get(i).copied())
                    .unwrap_or([0.0, 1.0, 0.0]),
                uv: uvs
                    .as_ref()
                    .and_then(|ts| ts.get(i).copied())
                    .unwrap_or([0.0, 0.0]),
                joints: [
                    j[0].min((MAX_JOINTS - 1) as u32),
                    j[1].min((MAX_JOINTS - 1) as u32),
                    j[2].min((MAX_JOINTS - 1) as u32),
                    j[3].min((MAX_JOINTS - 1) as u32),
                ],
                weights: w,
            });
        }

        let indices = if let Some(idx_acc) = prim.get("indices").and_then(JsonValue::as_usize) {
            gltf.read_indices_accessor(idx_acc).unwrap_or_default()
        } else {
            (0..vcount as u32).collect()
        };
        if indices.len() < 3 {
            continue;
        }
        let mat_idx = prim
            .get("material")
            .and_then(JsonValue::as_usize)
            .filter(|&m| m < material_count)
            .unwrap_or(0);

        out.push(VrmMesh {
            vertices,
            indices,
            material_index: mat_idx,
            skin_index,
            owner_node: Some(owner_node),
        });
    }
    out
}

fn parse_vrm1_spring_bones(
    sb: &JsonValue,
    node_count: usize,
    colliders: &mut Vec<SpringCollider>,
    chains: &mut Vec<SpringChain>,
) {
    if let Some(cols) = sb.get("colliders").and_then(JsonValue::as_array) {
        for col in cols {
            let Some(node) = col.get("node").and_then(JsonValue::as_usize) else {
                continue;
            };
            if node >= node_count {
                continue;
            }
            let Some(shape_obj) = col.get("shape") else {
                continue;
            };
            let shape = if let Some(sph) = shape_obj.get("sphere") {
                ColliderShape::Sphere {
                    offset: read_vec3(sph.get("offset"), Vec3::ZERO),
                    radius: sph.get("radius").and_then(JsonValue::as_f32).unwrap_or(0.05),
                }
            } else if let Some(cap) = shape_obj.get("capsule") {
                ColliderShape::Capsule {
                    offset: read_vec3(cap.get("offset"), Vec3::ZERO),
                    tail: read_vec3(cap.get("tail"), Vec3::ZERO),
                    radius: cap.get("radius").and_then(JsonValue::as_f32).unwrap_or(0.05),
                }
            } else {
                continue;
            };
            colliders.push(SpringCollider { node, shape });
        }
    }

    let groups: Vec<Vec<usize>> = sb
        .get("colliderGroups")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .map(|g| {
                    g.get("colliders")
                        .and_then(JsonValue::as_array)
                        .map(|cs| {
                            cs.iter()
                                .filter_map(JsonValue::as_usize)
                                .filter(|&idx| idx < colliders.len())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default();

    if let Some(springs) = sb.get("springs").and_then(JsonValue::as_array) {
        for (idx, sp) in springs.iter().enumerate() {
            let name = sp
                .get("name")
                .and_then(JsonValue::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("spring_{idx}"));
            let center_node = sp
                .get("center")
                .and_then(JsonValue::as_usize)
                .filter(|&n| n < node_count);
            let mut collider_indices = Vec::new();
            if let Some(cgs) = sp.get("colliderGroups").and_then(JsonValue::as_array) {
                for cg in cgs {
                    if let Some(gidx) = cg.as_usize()
                        && let Some(list) = groups.get(gidx)
                    {
                        collider_indices.extend_from_slice(list);
                    }
                }
            }
            let mut joints = Vec::new();
            if let Some(js) = sp.get("joints").and_then(JsonValue::as_array) {
                for j in js {
                    let Some(node) = j.get("node").and_then(JsonValue::as_usize) else {
                        continue;
                    };
                    if node >= node_count {
                        continue;
                    }
                    let gravity_dir =
                        read_vec3(j.get("gravityDir"), Vec3::new(0.0, -1.0, 0.0)).normalize_or_zero();
                    joints.push(SpringJoint {
                        node,
                        stiffness: j.get("stiffness").and_then(JsonValue::as_f32).unwrap_or(1.0),
                        gravity_power: j
                            .get("gravityPower")
                            .and_then(JsonValue::as_f32)
                            .unwrap_or(0.0),
                        gravity_dir: if gravity_dir.length_sq() > 1e-6 {
                            gravity_dir
                        } else {
                            Vec3::new(0.0, -1.0, 0.0)
                        },
                        drag_force: j
                            .get("dragForce")
                            .and_then(JsonValue::as_f32)
                            .unwrap_or(0.4)
                            .clamp(0.0, 1.0),
                        hit_radius: j.get("hitRadius").and_then(JsonValue::as_f32).unwrap_or(0.0),
                    });
                }
            }
            if !joints.is_empty() {
                chains.push(SpringChain {
                    name,
                    joints,
                    collider_indices,
                    center_node,
                });
            }
        }
    }
}

fn parse_vrm0_spring_bones(
    sec: &JsonValue,
    nodes: &[VrmNode],
    colliders: &mut Vec<SpringCollider>,
    chains: &mut Vec<SpringChain>,
) {
    let mut group_map: Vec<Vec<usize>> = Vec::new();
    if let Some(cgs) = sec.get("colliderGroups").and_then(JsonValue::as_array) {
        for cg in cgs {
            let mut indices = Vec::new();
            if let Some(node) = cg.get("node").and_then(JsonValue::as_usize)
                && node < nodes.len()
                && let Some(cols) = cg.get("colliders").and_then(JsonValue::as_array)
            {
                for col in cols {
                    let offset = read_vec3_obj(col.get("offset"), Vec3::ZERO);
                    let radius = col.get("radius").and_then(JsonValue::as_f32).unwrap_or(0.05);
                    let idx = colliders.len();
                    colliders.push(SpringCollider {
                        node,
                        shape: ColliderShape::Sphere { offset, radius },
                    });
                    indices.push(idx);
                }
            }
            group_map.push(indices);
        }
    }

    if let Some(bgs) = sec.get("boneGroups").and_then(JsonValue::as_array) {
        for (idx, bg) in bgs.iter().enumerate() {
            let comment = bg
                .get("comment")
                .and_then(JsonValue::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("bone_group_{idx}"));
            let stiffness = bg.get("stiffiness").and_then(JsonValue::as_f32).unwrap_or(1.0);
            let gravity_power = bg
                .get("gravityPower")
                .and_then(JsonValue::as_f32)
                .unwrap_or(0.0);
            let gravity_dir = read_vec3_obj(bg.get("gravityDir"), Vec3::new(0.0, -1.0, 0.0));
            let drag_force = bg
                .get("dragForce")
                .and_then(JsonValue::as_f32)
                .unwrap_or(0.4)
                .clamp(0.0, 1.0);
            let hit_radius = bg.get("hitRadius").and_then(JsonValue::as_f32).unwrap_or(0.02);
            let center_node = bg
                .get("center")
                .and_then(JsonValue::as_f64)
                .and_then(|v| if v >= 0.0 { Some(v as usize) } else { None })
                .filter(|&n| n < nodes.len());

            let mut collider_indices = Vec::new();
            if let Some(cgs) = bg.get("colliderGroups").and_then(JsonValue::as_array) {
                for cg in cgs {
                    if let Some(gidx) = cg.as_usize()
                        && let Some(list) = group_map.get(gidx)
                    {
                        collider_indices.extend_from_slice(list);
                    }
                }
            }

            if let Some(roots) = bg.get("bones").and_then(JsonValue::as_array) {
                for (r_idx, root_val) in roots.iter().enumerate() {
                    let Some(root_node) = root_val.as_usize() else {
                        continue;
                    };
                    if root_node >= nodes.len() {
                        continue;
                    }
                    // Flatten single linear chain per root (first child descent).
                    let mut joints = Vec::new();
                    let mut cur = Some(root_node);
                    let mut guard = 0usize;
                    while let Some(n) = cur {
                        if guard > 32 {
                            break;
                        }
                        guard += 1;
                        joints.push(SpringJoint {
                            node: n,
                            stiffness,
                            gravity_power,
                            gravity_dir: if gravity_dir.length_sq() > 1e-6 {
                                gravity_dir.normalize_or_zero()
                            } else {
                                Vec3::new(0.0, -1.0, 0.0)
                            },
                            drag_force,
                            hit_radius,
                        });
                        cur = nodes[n].children.first().copied().filter(|&c| c < nodes.len());
                    }
                    if !joints.is_empty() {
                        chains.push(SpringChain {
                            name: format!("{comment}_{r_idx}"),
                            joints,
                            collider_indices: collider_indices.clone(),
                            center_node,
                        });
                    }
                }
            }
        }
    }
}

struct GltfReader<'a> {
    root: &'a JsonValue,
    bin: &'a [u8],
}

struct AccessorInfo<'a> {
    data: &'a [u8],
    count: usize,
    stride: usize,
    component_type: u64,
    normalized: bool,
}

impl<'a> GltfReader<'a> {
    fn buffer_view_bytes(&self, bv_idx: usize) -> Option<&'a [u8]> {
        let bv = self
            .root
            .get("bufferViews")
            .and_then(JsonValue::as_array)?
            .get(bv_idx)?;
        let offset = bv.get("byteOffset").and_then(JsonValue::as_usize).unwrap_or(0);
        let len = bv.get("byteLength").and_then(JsonValue::as_usize)?;
        let end = offset.checked_add(len)?;
        self.bin.get(offset..end)
    }

    fn accessor_info(&self, acc_idx: usize) -> Option<AccessorInfo<'a>> {
        let acc = self
            .root
            .get("accessors")
            .and_then(JsonValue::as_array)?
            .get(acc_idx)?;
        let bv_idx = acc.get("bufferView").and_then(JsonValue::as_usize)?;
        let bv = self
            .root
            .get("bufferViews")
            .and_then(JsonValue::as_array)?
            .get(bv_idx)?;
        let bv_bytes = self.buffer_view_bytes(bv_idx)?;
        let acc_offset = acc.get("byteOffset").and_then(JsonValue::as_usize).unwrap_or(0);
        let data = bv_bytes.get(acc_offset..)?;
        let count = acc.get("count").and_then(JsonValue::as_usize)?;
        let component_type = acc.get("componentType").and_then(JsonValue::as_u64)?;
        let type_str = acc.get("type").and_then(JsonValue::as_str)?;
        let normalized = acc.get("normalized").and_then(JsonValue::as_bool).unwrap_or(false);
        let elem_size = match component_type {
            5120 | 5121 => 1usize,
            5122 | 5123 => 2usize,
            5125 | 5126 => 4usize,
            _ => return None,
        };
        let comp_count = match type_str {
            "SCALAR" => 1usize,
            "VEC2" => 2usize,
            "VEC3" => 3usize,
            "VEC4" => 4usize,
            "MAT4" => 16usize,
            _ => return None,
        };
        let packed_stride = elem_size * comp_count;
        let stride = bv
            .get("byteStride")
            .and_then(JsonValue::as_usize)
            .filter(|&s| s >= packed_stride)
            .unwrap_or(packed_stride);
        Some(AccessorInfo {
            data,
            count,
            stride,
            component_type,
            normalized,
        })
    }

    fn read_vec2_accessor(&self, acc_idx: usize) -> Option<Vec<[f32; 2]>> {
        let info = self.accessor_info(acc_idx)?;
        let mut out = Vec::with_capacity(info.count);
        for i in 0..info.count {
            let base = i * info.stride;
            let x = read_component_f32(info.data, base, info.component_type, info.normalized)?;
            let step = component_size(info.component_type);
            let y = read_component_f32(info.data, base + step, info.component_type, info.normalized)?;
            out.push([x, y]);
        }
        Some(out)
    }

    fn read_vec3_accessor(&self, acc_idx: usize) -> Option<Vec<[f32; 3]>> {
        let info = self.accessor_info(acc_idx)?;
        if info.component_type != 5126 {
            return None;
        }
        let mut out = Vec::with_capacity(info.count);
        for i in 0..info.count {
            let base = i * info.stride;
            let x = read_f32(info.data, base)?;
            let y = read_f32(info.data, base + 4)?;
            let z = read_f32(info.data, base + 8)?;
            out.push([x, y, z]);
        }
        Some(out)
    }

    fn read_joints_accessor(&self, acc_idx: usize) -> Option<Vec<[u32; 4]>> {
        let info = self.accessor_info(acc_idx)?;
        let mut out = Vec::with_capacity(info.count);
        let step = component_size(info.component_type);
        for i in 0..info.count {
            let base = i * info.stride;
            let mut j = [0u32; 4];
            for k in 0..4 {
                j[k] = read_component_u32(info.data, base + k * step, info.component_type)?;
            }
            out.push(j);
        }
        Some(out)
    }

    fn read_weights_accessor(&self, acc_idx: usize) -> Option<Vec<[f32; 4]>> {
        let info = self.accessor_info(acc_idx)?;
        let mut out = Vec::with_capacity(info.count);
        let step = component_size(info.component_type);
        for i in 0..info.count {
            let base = i * info.stride;
            let mut w = [0.0f32; 4];
            for k in 0..4 {
                w[k] = read_component_f32(
                    info.data,
                    base + k * step,
                    info.component_type,
                    info.normalized,
                )?;
            }
            out.push(w);
        }
        Some(out)
    }

    fn read_indices_accessor(&self, acc_idx: usize) -> Option<Vec<u32>> {
        let info = self.accessor_info(acc_idx)?;
        let mut out = Vec::with_capacity(info.count);
        for i in 0..info.count {
            let base = i * info.stride;
            out.push(read_component_u32(info.data, base, info.component_type)?);
        }
        Some(out)
    }

    fn read_mat4_accessor(&self, acc_idx: usize) -> Option<Vec<Mat4>> {
        let info = self.accessor_info(acc_idx)?;
        if info.component_type != 5126 {
            return None;
        }
        let mut out = Vec::with_capacity(info.count);
        for i in 0..info.count {
            let base = i * info.stride;
            let mut m = [0.0f32; 16];
            for k in 0..16 {
                m[k] = read_f32(info.data, base + k * 4)?;
            }
            out.push(Mat4::from_cols_array(m));
        }
        Some(out)
    }
}

fn component_size(component_type: u64) -> usize {
    match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => 1,
    }
}

fn read_f32(data: &[u8], off: usize) -> Option<f32> {
    let b = data.get(off..off + 4)?;
    Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_component_u32(data: &[u8], off: usize, component_type: u64) -> Option<u32> {
    match component_type {
        5121 => data.get(off).map(|&b| u32::from(b)),
        5123 => {
            let b = data.get(off..off + 2)?;
            Some(u32::from(u16::from_le_bytes([b[0], b[1]])))
        }
        5125 => {
            let b = data.get(off..off + 4)?;
            Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        _ => None,
    }
}

fn read_component_f32(data: &[u8], off: usize, component_type: u64, normalized: bool) -> Option<f32> {
    match component_type {
        5126 => read_f32(data, off),
        5121 => {
            let v = f32::from(*data.get(off)?);
            Some(if normalized { v / 255.0 } else { v })
        }
        5123 => {
            let b = data.get(off..off + 2)?;
            let v = f32::from(u16::from_le_bytes([b[0], b[1]]));
            Some(if normalized { v / 65535.0 } else { v })
        }
        _ => None,
    }
}

fn read_vec3(v: Option<&JsonValue>, default: Vec3) -> Vec3 {
    let Some(arr) = v.and_then(JsonValue::as_array) else {
        return default;
    };
    if arr.len() != 3 {
        return default;
    }
    Vec3::new(
        arr[0].as_f32().unwrap_or(default.x),
        arr[1].as_f32().unwrap_or(default.y),
        arr[2].as_f32().unwrap_or(default.z),
    )
}

fn read_vec3_obj(v: Option<&JsonValue>, default: Vec3) -> Vec3 {
    let Some(v) = v else {
        return default;
    };
    Vec3::new(
        v.get("x").and_then(JsonValue::as_f32).unwrap_or(default.x),
        v.get("y").and_then(JsonValue::as_f32).unwrap_or(default.y),
        v.get("z").and_then(JsonValue::as_f32).unwrap_or(default.z),
    )
}

fn read_quat(v: Option<&JsonValue>, default: Quat) -> Quat {
    let Some(arr) = v.and_then(JsonValue::as_array) else {
        return default;
    };
    if arr.len() != 4 {
        return default;
    }
    Quat::from_xyzw(
        arr[0].as_f32().unwrap_or(default.x),
        arr[1].as_f32().unwrap_or(default.y),
        arr[2].as_f32().unwrap_or(default.z),
        arr[3].as_f32().unwrap_or(default.w),
    )
    .normalize()
}

/// Builds a stylized humanoid test avatar (~1.72m tall) with a 4-panel pleated skirt
/// and twin long hair strands driven by real SpringBone physics + thigh colliders.
pub fn build_procedural_test_avatar() -> VrmModel {
    let mut nodes: Vec<VrmNode> = Vec::new();
    let add_node = |nodes: &mut Vec<VrmNode>, name: &str, parent: Option<usize>, t: Vec3| -> usize {
        let idx = nodes.len();
        nodes.push(VrmNode {
            name: name.to_owned(),
            parent,
            children: Vec::new(),
            rest_translation: t,
            rest_rotation: Quat::IDENTITY,
            rest_scale: Vec3::new(1.0, 1.0, 1.0),
        });
        if let Some(p) = parent {
            nodes[p].children.push(idx);
        }
        idx
    };

    let hips = add_node(&mut nodes, "Hips", None, Vec3::new(0.0, 0.90, 0.0));
    let spine = add_node(&mut nodes, "Spine", Some(hips), Vec3::new(0.0, 0.16, 0.0));
    let chest = add_node(&mut nodes, "Chest", Some(spine), Vec3::new(0.0, 0.22, 0.0));
    let neck = add_node(&mut nodes, "Neck", Some(chest), Vec3::new(0.0, 0.16, 0.0));
    let head = add_node(&mut nodes, "Head", Some(neck), Vec3::new(0.0, 0.08, 0.0));

    let l_uarm = add_node(&mut nodes, "LeftUpperArm", Some(chest), Vec3::new(0.18, 0.12, 0.0));
    let l_larm = add_node(&mut nodes, "LeftLowerArm", Some(l_uarm), Vec3::new(0.0, -0.26, 0.0));
    let r_uarm = add_node(&mut nodes, "RightUpperArm", Some(chest), Vec3::new(-0.18, 0.12, 0.0));
    let r_larm = add_node(&mut nodes, "RightLowerArm", Some(r_uarm), Vec3::new(0.0, -0.26, 0.0));

    let l_uleg = add_node(&mut nodes, "LeftUpperLeg", Some(hips), Vec3::new(0.10, -0.04, 0.0));
    let l_lleg = add_node(&mut nodes, "LeftLowerLeg", Some(l_uleg), Vec3::new(0.0, -0.43, 0.0));
    let r_uleg = add_node(&mut nodes, "RightUpperLeg", Some(hips), Vec3::new(-0.10, -0.04, 0.0));
    let r_lleg = add_node(&mut nodes, "RightLowerLeg", Some(r_uleg), Vec3::new(0.0, -0.43, 0.0));

    // Skirt root bones around hips (front, back, left, right)
    let skirt_defs = [
        ("SkirtF", Vec3::new(0.0, -0.02, 0.11)),
        ("SkirtB", Vec3::new(0.0, -0.02, -0.11)),
        ("SkirtL", Vec3::new(0.13, -0.02, 0.0)),
        ("SkirtR", Vec3::new(-0.13, -0.02, 0.0)),
    ];
    let mut skirt_chains = Vec::new();
    for (label, offset) in skirt_defs {
        let s0 = add_node(&mut nodes, &format!("{label}_0"), Some(hips), offset);
        let s1 = add_node(&mut nodes, &format!("{label}_1"), Some(s0), Vec3::new(0.0, -0.20, 0.0));
        let s2 = add_node(&mut nodes, &format!("{label}_2"), Some(s1), Vec3::new(0.0, -0.20, 0.0));
        skirt_chains.push((label, [s0, s1, s2]));
    }

    // Twin hair strands attached to head
    let hair_l0 = add_node(&mut nodes, "HairL_0", Some(head), Vec3::new(0.14, 0.16, -0.04));
    let hair_l1 = add_node(&mut nodes, "HairL_1", Some(hair_l0), Vec3::new(0.0, -0.24, 0.0));
    let hair_l2 = add_node(&mut nodes, "HairL_2", Some(hair_l1), Vec3::new(0.0, -0.24, 0.0));
    let hair_r0 = add_node(&mut nodes, "HairR_0", Some(head), Vec3::new(-0.14, 0.16, -0.04));
    let hair_r1 = add_node(&mut nodes, "HairR_1", Some(hair_r0), Vec3::new(0.0, -0.24, 0.0));
    let hair_r2 = add_node(&mut nodes, "HairR_2", Some(hair_r1), Vec3::new(0.0, -0.24, 0.0));

    let topo_order = build_topo_order(&mut nodes);

    // Compute rest world transforms to build inverseBindMatrices
    let mut world = vec![Mat4::IDENTITY; nodes.len()];
    for &idx in &topo_order {
        let local = nodes[idx].rest_local_matrix();
        world[idx] = match nodes[idx].parent {
            Some(p) => world[p].mul(local),
            None => local,
        };
    }

    let joints: Vec<usize> = (0..nodes.len()).collect();
    let ibm: Vec<Mat4> = joints.iter().map(|&j| world[j].inverse_trs()).collect();
    let skins = vec![VrmSkin {
        joints,
        inverse_bind_matrices: ibm,
    }];

    // Build simple colored materials (textures 0..5)
    let materials = vec![
        VrmMaterial { base_color_factor: [1.0, 0.87, 0.78, 1.0], ..Default::default() }, // 0 skin
        VrmMaterial { base_color_factor: [0.95, 0.96, 1.0, 1.0], ..Default::default() }, // 1 blouse
        VrmMaterial { base_color_factor: [0.22, 0.36, 0.68, 1.0], ..Default::default() }, // 2 skirt / ribbon
        VrmMaterial { base_color_factor: [0.28, 0.20, 0.42, 1.0], ..Default::default() }, // 3 hair
        VrmMaterial { base_color_factor: [0.16, 0.16, 0.20, 1.0], ..Default::default() }, // 4 boots
    ];

    let mut meshes = Vec::new();
    let push_box = |meshes: &mut Vec<VrmMesh>, node_idx: usize, center: Vec3, half: Vec3, mat_idx: usize| {
        let base = world[node_idx].translation();
        let (verts, idxs) = make_box_geometry(base + center, half, node_idx as u32);
        meshes.push(VrmMesh {
            vertices: verts,
            indices: idxs,
            material_index: mat_idx,
            skin_index: Some(0),
            owner_node: None,
        });
    };

    // Body parts
    push_box(&mut meshes, head, Vec3::new(0.0, 0.11, 0.0), Vec3::new(0.115, 0.115, 0.115), 0);
    push_box(&mut meshes, head, Vec3::new(0.0, 0.22, -0.01), Vec3::new(0.125, 0.035, 0.125), 3); // hair cap
    push_box(&mut meshes, spine, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.11, 0.11, 0.075), 1);
    push_box(&mut meshes, chest, Vec3::new(0.0, 0.02, 0.0), Vec3::new(0.13, 0.12, 0.085), 1);
    push_box(&mut meshes, chest, Vec3::new(0.0, 0.10, 0.09), Vec3::new(0.045, 0.04, 0.02), 2); // ribbon
    push_box(&mut meshes, l_uarm, Vec3::new(0.0, -0.12, 0.0), Vec3::new(0.045, 0.12, 0.045), 1);
    push_box(&mut meshes, l_larm, Vec3::new(0.0, -0.12, 0.0), Vec3::new(0.038, 0.12, 0.038), 0);
    push_box(&mut meshes, r_uarm, Vec3::new(0.0, -0.12, 0.0), Vec3::new(0.045, 0.12, 0.045), 1);
    push_box(&mut meshes, r_larm, Vec3::new(0.0, -0.12, 0.0), Vec3::new(0.038, 0.12, 0.038), 0);
    push_box(&mut meshes, l_uleg, Vec3::new(0.0, -0.20, 0.0), Vec3::new(0.055, 0.20, 0.055), 0);
    push_box(&mut meshes, l_lleg, Vec3::new(0.0, -0.21, 0.0), Vec3::new(0.052, 0.21, 0.055), 4);
    push_box(&mut meshes, r_uleg, Vec3::new(0.0, -0.20, 0.0), Vec3::new(0.055, 0.20, 0.055), 0);
    push_box(&mut meshes, r_lleg, Vec3::new(0.0, -0.21, 0.0), Vec3::new(0.052, 0.21, 0.055), 4);

    // Skirt panels (flared slightly outward)
    for (label, [s0, s1, s2]) in &skirt_chains {
        let (half_x, half_z, flare) = match *label {
            "SkirtF" => (0.16, 0.02, Vec3::new(0.0, 0.0, 0.03)),
            "SkirtB" => (0.16, 0.02, Vec3::new(0.0, 0.0, -0.03)),
            "SkirtL" => (0.02, 0.13, Vec3::new(0.03, 0.0, 0.0)),
            _ => (0.02, 0.13, Vec3::new(-0.03, 0.0, 0.0)),
        };
        push_box(&mut meshes, *s0, Vec3::new(0.0, -0.10, 0.0) + flare * 0.5, Vec3::new(half_x, 0.105, half_z), 2);
        push_box(&mut meshes, *s1, Vec3::new(0.0, -0.10, 0.0) + flare * 1.1, Vec3::new(half_x * 1.15, 0.105, half_z * 1.15), 2);
        push_box(&mut meshes, *s2, Vec3::new(0.0, -0.08, 0.0) + flare * 1.8, Vec3::new(half_x * 1.28, 0.085, half_z * 1.28), 2);
    }

    // Twin hair strands
    for [h0, h1, h2] in [[hair_l0, hair_l1, hair_l2], [hair_r0, hair_r1, hair_r2]] {
        push_box(&mut meshes, h0, Vec3::new(0.0, -0.12, 0.0), Vec3::new(0.038, 0.12, 0.035), 3);
        push_box(&mut meshes, h1, Vec3::new(0.0, -0.12, 0.0), Vec3::new(0.032, 0.12, 0.030), 3);
        push_box(&mut meshes, h2, Vec3::new(0.0, -0.11, 0.0), Vec3::new(0.026, 0.11, 0.025), 3);
    }

    let mut humanoid = HumanoidBones::default();
    humanoid.hips = Some(hips);
    humanoid.spine = Some(spine);
    humanoid.chest = Some(chest);
    humanoid.neck = Some(neck);
    humanoid.head = Some(head);
    humanoid.left_upper_arm = Some(l_uarm);
    humanoid.left_lower_arm = Some(l_larm);
    humanoid.right_upper_arm = Some(r_uarm);
    humanoid.right_lower_arm = Some(r_larm);
    humanoid.left_upper_leg = Some(l_uleg);
    humanoid.left_lower_leg = Some(l_lleg);
    humanoid.right_upper_leg = Some(r_uleg);
    humanoid.right_lower_leg = Some(r_lleg);

    // Thigh sphere colliders so skirt swings outward instead of clipping through legs
    let spring_colliders = vec![
        SpringCollider {
            node: l_uleg,
            shape: ColliderShape::Sphere {
                offset: Vec3::new(0.0, -0.18, 0.0),
                radius: 0.11,
            },
        },
        SpringCollider {
            node: r_uleg,
            shape: ColliderShape::Sphere {
                offset: Vec3::new(0.0, -0.18, 0.0),
                radius: 0.11,
            },
        },
    ];

    let mut spring_chains = Vec::new();
    for (label, [s0, s1, s2]) in skirt_chains {
        spring_chains.push(SpringChain {
            name: label.to_owned(),
            joints: vec![s0, s1, s2]
                .into_iter()
                .map(|node| SpringJoint {
                    node,
                    stiffness: 1.2,
                    gravity_power: 0.55,
                    gravity_dir: Vec3::new(0.0, -1.0, 0.0),
                    drag_force: 0.35,
                    hit_radius: 0.04,
                })
                .collect(),
            collider_indices: vec![0, 1],
            center_node: None,
        });
    }
    for (label, [h0, h1, h2]) in [("HairL", [hair_l0, hair_l1, hair_l2]), ("HairR", [hair_r0, hair_r1, hair_r2])] {
        spring_chains.push(SpringChain {
            name: label.to_owned(),
            joints: vec![h0, h1, h2]
                .into_iter()
                .map(|node| SpringJoint {
                    node,
                    stiffness: 0.9,
                    gravity_power: 0.7,
                    gravity_dir: Vec3::new(0.0, -1.0, 0.0),
                    drag_force: 0.30,
                    hit_radius: 0.03,
                })
                .collect(),
            collider_indices: Vec::new(),
            center_node: None,
        });
    }

    VrmModel {
        name: "procedural_test_avatar".to_owned(),
        version: VrmVersion::Vrm1,
        nodes,
        topo_order,
        skins,
        meshes,
        materials,
        textures: vec![VrmTexture::white_1x1()],
        humanoid,
        spring_colliders,
        spring_chains,
        height_meters: 1.72,
        min_y: 0.0,
    }
}

fn make_box_geometry(center: Vec3, h: Vec3, joint: u32) -> (Vec<GpuVertex>, Vec<u32>) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]),
        ([0.0, 0.0, -1.0], [[1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0]]),
        ([1.0, 0.0, 0.0], [[1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0]]),
        ([-1.0, 0.0, 0.0], [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]]),
        ([0.0, 1.0, 0.0], [[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0]]),
        ([0.0, -1.0, 0.0], [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]]),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, corners) in faces {
        let base = verts.len() as u32;
        for (c, uv) in corners.iter().zip(uvs.iter()) {
            verts.push(GpuVertex {
                pos: [center.x + c[0] * h.x, center.y + c[1] * h.y, center.z + c[2] * h.z],
                normal: n,
                uv: *uv,
                joints: [joint, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_avatar_has_springs_and_valid_indices() {
        let m = build_procedural_test_avatar();
        assert!(!m.meshes.is_empty());
        assert_eq!(m.spring_chains.len(), 6);
        assert_eq!(m.spring_colliders.len(), 2);
        for mesh in &m.meshes {
            for &idx in &mesh.indices {
                assert!((idx as usize) < mesh.vertices.len());
            }
        }
    }

    #[test]
    fn parse_mtoon_shade_colors_vrm0_and_vrm1() {
        let vrm0_json = JsonValue::parse(
            r#"{
                "materials": [{}, {}],
                "extensions": {
                    "VRM": {
                        "materialProperties": [
                            { "vectorProperties": { "_ShadeColor": [0.9686, 0.8118, 0.8588, 1.0] } },
                            {}
                        ]
                    }
                }
            }"#,
        )
        .unwrap();
        let mats0 = parse_materials(&vrm0_json);
        assert_eq!(mats0.len(), 2);
        assert!((mats0[0].shade_color_factor[0] - 0.9686_f32.powf(2.2)).abs() < 1e-3);
        assert!((mats0[0].shade_color_factor[1] - 0.8118_f32.powf(2.2)).abs() < 1e-3);
        assert!((mats0[0].shade_color_factor[2] - 0.8588_f32.powf(2.2)).abs() < 1e-3);
        assert_eq!(mats0[0].shade_color_factor[3], 1.0);
        assert_eq!(mats0[1].shade_color_factor, [0.86, 0.78, 0.76, 1.0]);

        let vrm1_json = JsonValue::parse(
            r#"{
                "materials": [
                    {
                        "extensions": {
                            "VRMC_materials_mtoon": {
                                "shadeColorFactor": [0.80, 0.65, 0.60]
                            }
                        }
                    }
                ]
            }"#,
        )
        .unwrap();
        let mats1 = parse_materials(&vrm1_json);
        assert_eq!(mats1.len(), 1);
        assert!((mats1[0].shade_color_factor[0] - 0.80).abs() < 1e-5);
        assert!((mats1[0].shade_color_factor[1] - 0.65).abs() < 1e-5);
        assert!((mats1[0].shade_color_factor[2] - 0.60).abs() < 1e-5);
        assert_eq!(mats1[0].shade_color_factor[3], 1.0);
    }
}
