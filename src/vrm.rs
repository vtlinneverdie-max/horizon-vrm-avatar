//! Minimal pure-Rust VRM 0.x / 1.0 (GLB / glTF 2.0) parser and procedural test avatar generator.

use std::io::Cursor;

use crate::json::JsonValue;
use crate::math::{Mat4, Quat, Vec3};

pub const MAX_JOINTS: usize = 1024;

/// GPU-ready skinned vertex layout (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
    /// Tangent vector `(tx, ty, tz, bitangent_sign)`.
    pub tangent: [f32; 4],
    /// `xyz` = position-welded smooth geometric normal for outline extrusion,
    /// `w` = `face_factor` in `0.0..=1.0`.
    pub smooth_normal_face: [f32; 4],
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SurfaceKind {
    Cloth = 0,
    FaceSkin = 1,
    Hair = 2,
    Eye = 3,
    Metal = 4,
}

impl SurfaceKind {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

pub fn classify_surface_kind(name: &str) -> SurfaceKind {
    let lower = name.to_ascii_lowercase();

    // 1. Eye (exclude eyelashes / eyebrows)
    let is_lash_or_brow = lower.contains("eyelash")
        || lower.contains("eyebrow")
        || lower.contains("lash")
        || lower.contains("brow")
        || name.contains('睫')
        || name.contains('眉');
    if !is_lash_or_brow
        && (lower.contains("eyehighlight")
            || lower.contains("iris")
            || lower.contains("pupil")
            || lower.contains("eye")
            || name.contains('瞳')
            || name.contains('眼')
            || name.contains('目'))
    {
        return SurfaceKind::Eye;
    }

    // 2. Hair (CJK "头"/"頭" commonly names hair in converted anime/MMD models)
    if lower.contains("hair")
        || lower.contains("bang")
        || lower.contains("ponytail")
        || name.contains('髪')
        || name.contains('发')
        || name.contains('髮')
        || name.contains('头')
        || name.contains('頭')
    {
        return SurfaceKind::Hair;
    }

    // Check leather/metal before Skin so "皮靴"/"皮革" isn't misclassified by '皮'
    let is_metal_or_glossy = lower.contains("metal")
        || lower.contains("gold")
        || lower.contains("silver")
        || lower.contains("armor")
        || lower.contains("gem")
        || lower.contains("glass")
        || lower.contains("leather")
        || name.contains("金属")
        || name.contains("金屬")
        || name.contains("皮靴")
        || name.contains("皮革");

    // 3. Face / Skin
    if !is_metal_or_glossy
        && (lower.contains("face")
            || lower.contains("skin")
            || lower.contains("body")
            || lower.contains("head")
            || name.contains('脸')
            || name.contains('臉')
            || name.contains('肌')
            || name.contains('皮')
            || name.contains('体')
            || name.contains('體'))
    {
        return SurfaceKind::FaceSkin;
    }

    // 4. Metal / Glossy
    if is_metal_or_glossy {
        return SurfaceKind::Metal;
    }

    SurfaceKind::Cloth
}

#[derive(Clone, Debug)]
pub struct VrmMaterial {
    pub name: String,
    pub surface_kind: SurfaceKind,
    pub base_color_factor: [f32; 4],
    pub shade_color_factor: [f32; 4],
    pub base_color_texture: Option<usize>,
    pub shade_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub matcap_texture: Option<usize>,
    pub matcap_factor: [f32; 4],
    pub emission_texture: Option<usize>,
    pub emission_factor: [f32; 4],
    pub rim_texture: Option<usize>,
    pub rim_color: [f32; 4],
    pub rim_fresnel_power: f32,
    pub rim_lift: f32,
    pub rim_lighting_mix: f32,
    /// Canonical VRM 1.0 convention: `dot(N, L) + shading_shift`.
    pub shading_shift: f32,
    /// Canonical VRM 1.0 convention: `linearstep(-(1 - toony), 1 - toony, ...)`.
    pub shading_toony: f32,
    /// `0` = None, `1` = WorldCoordinates, `2` = ScreenCoordinates.
    pub outline_width_mode: u32,
    /// Meters for WorldCoordinates, screen-height fraction for ScreenCoordinates.
    pub outline_width: f32,
    pub outline_width_texture: Option<usize>,
    /// Linear RGB outline color.
    pub outline_color: [f32; 4],
    /// `0` = FixedColor, `1` = MixedLighting.
    pub outline_color_mode: u32,
    pub outline_lighting_mix: f32,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub render_queue: i32,
}

impl Default for VrmMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            surface_kind: SurfaceKind::Cloth,
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            shade_color_factor: [0.86, 0.78, 0.76, 1.0],
            base_color_texture: None,
            shade_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            matcap_texture: None,
            matcap_factor: [1.0, 1.0, 1.0, 1.0],
            emission_texture: None,
            emission_factor: [0.0, 0.0, 0.0, 1.0],
            rim_texture: None,
            rim_color: [0.0, 0.0, 0.0, 1.0],
            rim_fresnel_power: 5.0,
            rim_lift: 0.0,
            rim_lighting_mix: 1.0,
            shading_shift: 0.05,
            shading_toony: 0.75,
            outline_width_mode: 0,
            outline_width: 0.0,
            outline_width_texture: None,
            outline_color: [0.12, 0.08, 0.12, 1.0],
            outline_color_mode: 1,
            outline_lighting_mix: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: true,
            render_queue: 2000,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MorphVertexDelta {
    pub vertex_index: u32,
    pub pos_delta: [f32; 3],
    pub nrm_delta: [f32; 3],
}

#[derive(Clone, Debug, Default)]
pub struct MorphTargetData {
    pub deltas: Vec<MorphVertexDelta>,
}

#[derive(Clone, Debug)]
pub struct VrmMesh {
    pub vertices: Vec<GpuVertex>,
    pub indices: Vec<u32>,
    pub material_index: usize,
    pub skin_index: Option<usize>,
    /// Node index when this mesh is unskinned (rigidly attached to a node).
    pub owner_node: Option<usize>,
    /// Original index into glTF `meshes[]` before multi-primitive flattening.
    pub gltf_mesh_index: usize,
    /// Morph targets for this primitive (empty if mesh has no morph targets).
    pub morph_targets: Vec<MorphTargetData>,
    /// Local-space bounding box center for translucent back-to-front sorting.
    pub bounds_center: [f32; 3],
}

pub fn compute_bounds_center(vertices: &[GpuVertex]) -> [f32; 3] {
    if vertices.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for i in 0..3 {
            let c = v.pos[i];
            if c.is_finite() {
                if c < min_p[i] {
                    min_p[i] = c;
                }
                if c > max_p[i] {
                    max_p[i] = c;
                }
            }
        }
    }
    if !min_p[0].is_finite() {
        return [0.0, 0.0, 0.0];
    }
    [
        (min_p[0] + max_p[0]) * 0.5,
        (min_p[1] + max_p[1]) * 0.5,
        (min_p[2] + max_p[2]) * 0.5,
    ]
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
pub struct FingerBones {
    pub proximal: Option<usize>,
    pub intermediate: Option<usize>,
    pub distal: Option<usize>,
}

impl FingerBones {
    pub fn count(&self) -> usize {
        self.proximal.is_some() as usize
            + self.intermediate.is_some() as usize
            + self.distal.is_some() as usize
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HandBones {
    pub thumb: FingerBones,
    pub index: FingerBones,
    pub middle: FingerBones,
    pub ring: FingerBones,
    pub little: FingerBones,
}

impl HandBones {
    pub fn count(&self) -> usize {
        self.thumb.count()
            + self.index.count()
            + self.middle.count()
            + self.ring.count()
            + self.little.count()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HumanoidBones {
    pub hips: Option<usize>,
    pub spine: Option<usize>,
    pub chest: Option<usize>,
    pub upper_chest: Option<usize>,
    pub neck: Option<usize>,
    pub head: Option<usize>,
    pub left_eye: Option<usize>,
    pub right_eye: Option<usize>,
    pub jaw: Option<usize>,
    pub left_upper_arm: Option<usize>,
    pub left_lower_arm: Option<usize>,
    pub left_hand: Option<usize>,
    pub right_upper_arm: Option<usize>,
    pub right_lower_arm: Option<usize>,
    pub right_hand: Option<usize>,
    pub left_shoulder: Option<usize>,
    pub right_shoulder: Option<usize>,
    pub left_upper_leg: Option<usize>,
    pub left_lower_leg: Option<usize>,
    pub left_foot: Option<usize>,
    pub left_toes: Option<usize>,
    pub right_upper_leg: Option<usize>,
    pub right_lower_leg: Option<usize>,
    pub right_foot: Option<usize>,
    pub right_toes: Option<usize>,
    pub left_fingers: HandBones,
    pub right_fingers: HandBones,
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
            "leftEye" => self.left_eye = Some(node),
            "rightEye" => self.right_eye = Some(node),
            "jaw" => self.jaw = Some(node),
            "leftShoulder" => self.left_shoulder = Some(node),
            "leftUpperArm" => self.left_upper_arm = Some(node),
            "leftLowerArm" => self.left_lower_arm = Some(node),
            "leftHand" => self.left_hand = Some(node),
            "rightShoulder" => self.right_shoulder = Some(node),
            "rightUpperArm" => self.right_upper_arm = Some(node),
            "rightLowerArm" => self.right_lower_arm = Some(node),
            "rightHand" => self.right_hand = Some(node),
            "leftUpperLeg" => self.left_upper_leg = Some(node),
            "leftLowerLeg" => self.left_lower_leg = Some(node),
            "leftFoot" => self.left_foot = Some(node),
            "leftToes" => self.left_toes = Some(node),
            "rightUpperLeg" => self.right_upper_leg = Some(node),
            "rightLowerLeg" => self.right_lower_leg = Some(node),
            "rightFoot" => self.right_foot = Some(node),
            "rightToes" => self.right_toes = Some(node),
            "leftThumbMetacarpal" => self.left_fingers.thumb.proximal = Some(node),
            "leftThumbProximal" => self.left_fingers.thumb.intermediate = Some(node),
            "leftThumbDistal" => self.left_fingers.thumb.distal = Some(node),
            "leftIndexProximal" => self.left_fingers.index.proximal = Some(node),
            "leftIndexIntermediate" => self.left_fingers.index.intermediate = Some(node),
            "leftIndexDistal" => self.left_fingers.index.distal = Some(node),
            "leftMiddleProximal" => self.left_fingers.middle.proximal = Some(node),
            "leftMiddleIntermediate" => self.left_fingers.middle.intermediate = Some(node),
            "leftMiddleDistal" => self.left_fingers.middle.distal = Some(node),
            "leftRingProximal" => self.left_fingers.ring.proximal = Some(node),
            "leftRingIntermediate" => self.left_fingers.ring.intermediate = Some(node),
            "leftRingDistal" => self.left_fingers.ring.distal = Some(node),
            "leftLittleProximal" => self.left_fingers.little.proximal = Some(node),
            "leftLittleIntermediate" => self.left_fingers.little.intermediate = Some(node),
            "leftLittleDistal" => self.left_fingers.little.distal = Some(node),
            "rightThumbMetacarpal" => self.right_fingers.thumb.proximal = Some(node),
            "rightThumbProximal" => self.right_fingers.thumb.intermediate = Some(node),
            "rightThumbDistal" => self.right_fingers.thumb.distal = Some(node),
            "rightIndexProximal" => self.right_fingers.index.proximal = Some(node),
            "rightIndexIntermediate" => self.right_fingers.index.intermediate = Some(node),
            "rightIndexDistal" => self.right_fingers.index.distal = Some(node),
            "rightMiddleProximal" => self.right_fingers.middle.proximal = Some(node),
            "rightMiddleIntermediate" => self.right_fingers.middle.intermediate = Some(node),
            "rightMiddleDistal" => self.right_fingers.middle.distal = Some(node),
            "rightRingProximal" => self.right_fingers.ring.proximal = Some(node),
            "rightRingIntermediate" => self.right_fingers.ring.intermediate = Some(node),
            "rightRingDistal" => self.right_fingers.ring.distal = Some(node),
            "rightLittleProximal" => self.right_fingers.little.proximal = Some(node),
            "rightLittleIntermediate" => self.right_fingers.little.intermediate = Some(node),
            "rightLittleDistal" => self.right_fingers.little.distal = Some(node),
            _ => {}
        }
    }

    pub fn finger_bone_count(&self) -> usize {
        self.left_fingers.count() + self.right_fingers.count()
    }

    pub fn has_eyes(&self) -> bool {
        self.left_eye.is_some() || self.right_eye.is_some()
    }
}

/// Normalizes VRM 0.x humanoid bone names to VRM 1.0 canonical camelCase names.
pub fn normalize_humanoid_bone_name(name: &str, version: VrmVersion) -> String {
    if version == VrmVersion::Vrm0 {
        match name {
            "leftThumbProximal" => return "leftThumbMetacarpal".to_owned(),
            "leftThumbIntermediate" => return "leftThumbProximal".to_owned(),
            "rightThumbProximal" => return "rightThumbMetacarpal".to_owned(),
            "rightThumbIntermediate" => return "rightThumbProximal".to_owned(),
            _ => {}
        }
    }
    name.to_owned()
}

#[derive(Clone, Debug)]
pub enum ColliderShape {
    Sphere { offset: Vec3, radius: f32 },
    Capsule { offset: Vec3, tail: Vec3, radius: f32 },
    Plane { offset: Vec3, normal: Vec3 },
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
    /// True when `heal_missing_cloth_sibling_chains` repaired interleaved static cloth siblings
    /// in this chain's cloth family (retains conservative swing angles to prevent cloth tearing).
    pub has_healed_siblings: bool,
}

#[derive(Clone, Debug)]
pub struct MorphTargetBind {
    pub mesh_index: usize,
    pub morph_target_index: usize,
    /// Normalized weight in `0.0..=1.0`.
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct VrmExpression {
    pub name: String,
    pub preset: Option<String>,
    pub binds: Vec<MorphTargetBind>,
    pub is_binary: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollAxis {
    X,
    Y,
    Z,
}

impl RollAxis {
    pub const fn as_vec3(self) -> Vec3 {
        match self {
            RollAxis::X => Vec3::X,
            RollAxis::Y => Vec3::Y,
            RollAxis::Z => Vec3::Z,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AimAxis {
    PositiveX,
    NegativeX,
    PositiveY,
    NegativeY,
    PositiveZ,
    NegativeZ,
}

impl AimAxis {
    pub const fn as_vec3(self) -> Vec3 {
        match self {
            AimAxis::PositiveX => Vec3::new(1.0, 0.0, 0.0),
            AimAxis::NegativeX => Vec3::new(-1.0, 0.0, 0.0),
            AimAxis::PositiveY => Vec3::new(0.0, 1.0, 0.0),
            AimAxis::NegativeY => Vec3::new(0.0, -1.0, 0.0),
            AimAxis::PositiveZ => Vec3::new(0.0, 0.0, 1.0),
            AimAxis::NegativeZ => Vec3::new(0.0, 0.0, -1.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeConstraintKind {
    Roll {
        source: usize,
        axis: RollAxis,
        weight: f32,
    },
    Aim {
        source: usize,
        axis: AimAxis,
        weight: f32,
    },
    Rotation {
        source: usize,
        weight: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeConstraint {
    pub dst_node: usize,
    pub kind: NodeConstraintKind,
}

impl NodeConstraint {
    pub const fn source(&self) -> usize {
        match self.kind {
            NodeConstraintKind::Roll { source, .. }
            | NodeConstraintKind::Aim { source, .. }
            | NodeConstraintKind::Rotation { source, .. } => source,
        }
    }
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
    /// Canonical VRM 1.0 camelCase bone name -> node index.
    pub humanoid_map: std::collections::BTreeMap<String, usize>,
    pub animations: Vec<crate::gltf_anim::GltfClip>,
    pub anim_overrides: Option<crate::gltf_anim::AnimOverrideConfig>,
    pub spring_colliders: Vec<SpringCollider>,
    pub spring_chains: Vec<SpringChain>,
    pub node_constraints: Vec<NodeConstraint>,
    pub expressions: Vec<VrmExpression>,
    /// Estimated total model height in meters for auto-scaling against player height (~1.8m).
    pub height_meters: f32,
    /// Minimum Y in rest pose so feet touch the ground at `y = 0`.
    pub min_y: f32,
    /// Rest pose world-space Y coordinate of the hips bone.
    pub rest_hips_y: f32,
    /// Rest pose vertical distance from hips to average foot position (default 0.85m).
    pub rest_leg_length: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StandardExpression {
    Neutral,
    Blink,
    BlinkLeft,
    BlinkRight,
    Happy,
    Angry,
    Sad,
    Relaxed,
    Surprised,
    Aa,
    Ih,
    Ou,
    Ee,
    Oh,
    LookUp,
    LookDown,
    LookLeft,
    LookRight,
}

impl StandardExpression {
    pub const ALL: [Self; 18] = [
        Self::Neutral,
        Self::Blink,
        Self::BlinkLeft,
        Self::BlinkRight,
        Self::Happy,
        Self::Angry,
        Self::Sad,
        Self::Relaxed,
        Self::Surprised,
        Self::Aa,
        Self::Ih,
        Self::Ou,
        Self::Ee,
        Self::Oh,
        Self::LookUp,
        Self::LookDown,
        Self::LookLeft,
        Self::LookRight,
    ];

    /// Parses a VRM 0.x / 1.0 / VRMA preset expression name into a `StandardExpression`.
    pub fn from_preset_name(name: &str) -> Option<Self> {
        let lower = name.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return None;
        }
        Self::ALL
            .into_iter()
            .find(|kind| kind.canonical_keys().iter().any(|&k| k == lower))
    }

    fn canonical_keys(self) -> &'static [&'static str] {
        match self {
            Self::Neutral => &["neutral"],
            Self::Blink => &["blink"],
            Self::BlinkLeft => &["blinkleft", "blink_l", "blink_left"],
            Self::BlinkRight => &["blinkright", "blink_r", "blink_right"],
            Self::Happy => &["happy", "joy"],
            Self::Angry => &["angry"],
            Self::Sad => &["sad", "sorrow"],
            Self::Relaxed => &["relaxed", "fun"],
            Self::Surprised => &["surprised", "surprise"],
            Self::Aa => &["aa", "a"],
            Self::Ih => &["ih", "i"],
            Self::Ou => &["ou", "u"],
            Self::Ee => &["ee", "e"],
            Self::Oh => &["oh", "o"],
            Self::LookUp => &["lookup", "look_up"],
            Self::LookDown => &["lookdown", "look_down"],
            Self::LookLeft => &["lookleft", "look_left"],
            Self::LookRight => &["lookright", "look_right"],
        }
    }

    fn cjk_exact_keys(self) -> &'static [&'static str] {
        match self {
            Self::Neutral => &["通常", "無表情", "无表情", "デフォルト"],
            Self::Blink => &["まばたき", "瞬き", "眨眼", "闭眼", "閉眼", "両目閉じ"],
            Self::BlinkLeft => &[
                "ウィンク",
                "ウインク",
                "ウィンク左",
                "左ウィンク",
                "ウインク左",
                "眨左眼",
                "左眨眼",
                "左眼闭",
                "左眼閉",
                "wink_l",
                "winkleft",
                "wink_left",
            ],
            Self::BlinkRight => &[
                "ウィンク右",
                "右ウィンク",
                "ウインク右",
                "ウィンク2",
                "ウィンク２",
                "眨右眼",
                "右眨眼",
                "右眼闭",
                "右眼閉",
                "wink_r",
                "winkright",
                "wink_right",
            ],
            Self::Happy => &["笑い", "笑顔", "にこり", "喜び", "嬉しい", "開心", "开心", "微笑", "笑"],
            Self::Angry => &["怒り", "怒", "生氣", "生气", "憤怒", "愤怒"],
            Self::Sad => &["哀しみ", "悲しみ", "悲しい", "困る", "悲傷", "悲伤", "難過", "难过", "哀"],
            Self::Relaxed => &["楽しい", "リラックス", "放鬆", "放松", "安心", "和やか"],
            Self::Surprised => &["びっくり", "驚き", "驚く", "驚訝", "惊讶", "吃驚", "吃惊"],
            Self::Aa => &["あ", "ア"],
            Self::Ih => &["い", "イ"],
            Self::Ou => &["う", "ウ"],
            Self::Ee => &["え", "エ"],
            Self::Oh => &["お", "オ"],
            Self::LookUp => &["見上げ", "向上看"],
            Self::LookDown => &["見下ろし", "向下看"],
            Self::LookLeft => &["左見", "向左看"],
            Self::LookRight => &["右見", "向右看"],
        }
    }

    fn cjk_substring_keys(self) -> &'static [&'static str] {
        match self {
            Self::Blink => &["まばたき", "瞬き", "眨眼", "闭眼", "閉眼"],
            Self::BlinkLeft => &["ウィンク", "ウインク", "眨左眼", "左眨眼"],
            Self::BlinkRight => &["ウィンク右", "右ウィンク", "ウインク右", "眨右眼", "右眨眼"],
            Self::Happy => &["笑い", "笑顔", "開心", "开心", "微笑"],
            Self::Angry => &["怒り", "生氣", "生气", "憤怒", "愤怒"],
            Self::Sad => &["哀しみ", "悲しみ", "悲傷", "悲伤", "難過", "难过"],
            Self::Relaxed => &["楽しい", "リラックス", "放鬆", "放松"],
            Self::Surprised => &["びっくり", "驚き", "驚訝", "惊讶"],
            _ => &[],
        }
    }

    fn from_alias(query: &str) -> Option<Self> {
        const ALL: [StandardExpression; 18] = [
            StandardExpression::Neutral,
            StandardExpression::Blink,
            StandardExpression::BlinkLeft,
            StandardExpression::BlinkRight,
            StandardExpression::Happy,
            StandardExpression::Angry,
            StandardExpression::Sad,
            StandardExpression::Relaxed,
            StandardExpression::Surprised,
            StandardExpression::Aa,
            StandardExpression::Ih,
            StandardExpression::Ou,
            StandardExpression::Ee,
            StandardExpression::Oh,
            StandardExpression::LookUp,
            StandardExpression::LookDown,
            StandardExpression::LookLeft,
            StandardExpression::LookRight,
        ];
        let trimmed = query.trim();
        let lower = trimmed.to_ascii_lowercase();
        for kind in ALL {
            if kind.canonical_keys().iter().any(|&k| k == lower)
                || kind.cjk_exact_keys().iter().any(|&k| k == trimmed || k == lower)
            {
                return Some(kind);
            }
        }
        None
    }
}

impl VrmModel {
    pub fn find_expression_index(&self, kind: StandardExpression) -> Option<usize> {
        let allow_empty_binds = kind == StandardExpression::Neutral;
        let is_usable = |e: &VrmExpression| allow_empty_binds || !e.binds.is_empty();

        // Pass 1: exact preset match (VRM 1.0 / VRM 0.x canonical keys)
        for (i, expr) in self.expressions.iter().enumerate() {
            if !is_usable(expr) {
                continue;
            }
            if let Some(preset) = expr.preset.as_deref() {
                let p = preset.trim().to_ascii_lowercase();
                if kind.canonical_keys().iter().any(|&k| k == p) {
                    return Some(i);
                }
            }
        }

        // Pass 2: exact name match (canonical keys + CJK exact keys)
        for (i, expr) in self.expressions.iter().enumerate() {
            if !is_usable(expr) {
                continue;
            }
            let trimmed = expr.name.trim();
            let lower = trimmed.to_ascii_lowercase();
            if kind.canonical_keys().iter().any(|&k| k == lower)
                || kind
                    .cjk_exact_keys()
                    .iter()
                    .any(|&k| k == trimmed || k == lower)
            {
                return Some(i);
            }
        }

        // Pass 3: CJK / converted-model substring fallback
        let subs = kind.cjk_substring_keys();
        if !subs.is_empty() {
            for (i, expr) in self.expressions.iter().enumerate() {
                if !is_usable(expr) {
                    continue;
                }
                let trimmed = expr.name.trim();
                let lower = trimmed.to_ascii_lowercase();
                if kind == StandardExpression::BlinkLeft
                    && (trimmed.contains('右')
                        || lower.contains("right")
                        || lower.ends_with("_r"))
                {
                    continue;
                }
                if kind == StandardExpression::Blink
                    && (trimmed.contains('左') || trimmed.contains('右'))
                {
                    continue;
                }
                if subs.iter().any(|&k| trimmed.contains(k) || lower.contains(k)) {
                    return Some(i);
                }
            }
        }

        None
    }

    pub fn find_expression_by_name(&self, query: &str) -> Option<usize> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lower = trimmed.to_ascii_lowercase();

        // Pass 1: exact case-insensitive match on preset or name (preferring non-empty binds)
        let mut empty_fallback = None;
        for (i, expr) in self.expressions.iter().enumerate() {
            let preset_match = expr
                .preset
                .as_deref()
                .map(|p| p.trim().to_ascii_lowercase() == lower)
                .unwrap_or(false);
            let name_match = expr.name.trim().to_ascii_lowercase() == lower;
            if preset_match || name_match {
                if !expr.binds.is_empty() {
                    return Some(i);
                }
                if empty_fallback.is_none() {
                    empty_fallback = Some(i);
                }
            }
        }

        // Pass 2: canonical alias lookup (cross-version VRM 0.x/1.0 & CJK fallback)
        if let Some(kind) = StandardExpression::from_alias(trimmed)
            && let Some(idx) = self.find_expression_index(kind)
        {
            return Some(idx);
        }

        empty_fallback
    }

    pub fn has_blink(&self) -> bool {
        self.find_expression_index(StandardExpression::Blink).is_some()
            || (self.find_expression_index(StandardExpression::BlinkLeft).is_some()
                && self.find_expression_index(StandardExpression::BlinkRight).is_some())
    }
}

pub fn load_vrm_file(path: &std::path::Path) -> Result<VrmModel, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("avatar.vrm")
        .to_owned();
    let mut model = parse_glb_vrm(&bytes, name)?;
    model.anim_overrides = crate::gltf_anim::AnimOverrideConfig::load_sidecar(path);
    Ok(model)
}

fn decode_base64_std(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            buf[count] = 0;
            count += 1;
            pad += 1;
        } else {
            if pad > 0 {
                return None;
            }
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => return None,
            };
            buf[count] = val;
            count += 1;
        }

        if count == 4 {
            let n = ((buf[0] as u32) << 18)
                | ((buf[1] as u32) << 12)
                | ((buf[2] as u32) << 6)
                | (buf[3] as u32);
            out.push(((n >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((n >> 8) & 0xFF) as u8);
            }
            if pad == 0 {
                out.push((n & 0xFF) as u8);
            }
            count = 0;
            pad = 0;
        }
    }

    if count != 0 {
        return None;
    }
    Some(out)
}

/// Lightweight extractor that reads only the GLB header, JSON chunk, and BIN chunk
/// to return the embedded VRM 1.0 (`VRMC_vrm.meta.thumbnailImage`) or VRM 0.x
/// (`VRM.meta.texture` -> `textures[i].source`) thumbnail image bytes without parsing
/// meshes, skins, or skeletons.
pub fn extract_vrm_thumbnail_bytes(path: &std::path::Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    let (root, bin_bytes) = extract_glb_chunks(&bytes).ok()?;

    let ext = root.get("extensions")?;
    let img_idx = ext
        .get("VRMC_vrm")
        .and_then(|v| v.get("meta"))
        .and_then(|m| m.get("thumbnailImage"))
        .and_then(JsonValue::as_usize)
        .or_else(|| {
            let tex_idx = ext
                .get("VRM")
                .and_then(|v| v.get("meta"))
                .and_then(|m| m.get("texture"))
                .and_then(JsonValue::as_usize)?;
            root.get("textures")
                .and_then(JsonValue::as_array)
                .and_then(|ts| ts.get(tex_idx))
                .and_then(|t| t.get("source"))
                .and_then(JsonValue::as_usize)
        })?;

    let img = root
        .get("images")
        .and_then(JsonValue::as_array)
        .and_then(|imgs| imgs.get(img_idx))?;

    if let Some(bv_idx) = img.get("bufferView").and_then(JsonValue::as_usize) {
        let gltf = GltfReader {
            root: &root,
            bin: bin_bytes,
        };
        if let Some(raw) = gltf.buffer_view_bytes(bv_idx)
            && !raw.is_empty()
        {
            return Some(raw.to_vec());
        }
    }

    if let Some(uri) = img.get("uri").and_then(JsonValue::as_str).map(str::trim) {
        if let Some(after_data) = uri.strip_prefix("data:") {
            if let Some((meta, payload)) = after_data.split_once(',')
                && meta.to_ascii_lowercase().contains(";base64")
            {
                return decode_base64_std(payload).filter(|b| !b.is_empty());
            }
        } else if !uri.is_empty()
            && !uri.contains("://")
            && let Some(parent) = path.parent()
            && let Some(rel_path) = crate::avatar_pack::resolve_safe_rel_path(parent, uri)
            && rel_path.is_file()
        {
            return std::fs::read(rel_path).ok().filter(|b| !b.is_empty());
        }
    }

    None
}

pub(crate) fn extract_glb_chunks(bytes: &[u8]) -> Result<(JsonValue, &[u8]), String> {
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
    Ok((root, bin_bytes))
}

pub fn parse_glb_vrm(bytes: &[u8], name: String) -> Result<VrmModel, String> {
    let (root, bin_bytes) = extract_glb_chunks(bytes)?;

    let gltf = GltfReader {
        root: &root,
        bin: bin_bytes,
    };

    // Nodes
    let mut nodes = parse_nodes(&root);
    let mut topo_order = build_topo_order(&mut nodes);

    // Embedded glTF 2.0 animations
    let animations = crate::gltf_anim::parse_gltf_animations(&gltf, nodes.len());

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
    let mut humanoid_map = std::collections::BTreeMap::new();
    let mut spring_colliders = Vec::new();
    let mut spring_chains = Vec::new();
    let mut expressions = Vec::new();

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
                        humanoid_map.insert(bone_name.clone(), node);
                    }
                }
            }
            if let Some(sb) = ext.get("VRMC_springBone") {
                parse_vrm1_spring_bones(sb, nodes.len(), &mut spring_colliders, &mut spring_chains);
            }
            expressions = parse_vrm1_expressions(vrmc, &root);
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
                        let canonical = normalize_humanoid_bone_name(bone_name, VrmVersion::Vrm0);
                        humanoid.set_by_name(&canonical, node);
                        humanoid_map.insert(canonical, node);
                    }
                }
            }
            if let Some(sec) = vrm0.get("secondaryAnimation") {
                parse_vrm0_spring_bones(sec, &nodes, &mut spring_colliders, &mut spring_chains);
            }
            expressions = parse_vrm0_expressions(vrm0);
        }
    }

    if heal_missing_cloth_sibling_chains(&mut nodes, &topo_order, &mut spring_chains) {
        topo_order = build_topo_order(&mut nodes);
    }
    let node_constraints = parse_vrm1_node_constraints(&root, &nodes);
    remap_expression_binds(&mut expressions, &meshes);

    let (rest_hips_y, rest_leg_length) =
        compute_rest_pose_metrics(&nodes, &topo_order, &humanoid);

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
        humanoid_map,
        animations,
        anim_overrides: None,
        spring_colliders,
        spring_chains,
        node_constraints,
        expressions,
        height_meters: (max_y - min_y).max(0.25),
        min_y,
        rest_hips_y,
        rest_leg_length,
    };
    unify_skins(&mut model);
    preprocess_mesh_normals(&mut model);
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

pub(crate) fn parse_nodes(root: &JsonValue) -> Vec<VrmNode> {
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

pub(crate) fn build_topo_order(nodes: &mut [VrmNode]) -> Vec<usize> {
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

fn srgb_to_linear_rgb(v: f32) -> f32 {
    v.clamp(0.0, 1.0).powf(2.2)
}

fn read_rgb_linear(val: Option<&JsonValue>, fallback: [f32; 3], max_val: f32) -> [f32; 4] {
    if let Some(arr) = val.and_then(JsonValue::as_array)
        && arr.len() >= 3
    {
        [
            arr[0].as_f32().unwrap_or(fallback[0]).clamp(0.0, max_val),
            arr[1].as_f32().unwrap_or(fallback[1]).clamp(0.0, max_val),
            arr[2].as_f32().unwrap_or(fallback[2]).clamp(0.0, max_val),
            1.0,
        ]
    } else {
        [fallback[0], fallback[1], fallback[2], 1.0]
    }
}

fn read_rgb_srgb_to_linear(val: Option<&JsonValue>, fallback: [f32; 3]) -> [f32; 4] {
    if let Some(arr) = val.and_then(JsonValue::as_array)
        && arr.len() >= 3
    {
        [
            srgb_to_linear_rgb(arr[0].as_f32().unwrap_or(fallback[0])),
            srgb_to_linear_rgb(arr[1].as_f32().unwrap_or(fallback[1])),
            srgb_to_linear_rgb(arr[2].as_f32().unwrap_or(fallback[2])),
            1.0,
        ]
    } else {
        [
            srgb_to_linear_rgb(fallback[0]),
            srgb_to_linear_rgb(fallback[1]),
            srgb_to_linear_rgb(fallback[2]),
            1.0,
        ]
    }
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
        let mp = vrm0_mat_props.and_then(|a| a.get(idx));

        mat.name = jm
            .get("name")
            .and_then(JsonValue::as_str)
            .or_else(|| mp.and_then(|p| p.get("name")).and_then(JsonValue::as_str))
            .unwrap_or("")
            .to_owned();

        // Standard glTF 2.0 PBR channels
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
        if let Some(nt) = jm.get("normalTexture") {
            mat.normal_texture = nt.get("index").and_then(JsonValue::as_usize);
            if let Some(scale) = nt.get("scale").and_then(JsonValue::as_f32) {
                mat.normal_scale = scale.clamp(0.0, 2.0);
            }
        }
        if let Some(et) = jm.get("emissiveTexture") {
            mat.emission_texture = et.get("index").and_then(JsonValue::as_usize);
        }
        if let Some(ef) = jm.get("emissiveFactor").and_then(JsonValue::as_array)
            && ef.len() >= 3
        {
            let strength = jm
                .get("extensions")
                .and_then(|e| e.get("KHR_materials_emissive_strength"))
                .and_then(|s| s.get("emissiveStrength"))
                .and_then(JsonValue::as_f32)
                .unwrap_or(1.0)
                .clamp(0.0, 4.0);
            mat.emission_factor = [
                (ef[0].as_f32().unwrap_or(0.0) * strength).clamp(0.0, 4.0),
                (ef[1].as_f32().unwrap_or(0.0) * strength).clamp(0.0, 4.0),
                (ef[2].as_f32().unwrap_or(0.0) * strength).clamp(0.0, 4.0),
                1.0,
            ];
        }

        if let Some(mode) = jm.get("alphaMode").and_then(JsonValue::as_str) {
            mat.alpha_mode = match mode {
                "MASK" => AlphaMode::Mask,
                "BLEND" => AlphaMode::Blend,
                _ => AlphaMode::Opaque,
            };
        }
        mat.render_queue = match mat.alpha_mode {
            AlphaMode::Opaque => 2000,
            AlphaMode::Mask => 2450,
            AlphaMode::Blend => 3000,
        };
        if let Some(cutoff) = jm.get("alphaCutoff").and_then(JsonValue::as_f32) {
            mat.alpha_cutoff = cutoff;
        }
        if let Some(ds) = jm.get("doubleSided").and_then(JsonValue::as_bool) {
            mat.double_sided = ds;
        }

        // VRM 1.0 VRMC_materials_mtoon vs VRM 0.x materialProperties
        if let Some(mtoon1) = jm
            .get("extensions")
            .and_then(|e| e.get("VRMC_materials_mtoon"))
        {
            if mtoon1.get("shadeColorFactor").is_some() {
                mat.shade_color_factor =
                    read_rgb_linear(mtoon1.get("shadeColorFactor"), [0.86, 0.78, 0.76], 1.0);
            }
            if let Some(t) = mtoon1
                .get("shadeMultiplyTexture")
                .and_then(|t| t.get("index"))
                .and_then(JsonValue::as_usize)
            {
                mat.shade_texture = Some(t);
            }
            if let Some(s) = mtoon1.get("shadingShiftFactor").and_then(JsonValue::as_f32) {
                mat.shading_shift = s.clamp(-1.0, 1.0);
            }
            if let Some(t) = mtoon1.get("shadingToonyFactor").and_then(JsonValue::as_f32) {
                mat.shading_toony = t.clamp(0.0, 0.995);
            }
            if let Some(t) = mtoon1
                .get("matcapTexture")
                .and_then(|t| t.get("index"))
                .and_then(JsonValue::as_usize)
            {
                mat.matcap_texture = Some(t);
            }
            if mtoon1.get("matcapFactor").is_some() {
                mat.matcap_factor =
                    read_rgb_linear(mtoon1.get("matcapFactor"), [1.0, 1.0, 1.0], 2.0);
            }
            if mtoon1.get("parametricRimColorFactor").is_some() {
                mat.rim_color = read_rgb_linear(
                    mtoon1.get("parametricRimColorFactor"),
                    [0.0, 0.0, 0.0],
                    4.0,
                );
            }
            if let Some(t) = mtoon1
                .get("rimMultiplyTexture")
                .and_then(|t| t.get("index"))
                .and_then(JsonValue::as_usize)
            {
                mat.rim_texture = Some(t);
            }
            if let Some(f) = mtoon1
                .get("parametricRimFresnelPowerFactor")
                .and_then(JsonValue::as_f32)
            {
                mat.rim_fresnel_power = f.clamp(0.1, 100.0);
            }
            if let Some(l) = mtoon1
                .get("parametricRimLiftFactor")
                .and_then(JsonValue::as_f32)
            {
                mat.rim_lift = l.clamp(-1.0, 1.0);
            }
            if let Some(m) = mtoon1.get("rimLightingMixFactor").and_then(JsonValue::as_f32) {
                mat.rim_lighting_mix = m.clamp(0.0, 1.0);
            }
            if let Some(mode) = mtoon1.get("outlineWidthMode").and_then(JsonValue::as_str) {
                mat.outline_width_mode = match mode {
                    "worldCoordinates" => 1,
                    "screenCoordinates" => 2,
                    _ => 0,
                };
            }
            if let Some(w) = mtoon1.get("outlineWidthFactor").and_then(JsonValue::as_f32) {
                mat.outline_width = w.clamp(0.0, 0.05);
            }
            if let Some(t) = mtoon1
                .get("outlineWidthMultiplyTexture")
                .and_then(|t| t.get("index"))
                .and_then(JsonValue::as_usize)
            {
                mat.outline_width_texture = Some(t);
            }
            if mtoon1.get("outlineColorFactor").is_some() {
                mat.outline_color =
                    read_rgb_linear(mtoon1.get("outlineColorFactor"), [0.12, 0.08, 0.12], 1.0);
            }
            if let Some(m) = mtoon1
                .get("outlineLightingMixFactor")
                .and_then(JsonValue::as_f32)
            {
                mat.outline_lighting_mix = m.clamp(0.0, 1.0);
            }
            mat.outline_color_mode = 1;
            if let Some(offset) = mtoon1
                .get("renderQueueOffsetNumber")
                .and_then(JsonValue::as_f64)
                .filter(|v| v.is_finite())
            {
                mat.render_queue = mat.render_queue.saturating_add(offset.round() as i32);
            }
        } else if let Some(mp) = mp {
            if let Some(rq) = mp
                .get("renderQueue")
                .and_then(JsonValue::as_f64)
                .filter(|v| v.is_finite())
            {
                mat.render_queue = rq.round() as i32;
            }
            let kw = mp.get("keywordMap");
            if let Some(tp) = mp.get("textureProperties") {
                if mat.base_color_texture.is_none() {
                    mat.base_color_texture = tp.get("_MainTex").and_then(JsonValue::as_usize);
                }
                if let Some(t) = tp.get("_ShadeTexture").and_then(JsonValue::as_usize) {
                    mat.shade_texture = Some(t);
                }
                if let Some(t) = tp.get("_BumpMap").and_then(JsonValue::as_usize) {
                    mat.normal_texture = Some(t);
                }
                if let Some(t) = tp.get("_SphereAdd").and_then(JsonValue::as_usize) {
                    mat.matcap_texture = Some(t);
                }
                if let Some(t) = tp.get("_EmissionMap").and_then(JsonValue::as_usize) {
                    mat.emission_texture = Some(t);
                }
                if let Some(t) = tp.get("_RimTexture").and_then(JsonValue::as_usize) {
                    mat.rim_texture = Some(t);
                }
                if let Some(t) = tp.get("_OutlineWidthTexture").and_then(JsonValue::as_usize) {
                    mat.outline_width_texture = Some(t);
                }
            }
            if kw
                .and_then(|k| k.get("_NORMALMAP"))
                .and_then(JsonValue::as_bool)
                == Some(false)
            {
                mat.normal_texture = None;
            }
            if let Some(vp) = mp.get("vectorProperties") {
                if vp.get("_ShadeColor").is_some() {
                    mat.shade_color_factor =
                        read_rgb_srgb_to_linear(vp.get("_ShadeColor"), [0.93, 0.89, 0.88]);
                }
                let emissive_zero = mat.emission_factor[0] <= 1e-5
                    && mat.emission_factor[1] <= 1e-5
                    && mat.emission_factor[2] <= 1e-5;
                if emissive_zero && vp.get("_EmissionColor").is_some() {
                    mat.emission_factor =
                        read_rgb_linear(vp.get("_EmissionColor"), [0.0, 0.0, 0.0], 4.0);
                }
                if vp.get("_RimColor").is_some() {
                    mat.rim_color = read_rgb_srgb_to_linear(vp.get("_RimColor"), [0.0, 0.0, 0.0]);
                }
                if vp.get("_OutlineColor").is_some() {
                    mat.outline_color =
                        read_rgb_srgb_to_linear(vp.get("_OutlineColor"), [0.12, 0.08, 0.12]);
                }
            }
            if let Some(fp) = mp.get("floatProperties") {
                if let Some(bs) = fp.get("_BumpScale").and_then(JsonValue::as_f32) {
                    mat.normal_scale = bs.clamp(0.0, 2.0);
                }
                // Exact algebraic conversion from VRM 0.x MToonCore.cginc to canonical VRM 1.0:
                // min_v = shift0, max_v = (1 - toony0) + min_v * toony0
                if fp.get("_ShadeShift").is_some() || fp.get("_ShadeToony").is_some() {
                    let shift0 = fp
                        .get("_ShadeShift")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(0.0)
                        .clamp(-1.0, 1.0);
                    let toony0 = fp
                        .get("_ShadeToony")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(0.9)
                        .clamp(0.0, 1.0);
                    let min_v = shift0;
                    let max_v = (1.0 - toony0) + min_v * toony0;
                    let mid = 0.5 * (min_v + max_v);
                    let half_w = (0.5 * (max_v - min_v)).max(0.0);
                    mat.shading_shift = (-mid).clamp(-1.0, 1.0);
                    mat.shading_toony = (1.0 - half_w).clamp(0.0, 0.995);
                }
                if let Some(f) = fp.get("_RimFresnelPower").and_then(JsonValue::as_f32) {
                    mat.rim_fresnel_power = f.clamp(0.1, 100.0);
                }
                if let Some(l) = fp.get("_RimLift").and_then(JsonValue::as_f32) {
                    mat.rim_lift = l.clamp(-1.0, 1.0);
                }
                if let Some(m) = fp.get("_RimLightingMix").and_then(JsonValue::as_f32) {
                    mat.rim_lighting_mix = m.clamp(0.0, 1.0);
                }
                if let Some(mode) = fp.get("_OutlineWidthMode").and_then(JsonValue::as_f64) {
                    mat.outline_width_mode = match mode.round() as i32 {
                        1 => 1,
                        2 => 2,
                        _ => 0,
                    };
                } else if kw
                    .and_then(|k| k.get("MTOON_OUTLINE_WIDTH_WORLD"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
                {
                    mat.outline_width_mode = 1;
                } else if kw
                    .and_then(|k| k.get("MTOON_OUTLINE_WIDTH_SCREEN"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
                {
                    mat.outline_width_mode = 2;
                }
                if let Some(raw_w) = fp.get("_OutlineWidth").and_then(JsonValue::as_f32) {
                    // VRM 0.x stores outline width in centimeters (Unity multiplies by 0.01).
                    mat.outline_width = (raw_w * 0.01).clamp(0.0, 0.05);
                }
                if let Some(cm) = fp.get("_OutlineColorMode").and_then(JsonValue::as_f64) {
                    mat.outline_color_mode = if cm.round() as i32 == 1 { 1 } else { 0 };
                } else {
                    mat.outline_color_mode = 0;
                }
                if let Some(m) = fp.get("_OutlineLightingMix").and_then(JsonValue::as_f32) {
                    mat.outline_lighting_mix = m.clamp(0.0, 1.0);
                }
            }
        }

        if mat.shade_texture.is_none() {
            mat.shade_texture = mat.base_color_texture;
        }
        mat.surface_kind = classify_surface_kind(&mat.name);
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
        let tangents = attrs
            .get("TANGENT")
            .and_then(JsonValue::as_usize)
            .and_then(|acc| gltf.read_vec4_accessor(acc));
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
            let n = normals
                .as_ref()
                .and_then(|ns| ns.get(i).copied())
                .unwrap_or([0.0, 1.0, 0.0]);
            let t = tangents
                .as_ref()
                .and_then(|ts| ts.get(i).copied())
                .unwrap_or([1.0, 0.0, 0.0, 1.0]);
            vertices.push(GpuVertex {
                pos: positions[i],
                normal: n,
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
                tangent: t,
                smooth_normal_face: [n[0], n[1], n[2], 0.0],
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
        if tangents.is_none() {
            compute_mesh_tangents(&mut vertices, &indices);
        }
        let mat_idx = prim
            .get("material")
            .and_then(JsonValue::as_usize)
            .filter(|&m| m < material_count)
            .unwrap_or(0);

        let mut morph_targets = Vec::new();
        if let Some(targets) = prim.get("targets").and_then(JsonValue::as_array) {
            morph_targets.reserve(targets.len());
            for target in targets {
                let Some(pos_acc) = target.get("POSITION").and_then(JsonValue::as_usize) else {
                    morph_targets.push(MorphTargetData::default());
                    continue;
                };
                let pos_deltas = gltf
                    .read_sparse_vec3_deltas(pos_acc, vcount)
                    .unwrap_or_default();
                let nrm_deltas = target
                    .get("NORMAL")
                    .and_then(JsonValue::as_usize)
                    .and_then(|acc| gltf.read_sparse_vec3_deltas(acc, vcount))
                    .unwrap_or_default();
                morph_targets.push(MorphTargetData {
                    deltas: merge_morph_deltas(pos_deltas, nrm_deltas),
                });
            }
        }

        let bounds_center = compute_bounds_center(&vertices);
        out.push(VrmMesh {
            vertices,
            indices,
            material_index: mat_idx,
            skin_index,
            owner_node: Some(owner_node),
            gltf_mesh_index: mesh_idx,
            morph_targets,
            bounds_center,
        });
    }
    out
}

fn merge_morph_deltas(
    pos_deltas: Vec<(u32, [f32; 3])>,
    nrm_deltas: Vec<(u32, [f32; 3])>,
) -> Vec<MorphVertexDelta> {
    if nrm_deltas.is_empty() {
        let mut out: Vec<MorphVertexDelta> = pos_deltas
            .into_iter()
            .map(|(vertex_index, pos_delta)| MorphVertexDelta {
                vertex_index,
                pos_delta,
                nrm_delta: [0.0; 3],
            })
            .collect();
        out.sort_unstable_by_key(|d| d.vertex_index);
        return out;
    }

    let mut map: std::collections::HashMap<u32, ([f32; 3], [f32; 3])> =
        std::collections::HashMap::with_capacity(pos_deltas.len().max(nrm_deltas.len()));
    for (vi, p) in pos_deltas {
        map.entry(vi).or_insert(([0.0; 3], [0.0; 3])).0 = p;
    }
    for (vi, n) in nrm_deltas {
        map.entry(vi).or_insert(([0.0; 3], [0.0; 3])).1 = n;
    }
    let mut out: Vec<MorphVertexDelta> = map
        .into_iter()
        .filter_map(|(vertex_index, (pos_delta, nrm_delta))| {
            let p_sq = pos_delta[0] * pos_delta[0]
                + pos_delta[1] * pos_delta[1]
                + pos_delta[2] * pos_delta[2];
            let n_sq = nrm_delta[0] * nrm_delta[0]
                + nrm_delta[1] * nrm_delta[1]
                + nrm_delta[2] * nrm_delta[2];
            if p_sq >= 1e-10 || n_sq >= 1e-10 {
                Some(MorphVertexDelta {
                    vertex_index,
                    pos_delta,
                    nrm_delta,
                })
            } else {
                None
            }
        })
        .collect();
    out.sort_unstable_by_key(|d| d.vertex_index);
    out
}

/// Expands glTF `meshes[]` indices stored in `MorphTargetBind.mesh_index` into
/// the actual flattened `VrmModel.meshes[]` indices that contain that morph target.
fn remap_expression_binds(expressions: &mut [VrmExpression], meshes: &[VrmMesh]) {
    for expr in expressions.iter_mut() {
        let mut remapped = Vec::with_capacity(expr.binds.len());
        for bind in &expr.binds {
            let gltf_idx = bind.mesh_index;
            for (vrm_mesh_idx, mesh) in meshes.iter().enumerate() {
                if mesh.gltf_mesh_index == gltf_idx
                    && bind.morph_target_index < mesh.morph_targets.len()
                {
                    remapped.push(MorphTargetBind {
                        mesh_index: vrm_mesh_idx,
                        morph_target_index: bind.morph_target_index,
                        weight: bind.weight,
                    });
                }
            }
        }
        expr.binds = remapped;
    }
}

fn parse_vrm0_expressions(vrm0: &JsonValue) -> Vec<VrmExpression> {
    let Some(groups) = vrm0
        .get("blendShapeMaster")
        .and_then(|m| m.get("blendShapeGroups"))
        .and_then(JsonValue::as_array)
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(groups.len());
    for (idx, group) in groups.iter().enumerate() {
        let name = group
            .get("name")
            .and_then(JsonValue::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("expr_{idx}"));
        let preset = group
            .get("presetName")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty() && *s != "unknown")
            .map(ToOwned::to_owned);
        let is_binary = group
            .get("isBinary")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let mut binds = Vec::new();
        if let Some(raw_binds) = group.get("binds").and_then(JsonValue::as_array) {
            for bind in raw_binds {
                let (Some(mesh_index), Some(morph_target_index)) = (
                    bind.get("mesh").and_then(JsonValue::as_usize),
                    bind.get("index").and_then(JsonValue::as_usize),
                ) else {
                    continue;
                };
                let weight = (bind.get("weight").and_then(JsonValue::as_f32).unwrap_or(100.0)
                    / 100.0)
                    .clamp(0.0, 1.0);
                binds.push(MorphTargetBind {
                    mesh_index,
                    morph_target_index,
                    weight,
                });
            }
        }
        out.push(VrmExpression {
            name,
            preset,
            binds,
            is_binary,
        });
    }
    out
}

fn parse_vrm1_expressions(vrmc: &JsonValue, root: &JsonValue) -> Vec<VrmExpression> {
    let Some(exprs) = vrmc.get("expressions") else {
        return Vec::new();
    };
    let json_nodes = root.get("nodes").and_then(JsonValue::as_array);
    let parse_one = |name: String, preset: Option<String>, obj: &JsonValue| -> VrmExpression {
        let is_binary = obj
            .get("isBinary")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let mut binds = Vec::new();
        if let Some(raw_binds) = obj.get("morphTargetBinds").and_then(JsonValue::as_array) {
            for bind in raw_binds {
                let (Some(node_idx), Some(morph_target_index)) = (
                    bind.get("node").and_then(JsonValue::as_usize),
                    bind.get("index").and_then(JsonValue::as_usize),
                ) else {
                    continue;
                };
                let Some(mesh_index) = json_nodes
                    .and_then(|arr| arr.get(node_idx))
                    .and_then(|n| n.get("mesh"))
                    .and_then(JsonValue::as_usize)
                else {
                    continue;
                };
                let weight = bind
                    .get("weight")
                    .and_then(JsonValue::as_f32)
                    .unwrap_or(1.0)
                    .clamp(0.0, 1.0);
                binds.push(MorphTargetBind {
                    mesh_index,
                    morph_target_index,
                    weight,
                });
            }
        }
        VrmExpression {
            name,
            preset,
            binds,
            is_binary,
        }
    };

    let mut out = Vec::new();
    if let Some(preset_map) = exprs.get("preset").and_then(JsonValue::as_object) {
        for (key, obj) in preset_map {
            out.push(parse_one(key.clone(), Some(key.clone()), obj));
        }
    }
    if let Some(custom_map) = exprs.get("custom").and_then(JsonValue::as_object) {
        for (key, obj) in custom_map {
            out.push(parse_one(key.clone(), None, obj));
        }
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
            } else if let Some(pl) = shape_obj.get("plane") {
                let raw_normal = read_vec3(pl.get("normal"), Vec3::Y);
                let normal = if raw_normal.length_sq() > 1e-6 {
                    raw_normal.normalize_or_zero()
                } else {
                    Vec3::Y
                };
                ColliderShape::Plane {
                    offset: read_vec3(pl.get("offset"), Vec3::ZERO),
                    normal,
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
                    has_healed_siblings: false,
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
                            has_healed_siblings: false,
                        });
                    }
                }
            }
        }
    }
}

fn cloth_family_prefix(name: &str) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_cloth = lower.contains("skirt")
        || lower.contains("coat")
        || lower.contains("dress")
        || lower.contains("cloth")
        || lower.contains("hem")
        || lower.contains("ribbon")
        || lower.contains("cape")
        || lower.contains("apron")
        || lower.contains("tail");
    if !is_cloth {
        return None;
    }
    let base = lower
        .split(|c: char| c == '_' || c == '-' || c == '.' || c == ' ')
        .next()
        .unwrap_or(&lower)
        .trim_end_matches(|c: char| c.is_ascii_digit());
    if base.len() >= 3 {
        Some(base.to_owned())
    } else {
        None
    }
}

/// Auto-heals missing cloth/skirt sibling chains that share the same parent and family prefix
/// (e.g., `SkirtB_1_12`, `SkirtB_9_15`, `SkirtC_3_7` omitted next to `SkirtB_0_*` / `SkirtC_0_*`
/// in converted MMD/VRM models).
///
/// Mid-row / bottom-hem orphaned bones that were reparented directly to `Hips` or `Chest` by
/// an exporter cannot move their root position by rotation alone (creating a "nailed hem" tear).
/// Those orphans are re-parented under their nearest same-family dynamic neighbor (preserving
/// exact rest-pose world transform and `children[0]` bone axes), and any non-leaf chain below
/// them is also appended to `chains`. Returns `true` if `nodes` hierarchy changed.
fn heal_missing_cloth_sibling_chains(
    nodes: &mut [VrmNode],
    topo_order: &[usize],
    chains: &mut Vec<SpringChain>,
) -> bool {
    // Compute rest-pose world transforms for spatial matching and exact re-parenting.
    let mut rest_world = vec![Mat4::IDENTITY; nodes.len()];
    for &idx in topo_order {
        if idx >= nodes.len() {
            continue;
        }
        let local = nodes[idx].rest_local_matrix();
        rest_world[idx] = match nodes[idx].parent {
            Some(p) if p < rest_world.len() => rest_world[p].mul(local),
            _ => local,
        };
    }

    let mut all_spring_nodes = std::collections::HashSet::new();
    let mut templates: std::collections::BTreeMap<(usize, String), usize> =
        std::collections::BTreeMap::new();
    let mut family_dyn_nodes: std::collections::BTreeMap<String, Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut family_root_max_y: std::collections::BTreeMap<(usize, String), f32> =
        std::collections::BTreeMap::new();

    for (c_idx, chain) in chains.iter().enumerate() {
        for j in &chain.joints {
            all_spring_nodes.insert(j.node);
        }
        if let Some(root_joint) = chain.joints.first()
            && let Some(root_node) = nodes.get(root_joint.node)
            && let Some(parent_idx) = root_node.parent
            && let Some(prefix) = cloth_family_prefix(&root_node.name)
        {
            templates.entry((parent_idx, prefix.clone())).or_insert(c_idx);
            let root_y = rest_world[root_joint.node].translation().y;
            family_root_max_y
                .entry((parent_idx, prefix.clone()))
                .and_modify(|y| *y = y.max(root_y))
                .or_insert(root_y);
            let dyn_list = family_dyn_nodes.entry(prefix).or_default();
            for j in &chain.joints {
                dyn_list.push(j.node);
            }
        }
    }

    let mut healed = Vec::new();
    let mut healed_families: std::collections::BTreeSet<(usize, String)> =
        std::collections::BTreeSet::new();
    let mut reparented = false;

    for ((parent_idx, prefix), tpl_idx) in templates {
        let Some(children_snapshot) = nodes.get(parent_idx).map(|n| n.children.clone()) else {
            continue;
        };
        let tpl_chain = chains[tpl_idx].clone();
        let Some(tpl_joint) = tpl_chain.joints.first().cloned() else {
            continue;
        };
        let root_max_y = family_root_max_y
            .get(&(parent_idx, prefix.clone()))
            .copied()
            .unwrap_or(f32::NEG_INFINITY);
        let dyn_candidates = family_dyn_nodes
            .get(&prefix)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let mut family_touched = false;
        for child_idx in children_snapshot {
            if all_spring_nodes.contains(&child_idx) || child_idx >= nodes.len() {
                continue;
            }
            if cloth_family_prefix(&nodes[child_idx].name).as_deref() != Some(prefix.as_str()) {
                continue;
            }

            let child_pos = rest_world[child_idx].translation();
            let is_leaf = nodes[child_idx].children.is_empty();
            let is_mid_or_lower_orphan = is_leaf || child_pos.y < root_max_y - 0.03;

            // Re-parent orphaned mid/bottom cloth bones under their nearest same-family dynamic bone
            // so their head position rides with the moving cloth instead of staying nailed to Hips/Chest.
            if is_mid_or_lower_orphan {
                let mut best_dyn = None;
                let mut best_dist_sq = 0.18f32 * 0.18f32;
                for &d_idx in dyn_candidates {
                    if d_idx == child_idx || d_idx >= nodes.len() {
                        continue;
                    }
                    let d_sq = (rest_world[d_idx].translation() - child_pos).length_sq();
                    if d_sq < best_dist_sq {
                        best_dist_sq = d_sq;
                        best_dyn = Some(d_idx);
                    }
                }
                if let Some(d_idx) = best_dyn {
                    // Never add a first child to a leaf dynamic bone (would alter its bone_axis);
                    // attach to its parent (which already has `d_idx` as children[0]) instead.
                    let attach_parent = if nodes[d_idx].children.is_empty() {
                        nodes[d_idx].parent.unwrap_or(d_idx)
                    } else {
                        d_idx
                    };
                    if attach_parent != parent_idx && attach_parent != child_idx {
                        nodes[parent_idx].children.retain(|&c| c != child_idx);
                        nodes[attach_parent].children.push(child_idx);
                        nodes[child_idx].parent = Some(attach_parent);
                        let rel = rest_world[attach_parent]
                            .inverse_trs()
                            .mul(rest_world[child_idx]);
                        nodes[child_idx].rest_translation = rel.translation();
                        nodes[child_idx].rest_rotation = rel.rotation_quat().normalize();
                        reparented = true;
                        family_touched = true;
                        if is_leaf {
                            // Leaf hem bone now rides rigidly with its immediate dynamic hem neighbor.
                            all_spring_nodes.insert(child_idx);
                            continue;
                        }
                    }
                }
            }

            let mut joints = Vec::new();
            let mut cur = Some(child_idx);
            let mut guard = 0usize;
            while let Some(n) = cur {
                if guard > 32 || all_spring_nodes.contains(&n) {
                    break;
                }
                guard += 1;
                all_spring_nodes.insert(n);
                joints.push(SpringJoint {
                    node: n,
                    stiffness: tpl_joint.stiffness,
                    gravity_power: tpl_joint.gravity_power,
                    gravity_dir: tpl_joint.gravity_dir,
                    drag_force: tpl_joint.drag_force,
                    hit_radius: tpl_joint.hit_radius,
                });
                cur = nodes[n]
                    .children
                    .first()
                    .copied()
                    .filter(|&c| c < nodes.len());
            }
            if !joints.is_empty() {
                family_touched = true;
                healed.push(SpringChain {
                    name: format!("healed_{}", nodes[child_idx].name),
                    joints,
                    collider_indices: tpl_chain.collider_indices.clone(),
                    center_node: tpl_chain.center_node,
                    has_healed_siblings: true,
                });
            }
        }
        if family_touched {
            healed_families.insert((parent_idx, prefix));
        }
    }
    if !healed_families.is_empty() {
        for chain in chains.iter_mut() {
            if let Some(root_joint) = chain.joints.first()
                && let Some(root_node) = nodes.get(root_joint.node)
                && let Some(parent_idx) = root_node.parent
                && let Some(prefix) = cloth_family_prefix(&root_node.name)
                && healed_families.contains(&(parent_idx, prefix))
            {
                chain.has_healed_siblings = true;
            }
        }
    }
    chains.extend(healed);
    reparented
}

pub(crate) struct GltfReader<'a> {
    pub(crate) root: &'a JsonValue,
    pub(crate) bin: &'a [u8],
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

    pub(crate) fn read_scalar_f32_accessor(&self, acc_idx: usize) -> Option<Vec<f32>> {
        let info = self.accessor_info(acc_idx)?;
        let mut out = Vec::with_capacity(info.count);
        for i in 0..info.count {
            let base = i * info.stride;
            out.push(read_component_f32(
                info.data,
                base,
                info.component_type,
                info.normalized,
            )?);
        }
        Some(out)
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

    fn read_sparse_vec3_entries(
        &self,
        acc: &JsonValue,
        component_type: u64,
        normalized: bool,
    ) -> Option<Vec<(usize, [f32; 3])>> {
        let sparse = acc.get("sparse")?;
        let sparse_count = sparse.get("count").and_then(JsonValue::as_usize)?;
        if sparse_count == 0 {
            return Some(Vec::new());
        }

        let indices_obj = sparse.get("indices")?;
        let idx_bv_idx = indices_obj.get("bufferView").and_then(JsonValue::as_usize)?;
        let idx_comp_type = indices_obj.get("componentType").and_then(JsonValue::as_u64)?;
        if !matches!(idx_comp_type, 5121 | 5123 | 5125) {
            return None;
        }
        let idx_bv = self
            .root
            .get("bufferViews")
            .and_then(JsonValue::as_array)?
            .get(idx_bv_idx)?;
        let idx_bv_bytes = self.buffer_view_bytes(idx_bv_idx)?;
        let idx_offset = indices_obj
            .get("byteOffset")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        let idx_data = idx_bv_bytes.get(idx_offset..)?;
        let idx_elem_size = component_size(idx_comp_type);
        let idx_stride = idx_bv
            .get("byteStride")
            .and_then(JsonValue::as_usize)
            .filter(|&s| s >= idx_elem_size)
            .unwrap_or(idx_elem_size);

        let values_obj = sparse.get("values")?;
        let val_bv_idx = values_obj.get("bufferView").and_then(JsonValue::as_usize)?;
        let val_bv = self
            .root
            .get("bufferViews")
            .and_then(JsonValue::as_array)?
            .get(val_bv_idx)?;
        let val_bv_bytes = self.buffer_view_bytes(val_bv_idx)?;
        let val_offset = values_obj
            .get("byteOffset")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        let val_data = val_bv_bytes.get(val_offset..)?;
        let val_step = component_size(component_type);
        let val_packed_stride = val_step * 3;
        let val_stride = val_bv
            .get("byteStride")
            .and_then(JsonValue::as_usize)
            .filter(|&s| s >= val_packed_stride)
            .unwrap_or(val_packed_stride);

        let mut entries = Vec::with_capacity(sparse_count);
        for i in 0..sparse_count {
            let target_idx =
                read_component_u32(idx_data, i * idx_stride, idx_comp_type)? as usize;
            let base = i * val_stride;
            let v = if component_type == 5126 {
                [
                    read_f32(val_data, base)?,
                    read_f32(val_data, base + 4)?,
                    read_f32(val_data, base + 8)?,
                ]
            } else {
                [
                    read_component_f32(val_data, base, component_type, normalized)?,
                    read_component_f32(val_data, base + val_step, component_type, normalized)?,
                    read_component_f32(val_data, base + val_step * 2, component_type, normalized)?,
                ]
            };
            entries.push((target_idx, v));
        }
        Some(entries)
    }

    pub(crate) fn read_vec3_accessor(&self, acc_idx: usize) -> Option<Vec<[f32; 3]>> {
        let acc = self
            .root
            .get("accessors")
            .and_then(JsonValue::as_array)?
            .get(acc_idx)?;
        let count = acc.get("count").and_then(JsonValue::as_usize)?;
        let component_type = acc.get("componentType").and_then(JsonValue::as_u64)?;
        let type_str = acc.get("type").and_then(JsonValue::as_str)?;
        if type_str != "VEC3" {
            return None;
        }
        let normalized = acc
            .get("normalized")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let mut out = if acc.get("bufferView").and_then(JsonValue::as_usize).is_some() {
            let info = self.accessor_info(acc_idx)?;
            let mut dense = Vec::with_capacity(info.count);
            if info.component_type == 5126 {
                for i in 0..info.count {
                    let base = i * info.stride;
                    let x = read_f32(info.data, base)?;
                    let y = read_f32(info.data, base + 4)?;
                    let z = read_f32(info.data, base + 8)?;
                    dense.push([x, y, z]);
                }
            } else {
                let step = component_size(info.component_type);
                for i in 0..info.count {
                    let base = i * info.stride;
                    let x =
                        read_component_f32(info.data, base, info.component_type, info.normalized)?;
                    let y = read_component_f32(
                        info.data,
                        base + step,
                        info.component_type,
                        info.normalized,
                    )?;
                    let z = read_component_f32(
                        info.data,
                        base + step * 2,
                        info.component_type,
                        info.normalized,
                    )?;
                    dense.push([x, y, z]);
                }
            }
            dense
        } else {
            vec![[0.0, 0.0, 0.0]; count]
        };

        if acc.get("sparse").is_some() {
            let sparse_entries = self.read_sparse_vec3_entries(acc, component_type, normalized)?;
            for (idx, val) in sparse_entries {
                if idx < out.len() {
                    out[idx] = val;
                }
            }
        }
        Some(out)
    }

    pub(crate) fn read_sparse_vec3_deltas(
        &self,
        acc_idx: usize,
        vcount: usize,
    ) -> Option<Vec<(u32, [f32; 3])>> {
        let acc = self
            .root
            .get("accessors")
            .and_then(JsonValue::as_array)?
            .get(acc_idx)?;
        let count = acc.get("count").and_then(JsonValue::as_usize)?;
        let component_type = acc.get("componentType").and_then(JsonValue::as_u64)?;
        let type_str = acc.get("type").and_then(JsonValue::as_str)?;
        if type_str != "VEC3" {
            return None;
        }
        let normalized = acc
            .get("normalized")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let limit = count.min(vcount);

        // Fast path: pure sparse accessor (no base bufferView) avoids allocating a full dense Vec.
        if acc.get("bufferView").and_then(JsonValue::as_usize).is_none() {
            if acc.get("sparse").is_none() {
                return Some(Vec::new());
            }
            let sparse_entries = self.read_sparse_vec3_entries(acc, component_type, normalized)?;
            let mut out = Vec::with_capacity(sparse_entries.len());
            for (idx, v) in sparse_entries {
                if idx < limit
                    && v[0].is_finite()
                    && v[1].is_finite()
                    && v[2].is_finite()
                    && (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) >= 1e-10
                {
                    out.push((idx as u32, v));
                }
            }
            return Some(out);
        }

        let dense = self.read_vec3_accessor(acc_idx)?;
        let mut out = Vec::new();
        for (idx, v) in dense.into_iter().take(limit).enumerate() {
            if v[0].is_finite()
                && v[1].is_finite()
                && v[2].is_finite()
                && (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) >= 1e-10
            {
                out.push((idx as u32, v));
            }
        }
        Some(out)
    }

    pub(crate) fn read_vec4_accessor(&self, acc_idx: usize) -> Option<Vec<[f32; 4]>> {
        let info = self.accessor_info(acc_idx)?;
        let mut out = Vec::with_capacity(info.count);
        if info.component_type == 5126 {
            for i in 0..info.count {
                let base = i * info.stride;
                let x = read_f32(info.data, base)?;
                let y = read_f32(info.data, base + 4)?;
                let z = read_f32(info.data, base + 8)?;
                let w = read_f32(info.data, base + 12)?;
                out.push([x, y, z, w]);
            }
        } else {
            let step = component_size(info.component_type);
            for i in 0..info.count {
                let base = i * info.stride;
                let x = read_component_f32(info.data, base, info.component_type, info.normalized)?;
                let y = read_component_f32(
                    info.data,
                    base + step,
                    info.component_type,
                    info.normalized,
                )?;
                let z = read_component_f32(
                    info.data,
                    base + step * 2,
                    info.component_type,
                    info.normalized,
                )?;
                let w = read_component_f32(
                    info.data,
                    base + step * 3,
                    info.component_type,
                    info.normalized,
                )?;
                out.push([x, y, z, w]);
            }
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
        5120 => {
            let v = *data.get(off)? as i8 as f32;
            Some(if normalized { (v / 127.0).max(-1.0) } else { v })
        }
        5121 => {
            let v = f32::from(*data.get(off)?);
            Some(if normalized { v / 255.0 } else { v })
        }
        5122 => {
            let b = data.get(off..off + 2)?;
            let v = i16::from_le_bytes([b[0], b[1]]) as f32;
            Some(if normalized { (v / 32767.0).max(-1.0) } else { v })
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

/// Parses VRM 1.0 `VRMC_node_constraint` extensions on glTF nodes and returns them
/// topologically sorted by hierarchy and `source -> dst_node` dependencies.
fn parse_vrm1_node_constraints(root: &JsonValue, nodes: &[VrmNode]) -> Vec<NodeConstraint> {
    let Some(raw_nodes) = root.get("nodes").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let node_count = nodes.len();
    let mut raw: Vec<NodeConstraint> = Vec::new();

    for (dst_node, node_val) in raw_nodes.iter().enumerate() {
        if dst_node >= node_count {
            break;
        }
        let Some(constraint) = node_val
            .get("extensions")
            .and_then(|e| e.get("VRMC_node_constraint"))
            .and_then(|nc| nc.get("constraint"))
        else {
            continue;
        };

        let parsed = if let Some(roll) = constraint.get("roll") {
            let source = roll.get("source").and_then(JsonValue::as_usize);
            let axis = match roll.get("rollAxis").and_then(JsonValue::as_str) {
                Some("X") => Some(RollAxis::X),
                Some("Y") => Some(RollAxis::Y),
                Some("Z") => Some(RollAxis::Z),
                _ => None,
            };
            let weight = roll
                .get("weight")
                .and_then(JsonValue::as_f32)
                .filter(|w| w.is_finite())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            match (source, axis) {
                (Some(s), Some(a)) if s < node_count && s != dst_node => {
                    Some(NodeConstraintKind::Roll {
                        source: s,
                        axis: a,
                        weight,
                    })
                }
                _ => None,
            }
        } else if let Some(aim) = constraint.get("aim") {
            let source = aim.get("source").and_then(JsonValue::as_usize);
            let axis = match aim.get("aimAxis").and_then(JsonValue::as_str) {
                Some("PositiveX") => Some(AimAxis::PositiveX),
                Some("NegativeX") => Some(AimAxis::NegativeX),
                Some("PositiveY") => Some(AimAxis::PositiveY),
                Some("NegativeY") => Some(AimAxis::NegativeY),
                Some("PositiveZ") => Some(AimAxis::PositiveZ),
                Some("NegativeZ") => Some(AimAxis::NegativeZ),
                _ => None,
            };
            let weight = aim
                .get("weight")
                .and_then(JsonValue::as_f32)
                .filter(|w| w.is_finite())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            match (source, axis) {
                (Some(s), Some(a)) if s < node_count && s != dst_node => {
                    Some(NodeConstraintKind::Aim {
                        source: s,
                        axis: a,
                        weight,
                    })
                }
                _ => None,
            }
        } else if let Some(rot) = constraint.get("rotation") {
            let source = rot.get("source").and_then(JsonValue::as_usize);
            let weight = rot
                .get("weight")
                .and_then(JsonValue::as_f32)
                .filter(|w| w.is_finite())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            match source {
                Some(s) if s < node_count && s != dst_node => {
                    Some(NodeConstraintKind::Rotation { source: s, weight })
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some(kind) = parsed {
            raw.push(NodeConstraint { dst_node, kind });
        }
    }

    sort_node_constraints(raw, nodes)
}

/// Topologically sorts constraints so any constraint affecting a node's `source` or an ancestor
/// of `source`/`dst_node` executes first. Safely falls back to original order on cycles.
fn sort_node_constraints(
    constraints: Vec<NodeConstraint>,
    nodes: &[VrmNode],
) -> Vec<NodeConstraint> {
    let m = constraints.len();
    if m <= 1 {
        return constraints;
    }

    let mut dst_to_cidx: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::with_capacity(m);
    for (ci, c) in constraints.iter().enumerate() {
        dst_to_cidx.insert(c.dst_node, ci);
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut in_deg: Vec<usize> = vec![0; m];

    for (b_idx, c) in constraints.iter().enumerate() {
        let mut deps: Vec<usize> = Vec::new();
        // Dependencies via `source` and all its hierarchy ancestors
        let mut cur = Some(c.source());
        let mut guard = 0usize;
        while let Some(n_idx) = cur {
            if n_idx >= nodes.len() || guard > nodes.len() {
                break;
            }
            guard += 1;
            if let Some(&a_idx) = dst_to_cidx.get(&n_idx)
                && a_idx != b_idx
                && !deps.contains(&a_idx)
            {
                deps.push(a_idx);
            }
            cur = nodes[n_idx].parent;
        }
        // Dependencies via `dst_node`'s hierarchy ancestors
        let mut cur = nodes.get(c.dst_node).and_then(|n| n.parent);
        let mut guard = 0usize;
        while let Some(n_idx) = cur {
            if n_idx >= nodes.len() || guard > nodes.len() {
                break;
            }
            guard += 1;
            if let Some(&a_idx) = dst_to_cidx.get(&n_idx)
                && a_idx != b_idx
                && !deps.contains(&a_idx)
            {
                deps.push(a_idx);
            }
            cur = nodes[n_idx].parent;
        }
        for a_idx in deps {
            adj[a_idx].push(b_idx);
            in_deg[b_idx] += 1;
        }
    }

    let mut queue: std::collections::VecDeque<usize> = (0..m).filter(|&i| in_deg[i] == 0).collect();
    let mut order: Vec<usize> = Vec::with_capacity(m);
    let mut visited = vec![false; m];

    while let Some(u) = queue.pop_front() {
        if visited[u] {
            continue;
        }
        visited[u] = true;
        order.push(u);
        for &v in &adj[u] {
            in_deg[v] = in_deg[v].saturating_sub(1);
            if in_deg[v] == 0 && !visited[v] {
                queue.push_back(v);
            }
        }
    }

    // Safe cycle fallback: append any remaining constraints in original order.
    if order.len() < m {
        for i in 0..m {
            if !visited[i] {
                order.push(i);
            }
        }
    }

    order.into_iter().map(|i| constraints[i]).collect()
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

    // Build simple colored materials (textures 0..5) with subtle outlines
    let outline_defaults = VrmMaterial {
        outline_width_mode: 1,
        outline_width: 0.0022,
        outline_color_mode: 1,
        outline_color: [0.22, 0.16, 0.24, 1.0],
        outline_lighting_mix: 1.0,
        ..Default::default()
    };
    let materials = vec![
        VrmMaterial { name: "skin".to_owned(), surface_kind: SurfaceKind::FaceSkin, base_color_factor: [1.0, 0.87, 0.78, 1.0], ..outline_defaults.clone() }, // 0 skin
        VrmMaterial { name: "blouse_cloth".to_owned(), surface_kind: SurfaceKind::Cloth, base_color_factor: [0.95, 0.96, 1.0, 1.0], ..outline_defaults.clone() }, // 1 blouse
        VrmMaterial { name: "skirt_cloth".to_owned(), surface_kind: SurfaceKind::Cloth, base_color_factor: [0.22, 0.36, 0.68, 1.0], ..outline_defaults.clone() }, // 2 skirt / ribbon
        VrmMaterial { name: "hair".to_owned(), surface_kind: SurfaceKind::Hair, base_color_factor: [0.28, 0.20, 0.42, 1.0], ..outline_defaults.clone() }, // 3 hair
        VrmMaterial { name: "boots_shoe".to_owned(), surface_kind: SurfaceKind::Cloth, base_color_factor: [0.16, 0.16, 0.20, 1.0], ..outline_defaults }, // 4 boots
    ];

    let mut meshes = Vec::new();
    let push_box = |meshes: &mut Vec<VrmMesh>, node_idx: usize, center: Vec3, half: Vec3, mat_idx: usize| {
        let base = world[node_idx].translation();
        let (verts, idxs) = make_box_geometry(base + center, half, node_idx as u32);
        let gltf_mesh_index = meshes.len();
        let bounds_center = compute_bounds_center(&verts);
        meshes.push(VrmMesh {
            vertices: verts,
            indices: idxs,
            material_index: mat_idx,
            skin_index: Some(0),
            owner_node: None,
            gltf_mesh_index,
            morph_targets: Vec::new(),
            bounds_center,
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
            has_healed_siblings: false,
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
            has_healed_siblings: false,
        });
    }

    let mut humanoid_map = std::collections::BTreeMap::new();
    for (k, v) in [
        ("hips", hips),
        ("spine", spine),
        ("chest", chest),
        ("neck", neck),
        ("head", head),
        ("leftUpperArm", l_uarm),
        ("leftLowerArm", l_larm),
        ("rightUpperArm", r_uarm),
        ("rightLowerArm", r_larm),
        ("leftUpperLeg", l_uleg),
        ("leftLowerLeg", l_lleg),
        ("rightUpperLeg", r_uleg),
        ("rightLowerLeg", r_lleg),
    ] {
        humanoid_map.insert(k.to_owned(), v);
    }

    let (rest_hips_y, rest_leg_length) =
        compute_rest_pose_metrics(&nodes, &topo_order, &humanoid);

    let mut model = VrmModel {
        name: "procedural_test_avatar".to_owned(),
        version: VrmVersion::Vrm1,
        nodes,
        topo_order,
        skins,
        meshes,
        materials,
        textures: vec![VrmTexture::white_1x1()],
        humanoid,
        humanoid_map,
        animations: Vec::new(),
        anim_overrides: None,
        spring_colliders,
        spring_chains,
        node_constraints: Vec::new(),
        expressions: Vec::new(),
        height_meters: 1.72,
        min_y: 0.0,
        rest_hips_y,
        rest_leg_length,
    };
    preprocess_mesh_normals(&mut model);
    model
}

fn compute_rest_pose_metrics(
    nodes: &[VrmNode],
    topo_order: &[usize],
    humanoid: &HumanoidBones,
) -> (f32, f32) {
    let mut world_mats = vec![Mat4::IDENTITY; nodes.len()];
    for &idx in topo_order {
        let local = nodes[idx].rest_local_matrix();
        world_mats[idx] = match nodes[idx].parent {
            Some(p) if p < world_mats.len() => world_mats[p].mul(local),
            _ => local,
        };
    }

    let hips_y = humanoid
        .hips
        .and_then(|i| world_mats.get(i))
        .map(|m| m.translation().y)
        .filter(|y| y.is_finite());
    let left_foot_y = humanoid
        .left_foot
        .and_then(|i| world_mats.get(i))
        .map(|m| m.translation().y)
        .filter(|y| y.is_finite());
    let right_foot_y = humanoid
        .right_foot
        .and_then(|i| world_mats.get(i))
        .map(|m| m.translation().y)
        .filter(|y| y.is_finite());
    let avg_foot_y = match (left_foot_y, right_foot_y) {
        (Some(l), Some(r)) => Some(0.5 * (l + r)),
        (Some(l), None) => Some(l),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };

    let rest_hips_y = hips_y.unwrap_or(0.85);
    let rest_leg_length = match (hips_y, avg_foot_y) {
        (Some(hy), Some(fy)) if (hy - fy) > 0.05 => hy - fy,
        _ => 0.85,
    };
    (rest_hips_y, rest_leg_length)
}

fn orthogonal_fallback_tangent(n: Vec3) -> Vec3 {
    let ref_axis = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t = ref_axis.cross(n).normalize_or_zero();
    if t.length_sq() > 1e-6 { t } else { Vec3::X }
}

fn compute_mesh_tangents(vertices: &mut [GpuVertex], indices: &[u32]) {
    let vcount = vertices.len();
    let mut tan1 = vec![Vec3::ZERO; vcount];
    let mut tan2 = vec![Vec3::ZERO; vcount];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vcount || i1 >= vcount || i2 >= vcount {
            continue;
        }
        let p0 = Vec3::from_array(vertices[i0].pos);
        let p1 = Vec3::from_array(vertices[i1].pos);
        let p2 = Vec3::from_array(vertices[i2].pos);
        let uv0 = vertices[i0].uv;
        let uv1 = vertices[i1].uv;
        let uv2 = vertices[i2].uv;

        let dp1 = p1 - p0;
        let dp2 = p2 - p0;
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1e-10 {
            continue;
        }
        let inv_det = (1.0 / det).clamp(-1e4, 1e4);
        let t = (dp1 * dv2 - dp2 * dv1) * inv_det;
        let b = (dp2 * du1 - dp1 * du2) * inv_det;
        if !t.is_finite() || !b.is_finite() {
            continue;
        }
        tan1[i0] += t;
        tan1[i1] += t;
        tan1[i2] += t;
        tan2[i0] += b;
        tan2[i1] += b;
        tan2[i2] += b;
    }

    for i in 0..vcount {
        let n = Vec3::from_array(vertices[i].normal).normalize_or_zero();
        let n = if n.length_sq() > 1e-6 { n } else { Vec3::Y };
        let t_raw = tan1[i];
        let mut t_ortho = (t_raw - n * n.dot(t_raw)).normalize_or_zero();
        if t_ortho.length_sq() < 1e-6 {
            t_ortho = orthogonal_fallback_tangent(n);
        }
        // In glTF/OpenGL normal maps (+G = up in image = -V), B = cross(N, T) * w must align with -tan2.
        let w = if n.cross(t_ortho).dot(tan2[i]) > 0.0 {
            -1.0
        } else {
            1.0
        };
        vertices[i].tangent = [t_ortho.x, t_ortho.y, t_ortho.z, w];
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Post-`unify_skins` geometry preprocessing:
/// - Pass A: position-welded smooth geometric normals stored in `smooth_normal_face[0..3]`
///   for seamless inverted-hull outline extrusion across UV seams.
/// - Pass B: ellipsoidal soft face normals blended into `v.normal` + `face_factor` stored
///   in `smooth_normal_face[3]` to suppress harsh anime nose/cheek shadows.
fn preprocess_mesh_normals(model: &mut VrmModel) {
    // Pass A: welded smooth geometric normals per mesh (before any face normal blending)
    for mesh in &mut model.meshes {
        let mut buckets: std::collections::HashMap<(i32, i32, i32), Vec3> =
            std::collections::HashMap::with_capacity(mesh.vertices.len());
        for v in &mesh.vertices {
            let key = (
                (v.pos[0] * 10000.0).round() as i32,
                (v.pos[1] * 10000.0).round() as i32,
                (v.pos[2] * 10000.0).round() as i32,
            );
            let n = Vec3::from_array(v.normal).normalize_or_zero();
            *buckets.entry(key).or_insert(Vec3::ZERO) += n;
        }
        for v in &mut mesh.vertices {
            let key = (
                (v.pos[0] * 10000.0).round() as i32,
                (v.pos[1] * 10000.0).round() as i32,
                (v.pos[2] * 10000.0).round() as i32,
            );
            let sn = buckets
                .get(&key)
                .copied()
                .unwrap_or(Vec3::ZERO)
                .normalize_or_zero();
            let out_n = if sn.length_sq() > 1e-6 {
                sn
            } else {
                Vec3::from_array(v.normal).normalize_or_zero()
            };
            let out_n = if out_n.length_sq() > 1e-6 {
                out_n
            } else {
                Vec3::Y
            };
            v.smooth_normal_face = [out_n.x, out_n.y, out_n.z, 0.0];
        }
    }

    // Pass B: face soft normal anti-dark-shadow processing
    let Some(head_node) = model.humanoid.head else {
        return;
    };
    let n_nodes = model.nodes.len();
    let mut world = vec![Mat4::IDENTITY; n_nodes];
    for &idx in &model.topo_order {
        let local = model.nodes[idx].rest_local_matrix();
        world[idx] = match model.nodes[idx].parent {
            Some(p) => world[p].mul(local),
            None => local,
        };
    }

    // Collect spring bone nodes so hair/accessory chains attached to head are never flagged.
    let mut spring_nodes = std::collections::HashSet::new();
    for chain in &model.spring_chains {
        for j in &chain.joints {
            spring_nodes.insert(j.node);
        }
    }

    let mut head_nodes = std::collections::HashSet::new();
    head_nodes.insert(head_node);
    for &child in &model.nodes[head_node].children {
        if child < n_nodes && !spring_nodes.contains(&child) {
            head_nodes.insert(child);
        }
    }

    let mut head_joint_slots = std::collections::HashSet::new();
    if let Some(skin) = model.skins.first() {
        for (slot, &node) in skin.joints.iter().enumerate() {
            if head_nodes.contains(&node) {
                head_joint_slots.insert(slot as u32);
            }
        }
    }

    let neck_y = model
        .humanoid
        .neck
        .and_then(|n| world.get(n))
        .map(|m| m.translation().y)
        .unwrap_or_else(|| world[head_node].translation().y - 0.05);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum MatFaceClass {
        Excluded,
        ExplicitFace,
        SkinCandidate,
    }

    let mat_classes: Vec<MatFaceClass> = model
        .materials
        .iter()
        .map(|m| {
            let lower = m.name.to_ascii_lowercase();
            let is_excluded = [
                "hair", "glass", "cloth", "shoe", "top", "bottom", "onepiece", "skirt",
                "accessory", "matcap", "metal", "belt", "hat", "ribbon", "cape", "coat", "boot",
                "发", "髮", "髪", "衣", "服", "裙", "鞋", "帽", "尾", "饰", "飾", "镜", "鏡",
                "袜", "襪", "裤", "褲",
            ]
            .iter()
            .any(|k| lower.contains(k));
            if is_excluded {
                return MatFaceClass::Excluded;
            }
            let is_explicit_face = [
                "face", "eye", "mouth", "brow", "lash", "cheek", "lip", "nose", "teeth", "tongue",
                "脸", "臉", "顔", "眼", "目", "口", "嘴", "眉", "睫", "唇", "頬",
            ]
            .iter()
            .any(|k| lower.contains(k));
            if is_explicit_face {
                return MatFaceClass::ExplicitFace;
            }
            let is_skin = ["skin", "body", "head", "肤", "膚", "肌", "身", "体", "體"]
                .iter()
                .any(|k| lower.contains(k));
            if is_skin {
                MatFaceClass::SkinCandidate
            } else {
                MatFaceClass::Excluded
            }
        })
        .collect();

    let head_weight_of = |v: &GpuVertex| -> f32 {
        let mut sum = 0.0f32;
        for k in 0..4 {
            if head_joint_slots.contains(&v.joints[k]) {
                sum += v.weights[k];
            }
        }
        sum
    };

    let mut bb_min = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut bb_max = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut face_vert_count = 0usize;

    for mesh in &model.meshes {
        let class = mat_classes
            .get(mesh.material_index)
            .copied()
            .unwrap_or(MatFaceClass::Excluded);
        if class == MatFaceClass::Excluded {
            continue;
        }
        for v in &mesh.vertices {
            let include = match class {
                MatFaceClass::ExplicitFace => true,
                MatFaceClass::SkinCandidate => {
                    head_weight_of(v) >= 0.45 && v.pos[1] >= neck_y + 0.01
                }
                MatFaceClass::Excluded => false,
            };
            if include && v.pos[0].is_finite() && v.pos[1].is_finite() && v.pos[2].is_finite() {
                bb_min.x = bb_min.x.min(v.pos[0]);
                bb_min.y = bb_min.y.min(v.pos[1]);
                bb_min.z = bb_min.z.min(v.pos[2]);
                bb_max.x = bb_max.x.max(v.pos[0]);
                bb_max.y = bb_max.y.max(v.pos[1]);
                bb_max.z = bb_max.z.max(v.pos[2]);
                face_vert_count += 1;
            }
        }
    }

    if face_vert_count < 16 {
        return;
    }
    let face_center = (bb_min + bb_max) * 0.5;
    if !face_center.is_finite() {
        return;
    }

    for mesh in &mut model.meshes {
        let class = mat_classes
            .get(mesh.material_index)
            .copied()
            .unwrap_or(MatFaceClass::Excluded);
        if class == MatFaceClass::Excluded {
            continue;
        }
        for v in &mut mesh.vertices {
            let face_factor = match class {
                MatFaceClass::ExplicitFace => 1.0,
                MatFaceClass::SkinCandidate => {
                    head_weight_of(v).clamp(0.0, 1.0)
                        * smoothstep(neck_y, neck_y + 0.06, v.pos[1])
                }
                MatFaceClass::Excluded => 0.0,
            };
            if face_factor <= 0.01 {
                continue;
            }
            let d = Vec3::from_array(v.pos) - face_center;
            let ellip = Vec3::new(d.x, d.y * 0.65, d.z).normalize_or_zero();
            if ellip.length_sq() > 1e-4 {
                let n0 = Vec3::from_array(v.normal).normalize_or_zero();
                let blend = 0.55 * face_factor;
                let blended = (n0 * (1.0 - blend) + ellip * blend).normalize_or_zero();
                if blended.length_sq() > 1e-6 {
                    v.normal = blended.to_array();
                    // Re-orthogonalize tangent against updated face normal while preserving sign.
                    let t_raw = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                    let mut t_ortho = (t_raw - blended * blended.dot(t_raw)).normalize_or_zero();
                    if t_ortho.length_sq() < 1e-6 {
                        t_ortho = orthogonal_fallback_tangent(blended);
                    }
                    v.tangent = [t_ortho.x, t_ortho.y, t_ortho.z, v.tangent[3]];
                }
            }
            v.smooth_normal_face[3] = face_factor;
        }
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
                tangent: [1.0, 0.0, 0.0, 1.0],
                smooth_normal_face: [n[0], n[1], n[2], 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    compute_mesh_tangents(&mut verts, &indices);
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

    #[test]
    fn parse_render_queue_vrm0_and_vrm1() {
        let vrm0_json = JsonValue::parse(
            r#"{
                "materials": [
                    { "alphaMode": "OPAQUE" },
                    { "alphaMode": "MASK" },
                    { "alphaMode": "BLEND" },
                    { "alphaMode": "BLEND" },
                    { "alphaMode": "BLEND" },
                    { "alphaMode": "BLEND" },
                    { "alphaMode": "MASK" }
                ],
                "extensions": {
                    "VRM": {
                        "materialProperties": [
                            {},
                            { "renderQueue": 2450 },
                            { "renderQueue": 3000 },
                            { "renderQueue": 3500 },
                            { "renderQueue": 4500 },
                            { "renderQueue": 5000 },
                            {}
                        ]
                    }
                }
            }"#,
        )
        .unwrap();
        let mats0 = parse_materials(&vrm0_json);
        assert_eq!(mats0[0].render_queue, 2000);
        assert_eq!(mats0[1].render_queue, 2450);
        assert_eq!(mats0[2].render_queue, 3000);
        assert_eq!(mats0[3].render_queue, 3500);
        assert_eq!(mats0[4].render_queue, 4500);
        assert_eq!(mats0[5].render_queue, 5000);
        assert_eq!(mats0[6].render_queue, 2450);

        let vrm1_json = JsonValue::parse(
            r#"{
                "materials": [
                    {
                        "alphaMode": "BLEND",
                        "extensions": {
                            "VRMC_materials_mtoon": { "renderQueueOffsetNumber": 3 }
                        }
                    },
                    {
                        "alphaMode": "BLEND",
                        "extensions": {
                            "VRMC_materials_mtoon": { "renderQueueOffsetNumber": -2 }
                        }
                    },
                    {
                        "alphaMode": "OPAQUE",
                        "extensions": {
                            "VRMC_materials_mtoon": { "renderQueueOffsetNumber": 1 }
                        }
                    }
                ]
            }"#,
        )
        .unwrap();
        let mats1 = parse_materials(&vrm1_json);
        assert_eq!(mats1[0].render_queue, 3003);
        assert_eq!(mats1[1].render_queue, 2998);
        assert_eq!(mats1[2].render_queue, 2001);
    }

    #[test]
    fn parse_expressions_vrm0_and_blink_detection() {
        let vrm0 = JsonValue::parse(
            r#"{
                "blendShapeMaster": {
                    "blendShapeGroups": [
                        {
                            "name": "Neutral",
                            "presetName": "neutral",
                            "isBinary": false,
                            "binds": [{ "mesh": 0, "index": 0, "weight": 100 }]
                        },
                        {
                            "name": "Blink",
                            "presetName": "blink",
                            "isBinary": false,
                            "binds": [{ "mesh": 0, "index": 13, "weight": 75 }]
                        },
                        {
                            "name": "Surprised",
                            "presetName": "unknown",
                            "isBinary": true,
                            "binds": [{ "mesh": 0, "index": 20, "weight": 100 }]
                        }
                    ]
                }
            }"#,
        )
        .unwrap();
        let exprs = parse_vrm0_expressions(&vrm0);
        assert_eq!(exprs.len(), 3);
        assert_eq!(exprs[1].preset.as_deref(), Some("blink"));
        assert!((exprs[1].binds[0].weight - 0.75).abs() < 1e-5);
        assert_eq!(exprs[2].preset, None);
        assert!(exprs[2].is_binary);

        let mut model = build_procedural_test_avatar();
        assert!(!model.has_blink());
        model.expressions = exprs;
        assert!(model.has_blink());

        // Empty-bind blink must not count
        model.expressions = vec![VrmExpression {
            name: "Blink".to_owned(),
            preset: Some("blink".to_owned()),
            binds: Vec::new(),
            is_binary: false,
        }];
        assert!(!model.has_blink());

        // Separate left + right blink counts as having blink
        model.expressions = vec![
            VrmExpression {
                name: "Blink_L".to_owned(),
                preset: Some("blink_l".to_owned()),
                binds: vec![MorphTargetBind {
                    mesh_index: 0,
                    morph_target_index: 15,
                    weight: 1.0,
                }],
                is_binary: false,
            },
            VrmExpression {
                name: "Blink_R".to_owned(),
                preset: Some("blink_r".to_owned()),
                binds: vec![MorphTargetBind {
                    mesh_index: 0,
                    morph_target_index: 16,
                    weight: 1.0,
                }],
                is_binary: false,
            },
        ];
        assert!(model.has_blink());
    }

    #[test]
    fn parse_expressions_vrm1_resolves_node_to_mesh() {
        let root = JsonValue::parse(
            r#"{
                "nodes": [
                    { "name": "Root" },
                    { "name": "Face", "mesh": 2 }
                ]
            }"#,
        )
        .unwrap();
        let vrmc = JsonValue::parse(
            r#"{
                "expressions": {
                    "preset": {
                        "blinkLeft": {
                            "isBinary": false,
                            "morphTargetBinds": [{ "node": 1, "index": 4, "weight": 0.9 }]
                        },
                        "blinkRight": {
                            "isBinary": false,
                            "morphTargetBinds": [{ "node": 1, "index": 5, "weight": 1.0 }]
                        }
                    },
                    "custom": {
                        "wink": {
                            "isBinary": true,
                            "morphTargetBinds": [{ "node": 1, "index": 6, "weight": 1.0 }]
                        }
                    }
                }
            }"#,
        )
        .unwrap();
        let exprs = parse_vrm1_expressions(&vrmc, &root);
        assert_eq!(exprs.len(), 3);
        let bl = exprs.iter().find(|e| e.name == "blinkLeft").unwrap();
        assert_eq!(bl.preset.as_deref(), Some("blinkLeft"));
        assert_eq!(bl.binds.len(), 1);
        assert_eq!(bl.binds[0].mesh_index, 2);
        assert_eq!(bl.binds[0].morph_target_index, 4);
        assert!((bl.binds[0].weight - 0.9).abs() < 1e-5);
        let custom = exprs.iter().find(|e| e.name == "wink").unwrap();
        assert_eq!(custom.preset, None);
        assert!(custom.is_binary);

        let mut model = build_procedural_test_avatar();
        model.expressions = exprs;
        assert!(model.has_blink());
    }

    #[test]
    fn gpu_vertex_is_96_bytes_and_tangents_valid() {
        assert_eq!(std::mem::size_of::<GpuVertex>(), 96);
        let (verts, idxs) = make_box_geometry(Vec3::ZERO, Vec3::new(0.5, 0.5, 0.5), 0);
        assert_eq!(verts.len(), 24);
        assert_eq!(idxs.len(), 36);
        for v in &verts {
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            let n = Vec3::from_array(v.normal);
            assert!((t.length() - 1.0).abs() < 1e-3);
            assert!(t.dot(n).abs() < 1e-3);
            assert!(v.tangent[3].abs() == 1.0);
        }
    }

    #[test]
    fn parse_full_mtoon_channels_vrm0_and_vrm1() {
        let vrm0_json = JsonValue::parse(
            r#"{
                "materials": [
                    {
                        "name": "FaceMat",
                        "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } }
                    }
                ],
                "extensions": {
                    "VRM": {
                        "materialProperties": [
                            {
                                "textureProperties": {
                                    "_ShadeTexture": 1,
                                    "_BumpMap": 2,
                                    "_SphereAdd": 3,
                                    "_EmissionMap": 4,
                                    "_RimTexture": 5,
                                    "_OutlineWidthTexture": 6
                                },
                                "vectorProperties": {
                                    "_ShadeColor": [0.96, 0.81, 0.86, 1.0],
                                    "_EmissionColor": [0.5, 0.25, 0.1, 1.0],
                                    "_RimColor": [1.0, 0.5, 0.5, 1.0],
                                    "_OutlineColor": [0.27, 0.09, 0.12, 1.0]
                                },
                                "floatProperties": {
                                    "_BumpScale": 0.75,
                                    "_ShadeShift": -0.8,
                                    "_ShadeToony": 0.9,
                                    "_RimFresnelPower": 12.0,
                                    "_RimLift": 0.15,
                                    "_RimLightingMix": 0.4,
                                    "_OutlineWidthMode": 1,
                                    "_OutlineWidth": 0.08,
                                    "_OutlineColorMode": 0,
                                    "_OutlineLightingMix": 0.8
                                },
                                "keywordMap": {
                                    "_NORMALMAP": true
                                }
                            }
                        ]
                    }
                }
            }"#,
        )
        .unwrap();
        let mats0 = parse_materials(&vrm0_json);
        let m0 = &mats0[0];
        assert_eq!(m0.name, "FaceMat");
        assert_eq!(m0.shade_texture, Some(1));
        assert_eq!(m0.normal_texture, Some(2));
        assert!((m0.normal_scale - 0.75).abs() < 1e-5);
        assert_eq!(m0.matcap_texture, Some(3));
        assert_eq!(m0.emission_texture, Some(4));
        assert!((m0.emission_factor[0] - 0.5).abs() < 1e-5);
        assert_eq!(m0.rim_texture, Some(5));
        assert!((m0.rim_fresnel_power - 12.0).abs() < 1e-5);
        assert!((m0.rim_lift - 0.15).abs() < 1e-5);
        assert!((m0.rim_lighting_mix - 0.4).abs() < 1e-5);
        assert_eq!(m0.outline_width_mode, 1);
        assert!((m0.outline_width - 0.0008).abs() < 1e-6);
        assert_eq!(m0.outline_width_texture, Some(6));
        assert_eq!(m0.outline_color_mode, 0);
        assert!((m0.outline_lighting_mix - 0.8).abs() < 1e-5);
        // VRM 0.x shift=-0.8, toony=0.9 -> min=-0.8, max=-0.62, mid=-0.71, half=0.09
        assert!((m0.shading_shift - 0.71).abs() < 1e-4);
        assert!((m0.shading_toony - 0.91).abs() < 1e-4);

        let vrm1_json = JsonValue::parse(
            r#"{
                "materials": [
                    {
                        "name": "BodyVrm1",
                        "normalTexture": { "index": 2, "scale": 1.2 },
                        "emissiveTexture": { "index": 4 },
                        "emissiveFactor": [0.2, 0.3, 0.4],
                        "extensions": {
                            "VRMC_materials_mtoon": {
                                "shadeColorFactor": [0.7, 0.6, 0.65],
                                "shadeMultiplyTexture": { "index": 1 },
                                "shadingShiftFactor": -0.1,
                                "shadingToonyFactor": 0.85,
                                "matcapTexture": { "index": 3 },
                                "matcapFactor": [0.8, 0.8, 0.9],
                                "parametricRimColorFactor": [0.4, 0.5, 0.6],
                                "rimMultiplyTexture": { "index": 5 },
                                "parametricRimFresnelPowerFactor": 6.0,
                                "parametricRimLiftFactor": 0.2,
                                "rimLightingMixFactor": 0.7,
                                "outlineWidthMode": "screenCoordinates",
                                "outlineWidthFactor": 0.004,
                                "outlineWidthMultiplyTexture": { "index": 6 },
                                "outlineColorFactor": [0.1, 0.1, 0.15],
                                "outlineLightingMixFactor": 0.5
                            }
                        }
                    }
                ]
            }"#,
        )
        .unwrap();
        let mats1 = parse_materials(&vrm1_json);
        let m1 = &mats1[0];
        assert_eq!(m1.name, "BodyVrm1");
        assert_eq!(m1.shade_texture, Some(1));
        assert_eq!(m1.normal_texture, Some(2));
        assert!((m1.normal_scale - 1.2).abs() < 1e-5);
        assert_eq!(m1.matcap_texture, Some(3));
        assert_eq!(m1.emission_texture, Some(4));
        assert_eq!(m1.rim_texture, Some(5));
        assert!((m1.shading_shift - (-0.1)).abs() < 1e-5);
        assert!((m1.shading_toony - 0.85).abs() < 1e-5);
        assert_eq!(m1.outline_width_mode, 2);
        assert!((m1.outline_width - 0.004).abs() < 1e-5);
        assert_eq!(m1.outline_width_texture, Some(6));
        assert_eq!(m1.outline_color_mode, 1);
    }

    #[test]
    fn sparse_vec3_accessor_and_morph_target_parsing() {
        // Binary buffer layout:
        // [0..36]: 3 base vertex positions (3 * 12 bytes)
        // [36..40]: 4 bytes padding + sparse u16 indices at offset 38: [1u16, 2u16] -> [38..42]
        // [44..68]: sparse VEC3 f32 position deltas (2 * 12 bytes): [0.0, 0.25, 0.0], [0.0, 0.0, 0.0] (tiny/zero filtered)
        // [68..72]: sparse u8 index at offset 69: [1u8]
        // [72..84]: sparse VEC3 f32 normal delta: [0.0, 0.0, -0.5]
        let mut bin = vec![0u8; 84];
        let write_f32 = |buf: &mut [u8], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // 3 triangle vertices
        write_f32(&mut bin, 0, 0.0);
        write_f32(&mut bin, 4, 0.0);
        write_f32(&mut bin, 8, 0.0);
        write_f32(&mut bin, 12, 1.0);
        write_f32(&mut bin, 16, 0.0);
        write_f32(&mut bin, 20, 0.0);
        write_f32(&mut bin, 24, 0.0);
        write_f32(&mut bin, 28, 1.0);
        write_f32(&mut bin, 32, 0.0);
        // sparse u16 indices at byteOffset=2 within bv1 (36..44)
        bin[38..40].copy_from_slice(&1u16.to_le_bytes());
        bin[40..42].copy_from_slice(&2u16.to_le_bytes());
        // sparse pos deltas in bv2 (44..68)
        write_f32(&mut bin, 44, 0.0);
        write_f32(&mut bin, 48, 0.25);
        write_f32(&mut bin, 52, 0.0);
        write_f32(&mut bin, 56, 1e-6);
        write_f32(&mut bin, 60, 0.0);
        write_f32(&mut bin, 64, 0.0);
        // sparse u8 index at byteOffset=1 within bv3 (68..72)
        bin[69] = 1u8;
        // sparse normal delta in bv4 (72..84)
        write_f32(&mut bin, 72, 0.0);
        write_f32(&mut bin, 76, 0.0);
        write_f32(&mut bin, 80, -0.5);

        let root = JsonValue::parse(
            r#"{
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                    { "buffer": 0, "byteOffset": 36, "byteLength": 8 },
                    { "buffer": 0, "byteOffset": 44, "byteLength": 24 },
                    { "buffer": 0, "byteOffset": 68, "byteLength": 4 },
                    { "buffer": 0, "byteOffset": 72, "byteLength": 12 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                    {
                        "componentType": 5126,
                        "count": 3,
                        "type": "VEC3",
                        "sparse": {
                            "count": 2,
                            "indices": { "bufferView": 1, "byteOffset": 2, "componentType": 5123 },
                            "values": { "bufferView": 2, "byteOffset": 0 }
                        }
                    },
                    {
                        "componentType": 5126,
                        "count": 3,
                        "type": "VEC3",
                        "sparse": {
                            "count": 1,
                            "indices": { "bufferView": 3, "byteOffset": 1, "componentType": 5121 },
                            "values": { "bufferView": 4, "byteOffset": 0 }
                        }
                    }
                ],
                "meshes": [
                    {
                        "primitives": [
                            {
                                "attributes": { "POSITION": 0 },
                                "targets": [
                                    { "POSITION": 1, "NORMAL": 2 }
                                ]
                            }
                        ]
                    }
                ]
            }"#,
        )
        .unwrap();

        let gltf = GltfReader {
            root: &root,
            bin: &bin,
        };
        let dense = gltf.read_vec3_accessor(1).unwrap();
        assert_eq!(dense.len(), 3);
        assert_eq!(dense[0], [0.0, 0.0, 0.0]);
        assert!((dense[1][1] - 0.25).abs() < 1e-6);

        let prims = parse_mesh_primitives(&gltf, 0, None, 0, 1);
        assert_eq!(prims.len(), 1);
        assert_eq!(prims[0].gltf_mesh_index, 0);
        assert_eq!(prims[0].morph_targets.len(), 1);
        // Vertex 2 delta (1e-6)^2 = 1e-12 < 1e-10 should be filtered out, leaving only vertex 1.
        assert_eq!(prims[0].morph_targets[0].deltas.len(), 1);
        let d = prims[0].morph_targets[0].deltas[0];
        assert_eq!(d.vertex_index, 1);
        assert!((d.pos_delta[1] - 0.25).abs() < 1e-6);
        assert!((d.nrm_delta[2] - (-0.5)).abs() < 1e-6);
    }

    #[test]
    fn remap_expression_binds_expands_multi_primitive_meshes() {
        let make_mesh = |gltf_mesh_index: usize, num_targets: usize| VrmMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            material_index: 0,
            skin_index: None,
            owner_node: None,
            gltf_mesh_index,
            morph_targets: vec![MorphTargetData::default(); num_targets],
            bounds_center: [0.0; 3],
        };
        let meshes = vec![
            make_mesh(0, 0),  // vrm_mesh 0: body (no morphs)
            make_mesh(1, 10), // vrm_mesh 1: face prim A (10 targets)
            make_mesh(1, 10), // vrm_mesh 2: face prim B (10 targets)
            make_mesh(1, 2),  // vrm_mesh 3: face prim C (only 2 targets)
        ];
        let mut exprs = vec![VrmExpression {
            name: "Blink".to_owned(),
            preset: Some("blink".to_owned()),
            binds: vec![MorphTargetBind {
                mesh_index: 1, // glTF mesh index 1
                morph_target_index: 5,
                weight: 1.0,
            }],
            is_binary: false,
        }];

        remap_expression_binds(&mut exprs, &meshes);
        assert_eq!(exprs[0].binds.len(), 2);
        assert_eq!(exprs[0].binds[0].mesh_index, 1);
        assert_eq!(exprs[0].binds[1].mesh_index, 2);
        assert_eq!(exprs[0].binds[0].morph_target_index, 5);
        assert_eq!(exprs[0].binds[1].morph_target_index, 5);
    }

    #[test]
    fn canonical_expression_lookup_vrm0_vrm1_and_cjk() {
        let dummy_bind = || {
            vec![MorphTargetBind {
                mesh_index: 0,
                morph_target_index: 0,
                weight: 1.0,
            }]
        };
        let mut model = build_procedural_test_avatar();
        model.expressions = vec![
            VrmExpression {
                name: "Joy".to_owned(),
                preset: Some("joy".to_owned()),
                binds: dummy_bind(),
                is_binary: false,
            },
            VrmExpression {
                name: "まばたき".to_owned(),
                preset: None,
                binds: dummy_bind(),
                is_binary: false,
            },
            VrmExpression {
                name: "ウィンク".to_owned(),
                preset: None,
                binds: dummy_bind(),
                is_binary: false,
            },
            VrmExpression {
                name: "ウィンク右".to_owned(),
                preset: None,
                binds: dummy_bind(),
                is_binary: false,
            },
            VrmExpression {
                name: "驚訝".to_owned(),
                preset: None,
                binds: dummy_bind(),
                is_binary: false,
            },
            VrmExpression {
                name: "あ".to_owned(),
                preset: None,
                binds: dummy_bind(),
                is_binary: false,
            },
        ];

        assert_eq!(model.find_expression_index(StandardExpression::Happy), Some(0));
        assert_eq!(model.find_expression_index(StandardExpression::Blink), Some(1));
        assert_eq!(model.find_expression_index(StandardExpression::BlinkLeft), Some(2));
        assert_eq!(model.find_expression_index(StandardExpression::BlinkRight), Some(3));
        assert_eq!(model.find_expression_index(StandardExpression::Surprised), Some(4));
        assert_eq!(model.find_expression_index(StandardExpression::Aa), Some(5));
        assert!(model.has_blink());

        assert_eq!(model.find_expression_by_name("happy"), Some(0));
        assert_eq!(model.find_expression_by_name("JOY"), Some(0));
        assert_eq!(model.find_expression_by_name("blink"), Some(1));
        assert_eq!(model.find_expression_by_name("まばたき"), Some(1));
        assert_eq!(model.find_expression_by_name("surprised"), Some(4));
    }
}
