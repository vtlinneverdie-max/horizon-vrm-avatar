//! Shared state bridge between `mod_api::Hooks` (`src/lib.rs`) and the
//! `horizon_mod_render::render::world_drawn` mixin helper (`src/mixins/world_drawn.rs`).
//!
//! Kept free of `wgpu` types so the mod crate and the game's prebuilt `wgpu 31` never mix types.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::anim::{ItemUseKind, KinematicsTracker, PoseInput, evaluate_avatar};
use crate::avatar_pack::{
    AvatarEntry, AvatarPackMeta, scan_avatar_entries, scan_global_anim_packs,
};
use crate::expression::ExpressionController;
use crate::gltf_anim::{AnimController, AnimState, VrmaLibrary};
use crate::math::{Mat4, Quat, Vec3};
use crate::spring_bone::{SpringBoneState, SpringConfig};
use crate::vrm::{
    AlphaMode, GpuVertex, VrmModel, build_procedural_test_avatar, load_vrm_file,
};

pub const AVATAR_DIR_REL: &str = r"Horizon\vrm-avatars";
pub const ANIM_DIR_REL: &str = r"Horizon\vrm-animations";

#[derive(Clone, Debug)]
pub struct DrawTextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct DrawMaterialData {
    pub base_color_factor: [f32; 4],
    pub shade_color_factor: [f32; 4],
    pub emission_factor: [f32; 4],
    pub matcap_factor: [f32; 4],
    pub rim_color: [f32; 4],
    pub outline_color: [f32; 4],
    pub base_texture: Option<usize>,
    pub shade_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub matcap_texture: Option<usize>,
    pub emission_texture: Option<usize>,
    pub rim_texture: Option<usize>,
    pub rim_fresnel_power: f32,
    pub rim_lift: f32,
    pub rim_lighting_mix: f32,
    pub shading_shift: f32,
    pub shading_toony: f32,
    pub outline_width_mode: u32,
    pub outline_width: f32,
    pub outline_width_texture: Option<usize>,
    pub outline_color_mode: u32,
    pub outline_lighting_mix: f32,
    pub alpha_mode: u32, // 0=Opaque, 1=Mask, 2=Blend
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub render_queue: i32,
    pub surface_kind: u32,
}

#[derive(Clone, Debug)]
pub struct DrawMeshData {
    pub vertices: Vec<GpuVertex>,
    pub indices: Vec<u32>,
    pub material_index: usize,
    pub bounds_center: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct ModelUpload {
    pub revision: u64,
    pub textures: Vec<DrawTextureData>,
    pub materials: Vec<DrawMaterialData>,
    pub meshes: Vec<DrawMeshData>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VanillaPoseSnapshot {
    pub right_arm_rot: [f32; 3],
    pub left_arm_rot: [f32; 3],
    pub body_y_rot: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct FramePlayerState {
    pub world_pos: [f64; 3],
    pub body_yaw_deg: f32,
    pub head_yaw_rel_deg: f32,
    pub head_pitch_deg: f32,
    pub walk_position: f32,
    pub walk_speed: f32,
    pub age_ticks: f32,
    pub crouching: bool,
    pub sprinting: bool,
    pub blocking: bool,
    pub gliding: bool,
    pub swimming: bool,
    pub in_water: bool,
    pub riding: bool,
    pub has_main_hand_item: bool,
    pub has_off_hand_item: bool,
    pub main_arm_left: bool,
    pub item_use_kind: ItemUseKind,
    pub item_use_is_offhand: bool,
    pub item_use_ticks: f32,
    pub sleeping: bool,
    pub sleep_yaw_deg: Option<f32>,
    pub hurt_time: i32,
    pub death_time: i32,
    pub on_ground: bool,
    pub local_on_ground: bool,
    pub velocity: Option<[f64; 3]>,
    pub packed_light: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HandAttachment {
    /// Right hand palm position relative to player feet in world-oriented meters (already scaled).
    pub right_pos_rel: Option<[f32; 3]>,
    /// Right hand grip orientation quaternion `[x, y, z, w]` in world space.
    pub right_rot_world: Option<[f32; 4]>,
    /// Left hand palm position relative to player feet in world-oriented meters (already scaled).
    pub left_pos_rel: Option<[f32; 3]>,
    /// Left hand grip orientation quaternion `[x, y, z, w]` in world space.
    pub left_rot_world: Option<[f32; 4]>,
    pub model_scale: f32,
}

#[derive(Clone, Debug)]
pub struct MorphMeshUpload {
    pub mesh_index: usize,
    pub vertex_bytes: Arc<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct PreparedDraw {
    pub revision: u64,
    pub upload: Option<ModelUpload>,
    pub morph_uploads: Vec<MorphMeshUpload>,
    pub world_pos: [f64; 3],
    pub scale: f32,
    pub packed_light: u32,
    pub hurt_flash: f32,
    pub contact_shadow_strength: f32,
    pub head_forward: [f32; 3],
    pub head_right: [f32; 3],
    /// World-space offset from `world_pos` to left foot bone (fallback `[0, 0, 0]`).
    pub left_foot_world: [f32; 3],
    /// World-space offset from `world_pos` to right foot bone (fallback `[0, 0, 0]`).
    pub right_foot_world: [f32; 3],
    /// Character root transform matrix (`translate(0, -min_y, 0) * root_rot`) for mesh sorting.
    pub root_mat: [f32; 16],
    pub joint_matrices: Vec<[f32; 16]>,
}

struct MorphMeshBuffer {
    mesh_index: usize,
    base_vertices: Vec<GpuVertex>,
    deformed_vertices: Vec<GpuVertex>,
    last_target_weights: Vec<f32>,
    scratch_target_weights: Vec<f32>,
}

#[derive(Default)]
struct MorphDeformState {
    buffers: Vec<MorphMeshBuffer>,
    mesh_to_buf: Vec<Option<usize>>,
}

fn gpu_vertices_to_bytes(vertices: &[GpuVertex]) -> Vec<u8> {
    let byte_len = vertices.len() * std::mem::size_of::<GpuVertex>();
    let mut out = Vec::with_capacity(byte_len);
    // SAFETY: GpuVertex is #[repr(C)] composed strictly of f32/u32 arrays (96 bytes, no padding).
    let bytes = unsafe { std::slice::from_raw_parts(vertices.as_ptr() as *const u8, byte_len) };
    out.extend_from_slice(bytes);
    out
}

impl MorphDeformState {
    fn rebuild(&mut self, model: &VrmModel) {
        self.buffers.clear();
        self.mesh_to_buf.clear();
        self.mesh_to_buf.resize(model.meshes.len(), None);
        for (mesh_index, mesh) in model.meshes.iter().enumerate() {
            let has_morphs = mesh.morph_targets.iter().any(|t| !t.deltas.is_empty());
            if !has_morphs {
                continue;
            }
            let target_count = mesh.morph_targets.len();
            let buf_idx = self.buffers.len();
            self.mesh_to_buf[mesh_index] = Some(buf_idx);
            self.buffers.push(MorphMeshBuffer {
                mesh_index,
                base_vertices: mesh.vertices.clone(),
                deformed_vertices: mesh.vertices.clone(),
                last_target_weights: vec![0.0; target_count],
                scratch_target_weights: vec![0.0; target_count],
            });
        }
    }

    fn evaluate_morphs(
        &mut self,
        model: &VrmModel,
        expression_weights: &[f32],
        force_active: bool,
    ) -> Vec<MorphMeshUpload> {
        if self.buffers.is_empty() {
            return Vec::new();
        }
        for buf in &mut self.buffers {
            buf.scratch_target_weights.fill(0.0);
        }

        for (expr_idx, expr) in model.expressions.iter().enumerate() {
            let raw_w = expression_weights.get(expr_idx).copied().unwrap_or(0.0);
            let eff_w = if expr.is_binary {
                if raw_w >= 0.5 { 1.0 } else { 0.0 }
            } else {
                raw_w.clamp(0.0, 1.0)
            };
            if eff_w <= 1e-4 {
                continue;
            }
            for bind in &expr.binds {
                if let Some(Some(buf_idx)) = self.mesh_to_buf.get(bind.mesh_index) {
                    let buf = &mut self.buffers[*buf_idx];
                    if let Some(slot) = buf.scratch_target_weights.get_mut(bind.morph_target_index)
                    {
                        *slot = (*slot + eff_w * bind.weight).clamp(0.0, 1.0);
                    }
                }
            }
        }

        let mut uploads = Vec::new();
        for buf in &mut self.buffers {
            let mut dirty = false;
            let mut any_active = false;
            for (&new_w, &old_w) in buf
                .scratch_target_weights
                .iter()
                .zip(buf.last_target_weights.iter())
            {
                if new_w > 1e-4 {
                    any_active = true;
                }
                if (new_w - old_w).abs() > 1e-4 {
                    dirty = true;
                }
            }
            if force_active && any_active {
                dirty = true;
            }
            if !dirty {
                continue;
            }

            buf.last_target_weights
                .copy_from_slice(&buf.scratch_target_weights);
            buf.deformed_vertices.copy_from_slice(&buf.base_vertices);

            if any_active {
                let mesh = &model.meshes[buf.mesh_index];
                for (t_idx, &w) in buf.scratch_target_weights.iter().enumerate() {
                    if w <= 1e-4 {
                        continue;
                    }
                    let Some(target) = mesh.morph_targets.get(t_idx) else {
                        continue;
                    };
                    for d in &target.deltas {
                        let Some(v) = buf.deformed_vertices.get_mut(d.vertex_index as usize) else {
                            continue;
                        };
                        v.pos[0] += d.pos_delta[0] * w;
                        v.pos[1] += d.pos_delta[1] * w;
                        v.pos[2] += d.pos_delta[2] * w;
                        let n_sq = d.nrm_delta[0] * d.nrm_delta[0]
                            + d.nrm_delta[1] * d.nrm_delta[1]
                            + d.nrm_delta[2] * d.nrm_delta[2];
                        if n_sq >= 1e-10 {
                            let nx = v.normal[0] + d.nrm_delta[0] * w;
                            let ny = v.normal[1] + d.nrm_delta[1] * w;
                            let nz = v.normal[2] + d.nrm_delta[2] * w;
                            let len = (nx * nx + ny * ny + nz * nz).sqrt();
                            if len > 1e-6 {
                                let inv = 1.0 / len;
                                v.normal = [nx * inv, ny * inv, nz * inv];
                            }
                        }
                    }
                }
            }

            uploads.push(MorphMeshUpload {
                mesh_index: buf.mesh_index,
                vertex_bytes: Arc::new(gpu_vertices_to_bytes(&buf.deformed_vertices)),
            });
        }
        uploads
    }
}

struct BridgeState {
    avatar_dir: PathBuf,
    anim_dir: PathBuf,
    model: VrmModel,
    model_source: String,
    active_pack: Option<AvatarPackMeta>,
    active_pack_anim_dir: Option<PathBuf>,
    #[allow(dead_code)]
    active_pack_preview: Option<PathBuf>,
    active_global_anim_pack: Option<String>,
    revision: u64,
    enabled: bool,
    physics_enabled: bool,
    items_enabled: bool,
    scale_override: Option<f32>,
    head_scale: f32,
    spring_config: SpringConfig,
    pack_vrma_lib: VrmaLibrary,
    global_vrma_lib: VrmaLibrary,
    anim_ctrl: AnimController,
    morph_state: MorphDeformState,
    expr_ctrl: ExpressionController,
    pending_player: Option<FramePlayerState>,
    latest_vanilla_pose: Option<VanillaPoseSnapshot>,
    hand_attachment: HandAttachment,
    kinematics: KinematicsTracker,
    springs: SpringBoneState,
    world_mats: Vec<Mat4>,
    local_rots: Vec<Quat>,
    local_trans: Vec<Vec3>,
    local_scales: Vec<Vec3>,
    start_instant: Instant,
    last_frame_sec: f64,
}

struct LoadedAvatar {
    model: VrmModel,
    source_key: String,
    pack_meta: Option<AvatarPackMeta>,
    pack_anim_dir: Option<PathBuf>,
    pack_preview: Option<PathBuf>,
    pack_vrma: VrmaLibrary,
}

fn load_avatar_entry(entry: &AvatarEntry) -> Result<LoadedAvatar, String> {
    match entry {
        AvatarEntry::SingleFile {
            file_name, path, ..
        } => {
            let model = load_vrm_file(path)?;
            Ok(LoadedAvatar {
                model,
                source_key: file_name.clone(),
                pack_meta: None,
                pack_anim_dir: None,
                pack_preview: None,
                pack_vrma: VrmaLibrary::default(),
            })
        }
        AvatarEntry::Pack {
            meta,
            model_path,
            preview_path,
            anim_dir,
            ..
        } => {
            let mut model = load_vrm_file(model_path)?;
            // Merge `pack.json` `animations` with optional `<stem>.anim.json` sidecar
            // (sidecar overrides pack.json when both exist).
            model.anim_overrides = match (&meta.animations, &model.anim_overrides) {
                (Some(pack_cfg), Some(sidecar_cfg)) => Some(pack_cfg.merge_with(sidecar_cfg)),
                (Some(pack_cfg), None) => Some(pack_cfg.clone()),
                (None, sidecar) => sidecar.clone(),
            };
            let pack_vrma = anim_dir
                .as_deref()
                .map(VrmaLibrary::load_from_dir_flat)
                .unwrap_or_default();
            Ok(LoadedAvatar {
                model,
                source_key: meta.id.clone(),
                pack_meta: Some(meta.clone()),
                pack_anim_dir: anim_dir.clone(),
                pack_preview: preview_path.clone(),
                pack_vrma,
            })
        }
    }
}

fn apply_pack_defaults(
    meta: Option<&AvatarPackMeta>,
    scale_override: &mut Option<f32>,
    head_scale: &mut f32,
    spring_config: &mut SpringConfig,
) {
    *scale_override = None;
    *head_scale = 1.0;
    *spring_config = SpringConfig::default();
    if let Some(m) = meta {
        if let Some(sc) = m.scale {
            *scale_override = Some(sc.clamp(0.1, 10.0));
        }
        if let Some(hs) = m.head_scale {
            *head_scale = hs.clamp(0.5, 2.0);
        }
        if let Some(v) = m.spring_stiffness {
            spring_config.stiffness_scale = v.clamp(0.0, 3.0);
        }
        if let Some(v) = m.spring_drag {
            spring_config.drag_scale = v.clamp(0.0, 3.0);
        }
        if let Some(v) = m.spring_gravity {
            spring_config.gravity_scale = v.clamp(0.0, 3.0);
        }
        if let Some(v) = m.spring_wind {
            spring_config.wind_scale = v.clamp(0.0, 3.0);
        }
    }
}

fn load_global_vrma_lib(anim_dir: &Path, pack_name: Option<&str>) -> VrmaLibrary {
    if let Some(name) = pack_name {
        let packs = scan_global_anim_packs(anim_dir);
        if let Some(info) = packs.into_iter().find(|p| p.id.eq_ignore_ascii_case(name)) {
            return VrmaLibrary::load_from_dir_flat(&info.vrma_dir);
        }
        return VrmaLibrary::default();
    }
    VrmaLibrary::load_from_dir_flat(anim_dir)
}

fn avatar_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata).join(AVATAR_DIR_REL)
    } else {
        PathBuf::from("vrm-avatars")
    }
}

fn anim_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata).join(ANIM_DIR_REL)
    } else {
        PathBuf::from("vrm-animations")
    }
}

fn state() -> &'static Mutex<BridgeState> {
    static STATE: OnceLock<Mutex<BridgeState>> = OnceLock::new();
    STATE.get_or_init(|| {
        let dir = avatar_dir();
        let a_dir = anim_dir();
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::create_dir_all(&a_dir);
        let loaded = load_initial_model(&dir);
        let global_vrma_lib = load_global_vrma_lib(&a_dir, None);
        let mut scale_override = None;
        let mut head_scale = 1.0f32;
        let mut spring_config = SpringConfig::default();
        apply_pack_defaults(
            loaded.pack_meta.as_ref(),
            &mut scale_override,
            &mut head_scale,
            &mut spring_config,
        );
        let mut anim_ctrl = AnimController::new();
        anim_ctrl.rebuild(&loaded.model, &loaded.pack_vrma, &global_vrma_lib);
        let mut morph_state = MorphDeformState::default();
        morph_state.rebuild(&loaded.model);
        let mut expr_ctrl = ExpressionController::new();
        expr_ctrl.rebuild(&loaded.model);
        Mutex::new(BridgeState {
            avatar_dir: dir,
            anim_dir: a_dir,
            model: loaded.model,
            model_source: loaded.source_key,
            active_pack: loaded.pack_meta,
            active_pack_anim_dir: loaded.pack_anim_dir,
            active_pack_preview: loaded.pack_preview,
            active_global_anim_pack: None,
            revision: 1,
            enabled: true,
            physics_enabled: true,
            items_enabled: true,
            scale_override,
            head_scale,
            spring_config,
            pack_vrma_lib: loaded.pack_vrma,
            global_vrma_lib,
            anim_ctrl,
            morph_state,
            expr_ctrl,
            pending_player: None,
            latest_vanilla_pose: None,
            hand_attachment: HandAttachment::default(),
            kinematics: KinematicsTracker::default(),
            springs: SpringBoneState::default(),
            world_mats: Vec::new(),
            local_rots: Vec::new(),
            local_trans: Vec::new(),
            local_scales: Vec::new(),
            start_instant: Instant::now(),
            last_frame_sec: 0.0,
        })
    })
}

fn load_initial_model(dir: &Path) -> LoadedAvatar {
    for entry in scan_avatar_entries(dir) {
        if let Ok(loaded) = load_avatar_entry(&entry) {
            return loaded;
        }
    }
    LoadedAvatar {
        model: build_procedural_test_avatar(),
        source_key: "builtin:procedural".to_owned(),
        pack_meta: None,
        pack_anim_dir: None,
        pack_preview: None,
        pack_vrma: VrmaLibrary::default(),
    }
}

fn build_upload(model: &VrmModel, revision: u64) -> ModelUpload {
    let textures = model
        .textures
        .iter()
        .map(|t| DrawTextureData {
            width: t.width.max(1),
            height: t.height.max(1),
            rgba: if t.rgba.len() == (t.width as usize) * (t.height as usize) * 4 {
                t.rgba.clone()
            } else {
                vec![255, 255, 255, 255]
            },
        })
        .collect();
    let tex_count = model.textures.len();
    let clamp_tex = |opt: Option<usize>| opt.filter(|&i| i < tex_count);
    let materials = model
        .materials
        .iter()
        .map(|m| DrawMaterialData {
            base_color_factor: m.base_color_factor,
            shade_color_factor: m.shade_color_factor,
            emission_factor: m.emission_factor,
            matcap_factor: m.matcap_factor,
            rim_color: m.rim_color,
            outline_color: m.outline_color,
            base_texture: clamp_tex(m.base_color_texture),
            shade_texture: clamp_tex(m.shade_texture),
            normal_texture: clamp_tex(m.normal_texture),
            normal_scale: m.normal_scale,
            matcap_texture: clamp_tex(m.matcap_texture),
            emission_texture: clamp_tex(m.emission_texture),
            rim_texture: clamp_tex(m.rim_texture),
            rim_fresnel_power: m.rim_fresnel_power,
            rim_lift: m.rim_lift,
            rim_lighting_mix: m.rim_lighting_mix,
            shading_shift: m.shading_shift,
            shading_toony: m.shading_toony,
            outline_width_mode: m.outline_width_mode,
            outline_width: m.outline_width,
            outline_width_texture: clamp_tex(m.outline_width_texture),
            outline_color_mode: m.outline_color_mode,
            outline_lighting_mix: m.outline_lighting_mix,
            alpha_mode: match m.alpha_mode {
                AlphaMode::Opaque => 0,
                AlphaMode::Mask => 1,
                AlphaMode::Blend => 2,
            },
            alpha_cutoff: m.alpha_cutoff,
            double_sided: m.double_sided,
            render_queue: m.render_queue,
            surface_kind: m.surface_kind.as_u32(),
        })
        .collect();
    let mat_count = model.materials.len().max(1);
    let meshes = model
        .meshes
        .iter()
        .map(|mesh| DrawMeshData {
            vertices: mesh.vertices.clone(),
            indices: mesh.indices.clone(),
            material_index: mesh.material_index.min(mat_count - 1),
            bounds_center: mesh.bounds_center,
        })
        .collect();
    ModelUpload {
        revision,
        textures,
        materials,
        meshes,
    }
}

pub fn init() {
    let _ = state();
}

pub fn is_enabled() -> bool {
    state().lock().map(|s| s.enabled).unwrap_or(false)
}

pub fn is_items_enabled() -> bool {
    state().lock().map(|s| s.items_enabled).unwrap_or(true)
}

pub fn toggle_items() -> bool {
    let Ok(mut s) = state().lock() else {
        return true;
    };
    s.items_enabled = !s.items_enabled;
    s.items_enabled
}

pub fn latest_hand_attachment() -> HandAttachment {
    state()
        .lock()
        .map(|s| s.hand_attachment)
        .unwrap_or_default()
}

pub fn record_player_frame(player: FramePlayerState) {
    if let Ok(mut s) = state().lock() {
        s.pending_player = Some(player);
    }
}

pub fn record_vanilla_pose(snapshot: VanillaPoseSnapshot) {
    if let Ok(mut s) = state().lock() {
        s.latest_vanilla_pose = Some(snapshot);
    }
}

/// Called from `world_drawn` once per rendered world frame.
pub fn prepare_render_frame(last_uploaded_revision: u64) -> Option<PreparedDraw> {
    let mut s = state().lock().ok()?;
    let player = s.pending_player.take()?;
    let vanilla_pose = s.latest_vanilla_pose.take();
    if !s.enabled {
        return None;
    }

    let now_sec = s.start_instant.elapsed().as_secs_f64();
    let raw_dt = now_sec - s.last_frame_sec;
    if raw_dt > 0.25 {
        s.kinematics.reset();
    }
    let dt_sec = raw_dt.clamp(0.001, 0.05) as f32;
    s.last_frame_sec = now_sec;

    let sdk_velocity = player.velocity.and_then(|v| {
        let vx = (v[0] * 20.0) as f32;
        let vy = (v[1] * 20.0) as f32;
        let vz = (v[2] * 20.0) as f32;
        if vx.is_finite() && vy.is_finite() && vz.is_finite() {
            Some([vx, vy, vz])
        } else {
            None
        }
    });

    let on_ground = s.kinematics.update(
        player.world_pos,
        player.body_yaw_deg,
        sdk_velocity,
        player.local_on_ground,
        player.riding,
        player.swimming,
        dt_sec,
    );

    let hurt_flash = if player.hurt_time > 0 {
        0.24 + ((player.hurt_time as f32 / 10.0).clamp(0.0, 1.0)) * 0.24
    } else if player.death_time > 0 {
        0.45
    } else {
        0.0
    };

    let horiz_speed = (s.kinematics.local_vel.x * s.kinematics.local_vel.x
        + s.kinematics.local_vel.y * s.kinematics.local_vel.y)
        .sqrt();

    let pose = PoseInput {
        world_pos: player.world_pos,
        body_yaw_deg: player.body_yaw_deg,
        head_yaw_rel_deg: player.head_yaw_rel_deg,
        head_pitch_deg: player.head_pitch_deg,
        walk_position: player.walk_position,
        walk_speed: player.walk_speed,
        age_ticks: player.age_ticks,
        crouching: player.crouching,
        sprinting: player.sprinting,
        blocking: player.blocking,
        gliding: player.gliding,
        swimming: player.swimming,
        in_water: player.in_water,
        riding: player.riding,
        has_main_hand_item: player.has_main_hand_item,
        has_off_hand_item: player.has_off_hand_item,
        main_arm_left: player.main_arm_left,
        item_use_kind: player.item_use_kind,
        item_use_is_offhand: player.item_use_is_offhand,
        item_use_ticks: player.item_use_ticks,
        sleeping: player.sleeping,
        sleep_yaw_deg: player.sleep_yaw_deg,
        hurt_time: player.hurt_time,
        death_time: player.death_time,
        on_ground,
        local_on_ground: player.local_on_ground,
        is_rising: s.kinematics.is_rising,
        is_falling: s.kinematics.is_falling,
        landing_impulse: s.kinematics.landing_impulse,
        horiz_speed,
        local_vel: [s.kinematics.local_vel.x, s.kinematics.local_vel.y],
        local_accel: [s.kinematics.local_accel.x, s.kinematics.local_accel.y],
        body_yaw_vel: s.kinematics.body_yaw_vel,
        distance_traveled: s.kinematics.distance_traveled,
        sdk_velocity,
        vanilla_right_arm: vanilla_pose.map(|v| v.right_arm_rot),
        vanilla_left_arm: vanilla_pose.map(|v| v.left_arm_rot),
        vanilla_body_y_rot: vanilla_pose.map_or(0.0, |v| v.body_y_rot),
        time_sec: now_sec,
        dt_sec,
        physics_enabled: s.physics_enabled,
        head_scale: s.head_scale,
        spring_config: s.spring_config,
    };

    let auto_scale = (1.8 / s.model.height_meters).clamp(0.3, 4.0);
    let scale = s.scale_override.unwrap_or(auto_scale);

    // Split mutable borrows for evaluate_avatar, expr_ctrl & evaluate_morphs
    let BridgeState {
        model,
        anim_ctrl,
        pack_vrma_lib,
        global_vrma_lib,
        morph_state,
        expr_ctrl,
        kinematics,
        springs,
        world_mats,
        local_rots,
        local_trans,
        local_scales,
        revision,
        ..
    } = &mut *s;
    anim_ctrl.set_eye_blinking(expr_ctrl.current_blink_weight() > 0.7);
    let evaluated = evaluate_avatar(
        model,
        &pose,
        anim_ctrl,
        pack_vrma_lib,
        global_vrma_lib,
        springs,
        world_mats,
        local_rots,
        local_trans,
        local_scales,
    );

    let rev = *revision;
    let needs_full_upload = last_uploaded_revision != rev;
    let upload = if needs_full_upload {
        Some(build_upload(model, rev))
    } else {
        None
    };
    expr_ctrl.set_eye_look(anim_ctrl.eye_look_expressions(model));
    expr_ctrl.set_clip_expressions(anim_ctrl.clip_expr_weights());
    let expr_weights = expr_ctrl.update(model, &pose, kinematics, dt_sec);
    let morph_uploads = morph_state.evaluate_morphs(model, expr_weights, needs_full_upload);

    let contact_shadow_strength = if player.swimming || player.gliding || player.riding || player.sleeping {
        0.0
    } else if on_ground {
        1.0
    } else {
        let h = (player.world_pos[1] - kinematics.ground_y()).max(0.0) as f32;
        let t = (1.0 - h / 2.2).clamp(0.0, 1.0);
        t * t
    };

    let scale_pos = |opt: Option<[f32; 3]>| -> Option<[f32; 3]> {
        opt.map(|p| [p[0] * scale, p[1] * scale, p[2] * scale])
    };
    s.hand_attachment = HandAttachment {
        right_pos_rel: scale_pos(evaluated.right_hand_pos_local),
        right_rot_world: evaluated.right_hand_rot_world,
        left_pos_rel: scale_pos(evaluated.left_hand_pos_local),
        left_rot_world: evaluated.left_hand_rot_world,
        model_scale: scale,
    };

    let left_foot_world = [
        evaluated.left_foot_local[0] * scale,
        evaluated.left_foot_local[1] * scale,
        evaluated.left_foot_local[2] * scale,
    ];
    let right_foot_world = [
        evaluated.right_foot_local[0] * scale,
        evaluated.right_foot_local[1] * scale,
        evaluated.right_foot_local[2] * scale,
    ];

    Some(PreparedDraw {
        revision: rev,
        upload,
        morph_uploads,
        world_pos: player.world_pos,
        scale,
        packed_light: player.packed_light,
        hurt_flash,
        contact_shadow_strength,
        head_forward: evaluated.head_forward,
        head_right: evaluated.head_right,
        left_foot_world,
        right_foot_world,
        root_mat: evaluated.root_mat,
        joint_matrices: evaluated.joint_matrices,
    })
}

pub fn toggle_enabled() -> bool {
    let Ok(mut s) = state().lock() else {
        return false;
    };
    s.enabled = !s.enabled;
    if !s.enabled {
        s.pending_player = None;
        s.latest_vanilla_pose = None;
        s.kinematics.reset();
    }
    s.enabled
}

pub fn toggle_physics() -> bool {
    let Ok(mut s) = state().lock() else {
        return false;
    };
    s.physics_enabled = !s.physics_enabled;
    s.springs.reset();
    s.physics_enabled
}

pub fn set_scale(scale: f32) -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    if !scale.is_finite() || !(0.1..=10.0).contains(&scale) {
        return "縮放比例需在 0.1 ~ 10.0 之間 (輸入 auto 可重設)".to_owned();
    }
    s.scale_override = Some(scale);
    format!("已設定縮放比例為 {scale:.2}")
}

pub fn reset_scale() -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    s.scale_override = None;
    format!("已恢復自動縮放 (依模型高度 {:.2}m)", s.model.height_meters)
}

pub fn set_spring_param(param: &str, value: f32) -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    if !value.is_finite() || !(0.0..=3.0).contains(&value) {
        return "SpringBone 參數倍率需在 0.0 ~ 3.0 之間".to_owned();
    }
    match param.to_ascii_lowercase().as_str() {
        "stiffness" => {
            s.spring_config.stiffness_scale = value;
            format!("已設定 SpringBone stiffness 倍率為 {value:.2}")
        }
        "drag" => {
            s.spring_config.drag_scale = value;
            format!("已設定 SpringBone drag 倍率為 {value:.2}")
        }
        "gravity" => {
            s.spring_config.gravity_scale = value;
            format!("已設定 SpringBone gravity 倍率為 {value:.2}")
        }
        "wind" => {
            s.spring_config.wind_scale = value;
            format!("已設定 SpringBone wind 倍率為 {value:.2}")
        }
        _ => "用法: /vrm spring stiffness|drag|gravity|wind <0.0~3.0> 或 /vrm spring reset".to_owned(),
    }
}

pub fn reset_spring_config() -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    s.spring_config = SpringConfig::default();
    s.springs.reset();
    "已重設 SpringBone 參數倍率 (stiffness/drag/gravity/wind = 1.00)".to_owned()
}

pub fn spring_status() -> String {
    let Ok(s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    let cfg = s.spring_config;
    format!(
        "SpringBone 倍率: stiffness={:.2} | drag={:.2} | gravity={:.2} | wind={:.2} (用法: /vrm spring stiffness|drag|gravity|wind <0.0~3.0> | reset)",
        cfg.stiffness_scale, cfg.drag_scale, cfg.gravity_scale, cfg.wind_scale
    )
}

pub fn set_head_scale(scale: f32) -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    if !scale.is_finite() || !(0.5..=2.0).contains(&scale) {
        return "頭部縮放倍率需在 0.5 ~ 2.0 之間 (輸入 reset 或 auto 可恢復 1.0)".to_owned();
    }
    s.head_scale = scale;
    s.springs.reset();
    format!("已設定頭部縮放倍率為 {scale:.2}")
}

pub fn reset_head_scale() -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    s.head_scale = 1.0;
    s.springs.reset();
    "已恢復頭部縮放倍率為 1.00".to_owned()
}

pub fn list_models() -> Vec<String> {
    let Ok(s) = state().lock() else {
        return vec!["狀態鎖定失敗".to_owned()];
    };
    let entries = scan_avatar_entries(&s.avatar_dir);
    let mut lines = vec![format!("模型資料夾: {}", s.avatar_dir.display())];
    let builtin_mark = if s.model_source == "builtin:procedural" {
        " §a[使用中]"
    } else {
        ""
    };
    lines.push(format!("• builtin (內建測試裙擺角色){builtin_mark}"));
    if entries.is_empty() {
        lines.push("  (資料夾目前沒有 .vrm / .glb 檔案或角色包資料夾)".to_owned());
    } else {
        for entry in entries {
            let mark = if entry.load_key() == s.model_source {
                " §a[使用中]"
            } else {
                ""
            };
            match entry {
                AvatarEntry::SingleFile { file_name, .. } => {
                    lines.push(format!("• {file_name}{mark}"));
                }
                AvatarEntry::Pack {
                    meta, anim_count, ..
                } => {
                    let author_part = meta
                        .author
                        .as_deref()
                        .map(|a| format!(" by {a}"))
                        .unwrap_or_default();
                    let id_hint = if meta.name != meta.id {
                        format!(" ({})", meta.id)
                    } else {
                        String::new()
                    };
                    lines.push(format!(
                        "• §e[Pack] §f{}{}{author_part} §7({anim_count} 專屬動作){mark}",
                        meta.name, id_hint
                    ));
                }
            }
        }
    }
    lines
}

pub fn load_model(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("請指定檔名或角色包 ID，例如 /vrm load builtin 或 /vrm load <pack_id>".to_owned());
    }
    let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
    if trimmed.eq_ignore_ascii_case("builtin") {
        s.model = build_procedural_test_avatar();
        s.model_source = "builtin:procedural".to_owned();
        s.active_pack = None;
        s.active_pack_anim_dir = None;
        s.active_pack_preview = None;
        s.pack_vrma_lib = VrmaLibrary::default();
        let mut sc = None;
        let mut hs = 1.0f32;
        let mut cfg = SpringConfig::default();
        apply_pack_defaults(None, &mut sc, &mut hs, &mut cfg);
        s.scale_override = sc;
        s.head_scale = hs;
        s.spring_config = cfg;
        s.revision = s.revision.wrapping_add(1);
        s.latest_vanilla_pose = None;
        s.kinematics.reset();
        s.springs.reset();
        let BridgeState {
            model,
            pack_vrma_lib,
            global_vrma_lib,
            anim_ctrl,
            morph_state,
            expr_ctrl,
            ..
        } = &mut *s;
        anim_ctrl.rebuild(model, pack_vrma_lib, global_vrma_lib);
        morph_state.rebuild(model);
        expr_ctrl.rebuild(model);
        return Ok("已切換回內建測試裙擺角色 (已重置角色參數)".to_owned());
    }
    // Prevent path traversal outside vrm-avatars/
    if trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("只允許載入 vrm-avatars 資料夾內的檔名或角色包名稱".to_owned());
    }

    let entries = scan_avatar_entries(&s.avatar_dir);
    let matched = entries
        .iter()
        .find(|e| e.load_key() == trimmed)
        .or_else(|| {
            entries.iter().find(|e| match e {
                AvatarEntry::SingleFile { id, file_name, .. } => {
                    file_name.eq_ignore_ascii_case(trimmed) || id.eq_ignore_ascii_case(trimmed)
                }
                AvatarEntry::Pack { meta, .. } => {
                    meta.id.eq_ignore_ascii_case(trimmed) || meta.name.eq_ignore_ascii_case(trimmed)
                }
            })
        });

    let loaded = if let Some(entry) = matched {
        load_avatar_entry(entry)?
    } else {
        // Fallback direct file lookup for any valid file not caught above.
        let path = s.avatar_dir.join(trimmed);
        if path.is_dir() {
            return Err(format!(
                "資料夾 '{trimmed}' 內找不到 .vrm / .glb 模型檔 (請確認模型已放入資料夾，設定檔名需為 pack.json)"
            ));
        }
        let model = load_vrm_file(&path)?;
        LoadedAvatar {
            model,
            source_key: trimmed.to_owned(),
            pack_meta: None,
            pack_anim_dir: None,
            pack_preview: None,
            pack_vrma: VrmaLibrary::default(),
        }
    };

    let info = if let Some(meta) = &loaded.pack_meta {
        let author_part = meta
            .author
            .as_deref()
            .map(|a| format!(" by {a}"))
            .unwrap_or_default();
        format!(
            "已載入角色包 [Pack] {}{author_part} ({:?}, {} 網格, {} 專屬VRMA, {} 內嵌動畫, {} SpringBone 鏈, {} 表情)",
            meta.name,
            loaded.model.version,
            loaded.model.meshes.len(),
            loaded.pack_vrma.clips.len(),
            loaded.model.animations.len(),
            loaded.model.spring_chains.len(),
            loaded.model.expressions.len()
        )
    } else {
        format!(
            "已載入 {} ({:?}, {} 網格, {} 內嵌動畫, {} SpringBone 鏈, {} 表情)",
            loaded.source_key,
            loaded.model.version,
            loaded.model.meshes.len(),
            loaded.model.animations.len(),
            loaded.model.spring_chains.len(),
            loaded.model.expressions.len()
        )
    };

    let mut sc = None;
    let mut hs = 1.0f32;
    let mut cfg = SpringConfig::default();
    apply_pack_defaults(loaded.pack_meta.as_ref(), &mut sc, &mut hs, &mut cfg);
    s.scale_override = sc;
    s.head_scale = hs;
    s.spring_config = cfg;
    s.model = loaded.model;
    s.model_source = loaded.source_key;
    s.active_pack = loaded.pack_meta;
    s.active_pack_anim_dir = loaded.pack_anim_dir;
    s.active_pack_preview = loaded.pack_preview;
    s.pack_vrma_lib = loaded.pack_vrma;
    s.revision = s.revision.wrapping_add(1);
    s.latest_vanilla_pose = None;
    s.kinematics.reset();
    s.springs.reset();
    let BridgeState {
        model,
        pack_vrma_lib,
        global_vrma_lib,
        anim_ctrl,
        morph_state,
        expr_ctrl,
        ..
    } = &mut *s;
    anim_ctrl.rebuild(model, pack_vrma_lib, global_vrma_lib);
    morph_state.rebuild(model);
    expr_ctrl.rebuild(model);
    Ok(info)
}

pub fn reload_model() -> Result<String, String> {
    let current = state()
        .lock()
        .map_err(|_| "狀態鎖定失敗".to_owned())?
        .model_source
        .clone();
    {
        if let Ok(mut s) = state().lock() {
            let a_dir = s.anim_dir.clone();
            let active_pack = s.active_global_anim_pack.clone();
            s.global_vrma_lib = load_global_vrma_lib(&a_dir, active_pack.as_deref());
        }
    }
    if current == "builtin:procedural" {
        let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
        let loaded = load_initial_model(&s.avatar_dir);
        let source = loaded.source_key.clone();
        let mut sc = None;
        let mut hs = 1.0f32;
        let mut cfg = SpringConfig::default();
        apply_pack_defaults(loaded.pack_meta.as_ref(), &mut sc, &mut hs, &mut cfg);
        s.scale_override = sc;
        s.head_scale = hs;
        s.spring_config = cfg;
        s.model = loaded.model;
        s.model_source = loaded.source_key;
        s.active_pack = loaded.pack_meta;
        s.active_pack_anim_dir = loaded.pack_anim_dir;
        s.active_pack_preview = loaded.pack_preview;
        s.pack_vrma_lib = loaded.pack_vrma;
        s.revision = s.revision.wrapping_add(1);
        s.latest_vanilla_pose = None;
        s.kinematics.reset();
        s.springs.reset();
        let BridgeState {
            model,
            pack_vrma_lib,
            global_vrma_lib,
            anim_ctrl,
            morph_state,
            expr_ctrl,
            ..
        } = &mut *s;
        anim_ctrl.rebuild(model, pack_vrma_lib, global_vrma_lib);
        morph_state.rebuild(model);
        expr_ctrl.rebuild(model);
        Ok(format!("已重新掃描並載入: {source}"))
    } else {
        load_model(&current)
    }
}

pub fn list_expressions() -> Vec<String> {
    let Ok(s) = state().lock() else {
        return vec!["狀態鎖定失敗".to_owned()];
    };
    if s.model.expressions.is_empty() {
        return vec!["§e[VRM] 目前模型沒有定義任何表情".to_owned()];
    }
    let auto_str = if s.expr_ctrl.is_auto_enabled() {
        "開"
    } else {
        "關"
    };
    let mut lines = vec![format!(
        "§b[VRM] 可用表情 ({} 個, 自動表情={auto_str}):",
        s.model.expressions.len()
    )];
    let mut items = Vec::with_capacity(s.model.expressions.len());
    let active_weights = s.expr_ctrl.current_weights();
    for (i, expr) in s.model.expressions.iter().enumerate() {
        let mut label = match expr.preset.as_deref() {
            Some(p) if !p.eq_ignore_ascii_case(&expr.name) => format!("{} ({p})", expr.name),
            _ => expr.name.clone(),
        };
        if expr.binds.is_empty() {
            label.push_str("§8[空]§f");
        }
        if let Some((mw, rem)) = s.expr_ctrl.manual_info(i) {
            match rem {
                Some(t) if t > 0.0 => label.push_str(&format!("§a={mw:.2}({t:.1}s)§f")),
                _ => label.push_str(&format!("§a={mw:.2}§f")),
            }
        } else {
            let w = active_weights.get(i).copied().unwrap_or(0.0);
            if w > 0.02 {
                label.push_str(&format!("§7~{w:.2}§f"));
            }
        }
        items.push(label);
    }
    for chunk in items.chunks(5) {
        lines.push(format!("§f• {}", chunk.join("§7, §f")));
    }
    lines.push(
        "§7用法: /vrm expr <名稱> [權重] [持續秒數] | /vrm expr auto <on|off> | /vrm expr reset"
            .to_owned(),
    );
    lines
}

pub fn set_expression(
    query: &str,
    weight: f32,
    duration_sec: Option<f32>,
) -> Result<String, String> {
    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
        return Err("表情權重需在 0.0 ~ 1.0 之間".to_owned());
    }
    if let Some(d) = duration_sec {
        if !d.is_finite() || d <= 0.0 || d > 3600.0 {
            return Err("持續秒數需在 0.0 ~ 3600.0 之間".to_owned());
        }
    }
    let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
    let Some(idx) = s.model.find_expression_by_name(query) else {
        return Err(format!(
            "找不到表情 '{query}' (輸入 /vrm expr list 查看可用清單)"
        ));
    };
    s.expr_ctrl.set_manual(idx, weight, duration_sec);
    let expr = &s.model.expressions[idx];
    let dur_suffix = match duration_sec {
        Some(d) if weight > 1e-4 => format!("，維持 {d:.1}s 後平滑淡出"),
        _ => String::new(),
    };
    if expr.binds.is_empty() {
        Ok(format!(
            "已設定表情 {} = {weight:.2}{dur_suffix} (注意: 此表情未綁定任何 Morph Target)",
            expr.name
        ))
    } else {
        Ok(format!(
            "已設定表情 {} = {weight:.2}{dur_suffix} ({} 條綁定)",
            expr.name,
            expr.binds.len()
        ))
    }
}

pub fn reset_expressions() -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    s.expr_ctrl.clear_manual();
    if s.expr_ctrl.is_auto_enabled() {
        "已清除所有手動表情覆蓋 (恢復自動表情系統)".to_owned()
    } else {
        "已清除所有手動表情覆蓋 (自動表情目前為關閉狀態)".to_owned()
    }
}

pub fn set_expression_auto(enabled: bool) -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    s.expr_ctrl.set_auto_enabled(enabled);
    if enabled {
        "已開啟自動表情系統 (自動眨眼 + 狀態聯動微表情)".to_owned()
    } else {
        "已關閉自動表情系統 (僅套用手動表情)".to_owned()
    }
}

pub fn expression_auto_status() -> String {
    let Ok(s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    format!(
        "自動表情系統目前: {} (用法: /vrm expr auto <on|off>)",
        if s.expr_ctrl.is_auto_enabled() {
            "開"
        } else {
            "關"
        }
    )
}

pub fn toggle_anim() -> bool {
    let Ok(mut s) = state().lock() else {
        return false;
    };
    let next = !s.anim_ctrl.is_enabled();
    s.anim_ctrl.set_enabled(next);
    next
}

pub fn reload_animations() -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    let a_dir = s.anim_dir.clone();
    let active_global = s.active_global_anim_pack.clone();
    let pack_dir = s.active_pack_anim_dir.clone();
    s.global_vrma_lib = load_global_vrma_lib(&a_dir, active_global.as_deref());
    s.pack_vrma_lib = pack_dir
        .as_deref()
        .map(VrmaLibrary::load_from_dir_flat)
        .unwrap_or_default();
    let BridgeState {
        model,
        pack_vrma_lib,
        global_vrma_lib,
        anim_ctrl,
        ..
    } = &mut *s;
    anim_ctrl.rebuild(model, pack_vrma_lib, global_vrma_lib);
    format!(
        "已重新載入動畫 (角色專屬 {} 個, 全域通用 {} 個, 模型內嵌 {} 個)",
        pack_vrma_lib.clips.len(),
        global_vrma_lib.clips.len(),
        model.animations.len()
    )
}

pub fn anim_status_lines() -> Vec<String> {
    let Ok(s) = state().lock() else {
        return vec!["狀態鎖定失敗".to_owned()];
    };
    let mut lines = s
        .anim_ctrl
        .status_lines(&s.model, &s.pack_vrma_lib, &s.global_vrma_lib);
    let global_pack = s.active_global_anim_pack.as_deref().unwrap_or("default");
    lines.push(format!("§7全域動作包 (Layer 2): §f{global_pack}"));
    lines
}

pub fn play_emote(query: &str, looping: bool, speed: f32) -> Result<String, String> {
    if !speed.is_finite() || !(0.05..=8.0).contains(&speed) {
        return Err("播放速度需在 0.05 ~ 8.0 之間".to_owned());
    }
    let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
    let BridgeState {
        model,
        pack_vrma_lib,
        global_vrma_lib,
        anim_ctrl,
        ..
    } = &mut *s;
    let desc = anim_ctrl.play_emote(query, looping, speed, model, pack_vrma_lib, global_vrma_lib)?;
    Ok(format!("開始播放 Emote: {desc} (移動/起跳/蹲下/受傷自動平滑退出)"))
}

pub fn stop_emote() -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    if s.anim_ctrl.stop_emote() {
        "已停止 Emote 播放 (平滑回歸正常動作)".to_owned()
    } else {
        "目前沒有正在播放的 Emote".to_owned()
    }
}

pub fn bind_anim_state(state_str: &str, target: &str) -> Result<String, String> {
    let Some(anim_state) = AnimState::from_key(state_str) else {
        let valid: Vec<&str> = AnimState::ALL.iter().map(|st| st.as_key()).collect();
        return Err(format!(
            "未知的狀態名 '{state_str}'，可用狀態: {}",
            valid.join(", ")
        ));
    };
    let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
    let BridgeState {
        model,
        pack_vrma_lib,
        global_vrma_lib,
        anim_ctrl,
        ..
    } = &mut *s;
    let desc = anim_ctrl.bind_state(anim_state, target, model, pack_vrma_lib, global_vrma_lib)?;
    Ok(format!("已即時綁定: {desc}"))
}

pub fn anim_pack_command(arg: &str) -> Result<Vec<String>, String> {
    let trimmed = arg.trim();
    let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
    if trimmed.is_empty() {
        let packs = scan_global_anim_packs(&s.anim_dir);
        let default_count = crate::avatar_pack::count_vrma_in_dir(&s.anim_dir);
        let mut lines = vec![format!(
            "§b[VRM] 全域動作庫 (Layer 2): §7{}",
            s.anim_dir.display()
        )];
        let def_mark = if s.active_global_anim_pack.is_none() {
            " §a[使用中]"
        } else {
            ""
        };
        lines.push(format!(
            "§f• default §7({default_count} 個 .vrma){def_mark}"
        ));
        if packs.is_empty() {
            lines.push("§7  (尚無子資料夾動作包，可放於 vrm-animations/<pack>/)".to_owned());
        } else {
            for p in packs {
                let mark = if s
                    .active_global_anim_pack
                    .as_deref()
                    .is_some_and(|cur| cur.eq_ignore_ascii_case(&p.id))
                {
                    " §a[使用中]"
                } else {
                    ""
                };
                let author_part = p
                    .author
                    .as_deref()
                    .map(|a| format!(" by {a}"))
                    .unwrap_or_default();
                let id_hint = if p.name != p.id {
                    format!(" ({})", p.id)
                } else {
                    String::new()
                };
                lines.push(format!(
                    "§f• §e[AnimPack] §f{}{}{author_part} §7({} 個 .vrma){mark}",
                    p.name, id_hint, p.clip_count
                ));
            }
        }
        lines.push("§7用法: /vrm anim pack <名稱|default>".to_owned());
        return Ok(lines);
    }

    if trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("只允許選擇 vrm-animations 資料夾內的子資料夾名稱或 default".to_owned());
    }

    if trimmed.eq_ignore_ascii_case("default") {
        let a_dir = s.anim_dir.clone();
        s.active_global_anim_pack = None;
        s.global_vrma_lib = load_global_vrma_lib(&a_dir, None);
        let BridgeState {
            model,
            pack_vrma_lib,
            global_vrma_lib,
            anim_ctrl,
            ..
        } = &mut *s;
        anim_ctrl.rebuild(model, pack_vrma_lib, global_vrma_lib);
        return Ok(vec![format!(
            "§a[VRM] 已切換全域通用動作庫為 default ({} 個 .vrma)",
            global_vrma_lib.clips.len()
        )]);
    }

    let packs = scan_global_anim_packs(&s.anim_dir);
    let Some(found) = packs
        .into_iter()
        .find(|p| p.id.eq_ignore_ascii_case(trimmed) || p.name.eq_ignore_ascii_case(trimmed))
    else {
        return Err(format!(
            "找不到全域動作包 '{trimmed}' (輸入 /vrm anim pack 查看清單)"
        ));
    };
    let lib = VrmaLibrary::load_from_dir_flat(&found.vrma_dir);
    let count = lib.clips.len();
    let label = found.name.clone();
    s.active_global_anim_pack = Some(found.id);
    s.global_vrma_lib = lib;
    let BridgeState {
        model,
        pack_vrma_lib,
        global_vrma_lib,
        anim_ctrl,
        ..
    } = &mut *s;
    anim_ctrl.rebuild(model, pack_vrma_lib, global_vrma_lib);
    Ok(vec![format!(
        "§a[VRM] 已切換全域通用動作庫為 {label} ({count} 個 .vrma)"
    )])
}

pub fn anim_info_lines() -> Vec<String> {
    let Ok(s) = state().lock() else {
        return vec!["狀態鎖定失敗".to_owned()];
    };
    let mut lines =
        s.anim_ctrl
            .binding_summary_lines(&s.model, &s.pack_vrma_lib, &s.global_vrma_lib);
    let global_pack = s.active_global_anim_pack.as_deref().unwrap_or("default");
    lines.push(format!(
        "§7全域動作庫 (Layer 2 = {global_pack}): {}",
        s.anim_dir.display()
    ));
    if !s.pack_vrma_lib.clips.is_empty() {
        let names: Vec<String> = s
            .pack_vrma_lib
            .clips
            .iter()
            .map(|c| format!("{} ({:.2}s)", c.file_name, c.clip.duration))
            .collect();
        lines.push(format!("§e角色專屬 VRMA: §f{}", names.join(", ")));
    }
    if !s.model.animations.is_empty() {
        let names: Vec<String> = s
            .model
            .animations
            .iter()
            .enumerate()
            .map(|(i, c)| format!("[{i}] {} ({:.2}s)", c.name, c.duration))
            .collect();
        lines.push(format!("§7內嵌軌道: {}", names.join(", ")));
    }
    if !s.global_vrma_lib.clips.is_empty() {
        let names: Vec<String> = s
            .global_vrma_lib
            .clips
            .iter()
            .map(|c| format!("{} ({:.2}s)", c.file_name, c.clip.duration))
            .collect();
        lines.push(format!("§7全域 VRMA: {}", names.join(", ")));
    }
    if s.model.anim_overrides.is_some() {
        lines.push("§7覆蓋設定: 已載入 pack.json / .anim.json".to_owned());
    }
    lines.push(
        "§7用法: /vrm anim [list|status|play <關鍵字> [loop|once] [速度]|stop|bind <狀態> <關鍵字|procedural>|pack [名稱|default]|toggle|reload]"
            .to_owned(),
    );
    lines
}

pub fn info_lines() -> Vec<String> {
    let Ok(s) = state().lock() else {
        return vec!["狀態鎖定失敗".to_owned()];
    };
    let scale = s
        .scale_override
        .unwrap_or_else(|| (1.8 / s.model.height_meters).clamp(0.3, 4.0));
    let auto_cols = crate::spring_bone::auto_body_colliders(&s.model).len();
    let auto_label = if auto_cols > 0 {
        format!(" (+{auto_cols} 自動身體)")
    } else {
        String::new()
    };
    let morph_meshes = s
        .model
        .meshes
        .iter()
        .filter(|m| m.morph_targets.iter().any(|t| !t.deltas.is_empty()))
        .count();
    let morph_targets: usize = s
        .model
        .meshes
        .iter()
        .map(|m| m.morph_targets.iter().filter(|t| !t.deltas.is_empty()).count())
        .sum();
    let model_header = if let Some(meta) = &s.active_pack {
        let author_part = meta
            .author
            .as_deref()
            .map(|a| format!(" by {a}"))
            .unwrap_or_default();
        format!(
            "§b[VRM] 目前模型: §e[Pack] §f{}{author_part} ({:?})",
            meta.name, s.model.version
        )
    } else {
        format!("§b[VRM] 目前模型: §f{} ({:?})", s.model_source, s.model.version)
    };
    let global_pack = s.active_global_anim_pack.as_deref().unwrap_or("default");
    vec![
        model_header,
        format!(
            "§b[VRM] 狀態: §f渲染={} §7| §f物理={} §7| §f手持物品={} §7| §f縮放={:.2} §7| §f頭比例={:.2}",
            if s.enabled { "開" } else { "關" },
            if s.physics_enabled { "開" } else { "關" },
            if s.items_enabled { "開" } else { "關" },
            scale,
            s.head_scale
        ),
        format!(
            "§b[VRM] SpringBone: §fstiffness={:.2} §7| §fdrag={:.2} §7| §fgravity={:.2} §7| §fwind={:.2}",
            s.spring_config.stiffness_scale,
            s.spring_config.drag_scale,
            s.spring_config.gravity_scale,
            s.spring_config.wind_scale
        ),
        format!(
            "§b[VRM] 幾何: §f{} 網格 / {} 節點 / {} SpringBone 鏈 / {} 碰撞體{}",
            s.model.meshes.len(),
            s.model.nodes.len(),
            s.model.spring_chains.len(),
            s.model.spring_colliders.len(),
            auto_label
        ),
        format!(
            "§b[VRM] 骨架: §ffingers: {}/30 §7| §feyes: {}",
            s.model.humanoid.finger_bone_count(),
            if s.model.humanoid.has_eyes() {
                "yes"
            } else {
                "no"
            }
        ),
        format!(
            "§b[VRM] 表情: §f{} 個 §7| §fBlink 眨眼={} §7| §f自動={} §7| §fmorphs: {} meshes, {} targets",
            s.model.expressions.len(),
            if s.model.has_blink() { "有" } else { "無" },
            if s.expr_ctrl.is_auto_enabled() { "開" } else { "關" },
            morph_meshes,
            morph_targets
        ),
        format!(
            "§b[VRM] 動畫: §f{} §7| §f專屬={} §7| §f內嵌={} §7| §f全域({global_pack})={} §7| §f目前={} ({})",
            if s.anim_ctrl.is_enabled() { "開" } else { "關" },
            s.pack_vrma_lib.clips.len(),
            s.model.animations.len(),
            s.global_vrma_lib.clips.len(),
            s.anim_ctrl.current_state().as_key(),
            s.anim_ctrl.current_source_label()
        ),
        "§7指令: /vrm list | load <名稱|builtin> | reload | open | toggle | physics | items | anim [list|status|play|stop|bind|pack|toggle|reload] | expr [...] | scale | headscale | spring".to_owned(),
    ]
}

// ---------------------------------------------------------------------------
// UI structured snapshots, drag-and-drop import bridge & folder launchers
// ---------------------------------------------------------------------------

pub fn avatar_dir_path() -> PathBuf {
    avatar_dir()
}

pub fn anim_dir_path() -> PathBuf {
    anim_dir()
}

#[derive(Clone, Debug)]
pub struct UiAvatarItem {
    pub load_key: String,
    pub display_name: String,
    pub is_pack: bool,
    pub author: Option<String>,
    pub license: Option<String>,
    pub description: Option<String>,
    pub preview_path: Option<PathBuf>,
    pub model_path: PathBuf,
    pub anim_count: usize,
    pub is_active: bool,
}

#[derive(Clone, Debug)]
pub struct UiExprItem {
    pub name: String,
    pub weight: f32,
    pub is_manual: bool,
}

#[derive(Clone, Debug)]
pub struct UiEmoteItem {
    pub query: String,
    pub label: String,
    pub source_tag: String,
}

#[derive(Clone, Debug)]
pub struct UiMenuSnapshot {
    pub enabled: bool,
    pub physics_enabled: bool,
    pub anim_enabled: bool,
    pub active_load_key: String,
    pub active_display_name: String,
    pub scale: f32,
    pub head_scale: f32,
    pub active_global_anim_pack: Option<String>,
    pub global_anim_packs: Vec<String>,
    pub avatars: Vec<UiAvatarItem>,
    pub avatar_dir: PathBuf,
    pub anim_dir: PathBuf,
}

#[derive(Clone, Debug)]
pub struct UiWheelSnapshot {
    pub expr_auto: bool,
    pub expressions: Vec<UiExprItem>,
    pub emotes: Vec<UiEmoteItem>,
    pub emote_playing: bool,
    pub active_emote_query: Option<String>,
}

fn strip_vrma_ext(file_name: &str) -> String {
    Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(file_name)
        .to_owned()
}

pub fn ui_menu_snapshot() -> UiMenuSnapshot {
    let Ok(s) = state().lock() else {
        let av_dir = avatar_dir();
        let an_dir = anim_dir();
        return UiMenuSnapshot {
            enabled: false,
            physics_enabled: false,
            anim_enabled: false,
            active_load_key: String::new(),
            active_display_name: String::new(),
            scale: 1.0,
            head_scale: 1.0,
            active_global_anim_pack: None,
            global_anim_packs: Vec::new(),
            avatars: Vec::new(),
            avatar_dir: av_dir,
            anim_dir: an_dir,
        };
    };

    let scale = s
        .scale_override
        .unwrap_or_else(|| (1.8 / s.model.height_meters).clamp(0.3, 4.0));
    let active_display_name = if let Some(meta) = &s.active_pack {
        meta.name.clone()
    } else if s.model_source == "builtin:procedural" {
        "內建測試角色".to_owned()
    } else {
        s.model_source.clone()
    };

    let entries = scan_avatar_entries(&s.avatar_dir);
    let avatars = entries
        .into_iter()
        .map(|entry| match entry {
            AvatarEntry::SingleFile {
                id,
                file_name,
                path,
                preview_path,
            } => {
                let is_active = s.model_source == file_name;
                UiAvatarItem {
                    load_key: file_name,
                    display_name: id,
                    is_pack: false,
                    author: None,
                    license: None,
                    description: None,
                    preview_path,
                    model_path: path,
                    anim_count: 0,
                    is_active,
                }
            }
            AvatarEntry::Pack {
                meta,
                model_path,
                preview_path,
                anim_count,
                ..
            } => {
                let is_active = s.model_source == meta.id;
                UiAvatarItem {
                    load_key: meta.id,
                    display_name: meta.name,
                    is_pack: true,
                    author: meta.author,
                    license: meta.license,
                    description: meta.description,
                    preview_path,
                    model_path,
                    anim_count,
                    is_active,
                }
            }
        })
        .collect();

    let global_anim_packs = scan_global_anim_packs(&s.anim_dir)
        .into_iter()
        .map(|p| p.id)
        .collect();

    UiMenuSnapshot {
        enabled: s.enabled,
        physics_enabled: s.physics_enabled,
        anim_enabled: s.anim_ctrl.is_enabled(),
        active_load_key: s.model_source.clone(),
        active_display_name,
        scale,
        head_scale: s.head_scale,
        active_global_anim_pack: s.active_global_anim_pack.clone(),
        global_anim_packs,
        avatars,
        avatar_dir: s.avatar_dir.clone(),
        anim_dir: s.anim_dir.clone(),
    }
}

pub fn ui_wheel_snapshot() -> UiWheelSnapshot {
    let Ok(s) = state().lock() else {
        return UiWheelSnapshot {
            expr_auto: true,
            expressions: Vec::new(),
            emotes: Vec::new(),
            emote_playing: false,
            active_emote_query: None,
        };
    };

    let active_weights = s.expr_ctrl.current_weights();
    let expressions = s
        .model
        .expressions
        .iter()
        .enumerate()
        .map(|(i, expr)| {
            let manual = s.expr_ctrl.manual_info(i);
            let is_manual = manual.is_some();
            let weight = manual
                .map(|(w, _)| w)
                .unwrap_or_else(|| active_weights.get(i).copied().unwrap_or(0.0));
            UiExprItem {
                name: expr.name.clone(),
                weight,
                is_manual,
            }
        })
        .collect();

    let mut emotes = Vec::with_capacity(
        s.pack_vrma_lib.clips.len() + s.model.animations.len() + s.global_vrma_lib.clips.len(),
    );
    for clip in &s.pack_vrma_lib.clips {
        emotes.push(UiEmoteItem {
            query: format!("pack:{}", clip.file_name),
            label: strip_vrma_ext(&clip.file_name),
            source_tag: "pack".to_owned(),
        });
    }
    for clip in &s.model.animations {
        emotes.push(UiEmoteItem {
            query: format!("glb:{}", clip.name),
            label: clip.name.clone(),
            source_tag: "glb".to_owned(),
        });
    }
    for clip in &s.global_vrma_lib.clips {
        emotes.push(UiEmoteItem {
            query: format!("global:{}", clip.file_name),
            label: strip_vrma_ext(&clip.file_name),
            source_tag: "global".to_owned(),
        });
    }

    UiWheelSnapshot {
        expr_auto: s.expr_ctrl.is_auto_enabled(),
        expressions,
        emotes,
        emote_playing: s.anim_ctrl.is_emote_playing(),
        active_emote_query: s.anim_ctrl.active_emote_query(
            &s.model,
            &s.pack_vrma_lib,
            &s.global_vrma_lib,
        ),
    }
}

pub fn import_dropped_files(paths: &[PathBuf]) -> crate::file_import::ImportReport {
    let report = crate::file_import::import_dropped_paths(paths, &avatar_dir(), &anim_dir());
    if !report.anims_imported.is_empty() {
        let _ = reload_animations();
    }
    if let Some(ref key) = report.last_avatar_load_key {
        let _ = load_model(key);
    }
    report
}

pub fn open_avatar_dir() -> Result<(), String> {
    crate::file_import::open_folder_in_explorer(&avatar_dir())
}

pub fn open_anim_dir() -> Result<(), String> {
    crate::file_import::open_folder_in_explorer(&anim_dir())
}
