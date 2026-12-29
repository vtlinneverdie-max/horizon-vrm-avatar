//! Shared state bridge between `mod_api::Hooks` (`src/lib.rs`) and the
//! `horizon_mod_render::render::world_drawn` mixin helper (`src/mixins/world_drawn.rs`).
//!
//! Kept free of `wgpu` types so the mod crate and the game's prebuilt `wgpu 31` never mix types.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::anim::{PoseInput, evaluate_avatar};
use crate::math::{Mat4, Quat, Vec3};
use crate::spring_bone::{SpringBoneState, SpringConfig};
use crate::vrm::{
    AlphaMode, GpuVertex, VrmModel, build_procedural_test_avatar, load_vrm_file,
};

pub const AVATAR_DIR_REL: &str = r"Horizon\vrm-avatars";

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
    pub texture_index: usize,
    pub alpha_mode: u32, // 0=Opaque, 1=Mask, 2=Blend
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

#[derive(Clone, Debug)]
pub struct DrawMeshData {
    pub vertices: Vec<GpuVertex>,
    pub indices: Vec<u32>,
    pub material_index: usize,
}

#[derive(Clone, Debug)]
pub struct ModelUpload {
    pub revision: u64,
    pub textures: Vec<DrawTextureData>,
    pub materials: Vec<DrawMaterialData>,
    pub meshes: Vec<DrawMeshData>,
}

#[derive(Clone, Copy, Debug)]
pub struct FramePlayerState {
    pub world_pos: [f64; 3],
    pub body_yaw_deg: f32,
    pub head_yaw_rel_deg: f32,
    pub head_pitch_deg: f32,
    pub walk_position: f32,
    pub walk_speed: f32,
    pub crouching: bool,
    pub gliding: bool,
    pub on_ground: bool,
    pub packed_light: u32,
}

#[derive(Clone, Debug)]
pub struct PreparedDraw {
    pub revision: u64,
    pub upload: Option<ModelUpload>,
    pub world_pos: [f64; 3],
    pub scale: f32,
    pub packed_light: u32,
    pub joint_matrices: Vec<[f32; 16]>,
}

struct BridgeState {
    avatar_dir: PathBuf,
    model: VrmModel,
    model_source: String,
    revision: u64,
    enabled: bool,
    physics_enabled: bool,
    scale_override: Option<f32>,
    head_scale: f32,
    spring_config: SpringConfig,
    pending_player: Option<FramePlayerState>,
    springs: SpringBoneState,
    world_mats: Vec<Mat4>,
    local_rots: Vec<Quat>,
    local_trans: Vec<Vec3>,
    start_instant: Instant,
    last_frame_sec: f64,
}

fn avatar_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata).join(AVATAR_DIR_REL)
    } else {
        PathBuf::from("vrm-avatars")
    }
}

fn state() -> &'static Mutex<BridgeState> {
    static STATE: OnceLock<Mutex<BridgeState>> = OnceLock::new();
    STATE.get_or_init(|| {
        let dir = avatar_dir();
        let _ = std::fs::create_dir_all(&dir);
        let (model, source) = load_initial_model(&dir);
        Mutex::new(BridgeState {
            avatar_dir: dir,
            model,
            model_source: source,
            revision: 1,
            enabled: true,
            physics_enabled: true,
            scale_override: None,
            head_scale: 1.0,
            spring_config: SpringConfig::default(),
            pending_player: None,
            springs: SpringBoneState::default(),
            world_mats: Vec::new(),
            local_rots: Vec::new(),
            local_trans: Vec::new(),
            start_instant: Instant::now(),
            last_frame_sec: 0.0,
        })
    })
}

fn scan_avatar_files(dir: &PathBuf) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "vrm" | "glb"))
                    .unwrap_or(false)
        })
        .collect();
    files.sort();
    files
}

fn load_initial_model(dir: &PathBuf) -> (VrmModel, String) {
    for path in scan_avatar_files(dir) {
        if let Ok(model) = load_vrm_file(&path) {
            let label = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("avatar.vrm")
                .to_owned();
            return (model, label);
        }
    }
    (build_procedural_test_avatar(), "builtin:procedural".to_owned())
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
    let tex_count = model.textures.len().max(1);
    let materials = model
        .materials
        .iter()
        .map(|m| DrawMaterialData {
            base_color_factor: m.base_color_factor,
            shade_color_factor: m.shade_color_factor,
            texture_index: m.base_color_texture.unwrap_or(0).min(tex_count - 1),
            alpha_mode: match m.alpha_mode {
                AlphaMode::Opaque => 0,
                AlphaMode::Mask => 1,
                AlphaMode::Blend => 2,
            },
            alpha_cutoff: m.alpha_cutoff,
            double_sided: m.double_sided,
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

pub fn record_player_frame(player: FramePlayerState) {
    if let Ok(mut s) = state().lock() {
        s.pending_player = Some(player);
    }
}

/// Called from `world_drawn` once per rendered world frame.
pub fn prepare_render_frame(last_uploaded_revision: u64) -> Option<PreparedDraw> {
    let mut s = state().lock().ok()?;
    let player = s.pending_player.take()?;
    if !s.enabled {
        return None;
    }

    let now_sec = s.start_instant.elapsed().as_secs_f64();
    let dt_sec = (now_sec - s.last_frame_sec).clamp(0.001, 0.05) as f32;
    s.last_frame_sec = now_sec;

    let pose = PoseInput {
        world_pos: player.world_pos,
        body_yaw_deg: player.body_yaw_deg,
        head_yaw_rel_deg: player.head_yaw_rel_deg,
        head_pitch_deg: player.head_pitch_deg,
        walk_position: player.walk_position,
        walk_speed: player.walk_speed,
        crouching: player.crouching,
        gliding: player.gliding,
        on_ground: player.on_ground,
        time_sec: now_sec,
        dt_sec,
        physics_enabled: s.physics_enabled,
        head_scale: s.head_scale,
        spring_config: s.spring_config,
    };

    let auto_scale = (1.8 / s.model.height_meters).clamp(0.3, 4.0);
    let scale = s.scale_override.unwrap_or(auto_scale);

    // Split mutable borrows for evaluate_avatar
    let BridgeState {
        model,
        springs,
        world_mats,
        local_rots,
        local_trans,
        revision,
        ..
    } = &mut *s;
    let joint_matrices = evaluate_avatar(model, &pose, springs, world_mats, local_rots, local_trans);

    let rev = *revision;
    let upload = if last_uploaded_revision != rev {
        Some(build_upload(model, rev))
    } else {
        None
    };

    Some(PreparedDraw {
        revision: rev,
        upload,
        world_pos: player.world_pos,
        scale,
        packed_light: player.packed_light,
        joint_matrices,
    })
}

pub fn toggle_enabled() -> bool {
    let Ok(mut s) = state().lock() else {
        return false;
    };
    s.enabled = !s.enabled;
    if !s.enabled {
        s.pending_player = None;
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
        _ => "用法: /vrm spring stiffness|drag|gravity <0.0~3.0> 或 /vrm spring reset".to_owned(),
    }
}

pub fn reset_spring_config() -> String {
    let Ok(mut s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    s.spring_config = SpringConfig::default();
    s.springs.reset();
    "已重設 SpringBone 參數倍率 (stiffness/drag/gravity = 1.00)".to_owned()
}

pub fn spring_status() -> String {
    let Ok(s) = state().lock() else {
        return "狀態鎖定失敗".to_owned();
    };
    let cfg = s.spring_config;
    format!(
        "SpringBone 倍率: stiffness={:.2} | drag={:.2} | gravity={:.2} (用法: /vrm spring stiffness|drag|gravity <0.0~3.0> | reset)",
        cfg.stiffness_scale, cfg.drag_scale, cfg.gravity_scale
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
    let files = scan_avatar_files(&s.avatar_dir);
    let mut lines = vec![format!("模型資料夾: {}", s.avatar_dir.display())];
    lines.push("• builtin (內建測試裙擺角色)".to_owned());
    if files.is_empty() {
        lines.push("  (資料夾目前沒有 .vrm / .glb 檔案)".to_owned());
    } else {
        for f in files {
            if let Some(name) = f.file_name().and_then(|n| n.to_str()) {
                let mark = if name == s.model_source { " [使用中]" } else { "" };
                lines.push(format!("• {name}{mark}"));
            }
        }
    }
    lines
}

pub fn load_model(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("請指定檔名，例如 /vrm load builtin 或 /vrm load model.vrm".to_owned());
    }
    let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
    if trimmed.eq_ignore_ascii_case("builtin") {
        s.model = build_procedural_test_avatar();
        s.model_source = "builtin:procedural".to_owned();
        s.revision = s.revision.wrapping_add(1);
        s.springs.reset();
        return Ok("已切換回內建測試裙擺角色".to_owned());
    }
    // Prevent path traversal outside vrm-avatars/
    if trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("只允許載入 vrm-avatars 資料夾內的檔名".to_owned());
    }
    let path = s.avatar_dir.join(trimmed);
    let model = load_vrm_file(&path)?;
    let info = format!(
        "已載入 {} ({:?}, {} 網格, {} SpringBone 鏈)",
        trimmed,
        model.version,
        model.meshes.len(),
        model.spring_chains.len()
    );
    s.model = model;
    s.model_source = trimmed.to_owned();
    s.revision = s.revision.wrapping_add(1);
    s.springs.reset();
    Ok(info)
}

pub fn reload_model() -> Result<String, String> {
    let current = state()
        .lock()
        .map_err(|_| "狀態鎖定失敗".to_owned())?
        .model_source
        .clone();
    if current == "builtin:procedural" {
        let mut s = state().lock().map_err(|_| "狀態鎖定失敗".to_owned())?;
        let (model, source) = load_initial_model(&s.avatar_dir);
        s.model = model;
        s.model_source = source.clone();
        s.revision = s.revision.wrapping_add(1);
        s.springs.reset();
        Ok(format!("已重新掃描並載入: {source}"))
    } else {
        load_model(&current)
    }
}

pub fn info_lines() -> Vec<String> {
    let Ok(s) = state().lock() else {
        return vec!["狀態鎖定失敗".to_owned()];
    };
    let scale = s
        .scale_override
        .unwrap_or_else(|| (1.8 / s.model.height_meters).clamp(0.3, 4.0));
    vec![
        format!("§b[VRM] 目前模型: §f{} ({:?})", s.model_source, s.model.version),
        format!(
            "§b[VRM] 狀態: §f渲染={} §7| §f物理={} §7| §f縮放={:.2} §7| §f頭比例={:.2}",
            if s.enabled { "開" } else { "關" },
            if s.physics_enabled { "開" } else { "關" },
            scale,
            s.head_scale
        ),
        format!(
            "§b[VRM] SpringBone: §fstiffness={:.2} §7| §fdrag={:.2} §7| §fgravity={:.2}",
            s.spring_config.stiffness_scale,
            s.spring_config.drag_scale,
            s.spring_config.gravity_scale
        ),
        format!(
            "§b[VRM] 幾何: §f{} 網格 / {} 節點 / {} SpringBone 鏈 / {} 碰撞體",
            s.model.meshes.len(),
            s.model.nodes.len(),
            s.model.spring_chains.len(),
            s.model.spring_colliders.len()
        ),
        "§7指令: /vrm list | load <檔名|builtin> | reload | toggle | physics | scale <數值|auto> | headscale <倍率|reset> | spring [stiffness|drag|gravity <倍率>|reset]".to_owned(),
    ]
}
