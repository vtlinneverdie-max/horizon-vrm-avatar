//! Standard Avatar Pack (`vrm-avatars/<pack_id>/`) and Global Animation Pack
//! (`vrm-animations/<pack>/`) metadata parser and directory scanner.
//!
//! Pure-`std` implementation using `crate::json::JsonValue` (no `serde`).

use std::path::{Component, Path, PathBuf};

use crate::gltf_anim::AnimOverrideConfig;
use crate::json::JsonValue;

#[derive(Clone, Debug, Default)]
pub struct AvatarPackMeta {
    pub id: String,
    pub name: String,
    pub author: Option<String>,
    pub license: Option<String>,
    pub description: Option<String>,
    pub model: Option<String>,
    pub preview: Option<String>,
    pub animations_dir: Option<String>,
    pub scale: Option<f32>,
    pub head_scale: Option<f32>,
    pub spring_stiffness: Option<f32>,
    pub spring_drag: Option<f32>,
    pub spring_gravity: Option<f32>,
    pub spring_wind: Option<f32>,
    pub animations: Option<AnimOverrideConfig>,
}

impl AvatarPackMeta {
    pub fn default_for_id(id: String) -> Self {
        Self {
            name: id.clone(),
            id,
            ..Self::default()
        }
    }

    pub fn parse_json(text: &str, fallback_id: &str) -> Result<Self, String> {
        let root = JsonValue::parse(text)?;
        let Some(obj) = root.as_object() else {
            return Err("pack.json root must be a JSON object".to_owned());
        };

        let non_empty_str = |key: &str| -> Option<String> {
            obj.get(key)
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        };

        let finite_f32 = |key: &str| -> Option<f32> {
            obj.get(key)
                .and_then(JsonValue::as_f32)
                .filter(|v| v.is_finite())
        };

        let id = non_empty_str("id").unwrap_or_else(|| fallback_id.to_owned());
        let name = non_empty_str("name").unwrap_or_else(|| id.clone());

        // Support both top-level `spring_*` and optional nested `"spring": { ... }` object.
        let spring_obj = obj.get("spring").and_then(JsonValue::as_object);
        let spring_f32 = |top_key: &str, nested_key: &str| -> Option<f32> {
            finite_f32(top_key).or_else(|| {
                spring_obj
                    .and_then(|m| m.get(nested_key))
                    .and_then(JsonValue::as_f32)
                    .filter(|v| v.is_finite())
            })
        };

        let animations = obj
            .get("animations")
            .and_then(|v| AnimOverrideConfig::parse_value(v).ok());

        Ok(Self {
            id,
            name,
            author: non_empty_str("author"),
            license: non_empty_str("license"),
            description: non_empty_str("description"),
            model: non_empty_str("model"),
            preview: non_empty_str("preview"),
            animations_dir: non_empty_str("animations_dir"),
            scale: finite_f32("scale").map(|v| v.clamp(0.1, 10.0)),
            head_scale: finite_f32("head_scale").map(|v| v.clamp(0.5, 2.0)),
            spring_stiffness: spring_f32("spring_stiffness", "stiffness")
                .map(|v| v.clamp(0.0, 3.0)),
            spring_drag: spring_f32("spring_drag", "drag").map(|v| v.clamp(0.0, 3.0)),
            spring_gravity: spring_f32("spring_gravity", "gravity").map(|v| v.clamp(0.0, 3.0)),
            spring_wind: spring_f32("spring_wind", "wind").map(|v| v.clamp(0.0, 3.0)),
            animations,
        })
    }

    pub fn load_from_dir(pack_dir: &Path, folder_id: &str) -> Self {
        let pack_json = pack_dir.join("pack.json");
        if pack_json.is_file()
            && let Ok(text) = std::fs::read_to_string(&pack_json)
            && let Ok(mut meta) = Self::parse_json(&text, folder_id)
        {
            // Keep folder name as canonical pack_id for `/vrm load <pack_id>` consistency.
            meta.id = folder_id.to_owned();
            return meta;
        }
        Self::default_for_id(folder_id.to_owned())
    }
}

/// Resolves a relative path inside `base`, rejecting absolute paths or `..` traversal.
pub fn resolve_safe_rel_path(base: &Path, rel: &str) -> Option<PathBuf> {
    let trimmed = rel.trim();
    if trimmed.is_empty() {
        return None;
    }
    let rel_path = Path::new(trimmed);
    if rel_path.is_absolute() {
        return None;
    }
    let mut out = base.to_path_buf();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

fn is_model_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "vrm" | "glb"))
}

fn is_vrma_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("vrma"))
}

pub fn count_vrma_in_dir(dir: &Path) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    rd.filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| is_vrma_file(p))
        .count()
}

fn find_first_model_in_dir(dir: &Path) -> Option<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return None;
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| is_model_file(p))
        .collect();
    files.sort();
    files.into_iter().next()
}

#[derive(Clone, Debug)]
pub enum AvatarEntry {
    SingleFile {
        id: String,
        file_name: String,
        path: PathBuf,
        preview_path: Option<PathBuf>,
    },
    Pack {
        meta: AvatarPackMeta,
        dir: PathBuf,
        model_path: PathBuf,
        preview_path: Option<PathBuf>,
        anim_dir: Option<PathBuf>,
        anim_count: usize,
    },
}

impl AvatarEntry {
    pub fn load_key(&self) -> &str {
        match self {
            AvatarEntry::SingleFile { file_name, .. } => file_name,
            AvatarEntry::Pack { meta, .. } => &meta.id,
        }
    }

    pub fn sort_key(&self) -> String {
        self.load_key().to_ascii_lowercase()
    }
}

/// Scans `vrm-avatars/` for both standalone `.vrm`/`.glb` files and avatar pack subdirectories.
pub fn scan_avatar_entries(dir: &Path) -> Vec<AvatarEntry> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for item in rd.filter_map(Result::ok) {
        let path = item.path();
        if is_model_file(&path) {
            let Some(file_name) = path.file_name().and_then(|s| s.to_str()).map(ToOwned::to_owned)
            else {
                continue;
            };
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&file_name)
                .to_owned();
            let preview_path = ["png", "jpg", "jpeg"]
                .into_iter()
                .map(|ext| dir.join(format!("{id}.{ext}")))
                .find(|p| p.is_file());
            entries.push(AvatarEntry::SingleFile {
                id,
                file_name,
                path,
                preview_path,
            });
        } else if path.is_dir() {
            let Some(folder_id) = path
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.starts_with('.'))
                .map(ToOwned::to_owned)
            else {
                continue;
            };
            let meta = AvatarPackMeta::load_from_dir(&path, &folder_id);
            let model_path = meta
                .model
                .as_deref()
                .and_then(|rel| resolve_safe_rel_path(&path, rel))
                .filter(|p| is_model_file(p))
                .or_else(|| find_first_model_in_dir(&path));
            let Some(model_path) = model_path else {
                continue;
            };

            let preview_path = meta
                .preview
                .as_deref()
                .and_then(|rel| resolve_safe_rel_path(&path, rel))
                .filter(|p| p.is_file())
                .or_else(|| {
                    let p = path.join("preview.png");
                    p.is_file().then_some(p)
                })
                .or_else(|| {
                    let p = path.join("preview.jpg");
                    p.is_file().then_some(p)
                });

            let anim_dir_candidate = meta
                .animations_dir
                .as_deref()
                .and_then(|rel| resolve_safe_rel_path(&path, rel))
                .unwrap_or_else(|| path.join("animations"));
            let (anim_dir, anim_count) = if anim_dir_candidate.is_dir() {
                let count = count_vrma_in_dir(&anim_dir_candidate);
                (Some(anim_dir_candidate), count)
            } else {
                (None, 0)
            };

            entries.push(AvatarEntry::Pack {
                meta,
                dir: path,
                model_path,
                preview_path,
                anim_dir,
                anim_count,
            });
        }
    }
    entries.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
    entries
}

/// Metadata for a global Layer-2 animation pack folder under `vrm-animations/<pack>/`.
#[derive(Clone, Debug)]
pub struct AnimPackInfo {
    pub id: String,
    pub name: String,
    pub author: Option<String>,
    pub license: Option<String>,
    pub dir: PathBuf,
    pub vrma_dir: PathBuf,
    pub clip_count: usize,
}

fn resolve_anim_pack_vrma_dir(pack_dir: &Path, meta: &AvatarPackMeta) -> PathBuf {
    if let Some(rel) = meta.animations_dir.as_deref()
        && let Some(p) = resolve_safe_rel_path(pack_dir, rel)
        && p.is_dir()
    {
        return p;
    }
    let direct = count_vrma_in_dir(pack_dir);
    if direct > 0 {
        return pack_dir.to_path_buf();
    }
    let sub = pack_dir.join("animations");
    if sub.is_dir() {
        return sub;
    }
    pack_dir.to_path_buf()
}

/// Scans `vrm-animations/` for global animation pack subdirectories.
pub fn scan_global_anim_packs(anim_dir: &Path) -> Vec<AnimPackInfo> {
    let Ok(rd) = std::fs::read_dir(anim_dir) else {
        return Vec::new();
    };
    let mut packs = Vec::new();
    for item in rd.filter_map(Result::ok) {
        let path = item.path();
        if !path.is_dir() {
            continue;
        }
        let Some(folder_id) = path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.starts_with('.'))
            .map(ToOwned::to_owned)
        else {
            continue;
        };
        let meta = AvatarPackMeta::load_from_dir(&path, &folder_id);
        let vrma_dir = resolve_anim_pack_vrma_dir(&path, &meta);
        let clip_count = count_vrma_in_dir(&vrma_dir);
        packs.push(AnimPackInfo {
            id: folder_id,
            name: meta.name,
            author: meta.author,
            license: meta.license,
            dir: path,
            vrma_dir,
            clip_count,
        });
    }
    packs.sort_by(|a, b| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()));
    packs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf_anim::{AnimState, ClipSelector};

    #[test]
    fn parses_pack_json_with_metadata_spring_and_animations() {
        let raw = r#"{
            "id": "furina_pack",
            "name": "芙寧娜標準包",
            "author": "CreatorA",
            "license": "CC-BY-4.0",
            "description": "含專屬待機與攻擊動作",
            "model": "furina.vrm",
            "preview": "preview.png",
            "scale": 1.05,
            "head_scale": 1.15,
            "spring_stiffness": 0.9,
            "spring_drag": 1.1,
            "spring_gravity": 0.85,
            "spring_wind": 1.2,
            "animations": {
                "cross_fade_sec": 0.18,
                "idle": { "clip": "furina_idle.vrma", "speed": 1.0, "auto_ground": true },
                "run": "procedural"
            }
        }"#;
        let meta = AvatarPackMeta::parse_json(raw, "fallback").expect("parse pack.json");
        assert_eq!(meta.id, "furina_pack");
        assert_eq!(meta.name, "芙寧娜標準包");
        assert_eq!(meta.author.as_deref(), Some("CreatorA"));
        assert_eq!(meta.license.as_deref(), Some("CC-BY-4.0"));
        assert_eq!(meta.model.as_deref(), Some("furina.vrm"));
        assert_eq!(meta.preview.as_deref(), Some("preview.png"));
        assert!((meta.scale.unwrap() - 1.05).abs() < 1e-5);
        assert!((meta.head_scale.unwrap() - 1.15).abs() < 1e-5);
        assert!((meta.spring_stiffness.unwrap() - 0.9).abs() < 1e-5);
        assert!((meta.spring_drag.unwrap() - 1.1).abs() < 1e-5);
        assert!((meta.spring_gravity.unwrap() - 0.85).abs() < 1e-5);
        assert!((meta.spring_wind.unwrap() - 1.2).abs() < 1e-5);

        let anims = meta.animations.expect("animations parsed");
        assert!((anims.cross_fade_sec.unwrap() - 0.18).abs() < 1e-5);
        assert_eq!(
            anims.states.get(&AnimState::Idle).unwrap().selector,
            ClipSelector::Name("furina_idle.vrma".to_owned())
        );
        assert_eq!(
            anims.states.get(&AnimState::Run).unwrap().selector,
            ClipSelector::Disabled
        );
    }

    #[test]
    fn safe_rel_path_blocks_traversal() {
        let base = Path::new("vrm-avatars/demo");
        assert!(resolve_safe_rel_path(base, "../secret.vrm").is_none());
        assert!(resolve_safe_rel_path(base, "/abs/path.vrm").is_none());
        assert!(resolve_safe_rel_path(base, "sub/model.vrm").is_some());
    }
}
