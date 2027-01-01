//! Pure-`std` drag-and-drop file importer and OS file-explorer launcher for
//! `horizon-vrm-avatar`.

use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub struct ImportReport {
    pub avatars_imported: Vec<String>,
    pub anims_imported: Vec<String>,
    pub skipped: Vec<String>,
    pub last_avatar_load_key: Option<String>,
}

impl ImportReport {
    pub fn is_empty(&self) -> bool {
        self.avatars_imported.is_empty()
            && self.anims_imported.is_empty()
            && self.skipped.is_empty()
    }

    pub fn summary_title(&self) -> String {
        let imported_count = self.avatars_imported.len() + self.anims_imported.len();
        if imported_count > 0 && self.skipped.is_empty() {
            "VRM 匯入完成".to_owned()
        } else if imported_count > 0 {
            "VRM 匯入完成 (部分略過)".to_owned()
        } else if !self.skipped.is_empty() {
            "VRM 匯入略過".to_owned()
        } else {
            "VRM 未匯入任何檔案".to_owned()
        }
    }

    pub fn summary_detail(&self) -> String {
        let mut parts = Vec::new();
        if !self.avatars_imported.is_empty() {
            let names = join_preview(&self.avatars_imported, 2);
            parts.push(format!("角色 {} 項 ({names})", self.avatars_imported.len()));
        }
        if !self.anims_imported.is_empty() {
            let names = join_preview(&self.anims_imported, 2);
            parts.push(format!("動作 {} 項 ({names})", self.anims_imported.len()));
        }
        if !self.skipped.is_empty() {
            let first = self.skipped.first().map(String::as_str).unwrap_or("");
            if self.skipped.len() == 1 {
                parts.push(format!("略過: {first}"));
            } else {
                parts.push(format!("略過 {} 項 ({first}…)", self.skipped.len()));
            }
        }
        if parts.is_empty() {
            "沒有可處理的拖放項目".to_owned()
        } else {
            parts.join(" | ")
        }
    }
}

fn join_preview(items: &[String], max_items: usize) -> String {
    if items.len() <= max_items {
        items.join(", ")
    } else {
        format!(
            "{} +{}",
            items[..max_items].join(", "),
            items.len() - max_items
        )
    }
}

fn same_canonical_path(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn is_model_ext(ext: &str) -> bool {
    matches!(ext.to_ascii_lowercase().as_str(), "vrm" | "glb")
}

fn is_model_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(is_model_ext)
}

fn is_vrma_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("vrma"))
}

fn is_anim_json_name(file_name: &str) -> bool {
    file_name.to_ascii_lowercase().ends_with(".anim.json")
}

fn should_ignore_entry_name(name: &str) -> bool {
    name.starts_with('.') || name.eq_ignore_ascii_case("__MACOSX") || name.eq_ignore_ascii_case("Thumbs.db")
}

fn dir_has_direct_model(dir: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    rd.filter_map(Result::ok)
        .map(|e| e.path())
        .any(|p| is_model_file(&p))
}

fn dir_has_direct_vrma(dir: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    rd.filter_map(Result::ok)
        .map(|e| e.path())
        .any(|p| is_vrma_file(&p))
}

fn is_avatar_pack_dir(dir: &Path) -> bool {
    dir.join("pack.json").is_file() || dir_has_direct_model(dir)
}

fn is_anim_pack_dir(dir: &Path) -> bool {
    if dir_has_direct_vrma(dir) {
        return true;
    }
    let sub = dir.join("animations");
    sub.is_dir() && dir_has_direct_vrma(&sub)
}

fn copy_file_if_different(src: &Path, dst: &Path) -> Result<(), String> {
    if same_canonical_path(src, dst) {
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("建立目錄失敗 ({}): {e}", parent.display()))?;
    }
    std::fs::copy(src, dst)
        .map(|_| ())
        .map_err(|e| format!("複製檔案失敗 ({} -> {}): {e}", src.display(), dst.display()))
}

fn copy_dir_recursive_no_symlink(src: &Path, dst: &Path) -> Result<(), String> {
    if same_canonical_path(src, dst) {
        return Ok(());
    }
    // Guard against copying a directory into a subdirectory of itself.
    if let Ok(src_canon) = std::fs::canonicalize(src) {
        if let Some(dst_parent) = dst.parent()
            && let Ok(dst_parent_canon) = std::fs::canonicalize(dst_parent)
            && dst_parent_canon.starts_with(&src_canon)
        {
            return Err("無法將資料夾複製到自身子目錄中".to_owned());
        }
    }
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("建立目標資料夾失敗 ({}): {e}", dst.display()))?;

    let rd = std::fs::read_dir(src)
        .map_err(|e| format!("讀取資料夾失敗 ({}): {e}", src.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("讀取目錄項目失敗: {e}"))?;
        let name_os = entry.file_name();
        let Some(name_str) = name_os.to_str() else {
            continue;
        };
        if should_ignore_entry_name(name_str) {
            continue;
        }
        let child_src = entry.path();
        let meta = match std::fs::symlink_metadata(&child_src) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let child_dst = dst.join(name_str);
        if meta.is_dir() {
            copy_dir_recursive_no_symlink(&child_src, &child_dst)?;
        } else if meta.is_file() {
            copy_file_if_different(&child_src, &child_dst)?;
        }
    }
    Ok(())
}

fn copy_matching_anim_sidecars(model_path: &Path, file_name: &str, avatar_dir: &Path) {
    let Some(parent) = model_path.parent() else {
        return;
    };
    let mut candidates = Vec::new();
    if let Some(stem) = model_path.file_stem().and_then(|s| s.to_str()) {
        candidates.push(format!("{stem}.anim.json"));
    }
    candidates.push(format!("{file_name}.anim.json"));

    for sidecar_name in candidates {
        let src = parent.join(&sidecar_name);
        if src.is_file() {
            let dst = avatar_dir.join(&sidecar_name);
            let _ = copy_file_if_different(&src, &dst);
        }
    }
}

/// Imports files or folders dropped onto the game window into `avatar_dir` / `anim_dir`.
pub fn import_dropped_paths(
    paths: &[PathBuf],
    avatar_dir: &Path,
    anim_dir: &Path,
) -> ImportReport {
    let mut report = ImportReport::default();
    let _ = std::fs::create_dir_all(avatar_dir);
    let _ = std::fs::create_dir_all(anim_dir);

    for path in paths {
        let display_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| path.display().to_string());

        let meta = match std::fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(_) => {
                report
                    .skipped
                    .push(format!("{display_name} (找不到檔案或無法讀取)"));
                continue;
            }
        };

        if meta.file_type().is_symlink() {
            report
                .skipped
                .push(format!("{display_name} (不支援符號連結)"));
            continue;
        }

        if meta.is_dir() {
            if is_avatar_pack_dir(path) {
                let dst = avatar_dir.join(&display_name);
                match copy_dir_recursive_no_symlink(path, &dst) {
                    Ok(()) => {
                        report.avatars_imported.push(display_name.clone());
                        report.last_avatar_load_key = Some(display_name);
                    }
                    Err(err) => {
                        report.skipped.push(format!("{display_name} ({err})"));
                    }
                }
            } else if is_anim_pack_dir(path) {
                let dst = anim_dir.join(&display_name);
                match copy_dir_recursive_no_symlink(path, &dst) {
                    Ok(()) => {
                        report.anims_imported.push(display_name);
                    }
                    Err(err) => {
                        report.skipped.push(format!("{display_name} ({err})"));
                    }
                }
            } else {
                report
                    .skipped
                    .push(format!("{display_name} (未偵測到模型或動作檔)"));
            }
            continue;
        }

        if !meta.is_file() {
            report
                .skipped
                .push(format!("{display_name} (不支援的格式)"));
            continue;
        }

        if is_anim_json_name(&display_name) {
            let dst = avatar_dir.join(&display_name);
            match copy_file_if_different(path, &dst) {
                Ok(()) => report.anims_imported.push(display_name),
                Err(err) => report.skipped.push(format!("{display_name} ({err})")),
            }
            continue;
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        match ext.as_str() {
            "vrm" | "glb" => {
                let dst = avatar_dir.join(&display_name);
                match copy_file_if_different(path, &dst) {
                    Ok(()) => {
                        copy_matching_anim_sidecars(path, &display_name, avatar_dir);
                        report.avatars_imported.push(display_name.clone());
                        report.last_avatar_load_key = Some(display_name);
                    }
                    Err(err) => report.skipped.push(format!("{display_name} ({err})")),
                }
            }
            "vrma" => {
                let dst = anim_dir.join(&display_name);
                match copy_file_if_different(path, &dst) {
                    Ok(()) => report.anims_imported.push(display_name),
                    Err(err) => report.skipped.push(format!("{display_name} ({err})")),
                }
            }
            "zip" | "rar" | "7z" => {
                report.skipped.push(format!(
                    "{display_name} (請先解壓縮後再拖入資料夾)"
                ));
            }
            _ => {
                report
                    .skipped
                    .push(format!("{display_name} (不支援的格式)"));
            }
        }
    }

    report
}

/// Ensures `dir` exists and opens it in the platform's file explorer.
pub fn open_folder_in_explorer(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("建立資料夾失敗 ({}): {e}", dir.display()))?;

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("explorer");
        c.arg(dir);
        c
    };

    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg(dir);
        c
    };

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(dir);
        c
    };

    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("無法開啟檔案總管 ({}): {e}", dir.display()))
}

/// Opens an `https://` URL in the user's default web browser without flashing a console window.
pub fn open_url_in_browser(url: &str) -> Result<(), String> {
    if !url.starts_with("https://") {
        return Err("僅支援開啟 https:// 網址".to_owned());
    }

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("explorer");
        c.arg(url);
        c
    };

    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg(url);
        c
    };

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(url);
        c
    };

    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("無法開啟瀏覽器 ({url}): {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_root(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "horizon_vrm_import_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp root");
        dir
    }

    #[test]
    fn imports_single_vrm_with_sidecar_and_vrma() {
        let root = make_temp_root("single");
        let src_dir = root.join("src");
        let avatar_dir = root.join("vrm-avatars");
        let anim_dir = root.join("vrm-animations");
        std::fs::create_dir_all(&src_dir).unwrap();

        let vrm = src_dir.join("Hero.VRM");
        let sidecar = src_dir.join("Hero.anim.json");
        let vrma = src_dir.join("Dance.vrma");
        let standalone_json = src_dir.join("Extra.anim.json");
        std::fs::write(&vrm, b"vrm-bytes").unwrap();
        std::fs::write(&sidecar, b"{}").unwrap();
        std::fs::write(&vrma, b"vrma-bytes").unwrap();
        std::fs::write(&standalone_json, b"{}").unwrap();

        let report = import_dropped_paths(
            &[vrm.clone(), vrma.clone(), standalone_json.clone()],
            &avatar_dir,
            &anim_dir,
        );
        assert!(!report.is_empty());
        assert_eq!(report.avatars_imported, vec!["Hero.VRM".to_owned()]);
        assert_eq!(report.last_avatar_load_key.as_deref(), Some("Hero.VRM"));
        assert_eq!(
            report.anims_imported,
            vec!["Dance.vrma".to_owned(), "Extra.anim.json".to_owned()]
        );
        assert!(report.skipped.is_empty());
        assert!(avatar_dir.join("Hero.VRM").is_file());
        assert!(avatar_dir.join("Hero.anim.json").is_file());
        assert!(avatar_dir.join("Extra.anim.json").is_file());
        assert!(anim_dir.join("Dance.vrma").is_file());

        // Re-dropping the already-imported file should succeed without error.
        let same_report =
            import_dropped_paths(&[avatar_dir.join("Hero.VRM")], &avatar_dir, &anim_dir);
        assert_eq!(same_report.avatars_imported, vec!["Hero.VRM".to_owned()]);
        assert!(same_report.skipped.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn imports_avatar_pack_and_anim_pack_folders() {
        let root = make_temp_root("packs");
        let src_dir = root.join("src");
        let avatar_dir = root.join("vrm-avatars");
        let anim_dir = root.join("vrm-animations");

        // Avatar pack folder with hidden .git directory
        let pack = src_dir.join("furina_pack");
        std::fs::create_dir_all(pack.join("animations")).unwrap();
        std::fs::create_dir_all(pack.join(".git")).unwrap();
        std::fs::write(pack.join("pack.json"), b"{\"name\":\"Furina\"}").unwrap();
        std::fs::write(pack.join("furina.vrm"), b"vrm").unwrap();
        std::fs::write(pack.join("animations").join("idle.vrma"), b"vrma").unwrap();
        std::fs::write(pack.join(".git").join("HEAD"), b"ref").unwrap();

        // Pure animation pack folder (animations/ subdir)
        let anim_pack = src_dir.join("cute_anims");
        std::fs::create_dir_all(anim_pack.join("animations")).unwrap();
        std::fs::write(anim_pack.join("animations").join("walk.vrma"), b"vrma").unwrap();

        // Empty folder
        let empty_dir = src_dir.join("empty_folder");
        std::fs::create_dir_all(&empty_dir).unwrap();

        let report =
            import_dropped_paths(&[pack, anim_pack, empty_dir], &avatar_dir, &anim_dir);
        assert_eq!(report.avatars_imported, vec!["furina_pack".to_owned()]);
        assert_eq!(report.last_avatar_load_key.as_deref(), Some("furina_pack"));
        assert_eq!(report.anims_imported, vec!["cute_anims".to_owned()]);
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].contains("未偵測到模型或動作檔"));

        assert!(avatar_dir.join("furina_pack").join("pack.json").is_file());
        assert!(
            avatar_dir
                .join("furina_pack")
                .join("animations")
                .join("idle.vrma")
                .is_file()
        );
        assert!(!avatar_dir.join("furina_pack").join(".git").exists());
        assert!(
            anim_dir
                .join("cute_anims")
                .join("animations")
                .join("walk.vrma")
                .is_file()
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn skips_archives_and_unsupported_formats_with_hints() {
        let root = make_temp_root("unsupported");
        let src_dir = root.join("src");
        let avatar_dir = root.join("vrm-avatars");
        let anim_dir = root.join("vrm-animations");
        std::fs::create_dir_all(&src_dir).unwrap();

        let zip_file = src_dir.join("bundle.zip");
        let txt_file = src_dir.join("readme.txt");
        std::fs::write(&zip_file, b"pk").unwrap();
        std::fs::write(&txt_file, b"hello").unwrap();

        let report = import_dropped_paths(&[zip_file, txt_file], &avatar_dir, &anim_dir);
        assert!(report.avatars_imported.is_empty());
        assert!(report.anims_imported.is_empty());
        assert_eq!(report.skipped.len(), 2);
        assert!(report.skipped[0].contains("請先解壓縮後再拖入資料夾"));
        assert!(report.skipped[1].contains("不支援的格式"));
        assert_eq!(report.summary_title(), "VRM 匯入略過");

        let _ = std::fs::remove_dir_all(&root);
    }
}
