//! Zero-dependency background downloader for the official Horizon VRM Starter Pack.
//!
//! Triggered strictly by explicit user click in the VRM Avatar Menu. Downloads the
//! pinned GitHub Release archive via system `curl`, verifies its exact SHA-256 digest
//! in pure Rust, extracts it with system `tar`/`unzip`, and installs the 4 starter
//! avatars + 12 starter VRMA animations into `vrm-avatars/` and `vrm-animations/`.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use crate::i18n::{self, Lang};
use crate::render_bridge;

pub const STARTER_PACK_URL: &str = "https://github.com/vtlinneverdie-max/horizon-vrm-packs/releases/download/v0.1.0/horizon-vrm-starter-pack-v0.1.0.zip";
pub const STARTER_PACK_RELEASE_PAGE: &str =
    "https://github.com/vtlinneverdie-max/horizon-vrm-packs/releases/tag/v0.1.0";
pub const STARTER_PACK_SHA256: &str =
    "2963df4a252f4c9e8c9ce78bd59477a56e4c1de9615fac568354c5799dd6375f";

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownloadPhase {
    Idle,
    Downloading,
    Verifying,
    Extracting,
    Installing,
}

#[derive(Clone, Debug)]
pub struct DownloadCompletion {
    pub ok: bool,
    pub avatars_installed: usize,
    pub anims_installed: usize,
    pub first_avatar_key: Option<String>,
    pub error: Option<String>,
}

struct StarterDownloadState {
    phase: DownloadPhase,
    pending_completion: Option<DownloadCompletion>,
}

static STATE: OnceLock<Mutex<StarterDownloadState>> = OnceLock::new();

fn dl_state() -> &'static Mutex<StarterDownloadState> {
    STATE.get_or_init(|| {
        Mutex::new(StarterDownloadState {
            phase: DownloadPhase::Idle,
            pending_completion: None,
        })
    })
}

pub fn current_phase() -> DownloadPhase {
    dl_state()
        .lock()
        .map(|s| s.phase)
        .unwrap_or(DownloadPhase::Idle)
}

pub fn is_busy() -> bool {
    current_phase() != DownloadPhase::Idle
}

pub fn take_completion() -> Option<DownloadCompletion> {
    dl_state()
        .lock()
        .ok()
        .and_then(|mut s| s.pending_completion.take())
}

fn set_phase(phase: DownloadPhase) {
    if let Ok(mut s) = dl_state().lock() {
        s.phase = phase;
    }
}

fn finish_with(result: DownloadCompletion) {
    if let Ok(mut s) = dl_state().lock() {
        s.phase = DownloadPhase::Idle;
        s.pending_completion = Some(result);
    }
}

pub fn phase_label(phase: DownloadPhase) -> &'static str {
    match phase {
        DownloadPhase::Idle => i18n::tr(
            "Download Starter Pack",
            "下載免費示範角色包",
            "下载免费示范角色包",
            "無料スターターパックを入手",
        ),
        DownloadPhase::Downloading => i18n::tr(
            "Downloading (~41 MB)...",
            "下載中 (~41 MB)...",
            "下载中 (~41 MB)...",
            "ダウンロード中 (~41 MB)...",
        ),
        DownloadPhase::Verifying => i18n::tr(
            "Verifying SHA-256...",
            "驗證檔案雜湊中...",
            "校验文件哈希中...",
            "SHA-256 検証中...",
        ),
        DownloadPhase::Extracting => i18n::tr(
            "Extracting archive...",
            "解壓縮檔案中...",
            "正在解压文件...",
            "アーカイブを展開中...",
        ),
        DownloadPhase::Installing => i18n::tr(
            "Installing packs...",
            "安裝角色與動作包中...",
            "正在安装角色与动作包...",
            "パックをインストール中...",
        ),
    }
}

pub fn start_download() -> Result<(), String> {
    {
        let mut s = dl_state().lock().map_err(|_| "lock poisoned".to_owned())?;
        if s.phase != DownloadPhase::Idle {
            return Err(i18n::tr(
                "Starter pack download is already in progress",
                "示範角色包正在下載中，請稍候",
                "示范角色包正在下载中，请稍候",
                "スターターパックをダウンロード中です",
            )
            .to_owned());
        }
        s.phase = DownloadPhase::Downloading;
        s.pending_completion = None;
    }

    let avatar_dir = render_bridge::avatar_dir_path();
    let anim_dir = render_bridge::anim_dir_path();

    std::thread::Builder::new()
        .name("horizon-vrm-starter-dl".to_owned())
        .spawn(move || {
            let outcome = run_download_pipeline(&avatar_dir, &anim_dir);
            match outcome {
                Ok((avatars_installed, anims_installed, first_avatar_key)) => {
                    finish_with(DownloadCompletion {
                        ok: true,
                        avatars_installed,
                        anims_installed,
                        first_avatar_key,
                        error: None,
                    });
                }
                Err(err) => {
                    finish_with(DownloadCompletion {
                        ok: false,
                        avatars_installed: 0,
                        anims_installed: 0,
                        first_avatar_key: None,
                        error: Some(err),
                    });
                }
            }
        })
        .map_err(|e| {
            set_phase(DownloadPhase::Idle);
            format!("Failed to spawn download thread: {e}")
        })?;

    Ok(())
}

fn run_download_pipeline(
    avatar_dir: &Path,
    anim_dir: &Path,
) -> Result<(usize, usize, Option<String>), String> {
    let temp_root = std::env::temp_dir().join(format!(
        "horizon_vrm_starter_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&temp_root);
    fs::create_dir_all(&temp_root).map_err(|e| format!("Failed to create temp dir: {e}"))?;

    let zip_path = temp_root.join("starter_pack.zip");
    let extract_dir = temp_root.join("extracted");
    fs::create_dir_all(&extract_dir)
        .map_err(|e| format!("Failed to create extract dir: {e}"))?;

    let res = (|| -> Result<(usize, usize, Option<String>), String> {
        set_phase(DownloadPhase::Downloading);
        download_with_curl(STARTER_PACK_URL, &zip_path)?;

        set_phase(DownloadPhase::Verifying);
        let actual_hash = sha256_file(&zip_path)?;
        if actual_hash != STARTER_PACK_SHA256 {
            return Err(match i18n::current_lang() {
                Lang::En => format!(
                    "SHA-256 mismatch (expected {}, got {})",
                    &STARTER_PACK_SHA256[..12],
                    &actual_hash[..actual_hash.len().min(12)]
                ),
                Lang::ZhTw => format!(
                    "檔案 SHA-256 驗證不符 (預期 {}, 實際 {})",
                    &STARTER_PACK_SHA256[..12],
                    &actual_hash[..actual_hash.len().min(12)]
                ),
                Lang::ZhCn => format!(
                    "文件 SHA-256 校验不符 (预期 {}, 实际 {})",
                    &STARTER_PACK_SHA256[..12],
                    &actual_hash[..actual_hash.len().min(12)]
                ),
                Lang::Ja => format!(
                    "SHA-256 が一致しません (期待 {}, 実際 {})",
                    &STARTER_PACK_SHA256[..12],
                    &actual_hash[..actual_hash.len().min(12)]
                ),
            });
        }

        set_phase(DownloadPhase::Extracting);
        extract_zip(&zip_path, &extract_dir)?;

        set_phase(DownloadPhase::Installing);
        fs::create_dir_all(avatar_dir)
            .map_err(|e| format!("Failed to create vrm-avatars dir: {e}"))?;
        fs::create_dir_all(anim_dir)
            .map_err(|e| format!("Failed to create vrm-animations dir: {e}"))?;

        let mut avatars_installed = 0usize;
        let mut first_avatar_key: Option<String> = None;
        let packs_src = extract_dir.join("packs");
        if packs_src.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(&packs_src)
                .map_err(|e| format!("Failed to read extracted packs: {e}"))?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            entries.sort();
            for pack_dir in entries {
                let Some(name) = pack_dir.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.starts_with('.') || name.starts_with('_') {
                    continue;
                }
                let dst = avatar_dir.join(name);
                copy_dir_no_symlink(&pack_dir, &dst)?;
                avatars_installed += 1;
                if name == "vroid_vita_cc0" || first_avatar_key.is_none() {
                    first_avatar_key = Some(name.to_owned());
                }
            }
        }

        let mut anims_installed = 0usize;
        let anims_src = extract_dir.join("animations");
        if anims_src.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(&anims_src)
                .map_err(|e| format!("Failed to read extracted animations: {e}"))?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            entries.sort();
            for anim_pack in entries {
                let Some(name) = anim_pack.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.starts_with('.') || name.starts_with('_') {
                    continue;
                }
                let dst = anim_dir.join(name);
                copy_dir_no_symlink(&anim_pack, &dst)?;
                anims_installed += 1;
            }
        }

        if avatars_installed == 0 {
            return Err(i18n::tr(
                "No avatar packs found inside downloaded archive",
                "下載的壓縮檔中找不到角色包",
                "下载的压缩包中找不到角色包",
                "アーカイブ内にアバターパックが見つかりません",
            )
            .to_owned());
        }

        Ok((avatars_installed, anims_installed, first_avatar_key))
    })();

    let _ = fs::remove_dir_all(&temp_root);
    res
}

fn configure_hidden(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
}

fn download_with_curl(url: &str, dst: &Path) -> Result<(), String> {
    let curl_bin = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };
    let mut cmd = Command::new(curl_bin);
    configure_hidden(&mut cmd);
    let output = cmd
        .args(["-fsSL", "--max-time", "300", "-o"])
        .arg(dst)
        .arg(url)
        .output()
        .map_err(|e| format!("Failed to launch {curl_bin}: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return Err(if detail.is_empty() {
            format!("{curl_bin} exited with status {}", output.status)
        } else {
            detail.chars().take(160).collect()
        });
    }
    Ok(())
}

fn extract_zip(zip_path: &Path, dst_dir: &Path) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        let mut tar_cmd = Command::new("tar.exe");
        configure_hidden(&mut tar_cmd);
        if let Ok(out) = tar_cmd
            .arg("-xf")
            .arg(zip_path)
            .arg("-C")
            .arg(dst_dir)
            .output()
            && out.status.success()
        {
            return Ok(());
        }

        let mut ps_cmd = Command::new("powershell.exe");
        configure_hidden(&mut ps_cmd);
        let ps_script = format!(
            "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
            zip_path.display().to_string().replace('\'', "''"),
            dst_dir.display().to_string().replace('\'', "''")
        );
        let out = ps_cmd
            .args(["-NoProfile", "-NonInteractive", "-Command", &ps_script])
            .output()
            .map_err(|e| format!("Failed to extract archive: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "Archive extraction failed: {}",
                stderr.trim().chars().take(160).collect::<String>()
            ));
        }
        Ok(())
    }

    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(out) = Command::new("unzip")
            .arg("-oq")
            .arg(zip_path)
            .arg("-d")
            .arg(dst_dir)
            .output()
            && out.status.success()
        {
            return Ok(());
        }
        let out = Command::new("tar")
            .arg("-xf")
            .arg(zip_path)
            .arg("-C")
            .arg(dst_dir)
            .output()
            .map_err(|e| format!("Failed to extract archive: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "Archive extraction failed: {}",
                stderr.trim().chars().take(160).collect::<String>()
            ));
        }
        Ok(())
    }
}

fn copy_dir_no_symlink(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("Failed to create {}: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("Failed to read {}: {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("Failed to iterate {}: {e}", src.display()))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "__MACOSX" {
            continue;
        }
        let meta = entry
            .metadata()
            .map_err(|e| format!("Failed to stat {}: {e}", entry.path().display()))?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        if meta.is_dir() {
            copy_dir_no_symlink(&src_path, &dst_path)?;
        } else if meta.is_file() {
            fs::copy(&src_path, &dst_path)
                .map_err(|e| format!("Failed to copy {}: {e}", src_path.display()))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust SHA-256 (FIPS 180-4) — zero external dependencies
// ---------------------------------------------------------------------------

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_bytes(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize_hex()
    }

    #[test]
    fn sha256_standard_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
