//! Lightweight, pure-`std`, zero-dependency internationalization (`i18n`) for
//! `horizon-vrm-avatar` supporting English, Traditional Chinese, Simplified
//! Chinese, and Japanese.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    En,
    ZhTw,
    ZhCn,
    Ja,
}

const UNINIT: u8 = 0;
const LANG_EN: u8 = 1;
const LANG_ZH_TW: u8 = 2;
const LANG_ZH_CN: u8 = 3;
const LANG_JA: u8 = 4;

static CURRENT_LANG: AtomicU8 = AtomicU8::new(UNINIT);

impl Lang {
    pub const fn to_u8(self) -> u8 {
        match self {
            Lang::En => LANG_EN,
            Lang::ZhTw => LANG_ZH_TW,
            Lang::ZhCn => LANG_ZH_CN,
            Lang::Ja => LANG_JA,
        }
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            LANG_EN => Some(Lang::En),
            LANG_ZH_TW => Some(Lang::ZhTw),
            LANG_ZH_CN => Some(Lang::ZhCn),
            LANG_JA => Some(Lang::Ja),
            _ => None,
        }
    }

    /// Canonical config / CLI code (`en`, `zh_tw`, `zh_cn`, `ja`).
    pub const fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::ZhTw => "zh_tw",
            Lang::ZhCn => "zh_cn",
            Lang::Ja => "ja",
        }
    }

    /// Short pill label displayed in the in-game UI.
    pub const fn short_label(self) -> &'static str {
        match self {
            Lang::En => "EN",
            Lang::ZhTw => "繁中",
            Lang::ZhCn => "简中",
            Lang::Ja => "日本語",
        }
    }

    /// Full human-readable language name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Lang::En => "English",
            Lang::ZhTw => "繁體中文",
            Lang::ZhCn => "简体中文",
            Lang::Ja => "日本語",
        }
    }

    /// Next language in the cycle order: `En -> ZhTw -> ZhCn -> Ja -> En`.
    pub const fn next(self) -> Self {
        match self {
            Lang::En => Lang::ZhTw,
            Lang::ZhTw => Lang::ZhCn,
            Lang::ZhCn => Lang::Ja,
            Lang::Ja => Lang::En,
        }
    }

    /// Parses a manual override or `/vrm lang` code.
    pub fn from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "en" | "en_us" | "en_gb" => Some(Lang::En),
            "zh_tw" | "zh-tw" | "zh_hk" | "zh-hk" | "tw" => Some(Lang::ZhTw),
            "zh_cn" | "zh-cn" | "cn" => Some(Lang::ZhCn),
            "ja" | "ja_jp" | "ja-jp" | "jp" => Some(Lang::Ja),
            _ => None,
        }
    }
}

/// Maps a Minecraft `options.txt` `lang:` value to a supported [`Lang`].
/// Unknown or unsupported languages fall back to [`Lang::En`].
pub fn parse_options_lang(lang_value: &str) -> Lang {
    match lang_value.trim().to_ascii_lowercase().as_str() {
        "zh_tw" | "zh_hk" => Lang::ZhTw,
        "zh_cn" => Lang::ZhCn,
        "ja_jp" => Lang::Ja,
        _ => Lang::En,
    }
}

fn parse_options_txt(contents: &str) -> Lang {
    for line in contents.lines() {
        if let Some(val) = line.trim().strip_prefix("lang:") {
            return parse_options_lang(val);
        }
    }
    Lang::En
}

fn horizon_root_dir() -> PathBuf {
    let avatar_dir = crate::render_bridge::avatar_dir_path();
    avatar_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn lang_override_path() -> PathBuf {
    horizon_root_dir()
        .join("config")
        .join("horizon_vrm_lang.txt")
}

fn options_txt_path() -> PathBuf {
    horizon_root_dir().join("options.txt")
}

fn detect_from_options_file(options_path: &Path) -> Lang {
    match std::fs::read_to_string(options_path) {
        Ok(contents) => parse_options_txt(&contents),
        Err(_) => Lang::En,
    }
}

fn detect_initial_lang_from(override_path: &Path, options_path: &Path) -> Lang {
    if let Ok(raw) = std::fs::read_to_string(override_path) {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return detect_from_options_file(options_path);
        }
        if let Some(lang) = Lang::from_code(trimmed) {
            return lang;
        }
    }
    Lang::En
}

fn write_override_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, content);
}

/// Returns the active language, initializing lazily on first access.
pub fn current_lang() -> Lang {
    let raw = CURRENT_LANG.load(Ordering::Acquire);
    if let Some(lang) = Lang::from_u8(raw) {
        return lang;
    }
    let detected = detect_initial_lang_from(&lang_override_path(), &options_txt_path());
    match CURRENT_LANG.compare_exchange(
        UNINIT,
        detected.to_u8(),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => detected,
        Err(existing) => Lang::from_u8(existing).unwrap_or(detected),
    }
}

/// Sets the active language immediately and persists it to
/// `<horizon_root>/config/horizon_vrm_lang.txt`.
pub fn set_lang(lang: Lang) {
    CURRENT_LANG.store(lang.to_u8(), Ordering::Release);
    write_override_file(&lang_override_path(), lang.code());
}

/// Switches back to automatic language detection from `<horizon_root>/options.txt`,
/// persists `auto` to `config/horizon_vrm_lang.txt`, and returns the detected language.
pub fn set_lang_auto() -> Lang {
    write_override_file(&lang_override_path(), "auto");
    let detected = detect_from_options_file(&options_txt_path());
    CURRENT_LANG.store(detected.to_u8(), Ordering::Release);
    detected
}

/// Cycles to the next language (`En -> ZhTw -> ZhCn -> Ja -> En`), persists it,
/// and returns the new active language.
pub fn cycle_lang() -> Lang {
    let next = current_lang().next();
    set_lang(next);
    next
}

/// Zero-allocation static string lookup for the current language.
#[inline]
pub fn tr(
    en: &'static str,
    zh_tw: &'static str,
    zh_cn: &'static str,
    ja: &'static str,
) -> &'static str {
    match current_lang() {
        Lang::En => en,
        Lang::ZhTw => zh_tw,
        Lang::ZhCn => zh_cn,
        Lang::Ja => ja,
    }
}

/// Localized ON/OFF label for status lines.
#[inline]
pub fn on_off(on: bool) -> &'static str {
    if on {
        tr("ON", "開", "开", "ON")
    } else {
        tr("OFF", "關", "关", "OFF")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parse_options_lang_maps_supported_and_falls_back_to_en() {
        assert_eq!(parse_options_lang("zh_tw"), Lang::ZhTw);
        assert_eq!(parse_options_lang("zh_hk"), Lang::ZhTw);
        assert_eq!(parse_options_lang("ZH_TW\n"), Lang::ZhTw);
        assert_eq!(parse_options_lang("zh_cn"), Lang::ZhCn);
        assert_eq!(parse_options_lang("ja_jp"), Lang::Ja);
        assert_eq!(parse_options_lang("en_us"), Lang::En);
        assert_eq!(parse_options_lang("ko_kr"), Lang::En);
        assert_eq!(parse_options_lang("fr_fr"), Lang::En);
        assert_eq!(parse_options_lang(""), Lang::En);
    }

    #[test]
    fn parse_options_txt_reads_lang_line() {
        let sample = "version:4189\nautoJump:false\nlang:ja_jp\nfov:0.0\n";
        assert_eq!(parse_options_txt(sample), Lang::Ja);
        let no_lang = "version:4189\nautoJump:false\n";
        assert_eq!(parse_options_txt(no_lang), Lang::En);
    }

    #[test]
    fn cycle_lang_follows_expected_order() {
        assert_eq!(Lang::En.next(), Lang::ZhTw);
        assert_eq!(Lang::ZhTw.next(), Lang::ZhCn);
        assert_eq!(Lang::ZhCn.next(), Lang::Ja);
        assert_eq!(Lang::Ja.next(), Lang::En);

        assert_eq!(Lang::En.short_label(), "EN");
        assert_eq!(Lang::ZhTw.short_label(), "繁中");
        assert_eq!(Lang::ZhCn.short_label(), "简中");
        assert_eq!(Lang::Ja.short_label(), "日本語");
    }

    #[test]
    fn detect_initial_lang_prioritizes_override_over_options() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "horizon_vrm_i18n_test_{}_{nanos}",
            std::process::id()
        ));
        let cfg_dir = root.join("config");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        let override_path = cfg_dir.join("horizon_vrm_lang.txt");
        let options_path = root.join("options.txt");

        std::fs::write(&options_path, "lang:zh_tw\n").unwrap();
        assert_eq!(detect_initial_lang_from(&override_path, &options_path), Lang::En);

        std::fs::write(&override_path, "ja").unwrap();
        assert_eq!(detect_initial_lang_from(&override_path, &options_path), Lang::Ja);

        std::fs::write(&override_path, "auto").unwrap();
        assert_eq!(detect_initial_lang_from(&override_path, &options_path), Lang::ZhTw);

        let _ = std::fs::remove_dir_all(&root);
    }
}
