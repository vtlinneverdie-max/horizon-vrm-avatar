//! In-game GUI for `horizon-vrm-avatar`:
//! - **Step 2 (Avatar Menu, `K`)**: taller balanced panel with a paginated 2x2 avatar/pack card
//!   grid on the left and a compact right sidebar containing the narrow drag-and-drop zone,
//!   quick toggles/scale controls, and folder/rescan actions.
//! - **Step 3 (Hold-`V` Radial Wheel)**: 8-sector smooth ring wheel for expressions and emotes
//!   with tab switching, scroll pagination, release-to-trigger, and click-to-preview.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use mod_api::{
    ClientHost, DrawContext, DynamicTextureAddress, DynamicTextureFilter, DynamicTextureSampler,
    Flow, GuiVertex, Identifier, ModToast, ScreenMouseButtonPressedPreEvent,
    ScreenMouseScrolledPreEvent, ScreenRenderPostEvent, Text,
};

use crate::render_bridge::{self, UiAvatarItem, UiMenuSnapshot, UiWheelSnapshot};
use crate::MOD_ID;

const CARDS_PER_PAGE: usize = 4; // 2 cols x 2 rows
const WHEEL_SECTORS: usize = 8;
const PREVIEW_MAX_SIDE: u32 = 128;
const KOFI_URL: &str = "https://ko-fi.com/vtlinneverdiemax";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenMode {
    Menu,
    Wheel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WheelTab {
    Expressions,
    Emotes,
}

#[derive(Clone, Debug)]
enum PreviewEntry {
    Ready {
        sprite_id: String,
        width: u32,
        height: u32,
    },
    Failed,
}

struct UiState {
    mode: ScreenMode,
    menu_trigger_key: Option<String>,
    wheel_trigger_key: Option<String>,
    menu_page: usize,
    wheel_tab: WheelTab,
    wheel_expr_page: usize,
    wheel_emote_page: usize,
    wheel_emote_loop: bool,
    wheel_hovered_sector: Option<usize>,
    previews: HashMap<PathBuf, PreviewEntry>,
    previews_dirty: bool,
    menu_snapshot_cache: Option<UiMenuSnapshot>,
    next_preview_seq: u32,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            mode: ScreenMode::Menu,
            menu_trigger_key: None,
            wheel_trigger_key: None,
            menu_page: 0,
            wheel_tab: WheelTab::Expressions,
            wheel_expr_page: 0,
            wheel_emote_page: 0,
            wheel_emote_loop: true,
            wheel_hovered_sector: None,
            previews: HashMap::new(),
            previews_dirty: false,
            menu_snapshot_cache: None,
            next_preview_seq: 0,
        }
    }
}

fn ui_state() -> &'static Mutex<UiState> {
    static UI_STATE: OnceLock<Mutex<UiState>> = OnceLock::new();
    UI_STATE.get_or_init(|| Mutex::new(UiState::default()))
}

pub fn active_mode() -> ScreenMode {
    ui_state()
        .lock()
        .map(|s| s.mode)
        .unwrap_or(ScreenMode::Menu)
}

pub fn matches_menu_trigger_key(key: &str) -> bool {
    ui_state()
        .lock()
        .ok()
        .and_then(|s| s.menu_trigger_key.clone())
        .is_some_and(|k| k == key)
}

pub fn matches_wheel_trigger_key(key: &str) -> bool {
    ui_state()
        .lock()
        .ok()
        .and_then(|s| s.wheel_trigger_key.clone())
        .is_some_and(|k| k == key)
}

fn preview_cache_key(preview_path: Option<&PathBuf>, model_path: &Path) -> Option<PathBuf> {
    if let Some(p) = preview_path {
        Some(p.clone())
    } else if !model_path.as_os_str().is_empty() {
        Some(model_path.to_path_buf())
    } else {
        None
    }
}

fn refresh_menu_cache(clear_failed_previews: bool) -> UiMenuSnapshot {
    let snap = render_bridge::ui_menu_snapshot();
    if let Ok(mut s) = ui_state().lock() {
        if clear_failed_previews {
            s.previews
                .retain(|_, v| !matches!(v, PreviewEntry::Failed));
        }
        s.menu_snapshot_cache = Some(snap.clone());
        s.previews_dirty = true;
    }
    snap
}

fn cached_menu_snapshot() -> UiMenuSnapshot {
    if let Ok(s) = ui_state().lock()
        && let Some(ref snap) = s.menu_snapshot_cache
    {
        return snap.clone();
    }
    refresh_menu_cache(false)
}

pub fn on_files_imported() {
    let _ = refresh_menu_cache(true);
}

pub fn open_menu(host: &mut dyn ClientHost, trigger_key: &str) {
    let snap = refresh_menu_cache(false);
    if let Ok(mut s) = ui_state().lock() {
        s.mode = ScreenMode::Menu;
        s.menu_trigger_key = Some(trigger_key.to_owned());
        s.wheel_trigger_key = None;
        s.wheel_hovered_sector = None;
        s.previews_dirty = false;
    }
    sync_preview_textures(host, &snap.avatars);
    host.mod_screen_open(MOD_ID);
}

pub fn open_wheel(host: &mut dyn ClientHost, trigger_key: &str) {
    if let Ok(mut s) = ui_state().lock() {
        s.mode = ScreenMode::Wheel;
        s.wheel_trigger_key = Some(trigger_key.to_owned());
        s.wheel_hovered_sector = None;
    }
    host.mod_screen_open(MOD_ID);
}

pub fn commit_wheel_and_close(host: &mut dyn ClientHost) {
    let (hovered, tab, expr_page, emote_page, emote_loop) = {
        let Ok(mut s) = ui_state().lock() else {
            host.mod_screen_close(MOD_ID);
            return;
        };
        s.wheel_trigger_key = None;
        (
            s.wheel_hovered_sector.take(),
            s.wheel_tab,
            s.wheel_expr_page,
            s.wheel_emote_page,
            s.wheel_emote_loop,
        )
    };

    if let Some(sector) = hovered {
        let wheel = render_bridge::ui_wheel_snapshot();
        trigger_wheel_sector(host, &wheel, tab, expr_page, emote_page, emote_loop, sector);
    }
    host.mod_screen_close(MOD_ID);
}

// ---------------------------------------------------------------------------
// Preview image decoding & dynamic texture upload (PNG / JPEG via existing deps)
// ---------------------------------------------------------------------------

fn decode_preview_bytes_rgba(bytes: &[u8], ext_hint: Option<&str>) -> Option<(u32, u32, Vec<u8>)> {
    let ext = ext_hint.unwrap_or("");
    let (w, h, rgba) = if ext == "png" || bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png_rgba(bytes)?
    } else if ext == "jpg" || ext == "jpeg" || bytes.starts_with(&[0xFF, 0xD8]) {
        decode_jpeg_rgba(bytes)?
    } else {
        return None;
    };

    if w == 0 || h == 0 || rgba.len() != (w as usize) * (h as usize) * 4 {
        return None;
    }

    if w <= PREVIEW_MAX_SIDE && h <= PREVIEW_MAX_SIDE {
        return Some((w, h, rgba));
    }
    let scale = (PREVIEW_MAX_SIDE as f32 / w.max(h) as f32).min(1.0);
    let nw = ((w as f32 * scale).round() as u32).max(1);
    let nh = ((h as f32 * scale).round() as u32).max(1);
    Some((nw, nh, resize_rgba_nearest(w, h, &rgba, nw, nh)))
}

fn decode_avatar_preview_rgba(
    preview_path: Option<&Path>,
    model_path: &Path,
) -> Option<(u32, u32, Vec<u8>)> {
    if let Some(p) = preview_path
        && let Ok(bytes) = std::fs::read(p)
    {
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        if let Some(decoded) = decode_preview_bytes_rgba(&bytes, ext.as_deref()) {
            return Some(decoded);
        }
    }
    if !model_path.as_os_str().is_empty()
        && let Some(bytes) = crate::vrm::extract_vrm_thumbnail_bytes(model_path)
    {
        return decode_preview_bytes_rgba(&bytes, None);
    }
    None
}

fn decode_png_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let raw = &buf[..info.buffer_size()];
    let pixels = (info.width as usize).checked_mul(info.height as usize)?;
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(pixels * 4);
            for chunk in raw.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(pixels * 4);
            for chunk in raw.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(pixels * 4);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::Indexed => return None,
    };
    Some((info.width, info.height, rgba))
}

fn decode_jpeg_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    let raw = decoder.decode().ok()?;
    let info = decoder.info()?;
    let w = info.width as u32;
    let h = info.height as u32;
    let pixels = (w as usize).checked_mul(h as usize)?;
    let rgba = match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for chunk in raw.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        jpeg_decoder::PixelFormat::L8 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for &g in &raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        jpeg_decoder::PixelFormat::CMYK32 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for chunk in raw.chunks_exact(4) {
                let c = chunk[0] as f32 / 255.0;
                let m = chunk[1] as f32 / 255.0;
                let y = chunk[2] as f32 / 255.0;
                let k = chunk[3] as f32 / 255.0;
                let r = ((1.0 - c) * (1.0 - k) * 255.0).clamp(0.0, 255.0) as u8;
                let g = ((1.0 - m) * (1.0 - k) * 255.0).clamp(0.0, 255.0) as u8;
                let b = ((1.0 - y) * (1.0 - k) * 255.0).clamp(0.0, 255.0) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        _ => return None,
    };
    Some((w, h, rgba))
}

fn resize_rgba_nearest(sw: u32, sh: u32, src: &[u8], dw: u32, dh: u32) -> Vec<u8> {
    let mut out = vec![0u8; (dw as usize) * (dh as usize) * 4];
    for y in 0..dh {
        let sy = ((y as u64 * sh as u64) / dh as u64).min(sh as u64 - 1) as usize;
        for x in 0..dw {
            let sx = ((x as u64 * sw as u64) / dw as u64).min(sw as u64 - 1) as usize;
            let si = (sy * sw as usize + sx) * 4;
            let di = (y as usize * dw as usize + x as usize) * 4;
            out[di..di + 4].copy_from_slice(&src[si..si + 4]);
        }
    }
    out
}

pub fn sync_pending_previews_if_dirty(host: &mut dyn ClientHost) {
    let avatars = {
        let Ok(mut s) = ui_state().lock() else {
            return;
        };
        if !s.previews_dirty {
            return;
        }
        s.previews_dirty = false;
        s.menu_snapshot_cache
            .as_ref()
            .map(|snap| snap.avatars.clone())
    };
    let avatars = avatars.unwrap_or_else(|| {
        let snap = refresh_menu_cache(false);
        if let Ok(mut s) = ui_state().lock() {
            s.previews_dirty = false;
        }
        snap.avatars
    });
    sync_preview_textures(host, &avatars);
}

pub fn sync_preview_textures(host: &mut dyn ClientHost, avatars: &[UiAvatarItem]) {
    let active_keys: HashSet<PathBuf> = avatars
        .iter()
        .filter_map(|a| preview_cache_key(a.preview_path.as_ref(), &a.model_path))
        .collect();

    let (stale_sprite_ids, pending): (Vec<String>, Vec<(PathBuf, Option<PathBuf>, PathBuf)>) = {
        let Ok(mut s) = ui_state().lock() else {
            return;
        };

        let stale_keys: Vec<PathBuf> = s
            .previews
            .keys()
            .filter(|k| !active_keys.contains(*k))
            .cloned()
            .collect();
        let mut stale_ids = Vec::new();
        for k in stale_keys {
            if let Some(PreviewEntry::Ready { sprite_id, .. }) = s.previews.remove(&k) {
                stale_ids.push(sprite_id);
            }
        }

        let mut seen = HashSet::new();
        let mut pending = Vec::new();
        for a in avatars {
            let Some(key) = preview_cache_key(a.preview_path.as_ref(), &a.model_path) else {
                continue;
            };
            if !s.previews.contains_key(&key) && seen.insert(key.clone()) {
                pending.push((key, a.preview_path.clone(), a.model_path.clone()));
            }
        }
        (stale_ids, pending)
    };

    for sprite_id in stale_sprite_ids {
        if let Ok(id) = Identifier::parse(&sprite_id) {
            let _ = host.free_dynamic_texture(&id);
        }
    }

    for (key, preview_path, model_path) in pending {
        let Some((w, h, rgba)) =
            decode_avatar_preview_rgba(preview_path.as_deref(), &model_path)
        else {
            if let Ok(mut s) = ui_state().lock() {
                s.previews.insert(key, PreviewEntry::Failed);
            }
            continue;
        };

        let seq = {
            let Ok(mut s) = ui_state().lock() else {
                return;
            };
            let cur = s.next_preview_seq;
            s.next_preview_seq = s.next_preview_seq.wrapping_add(1);
            cur
        };

        let sprite_id = format!("{MOD_ID}:preview_{seq}");
        let Ok(id) = Identifier::parse(&sprite_id) else {
            continue;
        };
        let sampler = DynamicTextureSampler::new(
            DynamicTextureFilter::Linear,
            DynamicTextureAddress::ClampToEdge,
        );
        let entry = match host.create_dynamic_texture_with(&id, w, h, &rgba, sampler) {
            Ok(()) => PreviewEntry::Ready {
                sprite_id,
                width: w,
                height: h,
            },
            Err(_) => PreviewEntry::Failed,
        };
        if let Ok(mut s) = ui_state().lock() {
            s.previews.insert(key, entry);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared drawing helpers
// ---------------------------------------------------------------------------

fn rect_contains(rect: [f32; 4], px: f32, py: f32) -> bool {
    px >= rect[0] && px <= rect[0] + rect[2] && py >= rect[1] && py <= rect[1] + rect[3]
}

fn draw_rect_border(draw: &mut dyn DrawContext, rect: [f32; 4], thickness: f32, argb: u32) {
    let [x, y, w, h] = rect;
    draw.fill([x, y, w, thickness], argb);
    draw.fill([x, y + h - thickness, w, thickness], argb);
    draw.fill(
        [x, y + thickness, thickness, (h - thickness * 2.0).max(0.0)],
        argb,
    );
    draw.fill(
        [
            x + w - thickness,
            y + thickness,
            thickness,
            (h - thickness * 2.0).max(0.0),
        ],
        argb,
    );
}

fn draw_centered_text(draw: &mut dyn DrawContext, text: &str, cx: f32, y: f32, argb: u32) {
    let w = draw.text_width(text);
    draw.text(text, [(cx - w * 0.5).floor(), y], argb, true);
}

fn truncate_to_width(draw: &dyn DrawContext, text: &str, max_w: f32) -> String {
    if draw.text_width(text) <= max_w {
        return text.to_owned();
    }
    let ellipsis = "…";
    let ell_w = draw.text_width(ellipsis);
    if max_w <= ell_w {
        return ellipsis.to_owned();
    }
    let mut out = String::new();
    for ch in text.chars() {
        out.push(ch);
        if draw.text_width(&out) + ell_w > max_w {
            out.pop();
            break;
        }
    }
    out.push_str(ellipsis);
    out
}

fn draw_button(
    draw: &mut dyn DrawContext,
    rect: [f32; 4],
    label: &str,
    hovered: bool,
    accent: bool,
    enabled: bool,
) {
    let (bg, border, fg) = if !enabled {
        (0x77111827, 0x44475569, 0xFF64748B)
    } else if accent {
        if hovered {
            (0xEE0EA5E9, 0xFFBAE6FD, 0xFFFFFFFF)
        } else {
            (0xCC0369A1, 0xFF38BDF8, 0xFFF0F9FF)
        }
    } else if hovered {
        (0xDD2B5876, 0xFF7DD3FC, 0xFFFFFFFF)
    } else {
        (0xBB1E293B, 0x8864748B, 0xFFE2E8F0)
    };
    draw.fill(rect, bg);
    draw_rect_border(draw, rect, 1.0, border);
    let text = truncate_to_width(draw, label, (rect[2] - 8.0).max(8.0));
    let cx = rect[0] + rect[2] * 0.5;
    let ty = (rect[1] + (rect[3] - 8.0) * 0.5).floor();
    draw_centered_text(draw, &text, cx, ty, fg);
}

// ---------------------------------------------------------------------------
// Step 2: Paginated Avatar Card Menu + Compact Right Sidebar Layout
// ---------------------------------------------------------------------------

struct MenuCardItem {
    load_key: String,
    display_name: String,
    subtitle: String,
    badge: &'static str,
    accent_color: u32,
    preview_path: Option<PathBuf>,
    model_path: PathBuf,
    is_active: bool,
}

fn build_menu_cards(snap: &UiMenuSnapshot) -> Vec<MenuCardItem> {
    let mut cards = Vec::with_capacity(snap.avatars.len() + 1);
    for av in &snap.avatars {
        let (badge, accent_color, subtitle) = if av.is_pack {
            let sub = match (&av.author, av.anim_count) {
                (Some(author), n) if n > 0 => format!("{author} · {n}動作"),
                (Some(author), _) => author.clone(),
                (None, n) if n > 0 => format!("角色包 · {n} 專屬動作"),
                (None, _) => "標準角色包".to_owned(),
            };
            ("PACK", 0xFF38BDF8, sub)
        } else {
            let is_glb = av.load_key.to_ascii_lowercase().ends_with(".glb");
            let b = if is_glb { "GLB" } else { "VRM" };
            (b, 0xFFA78BFA, "單檔模型".to_owned())
        };
        cards.push(MenuCardItem {
            load_key: av.load_key.clone(),
            display_name: av.display_name.clone(),
            subtitle,
            badge,
            accent_color,
            preview_path: av.preview_path.clone(),
            model_path: av.model_path.clone(),
            is_active: av.is_active,
        });
    }
    cards.push(MenuCardItem {
        load_key: "builtin".to_owned(),
        display_name: "內建測試角色".to_owned(),
        subtitle: "內建裙擺測試模型".to_owned(),
        badge: "BUILTIN",
        accent_color: 0xFF34D399,
        preview_path: None,
        model_path: PathBuf::new(),
        is_active: snap.active_load_key == "builtin:procedural",
    });
    cards
}

struct MenuLayout {
    panel: [f32; 4],
    left_area: [f32; 4],
    cards: [[f32; 4]; CARDS_PER_PAGE],
    btn_prev_page: [f32; 4],
    btn_next_page: [f32; 4],
    page_label_cx: f32,
    page_label_y: f32,
    // Right sidebar (narrow drop zone with preserved height + controls + folder buttons)
    right_area: [f32; 4],
    drop_zone: [f32; 4],
    btn_toggle_render: [f32; 4],
    btn_toggle_physics: [f32; 4],
    btn_toggle_anim: [f32; 4],
    btn_scale_auto: [f32; 4],
    btn_scale_minus: [f32; 4],
    btn_scale_plus: [f32; 4],
    scale_label_cx: f32,
    scale_label_y: f32,
    btn_avatar_dir: [f32; 4],
    btn_anim_dir: [f32; 4],
    btn_rescan: [f32; 4],
    btn_kofi: [f32; 4],
}

fn compute_menu_layout(sw: f32, sh: f32) -> MenuLayout {
    // Keep the original width ceiling (460px) while increasing panel height for a taller layout.
    let panel_w = (sw - 32.0).clamp(320.0, 460.0);
    let panel_h = (sh - 24.0).clamp(248.0, 326.0);
    let px = ((sw - panel_w) * 0.5).floor();
    let py = ((sh - panel_h) * 0.5).floor();

    let pad = 12.0;
    let header_h = 34.0;
    let body_y = py + header_h + 6.0;
    let body_h = (panel_h - header_h - 6.0 - pad).max(180.0);
    let inner_w = panel_w - pad * 2.0;
    let col_gap = 10.0;

    // Narrow right sidebar (~134px) for the compact drop box & quick actions;
    // Left column (~292px) for the paginated 2x2 avatar card grid.
    let right_w = (inner_w * 0.31).clamp(118.0, 136.0).floor();
    let left_w = inner_w - right_w - col_gap;
    let left_x = px + pad;
    let right_x = left_x + left_w + col_gap;

    // Left: 2x2 avatar cards + pagination bar
    let pager_h = 22.0;
    let pager_gap = 6.0;
    let grid_h = (body_h - pager_h - pager_gap).max(120.0);
    let card_gap = 6.0;
    let card_w = ((left_w - card_gap) * 0.5).floor();
    let card_h = ((grid_h - card_gap) * 0.5).floor();

    let cards = [
        [left_x, body_y, card_w, card_h],
        [left_x + card_w + card_gap, body_y, left_w - card_w - card_gap, card_h],
        [left_x, body_y + card_h + card_gap, card_w, grid_h - card_h - card_gap],
        [
            left_x + card_w + card_gap,
            body_y + card_h + card_gap,
            left_w - card_w - card_gap,
            grid_h - card_h - card_gap,
        ],
    ];

    let pager_y = body_y + body_h - pager_h;
    let pager_btn_w = 68.0_f32.min((left_w * 0.32).floor());
    let btn_prev_page = [left_x, pager_y, pager_btn_w, pager_h];
    let btn_next_page = [left_x + left_w - pager_btn_w, pager_y, pager_btn_w, pager_h];
    let page_label_cx = left_x + left_w * 0.5;
    let page_label_y = (pager_y + (pager_h - 8.0) * 0.5).floor();

    // Right sidebar: preserve the original ~84px drop-zone height while narrowing width & moving right.
    let compact = body_h < 245.0;
    let drop_h = if compact { 72.0 } else { 84.0 };
    let drop_zone = [right_x, body_y, right_w, drop_h];

    let row_gap = if compact { 3.0 } else { 4.0 };
    let ctrl_h = if compact { 18.0 } else { 20.0 };
    let half_gap = 4.0;
    let half_w = ((right_w - half_gap) * 0.5).floor();
    let half_w2 = right_w - half_w - half_gap;

    let r1_y = body_y + drop_h + 6.0;
    let btn_toggle_render = [right_x, r1_y, half_w, ctrl_h];
    let btn_toggle_physics = [right_x + half_w + half_gap, r1_y, half_w2, ctrl_h];

    let r2_y = r1_y + ctrl_h + row_gap;
    let btn_toggle_anim = [right_x, r2_y, half_w, ctrl_h];
    let btn_scale_auto = [right_x + half_w + half_gap, r2_y, half_w2, ctrl_h];

    let r3_y = r2_y + ctrl_h + row_gap;
    let step_btn_w = 22.0;
    let btn_scale_minus = [right_x, r3_y, step_btn_w, ctrl_h];
    let btn_scale_plus = [right_x + right_w - step_btn_w, r3_y, step_btn_w, ctrl_h];
    let scale_label_cx = right_x + right_w * 0.5;
    let scale_label_y = (r3_y + (ctrl_h - 8.0) * 0.5).floor();

    // Bottom 3 folder/rescan buttons stacked at the bottom of the right sidebar
    let foot_h = if compact { 19.0 } else { 22.0 };
    let foot_gap = if compact { 3.0 } else { 4.0 };
    let btn_rescan_y = body_y + body_h - foot_h;
    let btn_anim_dir_y = btn_rescan_y - foot_gap - foot_h;
    let btn_avatar_dir_y = btn_anim_dir_y - foot_gap - foot_h;

    let btn_avatar_dir = [right_x, btn_avatar_dir_y, right_w, foot_h];
    let btn_anim_dir = [right_x, btn_anim_dir_y, right_w, foot_h];
    let btn_rescan = [right_x, btn_rescan_y, right_w, foot_h];

    // Floating Ko-fi pill tucked outside the bottom-right corner of the menu panel
    let kofi_w = 104.0;
    let kofi_h = 20.0;
    let kofi_x = px + panel_w - kofi_w;
    let kofi_y = (py + panel_h + 6.0).min(sh - kofi_h - 4.0);
    let btn_kofi = [kofi_x, kofi_y, kofi_w, kofi_h];

    MenuLayout {
        panel: [px, py, panel_w, panel_h],
        left_area: [left_x, body_y, left_w, body_h],
        cards,
        btn_prev_page,
        btn_next_page,
        page_label_cx,
        page_label_y,
        right_area: [right_x, body_y, right_w, body_h],
        drop_zone,
        btn_toggle_render,
        btn_toggle_physics,
        btn_toggle_anim,
        btn_scale_auto,
        btn_scale_minus,
        btn_scale_plus,
        scale_label_cx,
        scale_label_y,
        btn_avatar_dir,
        btn_anim_dir,
        btn_rescan,
        btn_kofi,
    }
}

fn draw_avatar_card(
    draw: &mut dyn DrawContext,
    rect: [f32; 4],
    item: &MenuCardItem,
    hovered: bool,
    preview_sprite: Option<(&str, u32, u32)>,
) {
    let [x, y, w, h] = rect;
    let bg = if item.is_active {
        0xDD16324A
    } else if hovered {
        0xDD1E2E42
    } else {
        0xBB151D2B
    };
    let border = if item.is_active {
        0xFF38BDF8
    } else if hovered {
        0xFF7DD3FC
    } else {
        0x66475569
    };

    draw.fill(rect, bg);
    draw_rect_border(draw, rect, if item.is_active { 1.5 } else { 1.0 }, border);

    // Top thumbnail area
    let pad = 5.0;
    let text_area_h = 28.0;
    let thumb_h = (h - pad * 2.0 - text_area_h).max(24.0);
    let thumb = [x + pad, y + pad, (w - pad * 2.0).max(16.0), thumb_h];

    draw.fill(thumb, 0xCC0B1120);
    if let Some((sprite_id, tw, th)) = preview_sprite {
        // Center-crop UV to preserve aspect ratio inside thumb box
        let box_ar = thumb[2] / thumb[3].max(1.0);
        let img_ar = tw as f32 / th.max(1) as f32;
        let (u0, v0, u1, v1) = if img_ar > box_ar {
            let keep = box_ar / img_ar;
            let m = (1.0 - keep) * 0.5;
            (m, 0.0, 1.0 - m, 1.0)
        } else {
            let keep = img_ar / box_ar;
            let m = (1.0 - keep) * 0.5;
            (0.0, m, 1.0, 1.0 - m)
        };
        let corners = [
            [thumb[0], thumb[1]],
            [thumb[0] + thumb[2], thumb[1]],
            [thumb[0] + thumb[2], thumb[1] + thumb[3]],
            [thumb[0], thumb[1] + thumb[3]],
        ];
        let uv = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
        let _ = draw.sprite_quad(sprite_id, corners, uv, None);
    } else {
        // Clean stylized placeholder with accent top strip and centered badge
        let tint_bg = (item.accent_color & 0x00FF_FFFF) | 0x2600_0000;
        draw.fill_gradient(thumb, tint_bg, 0x440F172A);
        let badge_cx = thumb[0] + thumb[2] * 0.5;
        let badge_cy = (thumb[1] + (thumb[3] - 8.0) * 0.5).floor();
        draw_centered_text(draw, item.badge, badge_cx, badge_cy, item.accent_color);
    }
    draw_rect_border(draw, thumb, 1.0, 0x44334155);

    // Top-left type pill when preview image is present
    if preview_sprite.is_some() {
        let pill_w = (draw.text_width(item.badge) + 6.0).min(thumb[2] * 0.55);
        let pill = [thumb[0] + 2.0, thumb[1] + 2.0, pill_w, 12.0];
        draw.fill(pill, 0xBB090D16);
        draw.text(
            item.badge,
            [pill[0] + 3.0, pill[1] + 2.0],
            item.accent_color,
            true,
        );
    }

    // Active pill at top-right of thumbnail
    if item.is_active {
        let active_txt = "使用中";
        let pw = draw.text_width(active_txt) + 6.0;
        let pill = [thumb[0] + thumb[2] - pw - 2.0, thumb[1] + 2.0, pw, 12.0];
        draw.fill(pill, 0xEE0284C7);
        draw.text(active_txt, [pill[0] + 3.0, pill[1] + 2.0], 0xFFFFFFFF, true);
    }

    // Card title & subtitle
    let max_text_w = (w - pad * 2.0).max(16.0);
    let title = truncate_to_width(draw, &item.display_name, max_text_w);
    let sub = truncate_to_width(draw, &item.subtitle, max_text_w);
    let title_y = thumb[1] + thumb[3] + 5.0;
    let sub_y = title_y + 11.0;
    draw.text(
        &title,
        [x + pad, title_y],
        if item.is_active {
            0xFFFFFFFF
        } else {
            0xFFF1F5F9
        },
        true,
    );
    draw.text(&sub, [x + pad, sub_y], 0xFF94A3B8, true);
}

fn render_menu(draw: &mut dyn DrawContext, mouse: [f32; 2]) {
    let [sw, sh] = draw.size();
    let layout = compute_menu_layout(sw, sh);
    let [mx, my] = mouse;
    let snap = cached_menu_snapshot();
    let cards = build_menu_cards(&snap);
    let total_pages = cards.len().div_ceil(CARDS_PER_PAGE).max(1);

    let (page, preview_lookup) = {
        let Ok(mut s) = ui_state().lock() else {
            return;
        };
        if s.menu_page >= total_pages {
            s.menu_page = total_pages - 1;
        }
        let p = s.menu_page;
        let map: HashMap<PathBuf, (String, u32, u32)> = s
            .previews
            .iter()
            .filter_map(|(k, v)| match v {
                PreviewEntry::Ready {
                    sprite_id,
                    width,
                    height,
                } => Some((k.clone(), (sprite_id.clone(), *width, *height))),
                PreviewEntry::Failed => None,
            })
            .collect();
        (p, map)
    };

    // Backdrop + frosted glass container
    draw.fill([0.0, 0.0, sw, sh], 0x55000000);
    let _ = draw.blur_region(layout.panel, 8.0, None);
    draw.fill(layout.panel, 0xD0111622);
    draw_rect_border(draw, layout.panel, 1.0, 0x5594A3B8);
    draw.fill(
        [layout.panel[0], layout.panel[1], layout.panel[2], 2.0],
        0xFF38BDF8,
    );

    // Header
    let title_x = layout.panel[0] + 12.0;
    draw.text(
        "VRM 角色選單（K / Esc 關閉）",
        [title_x, layout.panel[1] + 9.0],
        0xFFF8FAFC,
        true,
    );
    let active_summary = truncate_to_width(
        draw,
        &format!(
            "目前: {}  |  已裝 {} 個模型",
            snap.active_display_name,
            snap.avatars.len()
        ),
        layout.panel[2] - 24.0,
    );
    draw.text(
        &active_summary,
        [title_x, layout.panel[1] + 22.0],
        0xFF94A3B8,
        true,
    );

    // Subtle divider between left & right columns
    let div_x = layout.left_area[0] + layout.left_area[2] + 5.0;
    draw.fill(
        [div_x, layout.left_area[1], 1.0, layout.left_area[3]],
        0x3394A3B8,
    );

    // Left column: paginated 2x2 avatar cards
    let start_idx = page * CARDS_PER_PAGE;
    for slot in 0..CARDS_PER_PAGE {
        let card_rect = layout.cards[slot];
        if let Some(item) = cards.get(start_idx + slot) {
            let hovered = rect_contains(card_rect, mx, my);
            let preview = preview_cache_key(item.preview_path.as_ref(), &item.model_path)
                .and_then(|k| preview_lookup.get(&k))
                .map(|(id, w, h)| (id.as_str(), *w, *h));
            draw_avatar_card(draw, card_rect, item, hovered, preview);
        } else {
            draw.fill(card_rect, 0x330F172A);
            draw_rect_border(draw, card_rect, 1.0, 0x22475569);
        }
    }

    // Left pagination controls
    draw_button(
        draw,
        layout.btn_prev_page,
        "< 上一頁",
        rect_contains(layout.btn_prev_page, mx, my),
        false,
        page > 0,
    );
    draw_button(
        draw,
        layout.btn_next_page,
        "下一頁 >",
        rect_contains(layout.btn_next_page, mx, my),
        false,
        page + 1 < total_pages,
    );
    let page_txt = format!("第 {} / {} 頁", page + 1, total_pages);
    draw_centered_text(
        draw,
        &page_txt,
        layout.page_label_cx,
        layout.page_label_y,
        0xFFCBD5E1,
    );

    // Right column: compact narrow drop zone (same vertical height, moved right)
    draw.fill(layout.drop_zone, 0x551E293B);
    draw_rect_border(draw, layout.drop_zone, 1.0, 0x9938BDF8);
    let dz_cx = layout.drop_zone[0] + layout.drop_zone[2] * 0.5;
    let dz_cy = layout.drop_zone[1] + layout.drop_zone[3] * 0.5;
    draw_centered_text(draw, "拖放匯入", dz_cx, (dz_cy - 20.0).floor(), 0xFF7DD3FC);
    draw_centered_text(
        draw,
        ".vrm / .glb / .vrma",
        dz_cx,
        (dz_cy - 5.0).floor(),
        0xFFE0F2FE,
    );
    draw_centered_text(
        draw,
        "或角色包資料夾",
        dz_cx,
        (dz_cy + 10.0).floor(),
        0xFF94A3B8,
    );

    // Right quick toggles & scale row
    draw_button(
        draw,
        layout.btn_toggle_render,
        if snap.enabled { "渲染:開" } else { "渲染:關" },
        rect_contains(layout.btn_toggle_render, mx, my),
        snap.enabled,
        true,
    );
    draw_button(
        draw,
        layout.btn_toggle_physics,
        if snap.physics_enabled {
            "物理:開"
        } else {
            "物理:關"
        },
        rect_contains(layout.btn_toggle_physics, mx, my),
        snap.physics_enabled,
        true,
    );
    draw_button(
        draw,
        layout.btn_toggle_anim,
        if snap.anim_enabled {
            "動畫:開"
        } else {
            "動畫:關"
        },
        rect_contains(layout.btn_toggle_anim, mx, my),
        snap.anim_enabled,
        true,
    );
    draw_button(
        draw,
        layout.btn_scale_auto,
        "縮放自動",
        rect_contains(layout.btn_scale_auto, mx, my),
        false,
        true,
    );

    draw_button(
        draw,
        layout.btn_scale_minus,
        "-",
        rect_contains(layout.btn_scale_minus, mx, my),
        false,
        true,
    );
    draw_button(
        draw,
        layout.btn_scale_plus,
        "+",
        rect_contains(layout.btn_scale_plus, mx, my),
        false,
        true,
    );
    let scale_txt = format!("縮放 {:.2}", snap.scale);
    draw_centered_text(
        draw,
        &scale_txt,
        layout.scale_label_cx,
        layout.scale_label_y,
        0xFFE2E8F0,
    );

    // Right bottom action buttons
    draw_button(
        draw,
        layout.btn_avatar_dir,
        "開啟角色資料夾",
        rect_contains(layout.btn_avatar_dir, mx, my),
        false,
        true,
    );
    draw_button(
        draw,
        layout.btn_anim_dir,
        "開啟動作資料夾",
        rect_contains(layout.btn_anim_dir, mx, my),
        false,
        true,
    );
    draw_button(
        draw,
        layout.btn_rescan,
        "重新掃描",
        rect_contains(layout.btn_rescan, mx, my),
        false,
        true,
    );

    // Floating Ko-fi sponsor button outside bottom-right corner
    let kofi_hovered = rect_contains(layout.btn_kofi, mx, my);
    let kofi_bg = if kofi_hovered { 0xFFFF7875 } else { 0xE6FF5E5B };
    let kofi_border = if kofi_hovered { 0xFFFFE4E1 } else { 0xCC3B1313 };
    draw.fill(layout.btn_kofi, kofi_bg);
    draw_rect_border(draw, layout.btn_kofi, 1.0, kofi_border);
    let kofi_text = truncate_to_width(draw, "♥ Ko-fi 贊助", (layout.btn_kofi[2] - 8.0).max(8.0));
    let kofi_cx = layout.btn_kofi[0] + layout.btn_kofi[2] * 0.5;
    let kofi_ty = (layout.btn_kofi[1] + (layout.btn_kofi[3] - 8.0) * 0.5).floor();
    draw_centered_text(draw, &kofi_text, kofi_cx, kofi_ty, 0xFFFFFFFF);
}

fn handle_menu_click(
    host: &dyn ClientHost,
    sw: f32,
    sh: f32,
    mx: f32,
    my: f32,
    button: i32,
) -> Flow {
    let layout = compute_menu_layout(sw, sh);
    if button != 0 {
        return if rect_contains(layout.panel, mx, my) {
            Flow::Cancel
        } else {
            Flow::Continue
        };
    }
    let snap = cached_menu_snapshot();
    let cards = build_menu_cards(&snap);
    let total_pages = cards.len().div_ceil(CARDS_PER_PAGE).max(1);
    let page = ui_state()
        .lock()
        .map(|s| s.menu_page.min(total_pages - 1))
        .unwrap_or(0);

    // Card clicks -> load selected avatar immediately
    let start_idx = page * CARDS_PER_PAGE;
    for slot in 0..CARDS_PER_PAGE {
        if rect_contains(layout.cards[slot], mx, my)
            && let Some(item) = cards.get(start_idx + slot)
        {
            match render_bridge::load_model(&item.load_key) {
                Ok(msg) => {
                    let _ = refresh_menu_cache(false);
                    let _ = host.add_toast(
                        ModToast::new(Text::literal(format!("已切換角色: {}", item.display_name)))
                            .description(Text::literal(msg))
                            .token("vrm_switch"),
                    );
                }
                Err(err) => {
                    let _ = host.add_toast(
                        ModToast::new(Text::literal("切換角色失敗"))
                            .description(Text::literal(err))
                            .token("vrm_switch"),
                    );
                }
            }
            return Flow::Cancel;
        }
    }

    // Pagination clicks
    if rect_contains(layout.btn_prev_page, mx, my) {
        if let Ok(mut s) = ui_state().lock()
            && s.menu_page > 0
        {
            s.menu_page -= 1;
        }
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_next_page, mx, my) {
        if let Ok(mut s) = ui_state().lock()
            && s.menu_page + 1 < total_pages
        {
            s.menu_page += 1;
        }
        return Flow::Cancel;
    }

    // Quick toggles
    if rect_contains(layout.btn_toggle_render, mx, my) {
        let on = render_bridge::toggle_enabled();
        let _ = refresh_menu_cache(false);
        let _ = host.add_toast(
            ModToast::new(Text::literal(if on {
                "VRM 渲染已開啟"
            } else {
                "VRM 渲染已關閉"
            }))
            .token("vrm_toggle"),
        );
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_toggle_physics, mx, my) {
        let on = render_bridge::toggle_physics();
        let _ = refresh_menu_cache(false);
        let _ = host.add_toast(
            ModToast::new(Text::literal(if on {
                "SpringBone 物理已開啟"
            } else {
                "SpringBone 物理已關閉"
            }))
            .token("vrm_toggle"),
        );
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_toggle_anim, mx, my) {
        let on = render_bridge::toggle_anim();
        let _ = refresh_menu_cache(false);
        let _ = host.add_toast(
            ModToast::new(Text::literal(if on {
                "關鍵幀動畫已開啟"
            } else {
                "關鍵幀動畫已關閉"
            }))
            .token("vrm_toggle"),
        );
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_scale_auto, mx, my) {
        let msg = render_bridge::reset_scale();
        let _ = refresh_menu_cache(false);
        let _ = host.add_toast(
            ModToast::new(Text::literal("縮放已重設"))
                .description(Text::literal(msg))
                .token("vrm_scale"),
        );
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_scale_minus, mx, my) {
        let next = ((snap.scale - 0.1) * 10.0).round() / 10.0;
        let _ = render_bridge::set_scale(next.clamp(0.1, 10.0));
        let _ = refresh_menu_cache(false);
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_scale_plus, mx, my) {
        let next = ((snap.scale + 0.1) * 10.0).round() / 10.0;
        let _ = render_bridge::set_scale(next.clamp(0.1, 10.0));
        let _ = refresh_menu_cache(false);
        return Flow::Cancel;
    }

    // Folder & rescan buttons
    if rect_contains(layout.btn_avatar_dir, mx, my) {
        match render_bridge::open_avatar_dir() {
            Ok(()) => {
                let dir = render_bridge::avatar_dir_path();
                let _ = host.add_toast(
                    ModToast::new(Text::literal("已開啟角色資料夾"))
                        .description(Text::literal(dir.display().to_string()))
                        .token("vrm_folder"),
                );
            }
            Err(err) => {
                let _ = host.add_toast(
                    ModToast::new(Text::literal("開啟角色資料夾失敗"))
                        .description(Text::literal(err))
                        .token("vrm_folder"),
                );
            }
        }
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_anim_dir, mx, my) {
        match render_bridge::open_anim_dir() {
            Ok(()) => {
                let dir = render_bridge::anim_dir_path();
                let _ = host.add_toast(
                    ModToast::new(Text::literal("已開啟動作資料夾"))
                        .description(Text::literal(dir.display().to_string()))
                        .token("vrm_folder"),
                );
            }
            Err(err) => {
                let _ = host.add_toast(
                    ModToast::new(Text::literal("開啟動作資料夾失敗"))
                        .description(Text::literal(err))
                        .token("vrm_folder"),
                );
            }
        }
        return Flow::Cancel;
    }
    if rect_contains(layout.btn_rescan, mx, my) {
        let _ = render_bridge::reload_animations();
        let fresh = refresh_menu_cache(true);
        let wheel = render_bridge::ui_wheel_snapshot();
        let _ = host.add_toast(
            ModToast::new(Text::literal("已重新掃描 VRM 資料夾"))
                .description(Text::literal(format!(
                    "{} 個角色/角色包 | {} 個可用動作",
                    fresh.avatars.len(),
                    wheel.emotes.len()
                )))
                .token("vrm_rescan"),
        );
        return Flow::Cancel;
    }

    if rect_contains(layout.btn_kofi, mx, my) {
        match crate::file_import::open_url_in_browser(KOFI_URL) {
            Ok(()) => {
                let _ = host.add_toast(
                    ModToast::new(Text::literal("感謝支持！已在瀏覽器開啟 Ko-fi"))
                        .description(Text::literal(KOFI_URL))
                        .token("vrm_kofi"),
                );
            }
            Err(err) => {
                let _ = host.add_toast(
                    ModToast::new(Text::literal("無法開啟 Ko-fi 頁面"))
                        .description(Text::literal(err))
                        .token("vrm_kofi"),
                );
            }
        }
        return Flow::Cancel;
    }

    if rect_contains(layout.panel, mx, my) {
        return Flow::Cancel;
    }
    Flow::Continue
}

fn handle_menu_scroll(delta_y: f64) -> Flow {
    if delta_y.abs() < 1e-4 {
        return Flow::Continue;
    }
    let snap = cached_menu_snapshot();
    let total_pages = (snap.avatars.len() + 1).div_ceil(CARDS_PER_PAGE).max(1);
    if let Ok(mut s) = ui_state().lock() {
        if delta_y < 0.0 && s.menu_page + 1 < total_pages {
            s.menu_page += 1;
        } else if delta_y > 0.0 && s.menu_page > 0 {
            s.menu_page -= 1;
        }
    }
    Flow::Cancel
}

// ---------------------------------------------------------------------------
// Step 3: Hold-`V` Radial Expression & Emote Wheel
// ---------------------------------------------------------------------------

struct WheelLayout {
    cx: f32,
    cy: f32,
    inner_r: f32,
    outer_r: f32,
    tab_expr: [f32; 4],
    tab_emote: [f32; 4],
    // Expressions tab bottom buttons (2 buttons)
    btn_action_1: [f32; 4],
    btn_action_2: [f32; 4],
    // Emotes tab bottom buttons (3 buttons: stop, loop toggle, reload)
    btn_emote_stop: [f32; 4],
    btn_emote_loop: [f32; 4],
    btn_emote_reload: [f32; 4],
    btn_prev_page: [f32; 4],
    btn_next_page: [f32; 4],
}

fn compute_wheel_layout(sw: f32, sh: f32) -> WheelLayout {
    let cx = (sw * 0.5).floor();
    let cy = (sh * 0.5).floor();
    let max_r = (sh * 0.34).min(sw * 0.34).clamp(76.0, 108.0);
    let inner_r = (max_r * 0.32).clamp(26.0, 36.0);
    let outer_r = max_r;

    let tab_w = 82.0;
    let tab_h = 20.0;
    let tab_gap = 6.0;
    let tab_y = (cy - outer_r - 30.0).max(8.0);
    let tab_expr = [cx - tab_w - tab_gap * 0.5, tab_y, tab_w, tab_h];
    let tab_emote = [cx + tab_gap * 0.5, tab_y, tab_w, tab_h];

    let foot_y = (cy + outer_r + 12.0).min(sh - 28.0);
    let act_h = 20.0;
    let total_bar_w = 198.0;
    let bar_left = (cx - total_bar_w * 0.5).floor();

    // Expressions tab: 2 buttons spanning total_bar_w
    let gap2 = 6.0;
    let w2 = ((total_bar_w - gap2) * 0.5).floor();
    let btn_action_1 = [bar_left, foot_y, w2, act_h];
    let btn_action_2 = [bar_left + w2 + gap2, foot_y, total_bar_w - w2 - gap2, act_h];

    // Emotes tab: 3 buttons spanning total_bar_w
    let gap3 = 5.0;
    let w3 = ((total_bar_w - gap3 * 2.0) / 3.0).floor();
    let btn_emote_stop = [bar_left, foot_y, w3, act_h];
    let btn_emote_loop = [bar_left + w3 + gap3, foot_y, w3, act_h];
    let btn_emote_reload = [
        bar_left + (w3 + gap3) * 2.0,
        foot_y,
        total_bar_w - (w3 + gap3) * 2.0,
        act_h,
    ];

    let pager_w = 22.0;
    let btn_prev_page = [bar_left - pager_w - 6.0, foot_y, pager_w, act_h];
    let btn_next_page = [bar_left + total_bar_w + 6.0, foot_y, pager_w, act_h];

    WheelLayout {
        cx,
        cy,
        inner_r,
        outer_r,
        tab_expr,
        tab_emote,
        btn_action_1,
        btn_action_2,
        btn_emote_stop,
        btn_emote_loop,
        btn_emote_reload,
        btn_prev_page,
        btn_next_page,
    }
}

fn push_annulus_sector(
    tris: &mut Vec<[GuiVertex; 3]>,
    cx: f32,
    cy: f32,
    r0: f32,
    r1: f32,
    a0: f32,
    a1: f32,
    segments: usize,
    inner_argb: u32,
    outer_argb: u32,
) {
    let segs = segments.max(1);
    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let ang0 = a0 + (a1 - a0) * t0;
        let ang1 = a0 + (a1 - a0) * t1;
        let (s0, c0) = ang0.sin_cos();
        let (s1, c1) = ang1.sin_cos();

        let p00 = GuiVertex {
            pos: [cx + c0 * r0, cy + s0 * r0],
            argb: inner_argb,
        };
        let p01 = GuiVertex {
            pos: [cx + c0 * r1, cy + s0 * r1],
            argb: outer_argb,
        };
        let p10 = GuiVertex {
            pos: [cx + c1 * r0, cy + s1 * r0],
            argb: inner_argb,
        };
        let p11 = GuiVertex {
            pos: [cx + c1 * r1, cy + s1 * r1],
            argb: outer_argb,
        };
        tris.push([p00, p01, p11]);
        tris.push([p00, p11, p10]);
    }
}

fn push_filled_disc(
    tris: &mut Vec<[GuiVertex; 3]>,
    cx: f32,
    cy: f32,
    radius: f32,
    segments: usize,
    argb: u32,
) {
    let center = GuiVertex {
        pos: [cx, cy],
        argb,
    };
    let segs = segments.max(8);
    for i in 0..segs {
        let a0 = TAU * (i as f32 / segs as f32);
        let a1 = TAU * ((i + 1) as f32 / segs as f32);
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        tris.push([
            center,
            GuiVertex {
                pos: [cx + c0 * radius, cy + s0 * radius],
                argb,
            },
            GuiVertex {
                pos: [cx + c1 * radius, cy + s1 * radius],
                argb,
            },
        ]);
    }
}

fn rect_contains_padded(rect: [f32; 4], px: f32, py: f32, pad: f32) -> bool {
    px >= rect[0] - pad
        && px <= rect[0] + rect[2] + pad
        && py >= rect[1] - pad
        && py <= rect[1] + rect[3] + pad
}

fn wheel_point_in_controls(layout: &WheelLayout, mx: f32, my: f32) -> bool {
    let tab_bar = [
        layout.tab_expr[0],
        layout.tab_expr[1],
        (layout.tab_emote[0] + layout.tab_emote[2]) - layout.tab_expr[0],
        layout.tab_expr[3],
    ];
    let bottom_bar = [
        layout.btn_prev_page[0],
        layout.btn_prev_page[1],
        (layout.btn_next_page[0] + layout.btn_next_page[2]) - layout.btn_prev_page[0],
        layout.btn_prev_page[3],
    ];
    rect_contains_padded(tab_bar, mx, my, 2.0) || rect_contains_padded(bottom_bar, mx, my, 2.0)
}

fn wheel_sector_from_mouse(layout: &WheelLayout, mx: f32, my: f32) -> Option<usize> {
    if wheel_point_in_controls(layout, mx, my) {
        return None;
    }
    let dx = mx - layout.cx;
    let dy = my - layout.cy;
    let dist = (dx * dx + dy * dy).sqrt();
    if dist < layout.inner_r || dist > layout.outer_r + 8.0 {
        return None;
    }
    let step = TAU / WHEEL_SECTORS as f32;
    // Sector 0 centered at top (-PI/2)
    let mut rel = dy.atan2(dx) + FRAC_PI_2 + step * 0.5;
    rel = rel.rem_euclid(TAU);
    let idx = (rel / step).floor() as usize;
    Some(idx.min(WHEEL_SECTORS - 1))
}

fn render_wheel(draw: &mut dyn DrawContext, mouse: [f32; 2]) {
    let [sw, sh] = draw.size();
    let layout = compute_wheel_layout(sw, sh);
    let [mx, my] = mouse;
    let wheel = render_bridge::ui_wheel_snapshot();

    let (tab, page, total_pages, emote_loop) = {
        let Ok(mut s) = ui_state().lock() else {
            return;
        };
        let count = match s.wheel_tab {
            WheelTab::Expressions => wheel.expressions.len(),
            WheelTab::Emotes => wheel.emotes.len(),
        };
        let pages = count.div_ceil(WHEEL_SECTORS).max(1);
        let page = match s.wheel_tab {
            WheelTab::Expressions => {
                if s.wheel_expr_page >= pages {
                    s.wheel_expr_page = pages - 1;
                }
                s.wheel_expr_page
            }
            WheelTab::Emotes => {
                if s.wheel_emote_page >= pages {
                    s.wheel_emote_page = pages - 1;
                }
                s.wheel_emote_page
            }
        };
        (s.wheel_tab, page, pages, s.wheel_emote_loop)
    };

    let raw_hover = wheel_sector_from_mouse(&layout, mx, my);
    let start_idx = page * WHEEL_SECTORS;
    let hovered_valid = raw_hover.filter(|&sector| {
        let idx = start_idx + sector;
        match tab {
            WheelTab::Expressions => idx < wheel.expressions.len(),
            WheelTab::Emotes => idx < wheel.emotes.len(),
        }
    });

    if let Ok(mut s) = ui_state().lock() {
        s.wheel_hovered_sector = hovered_valid;
    }

    // Subtle dark radial backdrop without hiding the avatar
    draw.fill([0.0, 0.0, sw, sh], 0x28000000);

    // Draw 8 ring sectors + center hub via triangles
    let step = TAU / WHEEL_SECTORS as f32;
    let gap = 0.032;
    let mut tris = Vec::with_capacity(WHEEL_SECTORS * 28 + 32);

    for sector in 0..WHEEL_SECTORS {
        let a_center = -FRAC_PI_2 + step * sector as f32;
        let a0 = a_center - step * 0.5 + gap;
        let a1 = a_center + step * 0.5 - gap;
        let idx = start_idx + sector;
        let has_item = match tab {
            WheelTab::Expressions => idx < wheel.expressions.len(),
            WheelTab::Emotes => idx < wheel.emotes.len(),
        };
        let is_hovered = hovered_valid == Some(sector);
        let is_active = match tab {
            WheelTab::Expressions => wheel
                .expressions
                .get(idx)
                .is_some_and(|e| e.is_manual && e.weight > 0.05),
            WheelTab::Emotes => wheel
                .emotes
                .get(idx)
                .zip(wheel.active_emote_query.as_deref())
                .is_some_and(|(em, active)| em.query == active),
        };

        let r0 = layout.inner_r + 3.0;
        let r1 = if is_hovered {
            layout.outer_r + 5.0
        } else {
            layout.outer_r
        };

        let (inner_col, outer_col) = if !has_item {
            (0x55111622, 0x440D131F)
        } else if is_hovered {
            (0xDD0284C7, 0xEE38BDF8)
        } else if is_active {
            (0xCC1E3A5F, 0xDD0369A1)
        } else {
            (0xBB141C2B, 0xCC1E293B)
        };

        push_annulus_sector(
            &mut tris, layout.cx, layout.cy, r0, r1, a0, a1, 10, inner_col, outer_col,
        );

        // Thin outer highlight rim for hovered or active sectors
        if is_hovered || is_active {
            let rim_col = if is_hovered { 0xFFBAE6FD } else { 0xFF38BDF8 };
            push_annulus_sector(
                &mut tris,
                layout.cx,
                layout.cy,
                r1 - 2.0,
                r1,
                a0,
                a1,
                10,
                rim_col,
                rim_col,
            );
        }
    }

    // Center hub disc
    push_filled_disc(&mut tris, layout.cx, layout.cy, layout.inner_r, 24, 0xDD0F172A);
    push_annulus_sector(
        &mut tris,
        layout.cx,
        layout.cy,
        layout.inner_r - 1.5,
        layout.inner_r,
        0.0,
        TAU,
        24,
        0x8838BDF8,
        0x8838BDF8,
    );
    draw.triangles(&tris);

    // Sector labels
    let label_r = (layout.inner_r + layout.outer_r) * 0.52;
    let max_label_w = 56.0;
    for sector in 0..WHEEL_SECTORS {
        let idx = start_idx + sector;
        let a_center = -FRAC_PI_2 + step * sector as f32;
        let (sa, ca) = a_center.sin_cos();
        let lx = layout.cx + ca * label_r;
        let ly = layout.cy + sa * label_r;
        let is_hovered = hovered_valid == Some(sector);

        match tab {
            WheelTab::Expressions => {
                if let Some(expr) = wheel.expressions.get(idx) {
                    let label = truncate_to_width(draw, &expr.name, max_label_w);
                    let fg = if is_hovered {
                        0xFFFFFFFF
                    } else if expr.is_manual && expr.weight > 0.05 {
                        0xFF7DD3FC
                    } else {
                        0xFFE2E8F0
                    };
                    draw_centered_text(draw, &label, lx, (ly - 5.0).floor(), fg);
                    if expr.is_manual && expr.weight > 0.05 {
                        draw_centered_text(
                            draw,
                            &format!("{:.0}%", expr.weight * 100.0),
                            lx,
                            (ly + 5.0).floor(),
                            0xFFBAE6FD,
                        );
                    }
                }
            }
            WheelTab::Emotes => {
                if let Some(emote) = wheel.emotes.get(idx) {
                    let is_active = wheel
                        .active_emote_query
                        .as_deref()
                        .is_some_and(|active| emote.query == active);
                    let label = truncate_to_width(draw, &emote.label, max_label_w);
                    let fg = if is_hovered {
                        0xFFFFFFFF
                    } else if is_active {
                        0xFF7DD3FC
                    } else {
                        0xFFE2E8F0
                    };
                    draw_centered_text(draw, &label, lx, (ly - 5.0).floor(), fg);
                    draw_centered_text(
                        draw,
                        if is_active { "播放中" } else { &emote.source_tag },
                        lx,
                        (ly + 5.0).floor(),
                        if is_active { 0xFFBAE6FD } else { 0xFF94A3B8 },
                    );
                }
            }
        }
    }

    // Center hub status text
    let (center_top, center_bot) = if let Some(sector) = hovered_valid {
        let idx = start_idx + sector;
        match tab {
            WheelTab::Expressions => {
                let name = wheel
                    .expressions
                    .get(idx)
                    .map(|e| e.name.as_str())
                    .unwrap_or("");
                (
                    truncate_to_width(draw, name, layout.inner_r * 1.8),
                    "放開 V 套用".to_owned(),
                )
            }
            WheelTab::Emotes => {
                let name = wheel
                    .emotes
                    .get(idx)
                    .map(|e| e.label.as_str())
                    .unwrap_or("");
                (
                    truncate_to_width(draw, name, layout.inner_r * 1.8),
                    "放開 V 播放".to_owned(),
                )
            }
        }
    } else {
        let empty = match tab {
            WheelTab::Expressions => wheel.expressions.is_empty(),
            WheelTab::Emotes => wheel.emotes.is_empty(),
        };
        if empty {
            ("無可用項目".to_owned(), "右鍵切分頁".to_owned())
        } else {
            (
                match tab {
                    WheelTab::Expressions => "表情輪盤".to_owned(),
                    WheelTab::Emotes => "動作輪盤".to_owned(),
                },
                "移出選擇".to_owned(),
            )
        }
    };
    draw_centered_text(
        draw,
        &center_top,
        layout.cx,
        (layout.cy - 9.0).floor(),
        0xFFF8FAFC,
    );
    draw_centered_text(
        draw,
        &center_bot,
        layout.cx,
        (layout.cy + 2.0).floor(),
        0xFF94A3B8,
    );

    // Top tab pills
    draw_button(
        draw,
        layout.tab_expr,
        &format!("表情 ({})", wheel.expressions.len()),
        rect_contains(layout.tab_expr, mx, my),
        tab == WheelTab::Expressions,
        true,
    );
    draw_button(
        draw,
        layout.tab_emote,
        &format!("動作 ({})", wheel.emotes.len()),
        rect_contains(layout.tab_emote, mx, my),
        tab == WheelTab::Emotes,
        true,
    );

    // Bottom quick actions + page controls
    match tab {
        WheelTab::Expressions => {
            draw_button(
                draw,
                layout.btn_action_1,
                "重設表情",
                rect_contains(layout.btn_action_1, mx, my),
                false,
                true,
            );
            draw_button(
                draw,
                layout.btn_action_2,
                if wheel.expr_auto {
                    "自動表情:開"
                } else {
                    "自動表情:關"
                },
                rect_contains(layout.btn_action_2, mx, my),
                wheel.expr_auto,
                true,
            );
        }
        WheelTab::Emotes => {
            draw_button(
                draw,
                layout.btn_emote_stop,
                if wheel.emote_playing {
                    "停止 ●"
                } else {
                    "停止動作"
                },
                rect_contains(layout.btn_emote_stop, mx, my),
                wheel.emote_playing,
                true,
            );
            draw_button(
                draw,
                layout.btn_emote_loop,
                if emote_loop { "循環:開" } else { "單次播放" },
                rect_contains(layout.btn_emote_loop, mx, my),
                emote_loop,
                true,
            );
            draw_button(
                draw,
                layout.btn_emote_reload,
                "重載動作",
                rect_contains(layout.btn_emote_reload, mx, my),
                false,
                true,
            );
        }
    }

    if total_pages > 1 {
        draw_button(
            draw,
            layout.btn_prev_page,
            "<",
            rect_contains(layout.btn_prev_page, mx, my),
            false,
            page > 0,
        );
        draw_button(
            draw,
            layout.btn_next_page,
            ">",
            rect_contains(layout.btn_next_page, mx, my),
            false,
            page + 1 < total_pages,
        );
        draw_centered_text(
            draw,
            &format!("滾輪翻頁 {}/{}  |  右鍵切換分頁", page + 1, total_pages),
            layout.cx,
            layout.btn_action_1[1] + 24.0,
            0xFFCBD5E1,
        );
    } else {
        draw_centered_text(
            draw,
            "放開 V 套用  |  右鍵切換分頁  |  Esc 取消",
            layout.cx,
            layout.btn_action_1[1] + 24.0,
            0xFFCBD5E1,
        );
    }
}

fn trigger_wheel_sector(
    host: &dyn ClientHost,
    wheel: &UiWheelSnapshot,
    tab: WheelTab,
    expr_page: usize,
    emote_page: usize,
    emote_loop: bool,
    sector: usize,
) {
    match tab {
        WheelTab::Expressions => {
            let idx = expr_page * WHEEL_SECTORS + sector;
            let Some(expr) = wheel.expressions.get(idx) else {
                return;
            };
            let was_active = expr.is_manual && expr.weight > 0.5;
            let _ = render_bridge::reset_expressions();
            if was_active {
                let _ = host.add_toast(
                    ModToast::new(Text::literal(format!("取消表情: {}", expr.name)))
                        .description(Text::literal("已恢復自動表情"))
                        .token("vrm_wheel"),
                );
            } else {
                match render_bridge::set_expression(&expr.name, 1.0, None) {
                    Ok(msg) => {
                        let _ = host.add_toast(
                            ModToast::new(Text::literal(format!("表情: {}", expr.name)))
                                .description(Text::literal(msg))
                                .token("vrm_wheel"),
                        );
                    }
                    Err(err) => {
                        let _ = host.add_toast(
                            ModToast::new(Text::literal("設定表情失敗"))
                                .description(Text::literal(err))
                                .token("vrm_wheel"),
                        );
                    }
                }
            }
        }
        WheelTab::Emotes => {
            let idx = emote_page * WHEEL_SECTORS + sector;
            let Some(emote) = wheel.emotes.get(idx) else {
                return;
            };
            match render_bridge::play_emote(&emote.query, emote_loop, 1.0) {
                Ok(msg) => {
                    let mode_tag = if emote_loop { "循環" } else { "單次" };
                    let _ = host.add_toast(
                        ModToast::new(Text::literal(format!(
                            "播放動作 ({mode_tag}): {}",
                            emote.label
                        )))
                        .description(Text::literal(msg))
                        .token("vrm_wheel"),
                    );
                }
                Err(err) => {
                    let _ = host.add_toast(
                        ModToast::new(Text::literal("播放動作失敗"))
                            .description(Text::literal(err))
                            .token("vrm_wheel"),
                    );
                }
            }
        }
    }
}

fn handle_wheel_click(
    host: &dyn ClientHost,
    sw: f32,
    sh: f32,
    mx: f32,
    my: f32,
    button: i32,
) -> Flow {
    // Right-click toggles between Expressions and Emotes tabs
    if button == 1 {
        if let Ok(mut s) = ui_state().lock() {
            s.wheel_tab = match s.wheel_tab {
                WheelTab::Expressions => WheelTab::Emotes,
                WheelTab::Emotes => WheelTab::Expressions,
            };
            s.wheel_hovered_sector = None;
        }
        return Flow::Cancel;
    }
    if button != 0 {
        return Flow::Continue;
    }

    let layout = compute_wheel_layout(sw, sh);
    let wheel = render_bridge::ui_wheel_snapshot();

    if rect_contains(layout.tab_expr, mx, my) {
        if let Ok(mut s) = ui_state().lock() {
            s.wheel_tab = WheelTab::Expressions;
            s.wheel_hovered_sector = None;
        }
        return Flow::Cancel;
    }
    if rect_contains(layout.tab_emote, mx, my) {
        if let Ok(mut s) = ui_state().lock() {
            s.wheel_tab = WheelTab::Emotes;
            s.wheel_hovered_sector = None;
        }
        return Flow::Cancel;
    }

    let (tab, expr_page, emote_page, emote_loop, total_pages) = {
        let Ok(s) = ui_state().lock() else {
            return Flow::Continue;
        };
        let count = match s.wheel_tab {
            WheelTab::Expressions => wheel.expressions.len(),
            WheelTab::Emotes => wheel.emotes.len(),
        };
        (
            s.wheel_tab,
            s.wheel_expr_page,
            s.wheel_emote_page,
            s.wheel_emote_loop,
            count.div_ceil(WHEEL_SECTORS).max(1),
        )
    };

    if total_pages > 1 && rect_contains(layout.btn_prev_page, mx, my) {
        if let Ok(mut s) = ui_state().lock() {
            let p = match s.wheel_tab {
                WheelTab::Expressions => &mut s.wheel_expr_page,
                WheelTab::Emotes => &mut s.wheel_emote_page,
            };
            if *p > 0 {
                *p -= 1;
            }
        }
        return Flow::Cancel;
    }
    if total_pages > 1 && rect_contains(layout.btn_next_page, mx, my) {
        if let Ok(mut s) = ui_state().lock() {
            let p = match s.wheel_tab {
                WheelTab::Expressions => &mut s.wheel_expr_page,
                WheelTab::Emotes => &mut s.wheel_emote_page,
            };
            if *p + 1 < total_pages {
                *p += 1;
            }
        }
        return Flow::Cancel;
    }

    match tab {
        WheelTab::Expressions => {
            if rect_contains(layout.btn_action_1, mx, my) {
                let msg = render_bridge::reset_expressions();
                let _ = host.add_toast(
                    ModToast::new(Text::literal("已重設表情"))
                        .description(Text::literal(msg))
                        .token("vrm_wheel"),
                );
                return Flow::Cancel;
            }
            if rect_contains(layout.btn_action_2, mx, my) {
                let next = !wheel.expr_auto;
                let msg = render_bridge::set_expression_auto(next);
                let _ = host.add_toast(
                    ModToast::new(Text::literal(msg)).token("vrm_wheel"),
                );
                return Flow::Cancel;
            }
        }
        WheelTab::Emotes => {
            if rect_contains(layout.btn_emote_stop, mx, my) {
                let msg = render_bridge::stop_emote();
                let _ = host.add_toast(
                    ModToast::new(Text::literal(msg)).token("vrm_wheel"),
                );
                return Flow::Cancel;
            }
            if rect_contains(layout.btn_emote_loop, mx, my) {
                let next_loop = if let Ok(mut s) = ui_state().lock() {
                    s.wheel_emote_loop = !s.wheel_emote_loop;
                    s.wheel_emote_loop
                } else {
                    !emote_loop
                };
                let _ = host.add_toast(
                    ModToast::new(Text::literal(if next_loop {
                        "動作播放模式: 循環播放"
                    } else {
                        "動作播放模式: 單次播放"
                    }))
                    .token("vrm_wheel"),
                );
                return Flow::Cancel;
            }
            if rect_contains(layout.btn_emote_reload, mx, my) {
                let msg = render_bridge::reload_animations();
                let _ = host.add_toast(
                    ModToast::new(Text::literal("動作庫已重載"))
                        .description(Text::literal(msg))
                        .token("vrm_wheel"),
                );
                return Flow::Cancel;
            }
        }
    }

    // Direct left-click on a sector triggers immediately without closing the wheel
    if let Some(sector) = wheel_sector_from_mouse(&layout, mx, my) {
        trigger_wheel_sector(
            host,
            &wheel,
            tab,
            expr_page,
            emote_page,
            emote_loop,
            sector,
        );
        return Flow::Cancel;
    }

    Flow::Continue
}

fn handle_wheel_scroll(delta_y: f64) -> Flow {
    if delta_y.abs() < 1e-4 {
        return Flow::Continue;
    }
    let wheel = render_bridge::ui_wheel_snapshot();
    if let Ok(mut s) = ui_state().lock() {
        let count = match s.wheel_tab {
            WheelTab::Expressions => wheel.expressions.len(),
            WheelTab::Emotes => wheel.emotes.len(),
        };
        let total_pages = count.div_ceil(WHEEL_SECTORS).max(1);
        let p = match s.wheel_tab {
            WheelTab::Expressions => &mut s.wheel_expr_page,
            WheelTab::Emotes => &mut s.wheel_emote_page,
        };
        if delta_y < 0.0 && *p + 1 < total_pages {
            *p += 1;
        } else if delta_y > 0.0 && *p > 0 {
            *p -= 1;
        }
    }
    Flow::Cancel
}

// ---------------------------------------------------------------------------
// Public entry points called by Hooks in src/lib.rs
// ---------------------------------------------------------------------------

pub fn on_screen_render_post(host: &dyn ClientHost, event: &mut ScreenRenderPostEvent<'_>) {
    if host.mod_screen() != Some(MOD_ID) {
        return;
    }
    match active_mode() {
        ScreenMode::Menu => render_menu(event.draw, event.screen.mouse),
        ScreenMode::Wheel => render_wheel(event.draw, event.screen.mouse),
    }
}

pub fn on_screen_mouse_pressed(
    host: &dyn ClientHost,
    event: &mut ScreenMouseButtonPressedPreEvent<'_>,
) -> Flow {
    if host.mod_screen() != Some(MOD_ID) {
        return Flow::Continue;
    }
    let [_, _, sw, sh] = event.screen.rect;
    let [mx, my] = event.screen.mouse;
    match active_mode() {
        ScreenMode::Menu => handle_menu_click(host, sw, sh, mx, my, event.button),
        ScreenMode::Wheel => handle_wheel_click(host, sw, sh, mx, my, event.button),
    }
}

pub fn on_screen_mouse_scrolled(
    host: &dyn ClientHost,
    event: &mut ScreenMouseScrolledPreEvent<'_>,
) -> Flow {
    if host.mod_screen() != Some(MOD_ID) {
        return Flow::Continue;
    }
    match active_mode() {
        ScreenMode::Menu => handle_menu_scroll(event.scroll[1]),
        ScreenMode::Wheel => handle_wheel_scroll(event.scroll[1]),
    }
}

#[allow(dead_code)]
const _PI_USED: f32 = PI;
