//! Horizon VRM Avatar — Standalone Native Mod (Client-Side).
//!
//! Renders VRM 0.x / 1.0 (`.vrm` / `.glb`) 3D character models in-world via
//! `horizon_mod_render::render::world_drawn` with GPU vertex skinning and
//! CPU Verlet SpringBone physics (skirt, hair, ribbons).

pub mod anim;
pub mod avatar_pack;
pub mod expression;
pub mod file_import;
pub mod gltf_anim;
pub mod hand_pose;
pub mod i18n;
pub mod json;
pub mod look_at;
pub mod math;
pub mod render_bridge;
pub mod spring_bone;
pub mod starter_pack;
pub mod ui;
pub mod vrm;

use mod_api::{
    ClientHost, ClientSetupEvent, ClientTickPreEvent, Command, CommandEvent, Flow, Hand, Hooks,
    HumanoidPart, InputKeyEvent, ItemDisplayContext, KeyAction, KeyConflictContext,
    KeyRegistration, MainHand, ModToast, RegisterClientCommandsEvent, Registrar,
    RegistrationContext, RenderPlayerPreEvent, ScreenFilesDroppedEvent,
    ScreenMouseButtonPressedPreEvent, ScreenMouseScrolledPreEvent, ScreenRenderPostEvent,
    SetPlayerPoseEvent, Text, UseAnimation,
};
use anim::ItemUseKind;
use math::{Quat, Vec3};
use render_bridge::{FramePlayerState, VanillaPoseSnapshot};

pub const MOD_ID: &str = "horizon_vrm_avatar";
pub const KEY_MENU_ID: &str = "open_menu";
pub const KEY_WHEEL_ID: &str = "radial_wheel";

fn matches_registered_key(
    host: &dyn ClientHost,
    key_id: &str,
    event_key: &str,
    event_mods: u32,
    require_mods: bool,
) -> bool {
    let Some((bound_key, bound_mods)) = host.mod_key(MOD_ID, key_id) else {
        return false;
    };
    if bound_key != event_key {
        return false;
    }
    if require_mods {
        const MOD_MASK: u32 = 0xF; // Shift | Ctrl | Alt | Super (ignore CapsLock/NumLock)
        (event_mods & MOD_MASK) == (bound_mods.bits & MOD_MASK)
    } else {
        true
    }
}

fn map_use_animation(anim: UseAnimation, blocking: bool) -> ItemUseKind {
    match anim {
        UseAnimation::None => {
            if blocking {
                ItemUseKind::Block
            } else {
                ItemUseKind::None
            }
        }
        UseAnimation::Eat => ItemUseKind::Eat,
        UseAnimation::Drink => ItemUseKind::Drink,
        UseAnimation::Block => ItemUseKind::Block,
        UseAnimation::Bow => ItemUseKind::Bow,
        UseAnimation::Crossbow => ItemUseKind::Crossbow,
        UseAnimation::Trident => ItemUseKind::Trident,
        UseAnimation::Spyglass => ItemUseKind::Spyglass,
        _ => ItemUseKind::Other,
    }
}

fn bed_facing_to_sleep_yaw(facing: &str) -> Option<f32> {
    // Bed `facing` points from foot -> pillow (head). Lying back pitches head opposite to entity yaw,
    // so entity yaw points toward the foot of the bed (opposite of `facing`).
    match facing {
        "north" => Some(0.0),
        "south" => Some(180.0),
        "east" => Some(90.0),
        "west" => Some(270.0),
        _ => None,
    }
}

fn extract_facing_from_state_string(state_str: &str) -> Option<&str> {
    let props = state_str.split_once('[')?.1.strip_suffix(']')?;
    for pair in props.split(',') {
        if let Some((k, v)) = pair.split_once('=')
            && k.trim() == "facing"
        {
            return Some(v.trim());
        }
    }
    None
}

fn quat_to_axis_angle_deg(q: Quat) -> Option<([f32; 3], f32)> {
    let q = q.normalize();
    let q = if q.w < 0.0 {
        Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w)
    } else {
        q
    };
    let sin_half = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    if sin_half < 1e-5 {
        return None;
    }
    let angle_rad = 2.0 * sin_half.atan2(q.w);
    let inv = 1.0 / sin_half;
    Some(([q.x * inv, q.y * inv, q.z * inv], angle_rad.to_degrees()))
}

#[derive(Default)]
pub struct VrmAvatarMod;

#[mod_api::horizon_mod]
impl Hooks for VrmAvatarMod {
    fn register(&self, r: &mut dyn Registrar, _cx: &RegistrationContext) {
        r.register_key_mapping(
            KeyRegistration::new(KEY_MENU_ID, "key.keyboard.y")
                .label(i18n::tr(
                    "VRM Avatar Menu",
                    "VRM 角色選單",
                    "VRM 角色菜单",
                    "VRM アバターメニュー",
                ))
                .category("VRM Avatar")
                .context(KeyConflictContext::InGame),
        );
        r.register_key_mapping(
            KeyRegistration::new(KEY_WHEEL_ID, "key.keyboard.v")
                .label(i18n::tr(
                    "VRM Expression/Emote Wheel (Hold)",
                    "VRM 表情/動作輪盤 (長按)",
                    "VRM 表情/动作轮盘 (长按)",
                    "VRM 表情/エモートホイール (長押し)",
                ))
                .category("VRM Avatar")
                .context(KeyConflictContext::InGame),
        );
    }

    fn client_setup(&self, _host: &mut dyn ClientHost, _event: &mut ClientSetupEvent) {
        render_bridge::init();
    }

    fn client_tick_pre(&self, host: &mut dyn ClientHost, _event: &mut ClientTickPreEvent) {
        ui::poll_starter_pack_completion(host);
        ui::sync_pending_previews_if_dirty(host);
    }

    fn register_client_commands(
        &self,
        _host: &mut dyn ClientHost,
        event: &mut RegisterClientCommandsEvent<'_>,
    ) {
        event.commands.push(Command::new("vrm"));
        event.commands.push(Command::new("vrm list"));
        event.commands.push(Command::new("vrm info"));
        event.commands.push(Command::new("vrm toggle"));
        event.commands.push(Command::new("vrm physics"));
        event.commands.push(Command::new("vrm items"));
        event.commands.push(Command::new("vrm reload"));
        event.commands.push(Command::new("vrm open"));
        event.commands.push(Command::new("vrm lang"));
        event.commands.push(Command::new("vrm lang <lang:word>"));
        event.commands.push(Command::new("vrm anim"));
        event.commands.push(Command::new("vrm anim list"));
        event.commands.push(Command::new("vrm anim status"));
        event.commands.push(Command::new("vrm anim toggle"));
        event.commands.push(Command::new("vrm anim reload"));
        event.commands.push(Command::new("vrm anim stop"));
        event.commands.push(Command::new("vrm anim play <query:word>"));
        event.commands.push(Command::new("vrm anim play <query:word> <arg2:word>"));
        event.commands.push(Command::new(
            "vrm anim play <query:word> <mode:word> <speed:word>",
        ));
        event.commands.push(Command::new("vrm anim bind <state:word> <target:greedy>"));
        event.commands.push(Command::new("vrm anim pack"));
        event.commands.push(Command::new("vrm anim pack <name:greedy>"));
        event.commands.push(Command::new("vrm expr"));
        event.commands.push(Command::new("vrm expr list"));
        event.commands.push(Command::new("vrm expr reset"));
        event.commands.push(Command::new("vrm expr auto <state:word>"));
        event.commands.push(Command::new("vrm expr <name:word>"));
        event.commands.push(Command::new("vrm expr <name:word> <weight:word>"));
        event.commands.push(Command::new(
            "vrm expr <name:word> <weight:word> <duration:word>",
        ));
        event.commands.push(Command::new("vrm scale <value:word>"));
        event.commands.push(Command::new("vrm headscale <value:word>"));
        event.commands.push(Command::new("vrm spring"));
        event.commands.push(Command::new("vrm spring reset"));
        event.commands.push(Command::new("vrm spring <param:word> <value:word>"));
        event.commands.push(Command::new("vrm load <file:greedy>"));
    }

    fn command(&self, host: &mut dyn ClientHost, event: &mut CommandEvent<'_>) -> Flow {
        let cmd = event.command.trim();
        let rest = if cmd == "vrm" {
            ""
        } else if let Some(after) = cmd.strip_prefix("vrm ") {
            after.trim()
        } else {
            return Flow::Continue;
        };

        if rest.is_empty() || rest == "info" {
            for line in render_bridge::info_lines() {
                let _ = host.chat_line(Text::literal(line));
            }
            return Flow::Cancel;
        }

        let (sub, arg) = match rest.split_once(' ') {
            Some((s, a)) => (s.trim(), a.trim()),
            None => (rest, ""),
        };

        match sub {
            "list" => {
                for line in render_bridge::list_models() {
                    let _ = host.chat_line(Text::literal(format!("§b[VRM] §f{line}")));
                }
            }
            "toggle" => {
                let on = render_bridge::toggle_enabled();
                let msg = if on {
                    i18n::tr(
                        "§a[VRM] 3D avatar rendering enabled (press F5 for third-person view)",
                        "§a[VRM] 已開啟 3D 角色渲染 (按 F5 切換第三人稱查看)",
                        "§a[VRM] 已开启 3D 角色渲染 (按 F5 切换第三人称查看)",
                        "§a[VRM] 3Dアバター描画を有効化 (F5で三人称視点に切替)",
                    )
                } else {
                    i18n::tr(
                        "§e[VRM] 3D avatar rendering disabled (restored vanilla player)",
                        "§e[VRM] 已關閉 3D 角色渲染 (恢復原版史蒂夫)",
                        "§e[VRM] 已关闭 3D 角色渲染 (恢复原版史蒂夫)",
                        "§e[VRM] 3Dアバター描画を無効化 (バニラモデルに戻しました)",
                    )
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
            }
            "physics" => {
                let on = render_bridge::toggle_physics();
                let msg = if on {
                    i18n::tr(
                        "§a[VRM] SpringBone physics enabled",
                        "§a[VRM] 已開啟 SpringBone 物理擺動",
                        "§a[VRM] 已开启 SpringBone 物理摆动",
                        "§a[VRM] SpringBone 物理演算を有効化",
                    )
                } else {
                    i18n::tr(
                        "§e[VRM] SpringBone physics disabled",
                        "§e[VRM] 已關閉 SpringBone 物理擺動",
                        "§e[VRM] 已关闭 SpringBone 物理摆动",
                        "§e[VRM] SpringBone 物理演算を無効化",
                    )
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
            }
            "items" => {
                let on = render_bridge::toggle_items();
                let msg = if on {
                    i18n::tr(
                        "§a[VRM] Third-person VRM hand 3D held items enabled",
                        "§a[VRM] 已開啟第三人稱 VRM 手骨 3D 手持物品顯示",
                        "§a[VRM] 已开启第三人称 VRM 手骨 3D 手持物品显示",
                        "§a[VRM] 三人称 VRM 手ボーン 3D 手持ちアイテム表示を有効化",
                    )
                } else {
                    i18n::tr(
                        "§e[VRM] Third-person held items hidden (bare-hand mode)",
                        "§e[VRM] 已關閉第三人稱手持物品顯示 (純空手模式)",
                        "§e[VRM] 已关闭第三人称手持物品显示 (纯空手模式)",
                        "§e[VRM] 三人称の手持ちアイテム表示を無効化 (素手モード)",
                    )
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
            }
            "reload" => match render_bridge::reload_model() {
                Ok(msg) => {
                    let _ = host.chat_line(Text::literal(format!("§a[VRM] {msg}")));
                }
                Err(err) => {
                    let prefix = i18n::tr(
                        "§c[VRM] Reload failed",
                        "§c[VRM] 重載失敗",
                        "§c[VRM] 重载失败",
                        "§c[VRM] 再読込に失敗",
                    );
                    let _ = host.chat_line(Text::literal(format!("{prefix}: {err}")));
                }
            },
            "open" => match render_bridge::open_avatar_dir() {
                Ok(()) => {
                    let dir = render_bridge::avatar_dir_path();
                    let prefix = i18n::tr(
                        "§a[VRM] Opened avatar folder",
                        "§a[VRM] 已開啟角色資料夾",
                        "§a[VRM] 已打开角色文件夹",
                        "§a[VRM] アバターフォルダを開きました",
                    );
                    let _ = host.chat_line_tagged(
                        "vrm_status",
                        Text::literal(format!("{prefix}: {}", dir.display())),
                    );
                }
                Err(err) => {
                    let _ = host.chat_line(Text::literal(format!("§c[VRM] {err}")));
                }
            },
            "lang" => {
                if arg.is_empty() {
                    let cur = i18n::current_lang();
                    let msg = match cur {
                        i18n::Lang::En => format!(
                            "§b[VRM] Current language: §f{} ({}) §7| Usage: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                            cur.display_name(),
                            cur.code()
                        ),
                        i18n::Lang::ZhTw => format!(
                            "§b[VRM] 目前語言: §f{} ({}) §7| 用法: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                            cur.display_name(),
                            cur.code()
                        ),
                        i18n::Lang::ZhCn => format!(
                            "§b[VRM] 当前语言: §f{} ({}) §7| 用法: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                            cur.display_name(),
                            cur.code()
                        ),
                        i18n::Lang::Ja => format!(
                            "§b[VRM] 現在の言語: §f{} ({}) §7| 使い方: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                            cur.display_name(),
                            cur.code()
                        ),
                    };
                    let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
                } else if arg.eq_ignore_ascii_case("auto") {
                    let detected = i18n::set_lang_auto();
                    let msg = match detected {
                        i18n::Lang::En => format!(
                            "§a[VRM] Language set to auto (detected: {} [{}])",
                            detected.display_name(),
                            detected.code()
                        ),
                        i18n::Lang::ZhTw => format!(
                            "§a[VRM] 已恢復自動偵測語言 (目前: {} [{}])",
                            detected.display_name(),
                            detected.code()
                        ),
                        i18n::Lang::ZhCn => format!(
                            "§a[VRM] 已恢复自动检测语言 (当前: {} [{}])",
                            detected.display_name(),
                            detected.code()
                        ),
                        i18n::Lang::Ja => format!(
                            "§a[VRM] 言語を自動検出に戻しました (現在: {} [{}])",
                            detected.display_name(),
                            detected.code()
                        ),
                    };
                    let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
                } else if let Some(lang) = i18n::Lang::from_code(arg) {
                    i18n::set_lang(lang);
                    let msg = match lang {
                        i18n::Lang::En => format!(
                            "§a[VRM] Language switched to {} ({})",
                            lang.display_name(),
                            lang.code()
                        ),
                        i18n::Lang::ZhTw => format!(
                            "§a[VRM] 已切換語言為 {} ({})",
                            lang.display_name(),
                            lang.code()
                        ),
                        i18n::Lang::ZhCn => format!(
                            "§a[VRM] 已切换语言为 {} ({})",
                            lang.display_name(),
                            lang.code()
                        ),
                        i18n::Lang::Ja => format!(
                            "§a[VRM] 言語を {} ({}) に切り替えました",
                            lang.display_name(),
                            lang.code()
                        ),
                    };
                    let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
                } else {
                    let msg = i18n::tr(
                        "§e[VRM] Usage: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                        "§e[VRM] 用法: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                        "§e[VRM] 用法: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                        "§e[VRM] 使い方: /vrm lang <en|zh_tw|zh_cn|ja|auto>",
                    );
                    let _ = host.chat_line(Text::literal(msg));
                }
            }
            "anim" => {
                let (anim_sub, anim_rest) = match arg.split_once(' ') {
                    Some((s, r)) => (s.trim(), r.trim()),
                    None => (arg.trim(), ""),
                };
                match anim_sub.to_ascii_lowercase().as_str() {
                    "" | "list" => {
                        for line in render_bridge::anim_info_lines() {
                            let _ = host.chat_line(Text::literal(line));
                        }
                    }
                    "status" => {
                        for line in render_bridge::anim_status_lines() {
                            let _ = host.chat_line(Text::literal(line));
                        }
                    }
                    "toggle" => {
                        let on = render_bridge::toggle_anim();
                        let msg = if on {
                            i18n::tr(
                                "§a[VRM] glTF/VRMA keyframe animation enabled (falls back to procedural when unbound)",
                                "§a[VRM] 已開啟 glTF/VRMA 關鍵幀動畫 (無動畫時自動退回程序姿勢)",
                                "§a[VRM] 已开启 glTF/VRMA 关键帧动画 (无动画时自动退回程序姿势)",
                                "§a[VRM] glTF/VRMA キーフレーム動作を有効化 (未割当時は自動プロシージャル)",
                            )
                        } else {
                            i18n::tr(
                                "§e[VRM] glTF/VRMA keyframe animation disabled (procedural pose only)",
                                "§e[VRM] 已關閉 glTF/VRMA 關鍵幀動畫 (強制使用程序姿勢)",
                                "§e[VRM] 已关闭 glTF/VRMA 关键帧动画 (强制使用程序姿势)",
                                "§e[VRM] glTF/VRMA キーフレーム動作を無効化 (プロシージャル姿勢のみ)",
                            )
                        };
                        let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
                    }
                    "reload" => {
                        let msg = render_bridge::reload_animations();
                        let _ = host.chat_line(Text::literal(format!("§a[VRM] {msg}")));
                    }
                    "stop" => {
                        let msg = render_bridge::stop_emote();
                        let _ = host.chat_line_tagged(
                            "vrm_status",
                            Text::literal(format!("§b[VRM] {msg}")),
                        );
                    }
                    "play" => {
                        let tokens: Vec<&str> = anim_rest.split_whitespace().collect();
                        if tokens.is_empty() {
                            let _ = host.chat_line(Text::literal(i18n::tr(
                                "§e[VRM] Usage: /vrm anim play <query> [loop|once] [speed]",
                                "§e[VRM] 用法: /vrm anim play <檔名關鍵字> [loop|once] [速度]",
                                "§e[VRM] 用法: /vrm anim play <文件名关键字> [loop|once] [速度]",
                                "§e[VRM] 使い方: /vrm anim play <キーワード> [loop|once] [速度]",
                            )));
                        } else {
                            let mut looping = true;
                            let mut speed = 1.0f32;
                            let mut end = tokens.len();
                            if end >= 2
                                && let Ok(v) = tokens[end - 1].parse::<f32>()
                            {
                                speed = v;
                                end -= 1;
                            }
                            if end >= 2 {
                                match tokens[end - 1].to_ascii_lowercase().as_str() {
                                    "loop" => {
                                        looping = true;
                                        end -= 1;
                                    }
                                    "once" => {
                                        looping = false;
                                        end -= 1;
                                    }
                                    _ => {}
                                }
                            }
                            let query = tokens[..end].join(" ");
                            match render_bridge::play_emote(&query, looping, speed) {
                                Ok(msg) => {
                                    let _ = host.chat_line_tagged(
                                        "vrm_status",
                                        Text::literal(format!("§a[VRM] {msg}")),
                                    );
                                }
                                Err(err) => {
                                    let _ =
                                        host.chat_line(Text::literal(format!("§c[VRM] {err}")));
                                }
                            }
                        }
                    }
                    "bind" => {
                        if let Some((state_str, target)) = anim_rest.split_once(' ') {
                            match render_bridge::bind_anim_state(state_str.trim(), target.trim()) {
                                Ok(msg) => {
                                    let _ = host.chat_line_tagged(
                                        "vrm_status",
                                        Text::literal(format!("§a[VRM] {msg}")),
                                    );
                                }
                                Err(err) => {
                                    let _ =
                                        host.chat_line(Text::literal(format!("§c[VRM] {err}")));
                                }
                            }
                        } else {
                            let _ = host.chat_line(Text::literal(i18n::tr(
                                "§e[VRM] Usage: /vrm anim bind <state> <query|procedural>",
                                "§e[VRM] 用法: /vrm anim bind <狀態名> <檔名關鍵字|procedural>",
                                "§e[VRM] 用法: /vrm anim bind <状态名> <文件名关键字|procedural>",
                                "§e[VRM] 使い方: /vrm anim bind <状態名> <キーワード|procedural>",
                            )));
                        }
                    }
                    "pack" => match render_bridge::anim_pack_command(anim_rest) {
                        Ok(lines) => {
                            for line in lines {
                                let _ = host.chat_line(Text::literal(line));
                            }
                        }
                        Err(err) => {
                            let _ = host.chat_line(Text::literal(format!("§c[VRM] {err}")));
                        }
                    },
                    _ => {
                        let _ = host.chat_line(Text::literal(i18n::tr(
                            "§e[VRM] Usage: /vrm anim [list|status|play|stop|bind|pack|toggle|reload]",
                            "§e[VRM] 用法: /vrm anim [list|status|play|stop|bind|pack|toggle|reload]",
                            "§e[VRM] 用法: /vrm anim [list|status|play|stop|bind|pack|toggle|reload]",
                            "§e[VRM] 使い方: /vrm anim [list|status|play|stop|bind|pack|toggle|reload]",
                        )));
                    }
                }
            }
            "expr" => {
                if arg.is_empty() || arg.eq_ignore_ascii_case("list") {
                    for line in render_bridge::list_expressions() {
                        let _ = host.chat_line(Text::literal(line));
                    }
                } else if arg.eq_ignore_ascii_case("reset") {
                    let msg = render_bridge::reset_expressions();
                    let _ = host.chat_line_tagged("vrm_status", Text::literal(format!("§a[VRM] {msg}")));
                } else if arg.eq_ignore_ascii_case("auto") {
                    let msg = render_bridge::expression_auto_status();
                    let _ = host.chat_line_tagged("vrm_status", Text::literal(format!("§b[VRM] {msg}")));
                } else if let Some((first, rest)) = arg.split_once(' ').filter(|(f, _)| f.eq_ignore_ascii_case("auto")) {
                    let _ = first;
                    let state_str = rest.trim().to_ascii_lowercase();
                    let msg = match state_str.as_str() {
                        "on" | "true" | "1" => format!("§a[VRM] {}", render_bridge::set_expression_auto(true)),
                        "off" | "false" | "0" => format!("§e[VRM] {}", render_bridge::set_expression_auto(false)),
                        _ => i18n::tr(
                            "§e[VRM] Usage: /vrm expr auto <on|off>",
                            "§e[VRM] 用法: /vrm expr auto <on|off>",
                            "§e[VRM] 用法: /vrm expr auto <on|off>",
                            "§e[VRM] 使い方: /vrm expr auto <on|off>",
                        )
                        .to_owned(),
                    };
                    let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
                } else {
                    let tokens: Vec<&str> = arg.split_whitespace().collect();
                    let (name, weight, duration) = if tokens.len() >= 3 {
                        if let (Ok(w), Ok(d)) = (
                            tokens[tokens.len() - 2].parse::<f32>(),
                            tokens[tokens.len() - 1].parse::<f32>(),
                        ) {
                            (tokens[..tokens.len() - 2].join(" "), w, Some(d))
                        } else if let Ok(w) = tokens[tokens.len() - 1].parse::<f32>() {
                            (tokens[..tokens.len() - 1].join(" "), w, None)
                        } else {
                            (arg.to_owned(), 1.0, None)
                        }
                    } else if tokens.len() == 2 {
                        if let Ok(w) = tokens[1].parse::<f32>() {
                            (tokens[0].to_owned(), w, None)
                        } else {
                            (arg.to_owned(), 1.0, None)
                        }
                    } else {
                        (arg.to_owned(), 1.0, None)
                    };
                    match render_bridge::set_expression(&name, weight, duration) {
                        Ok(msg) => {
                            let _ = host.chat_line_tagged(
                                "vrm_status",
                                Text::literal(format!("§a[VRM] {msg}")),
                            );
                        }
                        Err(err) => {
                            let _ = host.chat_line(Text::literal(format!("§c[VRM] {err}")));
                        }
                    }
                }
            }
            "scale" => {
                let msg = if arg.eq_ignore_ascii_case("auto") {
                    render_bridge::reset_scale()
                } else if let Ok(v) = arg.parse::<f32>() {
                    render_bridge::set_scale(v)
                } else {
                    i18n::tr(
                        "Enter a valid number, e.g. /vrm scale 1.0 or /vrm scale auto",
                        "請輸入有效數字，例如 /vrm scale 1.0 或 /vrm scale auto",
                        "请输入有效数字，例如 /vrm scale 1.0 或 /vrm scale auto",
                        "有効な数値を入力してください (例: /vrm scale 1.0 または /vrm scale auto)",
                    )
                    .to_owned()
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(format!("§b[VRM] {msg}")));
            }
            "headscale" => {
                let msg = if arg.eq_ignore_ascii_case("reset") || arg.eq_ignore_ascii_case("auto") {
                    render_bridge::reset_head_scale()
                } else if let Ok(v) = arg.parse::<f32>() {
                    render_bridge::set_head_scale(v)
                } else {
                    i18n::tr(
                        "Enter a valid number, e.g. /vrm headscale 1.2 or /vrm headscale reset",
                        "請輸入有效數字，例如 /vrm headscale 1.2 或 /vrm headscale reset",
                        "请输入有效数字，例如 /vrm headscale 1.2 或 /vrm headscale reset",
                        "有効な数値を入力してください (例: /vrm headscale 1.2 または /vrm headscale reset)",
                    )
                    .to_owned()
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(format!("§b[VRM] {msg}")));
            }
            "spring" => {
                let msg = if arg.is_empty() {
                    render_bridge::spring_status()
                } else if arg.eq_ignore_ascii_case("reset") {
                    render_bridge::reset_spring_config()
                } else if let Some((param, val_str)) = arg.split_once(' ') {
                    if let Ok(v) = val_str.trim().parse::<f32>() {
                        render_bridge::set_spring_param(param.trim(), v)
                    } else {
                        i18n::tr(
                            "Enter a valid number, e.g. /vrm spring stiffness 0.8",
                            "請輸入有效數字，例如 /vrm spring stiffness 0.8",
                            "请输入有效数字，例如 /vrm spring stiffness 0.8",
                            "有効な数値を入力してください (例: /vrm spring stiffness 0.8)",
                        )
                        .to_owned()
                    }
                } else {
                    i18n::tr(
                        "Usage: /vrm spring stiffness|drag|gravity|wind <0.0~3.0> or /vrm spring reset",
                        "用法: /vrm spring stiffness|drag|gravity|wind <0.0~3.0> 或 /vrm spring reset",
                        "用法: /vrm spring stiffness|drag|gravity|wind <0.0~3.0> 或 /vrm spring reset",
                        "使い方: /vrm spring stiffness|drag|gravity|wind <0.0~3.0> または /vrm spring reset",
                    )
                    .to_owned()
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(format!("§b[VRM] {msg}")));
            }
            "load" => match render_bridge::load_model(arg) {
                Ok(msg) => {
                    let _ = host.chat_line(Text::literal(format!("§a[VRM] {msg}")));
                }
                Err(err) => {
                    let prefix = i18n::tr(
                        "§c[VRM] Load failed",
                        "§c[VRM] 載入失敗",
                        "§c[VRM] 加载失败",
                        "§c[VRM] 読込に失敗",
                    );
                    let _ = host.chat_line(Text::literal(format!("{prefix}: {err}")));
                }
            },
            _ => {
                let _ = host.chat_line(Text::literal(i18n::tr(
                    "§e[VRM] Unknown subcommand. Type §f/vrm info §efor usage",
                    "§e[VRM] 未知子指令，輸入 §f/vrm info §e查看用法",
                    "§e[VRM] 未知子命令，输入 §f/vrm info §e查看用法",
                    "§e[VRM] 不明なサブコマンドです。§f/vrm info §eで使い方を確認してください",
                )));
            }
        }

        Flow::Cancel
    }

    fn set_player_pose(&self, _host: &dyn ClientHost, event: &mut SetPlayerPoseEvent<'_>) {
        if !event.who.local || !render_bridge::is_enabled() {
            return;
        }
        let right = event.pose.vanilla(HumanoidPart::RightArm);
        let left = event.pose.vanilla(HumanoidPart::LeftArm);
        let body = event.pose.vanilla(HumanoidPart::Body);
        if let (Some(r), Some(l)) = (right, left) {
            render_bridge::record_vanilla_pose(VanillaPoseSnapshot {
                right_arm_rot: [r.x_rot, r.y_rot, r.z_rot],
                left_arm_rot: [l.x_rot, l.y_rot, l.z_rot],
                body_y_rot: body.map_or(0.0, |b| b.y_rot),
            });
        }
    }

    fn render_player_pre(
        &self,
        host: &dyn ClientHost,
        event: &mut RenderPlayerPreEvent<'_>,
    ) -> Flow {
        if !event.who.local || !render_bridge::is_enabled() {
            return Flow::Continue;
        }
        if host.camera_type().is_first_person() {
            return Flow::Continue;
        }

        let Some(local_player) = host.local_player() else {
            return Flow::Continue;
        };
        let entity = local_player.entity();
        let Some(world_pos) = entity.position_at(host, event.player.partial) else {
            return Flow::Continue;
        };

        let crouching = entity.is_crouching(host).unwrap_or(false);
        let sprinting = entity.is_sprinting(host).unwrap_or(false);
        let velocity = entity.velocity(host);
        let local_on_ground = host.local_is_on_ground();
        let living = host.living(entity);
        let blocking = living.and_then(|l| l.is_blocking(host)).unwrap_or(false);
        let gliding = host.local_is_fall_flying();
        let pose_str = entity.pose(host);
        let swimming = host.local_is_swimming() || pose_str == Some("swimming");
        let in_water = entity.is_in_water(host).unwrap_or(false);
        let riding = entity.is_passenger(host).unwrap_or(false) || entity.vehicle(host).is_some();

        // Held items, main arm, and active item-use state
        let main_stack = host.local_held_stack(Hand::Main);
        let off_stack = host.local_held_stack(Hand::Off);
        let has_main_hand_item = main_stack.as_ref().is_some_and(|s| s.count() > 0);
        let has_off_hand_item = off_stack.as_ref().is_some_and(|s| s.count() > 0);
        let main_arm_left = entity.main_arm(host) == Some(MainHand::Left);

        let (item_use_kind, item_use_is_offhand, item_use_ticks) =
            if let Some(iu) = host.local_item_use() {
                let is_off = iu.hand == Hand::Off;
                let ticks = (iu.ticks_used.max(0) as f32) + event.player.partial;
                let active_stack = host.local_item_in_use().or_else(|| match iu.hand {
                    Hand::Main => main_stack.clone(),
                    Hand::Off => off_stack.clone(),
                });
                let kind = active_stack
                    .as_ref()
                    .map(|s| map_use_animation(s.use_animation(host), blocking))
                    .unwrap_or(if blocking {
                        ItemUseKind::Block
                    } else {
                        ItemUseKind::None
                    });
                (kind, is_off, ticks)
            } else if blocking {
                let off_blocks = off_stack
                    .as_ref()
                    .is_some_and(|s| s.use_animation(host) == UseAnimation::Block);
                (ItemUseKind::Block, off_blocks || !has_main_hand_item, 0.0)
            } else {
                (ItemUseKind::None, false, 0.0)
            };

        // Sleeping state & bed orientation (client-side via sleeping_pos + block_state facing)
        let sleeping = host.local_sleep_timer().is_some_and(|t| t > 0 && t <= 100)
            || living.and_then(|l| l.is_sleeping(host)).unwrap_or(false);
        let sleep_yaw_deg = if sleeping {
            let bed_yaw = living
                .and_then(|l| l.sleeping_pos(host))
                .and_then(|pos| {
                    let lvl = host.client_session().client_level()?;
                    let bs = lvl.block_state(host, pos)?;
                    let s = host.block_state_string(bs)?;
                    extract_facing_from_state_string(&s).and_then(bed_facing_to_sleep_yaw)
                });
            Some(bed_yaw.unwrap_or(event.player.body_yaw))
        } else {
            None
        };

        let packed_light = event.draw.light();

        render_bridge::record_player_frame(FramePlayerState {
            world_pos,
            body_yaw_deg: event.player.body_yaw,
            head_yaw_rel_deg: event.player.head_yaw,
            head_pitch_deg: event.player.pitch,
            walk_position: event.player.walk_position,
            walk_speed: event.player.walk_speed,
            age_ticks: event.player.age,
            crouching,
            sprinting,
            blocking,
            gliding,
            swimming,
            in_water,
            riding,
            has_main_hand_item,
            has_off_hand_item,
            main_arm_left,
            item_use_kind,
            item_use_is_offhand,
            item_use_ticks,
            sleeping,
            sleep_yaw_deg,
            hurt_time: event.player.hurt_time,
            death_time: event.player.death_time,
            on_ground: event.player.on_ground,
            local_on_ground,
            velocity,
            packed_light,
        });

        // Attach vanilla 3D held items directly to the VRM hand bones via `event.draw.item`.
        // Verified in `native_mob_draw.rs`: `event.draw` geometry is committed to the entity
        // vertex buffer BEFORE `Flow::Cancel` skips the vanilla player model & vanilla layers.
        if render_bridge::is_items_enabled() && !sleeping {
            let attach = render_bridge::latest_hand_attachment();
            if attach.model_scale > 1e-4 {
                let (right_stack, left_stack) = if main_arm_left {
                    (off_stack.as_ref(), main_stack.as_ref())
                } else {
                    (main_stack.as_ref(), off_stack.as_ref())
                };
                // `event.draw` starts posed at player feet and rotated by `-body_yaw`;
                // undo `body_yaw` so our world-oriented VRM hand transform lands accurately.
                let inv_body_rot =
                    Quat::from_axis_angle(Vec3::Y, (-event.player.body_yaw).to_radians())
                        .conjugate();
                let item_scale = (attach.model_scale * 0.92).clamp(0.35, 2.5);
                let seed = event.player.id as i32;

                let draw_hand_item = |draw: &mut dyn mod_api::BlockEntityDrawContext,
                                      stack_opt: Option<&mod_api::ItemStack>,
                                      pos_opt: Option<[f32; 3]>,
                                      rot_opt: Option<[f32; 4]>,
                                      ctx: ItemDisplayContext| {
                    let Some(stack) = stack_opt.filter(|s| s.count() > 0) else {
                        return;
                    };
                    let (Some(pos_rel), Some(rot_w)) = (pos_opt, rot_opt) else {
                        return;
                    };
                    let pos_draw = inv_body_rot.rotate_vec3(Vec3::from_array(pos_rel));
                    let rot_draw = inv_body_rot.mul(Quat::from_array(rot_w)).normalize();
                    draw.push();
                    draw.translate(pos_draw.to_array());
                    if let Some((axis, deg)) = quat_to_axis_angle_deg(rot_draw) {
                        draw.rotate_about(axis, deg, [0.0, 0.0, 0.0]);
                    }
                    draw.scale([item_scale, item_scale, item_scale]);
                    let _ = draw.item(stack, ctx, Some(event.player.body_yaw), seed);
                    draw.pop();
                };

                draw_hand_item(
                    event.draw,
                    right_stack,
                    attach.right_pos_rel,
                    attach.right_rot_world,
                    ItemDisplayContext::ThirdPersonRightHand,
                );
                draw_hand_item(
                    event.draw,
                    left_stack,
                    attach.left_pos_rel,
                    attach.left_rot_world,
                    ItemDisplayContext::ThirdPersonLeftHand,
                );
            }
        }

        Flow::Cancel
    }

    fn input_key(&self, host: &mut dyn ClientHost, event: &mut InputKeyEvent<'_>) {
        // Handle active mod screen keys BEFORE checking `host.playing()`, because
        // `host.playing()` is `false` whenever `Screen::Mod` is open.
        if host.mod_screen() == Some(MOD_ID) {
            match ui::active_mode() {
                ui::ScreenMode::Wheel => {
                    if event.action == KeyAction::Release
                        && (ui::matches_wheel_trigger_key(event.key)
                            || matches_registered_key(
                                host,
                                KEY_WHEEL_ID,
                                event.key,
                                event.modifiers,
                                false,
                            ))
                    {
                        ui::commit_wheel_and_close(host);
                        return;
                    }
                    if event.action == KeyAction::Press
                        && (ui::matches_menu_trigger_key(event.key)
                            || matches_registered_key(
                                host,
                                KEY_MENU_ID,
                                event.key,
                                event.modifiers,
                                true,
                            ))
                    {
                        ui::open_menu(host, event.key);
                        return;
                    }
                }
                ui::ScreenMode::Menu => {
                    if event.action == KeyAction::Press
                        && (ui::matches_menu_trigger_key(event.key)
                            || matches_registered_key(
                                host,
                                KEY_MENU_ID,
                                event.key,
                                event.modifiers,
                                true,
                            )
                            || host.key_mapping_matches(
                                MOD_ID,
                                KEY_MENU_ID,
                                event.key,
                                event.modifiers,
                            ))
                    {
                        host.mod_screen_close(MOD_ID);
                        return;
                    }
                }
            }
            return;
        }

        if !host.playing() {
            return;
        }

        if event.action == KeyAction::Press
            && host.current_screen().is_none()
            && host.key_mapping_matches(MOD_ID, KEY_MENU_ID, event.key, event.modifiers)
        {
            ui::open_menu(host, event.key);
            return;
        }

        if event.action == KeyAction::Press
            && host.current_screen().is_none()
            && host.key_mapping_matches(MOD_ID, KEY_WHEEL_ID, event.key, event.modifiers)
        {
            ui::open_wheel(host, event.key);
        }
    }

    fn screen_render_post(
        &self,
        host: &dyn ClientHost,
        event: &mut ScreenRenderPostEvent<'_>,
    ) {
        ui::on_screen_render_post(host, event);
    }

    fn screen_mouse_button_pressed_pre(
        &self,
        host: &dyn ClientHost,
        event: &mut ScreenMouseButtonPressedPreEvent<'_>,
    ) -> Flow {
        ui::on_screen_mouse_pressed(host, event)
    }

    fn screen_mouse_scrolled_pre(
        &self,
        host: &dyn ClientHost,
        event: &mut ScreenMouseScrolledPreEvent<'_>,
    ) -> Flow {
        ui::on_screen_mouse_scrolled(host, event)
    }

    fn screen_files_dropped(
        &self,
        host: &dyn ClientHost,
        event: &mut ScreenFilesDroppedEvent<'_>,
    ) {
        if host.mod_screen() != Some(MOD_ID) {
            return;
        }
        let report = render_bridge::import_dropped_files(event.paths);
        if report.is_empty() {
            return;
        }
        ui::on_files_imported();
        let _ = host.add_toast(
            ModToast::new(Text::literal(report.summary_title()))
                .description(Text::literal(report.summary_detail()))
                .token("vrm_import"),
        );
    }
}
