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
pub mod json;
pub mod look_at;
pub mod math;
pub mod render_bridge;
pub mod spring_bone;
pub mod ui;
pub mod vrm;

use mod_api::{
    ClientHost, ClientSetupEvent, Command, CommandEvent, Flow, Hooks, HumanoidPart, InputKeyEvent,
    KeyAction, KeyConflictContext, KeyRegistration, ModToast, RegisterClientCommandsEvent,
    Registrar, RegistrationContext, RenderPlayerPreEvent, ScreenFilesDroppedEvent,
    ScreenMouseButtonPressedPreEvent, ScreenMouseScrolledPreEvent, ScreenRenderPostEvent,
    SetPlayerPoseEvent, Text,
};
use render_bridge::{FramePlayerState, VanillaPoseSnapshot};

pub const MOD_ID: &str = "horizon_vrm_avatar";
pub const KEY_MENU_ID: &str = "open_menu";
pub const KEY_WHEEL_ID: &str = "radial_wheel";

#[derive(Default)]
pub struct VrmAvatarMod;

#[mod_api::horizon_mod]
impl Hooks for VrmAvatarMod {
    fn register(&self, r: &mut dyn Registrar, _cx: &RegistrationContext) {
        r.register_key_mapping(
            KeyRegistration::new(KEY_MENU_ID, "key.keyboard.k")
                .label("VRM 角色選單")
                .category("VRM Avatar")
                .context(KeyConflictContext::InGame),
        );
        r.register_key_mapping(
            KeyRegistration::new(KEY_WHEEL_ID, "key.keyboard.v")
                .label("VRM 表情/動作輪盤 (長按)")
                .category("VRM Avatar")
                .context(KeyConflictContext::InGame),
        );
    }

    fn client_setup(&self, _host: &mut dyn ClientHost, _event: &mut ClientSetupEvent) {
        render_bridge::init();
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
        event.commands.push(Command::new("vrm reload"));
        event.commands.push(Command::new("vrm open"));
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
                    "§a[VRM] 已開啟 3D 角色渲染 (按 F5 切換第三人稱查看)"
                } else {
                    "§e[VRM] 已關閉 3D 角色渲染 (恢復原版史蒂夫)"
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
            }
            "physics" => {
                let on = render_bridge::toggle_physics();
                let msg = if on {
                    "§a[VRM] 已開啟 SpringBone 物理擺動"
                } else {
                    "§e[VRM] 已關閉 SpringBone 物理擺動"
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(msg));
            }
            "reload" => match render_bridge::reload_model() {
                Ok(msg) => {
                    let _ = host.chat_line(Text::literal(format!("§a[VRM] {msg}")));
                }
                Err(err) => {
                    let _ = host.chat_line(Text::literal(format!("§c[VRM] 重載失敗: {err}")));
                }
            },
            "open" => match render_bridge::open_avatar_dir() {
                Ok(()) => {
                    let dir = render_bridge::avatar_dir_path();
                    let _ = host.chat_line_tagged(
                        "vrm_status",
                        Text::literal(format!("§a[VRM] 已開啟角色資料夾: {}", dir.display())),
                    );
                }
                Err(err) => {
                    let _ = host.chat_line(Text::literal(format!("§c[VRM] {err}")));
                }
            },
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
                            "§a[VRM] 已開啟 glTF/VRMA 關鍵幀動畫 (無動畫時自動退回程序姿勢)"
                        } else {
                            "§e[VRM] 已關閉 glTF/VRMA 關鍵幀動畫 (強制使用程序姿勢)"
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
                            let _ = host.chat_line(Text::literal(
                                "§e[VRM] 用法: /vrm anim play <檔名關鍵字> [loop|once] [速度]",
                            ));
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
                            let _ = host.chat_line(Text::literal(
                                "§e[VRM] 用法: /vrm anim bind <狀態名> <檔名關鍵字|procedural>",
                            ));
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
                        let _ = host.chat_line(Text::literal(
                            "§e[VRM] 用法: /vrm anim [list|status|play|stop|bind|pack|toggle|reload]",
                        ));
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
                        _ => "§e[VRM] 用法: /vrm expr auto <on|off>".to_owned(),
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
                    "請輸入有效數字，例如 /vrm scale 1.0 或 /vrm scale auto".to_owned()
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(format!("§b[VRM] {msg}")));
            }
            "headscale" => {
                let msg = if arg.eq_ignore_ascii_case("reset") || arg.eq_ignore_ascii_case("auto") {
                    render_bridge::reset_head_scale()
                } else if let Ok(v) = arg.parse::<f32>() {
                    render_bridge::set_head_scale(v)
                } else {
                    "請輸入有效數字，例如 /vrm headscale 1.2 或 /vrm headscale reset".to_owned()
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
                        "請輸入有效數字，例如 /vrm spring stiffness 0.8".to_owned()
                    }
                } else {
                    "用法: /vrm spring stiffness|drag|gravity|wind <0.0~3.0> 或 /vrm spring reset"
                        .to_owned()
                };
                let _ = host.chat_line_tagged("vrm_status", Text::literal(format!("§b[VRM] {msg}")));
            }
            "load" => match render_bridge::load_model(arg) {
                Ok(msg) => {
                    let _ = host.chat_line(Text::literal(format!("§a[VRM] {msg}")));
                }
                Err(err) => {
                    let _ = host.chat_line(Text::literal(format!("§c[VRM] 載入失敗: {err}")));
                }
            },
            _ => {
                let _ = host.chat_line(Text::literal(
                    "§e[VRM] 未知子指令，輸入 §f/vrm info §e查看用法",
                ));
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
        let blocking = host
            .living(entity)
            .and_then(|l| l.is_blocking(host))
            .unwrap_or(false);
        let gliding = host.local_is_fall_flying();
        let pose_str = entity.pose(host);
        let swimming = host.local_is_swimming() || pose_str == Some("swimming");
        let in_water = entity.is_in_water(host).unwrap_or(false);
        let riding = entity.is_passenger(host).unwrap_or(false) || entity.vehicle(host).is_some();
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
            hurt_time: event.player.hurt_time,
            death_time: event.player.death_time,
            on_ground: event.player.on_ground,
            local_on_ground,
            velocity,
            packed_light,
        });

        Flow::Cancel
    }

    fn input_key(&self, host: &mut dyn ClientHost, event: &mut InputKeyEvent<'_>) {
        // Handle active mod screen keys BEFORE checking `host.playing()`, because
        // `host.playing()` is `false` whenever `Screen::Mod` is open.
        if host.mod_screen() == Some(MOD_ID) {
            match ui::active_mode() {
                ui::ScreenMode::Wheel => {
                    if event.action == KeyAction::Release
                        && ui::matches_wheel_trigger_key(event.key)
                    {
                        ui::commit_wheel_and_close(host);
                        return;
                    }
                    if event.action == KeyAction::Press
                        && ui::matches_menu_trigger_key(event.key)
                    {
                        ui::open_menu(host, event.key);
                        return;
                    }
                }
                ui::ScreenMode::Menu => {
                    if event.action == KeyAction::Press
                        && (ui::matches_menu_trigger_key(event.key)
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
        let _ = host.add_toast(
            ModToast::new(Text::literal(report.summary_title()))
                .description(Text::literal(report.summary_detail()))
                .token("vrm_import"),
        );
    }
}
