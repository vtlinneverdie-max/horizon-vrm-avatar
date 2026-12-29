//! Horizon VRM Avatar — Standalone Native Mod (Client-Side).
//!
//! Renders VRM 0.x / 1.0 (`.vrm` / `.glb`) 3D character models in-world via
//! `horizon_mod_render::render::world_drawn` with GPU vertex skinning and
//! CPU Verlet SpringBone physics (skirt, hair, ribbons).

pub mod anim;
pub mod json;
pub mod math;
pub mod render_bridge;
pub mod spring_bone;
pub mod vrm;

use mod_api::{
    ClientHost, ClientSetupEvent, Command, CommandEvent, Flow, Hooks, RegisterClientCommandsEvent,
    RenderPlayerPreEvent, Text,
};
use render_bridge::FramePlayerState;

#[derive(Default)]
pub struct VrmAvatarMod;

#[mod_api::horizon_mod]
impl Hooks for VrmAvatarMod {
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
                    "用法: /vrm spring stiffness|drag|gravity <0.0~3.0> 或 /vrm spring reset"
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
        let gliding = host.local_is_fall_flying();
        let packed_light = event.draw.light();

        render_bridge::record_player_frame(FramePlayerState {
            world_pos,
            body_yaw_deg: event.player.body_yaw,
            head_yaw_rel_deg: event.player.head_yaw,
            head_pitch_deg: event.player.pitch,
            walk_position: event.player.walk_position,
            walk_speed: event.player.walk_speed,
            crouching,
            gliding,
            on_ground: event.player.on_ground,
            packed_light,
        });

        Flow::Cancel
    }
}
