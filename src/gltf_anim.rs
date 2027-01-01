//! Generic glTF 2.0 keyframe animation engine with:
//! - Embedded `.glb` animation playback (keyword auto-mapping + `<file>.anim.json` overrides)
//! - `.vrma` (`VRMC_vrm_animation`) Humanoid rotation retargeting + pelvis height scaling
//! - Player animation state machine with 0.15s Cross-Fade blending

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::anim::{
    PoseInput, ProceduralDampState, apply_breathing_overlay, apply_distributed_look_at,
    apply_inertia_and_impact_overlay, apply_item_use_overlay, apply_vanilla_upper_body_swing,
    detect_attack_swing, evaluate_procedural_pose,
};
use crate::hand_pose::{
    HandPoseController, hand_bones_contains, is_left_finger_bone_name, is_right_finger_bone_name,
};
use crate::look_at::{EyeLookController, EyeLookWeights};
use crate::json::JsonValue;
use crate::math::{Mat4, Quat, Vec3};
use crate::vrm::{
    GltfReader, StandardExpression, VrmModel, VrmNode, VrmVersion, build_topo_order,
    extract_glb_chunks, parse_nodes,
};

pub const DEFAULT_CROSS_FADE_SEC: f32 = 0.15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    Step,
    CubicSpline,
}

#[derive(Clone, Debug)]
pub enum TrackValues {
    Translation(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
    Weights {
        values: Vec<f32>,
        target_count: usize,
    },
}

#[derive(Clone, Debug)]
pub struct AnimChannel {
    pub target_node: usize,
    pub interpolation: Interpolation,
    pub times: Vec<f32>,
    pub values: TrackValues,
}

#[derive(Clone, Debug)]
pub struct GltfClip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<AnimChannel>,
}

/// Parses `animations[]` from a glTF 2.0 JSON + BIN chunk pair.
/// Loads `translation`, `rotation`, `scale`, and morph-target `weights` tracks.
pub fn parse_gltf_animations(gltf: &GltfReader<'_>, node_count: usize) -> Vec<GltfClip> {
    let Some(anims) = gltf.root.get("animations").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut clips = Vec::with_capacity(anims.len());
    for (anim_idx, anim) in anims.iter().enumerate() {
        let name = anim
            .get("name")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("anim_{anim_idx}"));

        let Some(samplers) = anim.get("samplers").and_then(JsonValue::as_array) else {
            continue;
        };
        let Some(raw_channels) = anim.get("channels").and_then(JsonValue::as_array) else {
            continue;
        };

        let mut channels = Vec::new();
        let mut duration = 0.0f32;

        for ch in raw_channels {
            let Some(sampler_idx) = ch.get("sampler").and_then(JsonValue::as_usize) else {
                continue;
            };
            let Some(sampler) = samplers.get(sampler_idx) else {
                continue;
            };
            let Some(target) = ch.get("target") else {
                continue;
            };
            let Some(target_node) = target.get("node").and_then(JsonValue::as_usize) else {
                continue;
            };
            if target_node >= node_count {
                continue;
            }
            let Some(path) = target.get("path").and_then(JsonValue::as_str) else {
                continue;
            };
            if !matches!(path, "translation" | "rotation" | "scale" | "weights") {
                continue;
            }

            let interpolation = match sampler.get("interpolation").and_then(JsonValue::as_str) {
                Some("STEP") => Interpolation::Step,
                Some("CUBICSPLINE") => Interpolation::CubicSpline,
                _ => Interpolation::Linear,
            };

            let Some(in_acc) = sampler.get("input").and_then(JsonValue::as_usize) else {
                continue;
            };
            let Some(out_acc) = sampler.get("output").and_then(JsonValue::as_usize) else {
                continue;
            };
            let Some(times) = gltf.read_scalar_f32_accessor(in_acc) else {
                continue;
            };
            if times.is_empty() || times.iter().any(|t| !t.is_finite()) {
                continue;
            }
            let min_values = if interpolation == Interpolation::CubicSpline {
                times.len() * 3
            } else {
                times.len()
            };

            let values = match path {
                "translation" | "scale" => {
                    let Some(raw) = gltf.read_vec3_accessor(out_acc) else {
                        continue;
                    };
                    if raw.len() < min_values {
                        continue;
                    }
                    let vecs: Vec<Vec3> = raw
                        .into_iter()
                        .take(min_values)
                        .map(|a| {
                            let v = Vec3::from_array(a);
                            if v.is_finite() {
                                v
                            } else if path == "scale" {
                                Vec3::new(1.0, 1.0, 1.0)
                            } else {
                                Vec3::ZERO
                            }
                        })
                        .collect();
                    if path == "translation" {
                        TrackValues::Translation(vecs)
                    } else {
                        TrackValues::Scale(vecs)
                    }
                }
                "rotation" => {
                    let Some(raw) = gltf.read_vec4_accessor(out_acc) else {
                        continue;
                    };
                    if raw.len() < min_values {
                        continue;
                    }
                    let quats: Vec<Quat> = raw
                        .into_iter()
                        .take(min_values)
                        .enumerate()
                        .map(|(idx, a)| {
                            let q = Quat::from_array(a);
                            if interpolation == Interpolation::CubicSpline && idx % 3 != 1 {
                                // CubicSpline in/out tangents are not unit quaternions.
                                if q.x.is_finite()
                                    && q.y.is_finite()
                                    && q.z.is_finite()
                                    && q.w.is_finite()
                                {
                                    q
                                } else {
                                    Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)
                                }
                            } else {
                                q.normalize()
                            }
                        })
                        .collect();
                    TrackValues::Rotation(quats)
                }
                "weights" => {
                    let Some(raw) = gltf.read_scalar_f32_accessor(out_acc) else {
                        continue;
                    };
                    if raw.is_empty() || raw.len() % min_values != 0 {
                        continue;
                    }
                    let target_count = raw.len() / min_values;
                    if target_count == 0 {
                        continue;
                    }
                    let vals: Vec<f32> = raw
                        .into_iter()
                        .map(|w| if w.is_finite() { w } else { 0.0 })
                        .collect();
                    TrackValues::Weights {
                        values: vals,
                        target_count,
                    }
                }
                _ => continue,
            };

            if let Some(&last_t) = times.last()
                && last_t.is_finite()
                && last_t > duration
            {
                duration = last_t;
            }

            channels.push(AnimChannel {
                target_node,
                interpolation,
                times,
                values,
            });
        }

        if !channels.is_empty() {
            clips.push(GltfClip {
                name,
                duration,
                channels,
            });
        }
    }
    clips
}

fn find_keyframe_span(times: &[f32], t: f32) -> (usize, usize, f32, f32) {
    let n = times.len();
    if n <= 1 || t <= times[0] {
        return (0, 0, 0.0, 0.0);
    }
    if t >= times[n - 1] {
        return (n - 1, n - 1, 0.0, 0.0);
    }
    let i1 = times.partition_point(|&tk| tk <= t).clamp(1, n - 1);
    let i0 = i1 - 1;
    let t0 = times[i0];
    let t1 = times[i1];
    let dt = t1 - t0;
    if dt <= 1e-6 {
        return (i0, i0, 0.0, 0.0);
    }
    let u = ((t - t0) / dt).clamp(0.0, 1.0);
    (i0, i1, u, dt)
}

fn hermite_basis(u: f32) -> (f32, f32, f32, f32) {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    (h00, h10, h01, h11)
}

fn sample_vec3(times: &[f32], values: &[Vec3], interpolation: Interpolation, t: f32) -> Vec3 {
    if times.is_empty() || values.is_empty() {
        return Vec3::ZERO;
    }
    let (i0, i1, u, dt) = find_keyframe_span(times, t);
    match interpolation {
        Interpolation::Step => values[i0],
        Interpolation::Linear => {
            if i0 == i1 {
                values[i0]
            } else {
                values[i0].lerp(values[i1], u)
            }
        }
        Interpolation::CubicSpline => {
            if i0 == i1 {
                return values[i0 * 3 + 1];
            }
            let p0 = values[i0 * 3 + 1];
            let m0 = values[i0 * 3 + 2] * dt;
            let p1 = values[i1 * 3 + 1];
            let m1 = values[i1 * 3] * dt;
            let (h00, h10, h01, h11) = hermite_basis(u);
            p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11
        }
    }
}

fn sample_quat(times: &[f32], values: &[Quat], interpolation: Interpolation, t: f32) -> Quat {
    if times.is_empty() || values.is_empty() {
        return Quat::IDENTITY;
    }
    let (i0, i1, u, dt) = find_keyframe_span(times, t);
    match interpolation {
        Interpolation::Step => values[i0],
        Interpolation::Linear => {
            if i0 == i1 {
                values[i0]
            } else {
                values[i0].slerp(values[i1], u)
            }
        }
        Interpolation::CubicSpline => {
            if i0 == i1 {
                return values[i0 * 3 + 1].normalize();
            }
            let p0 = values[i0 * 3 + 1];
            let out0 = values[i0 * 3 + 2];
            let p1 = values[i1 * 3 + 1];
            let in1 = values[i1 * 3];
            let (h00, h10, h01, h11) = hermite_basis(u);
            let sign = if p0.dot(p1) < 0.0 { -1.0 } else { 1.0 };
            Quat::from_xyzw(
                h00 * p0.x + h10 * dt * out0.x + h01 * sign * p1.x + h11 * dt * sign * in1.x,
                h00 * p0.y + h10 * dt * out0.y + h01 * sign * p1.y + h11 * dt * sign * in1.y,
                h00 * p0.z + h10 * dt * out0.z + h01 * sign * p1.z + h11 * dt * sign * in1.z,
                h00 * p0.w + h10 * dt * out0.w + h01 * sign * p1.w + h11 * dt * sign * in1.w,
            )
            .normalize()
        }
    }
}

fn sample_weights(
    times: &[f32],
    values: &[f32],
    target_count: usize,
    interpolation: Interpolation,
    t: f32,
    out: &mut Vec<f32>,
) {
    out.clear();
    if times.is_empty() || values.is_empty() || target_count == 0 {
        return;
    }
    let (i0, i1, u, dt) = find_keyframe_span(times, t);
    out.resize(target_count, 0.0);
    match interpolation {
        Interpolation::Step => {
            let base = i0 * target_count;
            if base + target_count <= values.len() {
                out.copy_from_slice(&values[base..base + target_count]);
            }
        }
        Interpolation::Linear => {
            let base0 = i0 * target_count;
            let base1 = i1 * target_count;
            if base0 + target_count <= values.len() && base1 + target_count <= values.len() {
                if i0 == i1 {
                    out.copy_from_slice(&values[base0..base0 + target_count]);
                } else {
                    for k in 0..target_count {
                        let a = values[base0 + k];
                        let b = values[base1 + k];
                        out[k] = a + (b - a) * u;
                    }
                }
            }
        }
        Interpolation::CubicSpline => {
            let v0 = (i0 * 3 + 1) * target_count;
            if i0 == i1 {
                if v0 + target_count <= values.len() {
                    out.copy_from_slice(&values[v0..v0 + target_count]);
                }
                return;
            }
            let out0 = (i0 * 3 + 2) * target_count;
            let in1 = (i1 * 3) * target_count;
            let v1 = (i1 * 3 + 1) * target_count;
            if v1 + target_count <= values.len() {
                let (h00, h10, h01, h11) = hermite_basis(u);
                for k in 0..target_count {
                    let p0 = values[v0 + k];
                    let m0 = values[out0 + k] * dt;
                    let p1 = values[v1 + k];
                    let m1 = values[in1 + k] * dt;
                    out[k] = p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11;
                }
            }
        }
    }
}

fn wrap_clip_time(t: f32, duration: f32, looping: bool) -> f32 {
    if !t.is_finite() || duration <= 1e-5 {
        return 0.0;
    }
    if looping {
        t.rem_euclid(duration)
    } else {
        t.clamp(0.0, duration)
    }
}

/// Evaluates an embedded glTF 2.0 animation clip directly onto `local_trans`/`local_rots`/`local_scales`.
pub fn evaluate_gltf_clip(
    clip: &GltfClip,
    time_sec: f32,
    looping: bool,
    local_trans: &mut [Vec3],
    local_rots: &mut [Quat],
    local_scales: &mut [Vec3],
) {
    let t = wrap_clip_time(time_sec, clip.duration, looping);
    for ch in &clip.channels {
        let idx = ch.target_node;
        match &ch.values {
            TrackValues::Translation(vals) if idx < local_trans.len() => {
                local_trans[idx] = sample_vec3(&ch.times, vals, ch.interpolation, t);
            }
            TrackValues::Rotation(vals) if idx < local_rots.len() => {
                local_rots[idx] = sample_quat(&ch.times, vals, ch.interpolation, t);
            }
            TrackValues::Scale(vals) if idx < local_scales.len() => {
                local_scales[idx] = sample_vec3(&ch.times, vals, ch.interpolation, t);
            }
            _ => {}
        }
    }
}

// ============================================================================
// Animation States, Keyword Auto-Mapping & `<filename>.anim.json` Overrides
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnimState {
    Idle,
    Walk,
    Run,
    CrouchIdle,
    CrouchWalk,
    JumpRise,
    FallLoop,
    Land,
    Attack,
    Swim,
    TreadWater,
    Glide,
    Ride,
}

impl AnimState {
    pub const COUNT: usize = 13;

    pub const ALL: [AnimState; Self::COUNT] = [
        AnimState::Idle,
        AnimState::Walk,
        AnimState::Run,
        AnimState::CrouchIdle,
        AnimState::CrouchWalk,
        AnimState::JumpRise,
        AnimState::FallLoop,
        AnimState::Land,
        AnimState::Attack,
        AnimState::Swim,
        AnimState::TreadWater,
        AnimState::Glide,
        AnimState::Ride,
    ];

    pub const fn as_key(self) -> &'static str {
        match self {
            AnimState::Idle => "idle",
            AnimState::Walk => "walk",
            AnimState::Run => "run",
            AnimState::CrouchIdle => "crouch_idle",
            AnimState::CrouchWalk => "crouch_walk",
            AnimState::JumpRise => "jump_rise",
            AnimState::FallLoop => "fall_loop",
            AnimState::Land => "land",
            AnimState::Attack => "attack",
            AnimState::Swim => "swim",
            AnimState::TreadWater => "tread_water",
            AnimState::Glide => "glide",
            AnimState::Ride => "ride",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "idle" => Some(AnimState::Idle),
            "walk" => Some(AnimState::Walk),
            "run" => Some(AnimState::Run),
            "crouch" | "crouch_idle" | "crouchidle" | "sneak" => Some(AnimState::CrouchIdle),
            "crouch_walk" | "crouchwalk" | "sneak_walk" => Some(AnimState::CrouchWalk),
            "jump" | "jump_rise" | "jumprise" => Some(AnimState::JumpRise),
            "fall" | "fall_loop" | "fallloop" => Some(AnimState::FallLoop),
            "land" | "landing" => Some(AnimState::Land),
            "attack" => Some(AnimState::Attack),
            "swim" => Some(AnimState::Swim),
            "tread_water" | "treadwater" | "tread" => Some(AnimState::TreadWater),
            "glide" | "elytra" => Some(AnimState::Glide),
            "ride" | "riding" => Some(AnimState::Ride),
            _ => None,
        }
    }

    pub const fn is_looping(self) -> bool {
        !matches!(
            self,
            AnimState::Attack | AnimState::JumpRise | AnimState::Land
        )
    }
}

pub fn transition_duration(from: AnimState, to: AnimState) -> f32 {
    use AnimState::*;
    if from == to {
        return 0.0;
    }
    match (from, to) {
        (_, JumpRise) => 0.06,
        (JumpRise, FallLoop) => 0.14,
        (_, Land) => 0.07,
        (Land, Idle | Walk | Run) => 0.16,
        (_, Attack) => 0.08,
        (_, Swim | TreadWater | Glide | Ride) => 0.22,
        (CrouchIdle | CrouchWalk, _) | (_, CrouchIdle | CrouchWalk) => 0.20,
        (Idle | Walk | Run, Idle | Walk | Run) => 0.16,
        _ => DEFAULT_CROSS_FADE_SEC,
    }
}

fn state_keywords(state: AnimState) -> (&'static [&'static str], &'static [&'static str]) {
    match state {
        AnimState::Idle => (
            &["idle", "stand", "standing", "rest", "wait", "breath", "breathing", "stay", "default"],
            &["待機", "待机", "立ち", "站立", "閒置", "闲置"],
        ),
        AnimState::Walk => (
            &["walk", "walking", "stroll", "move", "moving", "locomotion", "march", "trot", "pace"],
            &["走路", "歩き", "走", "移動", "移动"],
        ),
        AnimState::Run => (
            &["run", "running", "sprint", "sprinting", "dash", "dashing", "jog", "jogging", "gallop", "rush"],
            &["跑步", "走る", "衝刺", "冲刺", "跑", "奔", "衝", "冲"],
        ),
        AnimState::CrouchIdle => (
            &["crouch_idle", "crouch", "crouching", "sneak", "sneaking", "duck", "squat", "stealth"],
            &["しゃがみ", "蹲", "潛行", "潜行", "伏"],
        ),
        AnimState::CrouchWalk => (
            &["crouch_walk", "crouchwalk", "sneak_walk", "sneakwalk", "crawl"],
            &["しゃがみ歩き", "蹲走", "潛行移動", "潜行移动", "爬"],
        ),
        AnimState::JumpRise => (
            &["jump_rise", "jump", "jumping", "leap", "hop", "takeoff", "launch", "rise"],
            &["ジャンプ", "跳", "躍", "跃"],
        ),
        AnimState::FallLoop => (
            &["fall_loop", "fall", "falling", "air", "airborne", "inair", "drop", "descent"],
            &["落下", "下落", "落", "掉", "墜", "坠"],
        ),
        AnimState::Land => (
            &["land", "landing", "touchdown"],
            &["着地", "落地", "著陸", "着陆"],
        ),
        AnimState::Attack => (
            &["attack", "swing", "slash", "punch", "atk", "hit", "strike", "kick", "bite", "claw", "shoot", "cast", "fire", "combat", "melee", "skill"],
            &["攻撃", "攻擊", "攻击", "揮", "挥", "攻", "擊", "击", "打", "斬", "斩"],
        ),
        AnimState::Swim => (
            &["swim", "swimming", "dive", "diving"],
            &["泳ぎ", "游泳", "游", "泳", "潛", "潜"],
        ),
        AnimState::TreadWater => (
            &["tread_water", "tread", "float", "paddle"],
            &["浮き", "踩水", "浮水"],
        ),
        AnimState::Glide => (
            &["glide", "gliding", "fly", "flying", "elytra", "soar", "hover"],
            &["滑空", "滑翔", "飛", "飞"],
        ),
        AnimState::Ride => (
            &["ride", "riding", "sit", "sitting", "mount", "mounted"],
            &["座り", "騎乘", "骑乘", "坐", "騎", "骑"],
        ),
    }
}

/// Tokenizes animation/file names across delimiters and CamelCase boundaries.
fn tokenize_name(name: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    let mut prev_digit = false;

    for ch in name.chars() {
        if matches!(ch, '_' | '-' | ' ' | '.' | '/' | ':' | '|' | '\\' | '(' | ')' | '[' | ']') {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            prev_lower = false;
            prev_digit = false;
            continue;
        }
        let is_upper = ch.is_ascii_uppercase();
        let is_digit = ch.is_ascii_digit();
        if !cur.is_empty() && ((is_upper && prev_lower) || (is_digit != prev_digit)) {
            tokens.push(std::mem::take(&mut cur));
        }
        for lc in ch.to_lowercase() {
            cur.push(lc);
        }
        prev_lower = ch.is_ascii_lowercase();
        prev_digit = is_digit;
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn score_name_for_state(name: &str, state: AnimState) -> i32 {
    let trimmed = name.trim();
    let lower = trimmed.to_lowercase();
    let tokens = tokenize_name(trimmed);
    let (ascii_kws, cjk_kws) = state_keywords(state);
    let exact_key = state.as_key();

    let mut score = 0i32;
    if lower == exact_key {
        score = 1000;
    } else if let Some(pos) = cjk_kws.iter().position(|&kw| trimmed == kw) {
        score = 920 - (pos as i32 * 5).min(100);
    } else if tokens.iter().any(|t| t == exact_key) {
        score = 600;
    } else if let Some(pos) = ascii_kws.iter().position(|&kw| tokens.iter().any(|t| t == kw)) {
        score = 450 - (pos as i32 * 5).min(100);
    } else if let Some(pos) = ascii_kws.iter().position(|&kw| lower.contains(kw)) {
        score = 260 - (pos as i32 * 5).min(100);
    } else if let Some(pos) = cjk_kws.iter().position(|&kw| trimmed.contains(kw)) {
        score = 320 - (pos as i32 * 5).min(100);
    }

    if score > 0 {
        // Prevent cross-state false positives for overlapping CJK/compound names.
        match state {
            AnimState::Walk => {
                if lower.contains("crouch")
                    || lower.contains("sneak")
                    || trimmed.contains("しゃがみ")
                    || trimmed.contains('蹲')
                {
                    score -= 400;
                }
            }
            AnimState::CrouchIdle => {
                if lower.contains("walk")
                    || trimmed.contains("歩き")
                    || trimmed.contains('走')
                {
                    score -= 400;
                }
            }
            AnimState::FallLoop => {
                if lower.contains("land")
                    || trimmed.contains("着地")
                    || trimmed.contains("落地")
                    || trimmed.contains("著陸")
                    || trimmed.contains("着陆")
                {
                    score -= 400;
                }
            }
            _ => {}
        }

        for bad in ["back", "backward", "left", "right", "hurt", "dead", "death", "die", "strafe"] {
            if tokens.iter().any(|t| t == bad) {
                score -= 80;
            }
        }
        // Prefer shorter clean names when scores tie (e.g. `Idle` over `Idle_Variation_02`).
        score -= (tokens.len() as i32).min(10);
        score -= (trimmed.chars().count() as i32 / 8).min(6);
    }
    score
}

fn best_match_index(names: &[String], state: AnimState) -> Option<usize> {
    let mut best: Option<(usize, i32)> = None;
    for (i, name) in names.iter().enumerate() {
        let s = score_name_for_state(name, state);
        if s > 0 && best.is_none_or(|(_, bs)| s > bs) {
            best = Some((i, s));
        }
    }
    best.map(|(i, _)| i)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipSelector {
    Disabled,
    Index(usize),
    Name(String),
}

#[derive(Clone, Debug)]
pub struct StateOverride {
    pub selector: ClipSelector,
    pub speed: f32,
    pub looping: Option<bool>,
    pub yaw_offset_deg: f32,
    pub hips_y_offset: f32,
    pub auto_ground: bool,
    pub disable_overlays: bool,
}

#[derive(Clone, Debug, Default)]
pub struct AnimOverrideConfig {
    pub cross_fade_sec: Option<f32>,
    pub use_vrma: Option<bool>,
    pub states: BTreeMap<AnimState, StateOverride>,
}

impl AnimOverrideConfig {
    pub fn load_sidecar(model_path: &Path) -> Option<Self> {
        let parent = model_path.parent()?;
        let mut candidates: Vec<PathBuf> = Vec::with_capacity(2);
        if let Some(stem) = model_path.file_stem().and_then(|s| s.to_str()) {
            candidates.push(parent.join(format!("{stem}.anim.json")));
        }
        if let Some(fname) = model_path.file_name().and_then(|s| s.to_str()) {
            candidates.push(parent.join(format!("{fname}.anim.json")));
        }
        for path in candidates {
            if path.is_file()
                && let Ok(text) = std::fs::read_to_string(&path)
                && let Ok(cfg) = Self::parse_json(&text)
            {
                return Some(cfg);
            }
        }
        None
    }

    pub fn parse_json(text: &str) -> Result<Self, String> {
        let root = JsonValue::parse(text)?;
        Self::parse_value(&root)
    }

    pub fn parse_value(root: &JsonValue) -> Result<Self, String> {
        let Some(obj) = root.as_object() else {
            return Err("anim override root must be a JSON object".to_owned());
        };
        let mut cfg = Self::default();
        if let Some(cf) = obj.get("cross_fade_sec").and_then(JsonValue::as_f32)
            && cf.is_finite()
        {
            cfg.cross_fade_sec = Some(cf.clamp(0.0, 2.0));
        }
        if let Some(uv) = obj.get("use_vrma").and_then(JsonValue::as_bool) {
            cfg.use_vrma = Some(uv);
        }

        let parse_selector = |v: &JsonValue| -> Option<ClipSelector> {
            match v {
                JsonValue::Null => Some(ClipSelector::Disabled),
                JsonValue::Str(s) => {
                    let trimmed = s.trim();
                    if trimmed.is_empty()
                        || trimmed.eq_ignore_ascii_case("none")
                        || trimmed.eq_ignore_ascii_case("procedural")
                    {
                        Some(ClipSelector::Disabled)
                    } else {
                        Some(ClipSelector::Name(trimmed.to_owned()))
                    }
                }
                JsonValue::Number(n) if *n >= 0.0 && n.is_finite() => {
                    Some(ClipSelector::Index(*n as usize))
                }
                _ => None,
            }
        };

        let parse_entry = |v: &JsonValue| -> Option<StateOverride> {
            if let Some(sel) = parse_selector(v) {
                return Some(StateOverride {
                    selector: sel,
                    speed: 1.0,
                    looping: None,
                    yaw_offset_deg: 0.0,
                    hips_y_offset: 0.0,
                    auto_ground: true,
                    disable_overlays: false,
                });
            }
            if let Some(map) = v.as_object() {
                let clip_val = map.get("clip")?;
                let selector = parse_selector(clip_val)?;
                let speed = map
                    .get("speed")
                    .and_then(JsonValue::as_f32)
                    .filter(|s| s.is_finite() && *s > 0.01)
                    .unwrap_or(1.0)
                    .clamp(0.05, 8.0);
                let looping = map.get("loop").and_then(JsonValue::as_bool);
                let yaw_offset_deg = map
                    .get("yaw_offset_deg")
                    .and_then(JsonValue::as_f32)
                    .filter(|y| y.is_finite())
                    .unwrap_or(0.0);
                let hips_y_offset = map
                    .get("hips_y_offset")
                    .and_then(JsonValue::as_f32)
                    .filter(|y| y.is_finite())
                    .unwrap_or(0.0)
                    .clamp(-2.0, 2.0);
                let auto_ground = map
                    .get("auto_ground")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true);
                let disable_overlays = map
                    .get("disable_overlays")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                return Some(StateOverride {
                    selector,
                    speed,
                    looping,
                    yaw_offset_deg,
                    hips_y_offset,
                    auto_ground,
                    disable_overlays,
                });
            }
            None
        };

        let target_map = obj
            .get("states")
            .and_then(JsonValue::as_object)
            .unwrap_or(obj);
        for (k, v) in target_map {
            if let Some(state) = AnimState::from_key(k)
                && let Some(entry) = parse_entry(v)
            {
                cfg.states.insert(state, entry);
            }
        }
        Ok(cfg)
    }

    /// Returns a merged config where fields/states present in `other` override `self`.
    pub fn merge_with(&self, other: &Self) -> Self {
        let mut merged = self.clone();
        if other.cross_fade_sec.is_some() {
            merged.cross_fade_sec = other.cross_fade_sec;
        }
        if other.use_vrma.is_some() {
            merged.use_vrma = other.use_vrma;
        }
        for (&state, ov) in &other.states {
            merged.states.insert(state, ov.clone());
        }
        merged
    }
}

// ============================================================================
// VRMA (`.vrma` / `VRMC_vrm_animation`) Loader & Humanoid Retargeting
// ============================================================================

#[derive(Clone, Debug)]
pub struct VrmaClip {
    pub file_name: String,
    pub clip: GltfClip,
    /// Canonical VRM 1.0 bone name -> VRMA node index.
    pub humanoid_nodes: BTreeMap<String, usize>,
    /// `VRMC_vrm_animation.expressions.preset` -> `(StandardExpression, node_index)`.
    pub expression_nodes: Vec<(StandardExpression, usize)>,
    pub rest_local_rots: Vec<Quat>,
    pub parent_rest_world_rots: Vec<Quat>,
    pub hips_node: Option<usize>,
    pub hips_rest_local_trans: Vec3,
    pub hips_parent_rest_world_mat: Mat4,
    pub source_hips_height: f32,
    pub has_hips_translation: bool,
    pub strip_root_motion_xz: bool,
    pub start_hips_xz_delta: Vec3,
    pub end_hips_xz_delta: Vec3,
}

impl VrmaClip {
    pub fn match_name(&self) -> String {
        let stem = Path::new(&self.file_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(self.file_name.as_str());
        if self.clip.name.starts_with("anim_") || self.clip.name.is_empty() {
            stem.to_owned()
        } else {
            format!("{stem} {}", self.clip.name)
        }
    }
}

fn compute_nodes_rest_world(nodes: &[VrmNode], topo_order: &[usize]) -> (Vec<Mat4>, Vec<Quat>) {
    let n = nodes.len();
    let mut world_mats = vec![Mat4::IDENTITY; n];
    let mut world_rots = vec![Quat::IDENTITY; n];
    let mut parent_world_rots = vec![Quat::IDENTITY; n];
    for &idx in topo_order {
        if idx >= n {
            continue;
        }
        let local = nodes[idx].rest_local_matrix();
        match nodes[idx].parent {
            Some(p) if p < n => {
                world_mats[idx] = world_mats[p].mul(local);
                parent_world_rots[idx] = world_rots[p];
                world_rots[idx] = world_rots[p].mul(nodes[idx].rest_rotation).normalize();
            }
            _ => {
                world_mats[idx] = local;
                parent_world_rots[idx] = Quat::IDENTITY;
                world_rots[idx] = nodes[idx].rest_rotation.normalize();
            }
        }
    }
    (world_mats, parent_world_rots)
}

/// Parses a `.vrma` binary (`VRMC_vrm_animation`) without requiring any meshes.
pub fn parse_vrma_bytes(bytes: &[u8], file_name: String) -> Result<Vec<VrmaClip>, String> {
    let (root, bin) = extract_glb_chunks(bytes)?;
    let gltf = GltfReader { root: &root, bin };
    let mut nodes = parse_nodes(&root);
    if nodes.is_empty() {
        return Err("VRMA has no nodes".to_owned());
    }
    let topo_order = build_topo_order(&mut nodes);
    let clips = parse_gltf_animations(&gltf, nodes.len());
    if clips.is_empty() {
        return Err("VRMA contains no animations".to_owned());
    }

    let mut humanoid_nodes = BTreeMap::new();
    if let Some(hb) = root
        .get("extensions")
        .and_then(|e| e.get("VRMC_vrm_animation"))
        .and_then(|a| a.get("humanoid"))
        .and_then(|h| h.get("humanBones"))
        .and_then(JsonValue::as_object)
    {
        for (bone_name, val) in hb {
            if let Some(node) = val.get("node").and_then(JsonValue::as_usize)
                && node < nodes.len()
            {
                humanoid_nodes.insert(bone_name.clone(), node);
            }
        }
    }
    if humanoid_nodes.is_empty() {
        return Err("VRMA missing VRMC_vrm_animation.humanoid.humanBones".to_owned());
    }

    let mut expression_nodes = Vec::new();
    if let Some(presets) = root
        .get("extensions")
        .and_then(|e| e.get("VRMC_vrm_animation"))
        .and_then(|a| a.get("expressions"))
        .and_then(|ex| ex.get("preset"))
        .and_then(JsonValue::as_object)
    {
        for (expr_name, val) in presets {
            if let Some(std_expr) = StandardExpression::from_preset_name(expr_name)
                && let Some(node) = val.get("node").and_then(JsonValue::as_usize)
                && node < nodes.len()
            {
                expression_nodes.push((std_expr, node));
            }
        }
    }

    let (rest_world_mats, parent_rest_world_rots) = compute_nodes_rest_world(&nodes, &topo_order);
    let rest_local_rots: Vec<Quat> = nodes.iter().map(|n| n.rest_rotation.normalize()).collect();

    let hips_node = humanoid_nodes.get("hips").copied();
    let (hips_rest_local_trans, hips_parent_rest_world_mat, source_hips_height) =
        if let Some(hn) = hips_node {
            let parent_mat = nodes[hn]
                .parent
                .and_then(|p| rest_world_mats.get(p).copied())
                .unwrap_or(Mat4::IDENTITY);
            let hips_y = rest_world_mats[hn].translation().y.abs().max(0.05);
            (nodes[hn].rest_translation, parent_mat, hips_y)
        } else {
            (Vec3::ZERO, Mat4::IDENTITY, 1.0)
        };

    let mut out = Vec::with_capacity(clips.len());
    for clip in clips {
        let mut has_hips_translation = false;
        let mut strip_root_motion_xz = false;
        let mut start_hips_xz_delta = Vec3::ZERO;
        let mut end_hips_xz_delta = Vec3::ZERO;

        if let Some(hn) = hips_node {
            for ch in &clip.channels {
                if ch.target_node == hn
                    && let TrackValues::Translation(vals) = &ch.values
                {
                    has_hips_translation = true;
                    let t_start = sample_vec3(&ch.times, vals, ch.interpolation, 0.0);
                    let t_end = sample_vec3(&ch.times, vals, ch.interpolation, clip.duration);
                    let d_start = hips_parent_rest_world_mat
                        .transform_dir(t_start - hips_rest_local_trans);
                    let d_end =
                        hips_parent_rest_world_mat.transform_dir(t_end - hips_rest_local_trans);
                    let dx = d_end.x - d_start.x;
                    let dz = d_end.z - d_start.z;
                    let horiz_drift = (dx * dx + dz * dz).sqrt();
                    if horiz_drift > 0.25 * source_hips_height {
                        strip_root_motion_xz = true;
                        start_hips_xz_delta = Vec3::new(d_start.x, 0.0, d_start.z);
                        end_hips_xz_delta = Vec3::new(d_end.x, 0.0, d_end.z);
                    }
                    break;
                }
            }
        }

        out.push(VrmaClip {
            file_name: file_name.clone(),
            clip,
            humanoid_nodes: humanoid_nodes.clone(),
            expression_nodes: expression_nodes.clone(),
            rest_local_rots: rest_local_rots.clone(),
            parent_rest_world_rots: parent_rest_world_rots.clone(),
            hips_node,
            hips_rest_local_trans,
            hips_parent_rest_world_mat,
            source_hips_height,
            has_hips_translation,
            strip_root_motion_xz,
            start_hips_xz_delta,
            end_hips_xz_delta,
        });
    }
    Ok(out)
}

#[derive(Clone, Debug, Default)]
pub struct VrmaLibrary {
    pub clips: Vec<VrmaClip>,
}

impl VrmaLibrary {
    pub fn load_from_dir(dir: &Path) -> Self {
        let mut files = Vec::new();
        collect_vrma_files(dir, 0, &mut files);
        Self::load_from_paths(files)
    }

    /// Loads only `.vrma` files directly inside `dir` (does not recurse into subdirectories).
    pub fn load_from_dir_flat(dir: &Path) -> Self {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return Self::default();
        };
        let files: Vec<PathBuf> = rd
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("vrma"))
            })
            .collect();
        Self::load_from_paths(files)
    }

    fn load_from_paths(mut files: Vec<PathBuf>) -> Self {
        files.sort();
        let mut clips = Vec::new();
        for path in files {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let label = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("anim.vrma")
                .to_owned();
            if let Ok(mut parsed) = parse_vrma_bytes(&bytes, label) {
                clips.append(&mut parsed);
            }
        }
        Self { clips }
    }

    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    pub fn find_by_name(&self, query: &str) -> Option<usize> {
        let q = query.trim().strip_prefix("vrma:").unwrap_or(query.trim());
        let ql = q.to_lowercase();
        let stem_of = |name: &str| {
            Path::new(name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(name)
                .to_lowercase()
        };
        if let Some(idx) = self
            .clips
            .iter()
            .position(|c| c.file_name.to_lowercase() == ql || stem_of(&c.file_name) == ql || c.clip.name.to_lowercase() == ql)
        {
            return Some(idx);
        }
        self.clips.iter().position(|c| {
            c.file_name.to_lowercase().contains(&ql) || c.clip.name.to_lowercase().contains(&ql)
        })
    }
}

fn collect_vrma_files(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_file() {
            let is_vrma = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("vrma"));
            if is_vrma {
                out.push(path);
            }
        } else if path.is_dir() && depth < 1 {
            collect_vrma_files(&path, depth + 1, out);
        }
    }
}

/// Cached rest-pose transforms for a target `VrmModel` used by VRMA retargeting.
#[derive(Clone, Debug, Default)]
pub struct TargetRigCache {
    pub rest_world_mats: Vec<Mat4>,
    pub parent_rest_world_rots: Vec<Quat>,
    pub hips_parent_rest_world_mat: Mat4,
    pub hips_parent_inv_mat: Mat4,
    pub hips_height: f32,
    pub rest_min_foot_y: f32,
    pub left_foot_chain: Vec<usize>,
    pub right_foot_chain: Vec<usize>,
    pub has_humanoid: bool,
}

fn build_chain_from_hips(nodes: &[VrmNode], hips: usize, target: Option<usize>) -> Vec<usize> {
    let Some(mut cur) = target else {
        return Vec::new();
    };
    if cur >= nodes.len() || cur == hips {
        return Vec::new();
    }
    let mut chain = Vec::with_capacity(6);
    let mut guard = 0usize;
    while cur != hips && guard < 16 {
        chain.push(cur);
        match nodes[cur].parent {
            Some(p) if p < nodes.len() => cur = p,
            _ => return Vec::new(),
        }
        guard += 1;
    }
    if cur != hips {
        return Vec::new();
    }
    chain.reverse();
    chain
}

impl TargetRigCache {
    pub fn build(model: &VrmModel) -> Self {
        let (rest_world_mats, parent_rest_world_rots) =
            compute_nodes_rest_world(&model.nodes, &model.topo_order);
        let (
            hips_parent_rest_world_mat,
            hips_parent_inv_mat,
            hips_height,
            left_foot_chain,
            right_foot_chain,
            rest_min_foot_y,
        ) = if let Some(hips) = model.humanoid.hips
            && hips < model.nodes.len()
        {
            let parent_mat = model.nodes[hips]
                .parent
                .and_then(|p| rest_world_mats.get(p).copied())
                .unwrap_or(Mat4::IDENTITY);
            let parent_inv = parent_mat.inverse_trs();
            let h = (rest_world_mats[hips].translation().y - model.min_y).max(0.05);
            let left_chain = build_chain_from_hips(&model.nodes, hips, model.humanoid.left_foot);
            let right_chain = build_chain_from_hips(&model.nodes, hips, model.humanoid.right_foot);
            let left_y = left_chain
                .last()
                .and_then(|&idx| rest_world_mats.get(idx))
                .map(|m| m.translation().y);
            let right_y = right_chain
                .last()
                .and_then(|&idx| rest_world_mats.get(idx))
                .map(|m| m.translation().y);
            let min_foot_y = match (left_y, right_y) {
                (Some(l), Some(r)) => l.min(r),
                (Some(l), None) => l,
                (None, Some(r)) => r,
                (None, None) => 0.0,
            };
            (
                parent_mat,
                parent_inv,
                h,
                left_chain,
                right_chain,
                min_foot_y,
            )
        } else {
            (Mat4::IDENTITY, Mat4::IDENTITY, 1.0, Vec::new(), Vec::new(), 0.0)
        };
        let has_humanoid = model.humanoid.hips.is_some() && model.humanoid_map.len() >= 4;
        Self {
            rest_world_mats,
            parent_rest_world_rots,
            hips_parent_rest_world_mat,
            hips_parent_inv_mat,
            hips_height,
            rest_min_foot_y,
            left_foot_chain,
            right_foot_chain,
            has_humanoid,
        }
    }
}

/// Per-clip calibration options for VRMA evaluation.
#[derive(Clone, Copy, Debug)]
pub struct VrmaCorrection {
    pub yaw_offset_deg: f32,
    pub hips_y_offset: f32,
    pub auto_ground: bool,
    /// When `true` (e.g. Emote playback), anti-sink lifting is preserved while
    /// downward clamping of lifted/jumping feet is disabled so jump/dance emotes
    /// can naturally leave the ground.
    pub allow_airborne_lift: bool,
}

impl Default for VrmaCorrection {
    fn default() -> Self {
        Self {
            yaw_offset_deg: 0.0,
            hips_y_offset: 0.0,
            auto_ground: true,
            allow_airborne_lift: false,
        }
    }
}

fn compute_min_foot_world_y(
    target_rig: &TargetRigCache,
    dst_hips: usize,
    local_trans: &[Vec3],
    local_rots: &[Quat],
    local_scales: &[Vec3],
) -> Option<f32> {
    if target_rig.left_foot_chain.is_empty() && target_rig.right_foot_chain.is_empty() {
        return None;
    }
    let hips_world = target_rig.hips_parent_rest_world_mat.mul(Mat4::from_trs(
        local_trans[dst_hips],
        local_rots[dst_hips],
        local_scales[dst_hips],
    ));

    let eval_chain = |chain: &[usize]| -> Option<f32> {
        if chain.is_empty() {
            return None;
        }
        let mut m = hips_world;
        for &idx in chain {
            if idx >= local_trans.len() || idx >= local_rots.len() || idx >= local_scales.len() {
                return None;
            }
            m = m.mul(Mat4::from_trs(
                local_trans[idx],
                local_rots[idx],
                local_scales[idx],
            ));
        }
        let y = m.translation().y;
        y.is_finite().then_some(y)
    };

    match (
        eval_chain(&target_rig.left_foot_chain),
        eval_chain(&target_rig.right_foot_chain),
    ) {
        (Some(l), Some(r)) => Some(l.min(r)),
        (Some(l), None) => Some(l),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    }
}

/// Evaluates a `.vrma` clip onto a target humanoid `VrmModel` using canonical T-pose
/// rotation retargeting, pelvis height ratio scaling, yaw calibration, and auto foot grounding.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_vrma_clip(
    vrma: &VrmaClip,
    model: &VrmModel,
    target_rig: &TargetRigCache,
    pose: &PoseInput,
    state: AnimState,
    correction: VrmaCorrection,
    effective_head_yaw_rel_deg: f32,
    time_sec: f32,
    looping: bool,
    local_trans: &mut [Vec3],
    local_rots: &mut [Quat],
    local_scales: &mut [Vec3],
) {
    // Start from target rest pose so un-animated bones stay clean.
    for (i, node) in model.nodes.iter().enumerate() {
        if i < local_trans.len() {
            local_trans[i] = node.rest_translation;
        }
        if i < local_rots.len() {
            local_rots[i] = node.rest_rotation;
        }
        if i < local_scales.len() {
            local_scales[i] = node.rest_scale;
        }
    }

    let t = wrap_clip_time(time_sec, vrma.clip.duration, looping);

    // Sample only source humanoid rotations & hips translation.
    let mut src_rot_by_node: BTreeMap<usize, Quat> = BTreeMap::new();
    let mut src_hips_trans: Option<Vec3> = None;
    for ch in &vrma.clip.channels {
        match &ch.values {
            TrackValues::Rotation(vals) => {
                src_rot_by_node.insert(
                    ch.target_node,
                    sample_quat(&ch.times, vals, ch.interpolation, t),
                );
            }
            TrackValues::Translation(vals) if vrma.hips_node == Some(ch.target_node) => {
                src_hips_trans = Some(sample_vec3(&ch.times, vals, ch.interpolation, t));
            }
            _ => {}
        }
    }

    // Step 1: Canonical T-pose world-space delta rotations keyed by bone name.
    let mut norm_rots: BTreeMap<&str, Quat> = BTreeMap::new();
    for (bone_name, &src_node) in &vrma.humanoid_nodes {
        let Some(&r_src) = src_rot_by_node.get(&src_node) else {
            continue;
        };
        let p_src = vrma
            .parent_rest_world_rots
            .get(src_node)
            .copied()
            .unwrap_or(Quat::IDENTITY);
        let r_src_rest = vrma
            .rest_local_rots
            .get(src_node)
            .copied()
            .unwrap_or(Quat::IDENTITY);
        let q_norm = p_src
            .mul(r_src)
            .mul(r_src_rest.conjugate())
            .mul(p_src.conjugate())
            .normalize();
        norm_rots.insert(bone_name.as_str(), q_norm);
    }

    // Step 2: Fold missing intermediate bones onto their nearest present parent.
    let fallbacks: [(&str, &[&str]); 4] = [
        ("upperChest", &["chest", "spine"]),
        ("chest", &["spine"]),
        ("leftShoulder", &["leftUpperArm"]),
        ("rightShoulder", &["rightUpperArm"]),
    ];
    for (child, parents) in fallbacks {
        if !model.humanoid_map.contains_key(child)
            && let Some(q_child) = norm_rots.remove(child)
        {
            for &parent in parents {
                if model.humanoid_map.contains_key(parent) {
                    let entry = norm_rots.entry(parent).or_insert(Quat::IDENTITY);
                    *entry = entry.mul(q_child).normalize();
                    break;
                }
            }
        }
    }

    // Step 3: Convert canonical world-space rotations into target bone local space.
    let is_vrm0 = model.version == VrmVersion::Vrm0;
    let has_yaw_offset = correction.yaw_offset_deg.abs() > 1e-4;
    let q_yaw = if has_yaw_offset {
        Quat::from_axis_angle(Vec3::Y, correction.yaw_offset_deg.to_radians())
    } else {
        Quat::IDENTITY
    };
    if has_yaw_offset && !norm_rots.contains_key("hips") {
        norm_rots.insert("hips", Quat::IDENTITY);
    }

    for (bone_name, q_norm) in norm_rots {
        let Some(&dst_node) = model.humanoid_map.get(bone_name) else {
            continue;
        };
        if dst_node >= model.nodes.len() || dst_node >= local_rots.len() {
            continue;
        }
        let mut q_target = if is_vrm0 {
            Quat::from_xyzw(-q_norm.x, q_norm.y, -q_norm.z, q_norm.w).normalize()
        } else {
            q_norm
        };
        if has_yaw_offset && bone_name == "hips" {
            q_target = q_yaw.mul(q_target).normalize();
        }
        let p_dst = target_rig
            .parent_rest_world_rots
            .get(dst_node)
            .copied()
            .unwrap_or(Quat::IDENTITY);
        let r_dst_rest = model.nodes[dst_node].rest_rotation.normalize();
        local_rots[dst_node] = p_dst
            .conjugate()
            .mul(q_target)
            .mul(p_dst)
            .mul(r_dst_rest)
            .normalize();
    }

    // Step 4: Retarget hips translation scaled by pelvis height ratio.
    if vrma.has_hips_translation
        && let (Some(t_src), Some(dst_hips)) = (src_hips_trans, model.humanoid.hips)
        && dst_hips < model.nodes.len()
        && dst_hips < local_trans.len()
    {
        let mut delta_world_src = vrma
            .hips_parent_rest_world_mat
            .transform_dir(t_src - vrma.hips_rest_local_trans);
        if vrma.strip_root_motion_xz && vrma.clip.duration > 1e-5 {
            let frac = (t / vrma.clip.duration).clamp(0.0, 1.0);
            let drift = vrma
                .start_hips_xz_delta
                .lerp(vrma.end_hips_xz_delta, frac);
            delta_world_src.x -= drift.x;
            delta_world_src.z -= drift.z;
        }
        let ratio = (target_rig.hips_height / vrma.source_hips_height.max(0.05)).clamp(0.15, 5.0);
        let scaled = delta_world_src * ratio;
        let mut delta_world_dst = if is_vrm0 {
            Vec3::new(-scaled.x, scaled.y, -scaled.z)
        } else {
            scaled
        };
        if has_yaw_offset {
            delta_world_dst = q_yaw.rotate_vec3(delta_world_dst);
        }
        let delta_local_dst = target_rig.hips_parent_inv_mat.transform_dir(delta_world_dst);
        if delta_local_dst.is_finite() {
            local_trans[dst_hips] = model.nodes[dst_hips].rest_translation + delta_local_dst;
        }
    }

    // Step 4b: Lightweight 2-chain FK Auto Foot Grounding (Y-Clamp) + manual hips_y_offset.
    if let Some(dst_hips) = model.humanoid.hips
        && dst_hips < model.nodes.len()
        && dst_hips < local_trans.len()
        && dst_hips < local_rots.len()
        && dst_hips < local_scales.len()
    {
        let is_grounded_state = matches!(
            state,
            AnimState::Idle
                | AnimState::Walk
                | AnimState::Run
                | AnimState::CrouchIdle
                | AnimState::CrouchWalk
                | AnimState::Land
        );
        let mut dy_world = 0.0f32;
        if correction.auto_ground
            && is_grounded_state
            && let Some(min_foot_y) = compute_min_foot_world_y(
                target_rig,
                dst_hips,
                local_trans,
                local_rots,
                local_scales,
            )
        {
            if min_foot_y < target_rig.rest_min_foot_y - 0.01 {
                dy_world = target_rig.rest_min_foot_y - min_foot_y;
            } else if !correction.allow_airborne_lift
                && matches!(state, AnimState::Idle | AnimState::CrouchIdle)
                && min_foot_y > target_rig.rest_min_foot_y + 0.02
            {
                let excess = min_foot_y - (target_rig.rest_min_foot_y + 0.02);
                let blend = (excess / 0.03).clamp(0.0, 1.0);
                dy_world = (target_rig.rest_min_foot_y - min_foot_y) * blend;
            }
        }
        dy_world += correction.hips_y_offset;
        if dy_world.abs() > 1e-5 {
            let delta_local = target_rig
                .hips_parent_inv_mat
                .transform_dir(Vec3::new(0.0, dy_world, 0.0));
            if delta_local.is_finite() {
                local_trans[dst_hips] += delta_local;
            }
        }
    }

    // Step 5: Gentle additive look-at distributed across chest/upper_chest/neck/head so mouse look
    // stays responsive and natural during VRMA playback.
    {
        let sign = if is_vrm0 { -1.0 } else { 1.0 };
        let hy = ((-effective_head_yaw_rel_deg).to_radians() * 0.85).clamp(-1.2, 1.2);
        let hp = (pose.head_pitch_deg.to_radians() * 0.75).clamp(-0.85, 0.85) * sign;
        apply_distributed_look_at(
            model,
            hy,
            hp,
            !pose.swimming && !pose.gliding,
            &target_rig.parent_rest_world_rots,
            local_rots,
        );
    }
}

// ============================================================================
// Upper-Body Mask & Layered Action Blending (Attack / Mining While Moving)
// ============================================================================

const UPPER_ACTION_FADE_IN_SEC: f32 = 0.06;
const UPPER_ACTION_FADE_OUT_SEC: f32 = 0.12;

/// Per-node blend weights for upper-body layered actions.
/// Includes `spine` (`0.65`), `chest`, `upper_chest`, `neck`, `head`, clavicles, arms, hands,
/// and all 30 finger bones (`1.0`). Explicitly excludes `hips`, legs, feet, and toes (`0.0`).
#[derive(Clone, Debug, Default)]
pub struct UpperBodyMask {
    weights: Vec<f32>,
}

impl UpperBodyMask {
    pub fn build(model: &VrmModel) -> Self {
        let mut weights = vec![0.0f32; model.nodes.len()];
        let mut mark = |opt: Option<usize>, w: f32| {
            if let Some(idx) = opt
                && idx < weights.len()
            {
                weights[idx] = w;
            }
        };
        let hb = model.humanoid;
        mark(hb.spine, 0.65);
        mark(hb.chest, 1.0);
        mark(hb.upper_chest, 1.0);
        mark(hb.neck, 1.0);
        mark(hb.head, 1.0);
        mark(hb.left_shoulder, 1.0);
        mark(hb.right_shoulder, 1.0);
        mark(hb.left_upper_arm, 1.0);
        mark(hb.left_lower_arm, 1.0);
        mark(hb.left_hand, 1.0);
        mark(hb.right_upper_arm, 1.0);
        mark(hb.right_lower_arm, 1.0);
        mark(hb.right_hand, 1.0);

        let mut mark_hand = |hand: crate::vrm::HandBones| {
            for f in [hand.thumb, hand.index, hand.middle, hand.ring, hand.little] {
                mark(f.proximal, 1.0);
                mark(f.intermediate, 1.0);
                mark(f.distal, 1.0);
            }
        };
        mark_hand(hb.left_fingers);
        mark_hand(hb.right_fingers);

        Self { weights }
    }

    pub fn weight(&self, node_idx: usize) -> f32 {
        self.weights.get(node_idx).copied().unwrap_or(0.0)
    }

    pub fn contains(&self, node_idx: usize) -> bool {
        self.weight(node_idx) > 0.0
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct UpperBodyActionLayer {
    active: bool,
    weight: f32,
    time: f32,
    clip: Option<ResolvedBinding>,
}

impl UpperBodyActionLayer {
    fn reset(&mut self) {
        self.active = false;
        self.weight = 0.0;
        self.time = 0.0;
        self.clip = None;
    }
}

// ============================================================================
// State Machine & 0.15s Cross-Fade Controller
// ============================================================================

const EMOTE_EXIT_FADE_SEC: f32 = 0.18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipSource {
    PackVrma(usize),
    Embedded(usize),
    GlobalVrma(usize),
}

#[derive(Clone, Copy, Debug)]
struct ResolvedBinding {
    source: ClipSource,
    speed: f32,
    looping: bool,
    yaw_offset_deg: f32,
    hips_y_offset: f32,
    auto_ground: bool,
    disable_overlays: bool,
}

impl ResolvedBinding {
    fn from_source(source: ClipSource, speed: f32, looping: bool) -> Self {
        Self {
            source,
            speed,
            looping,
            yaw_offset_deg: 0.0,
            hips_y_offset: 0.0,
            auto_ground: true,
            disable_overlays: false,
        }
    }

    fn from_override(source: ClipSource, ov: &StateOverride, state: AnimState) -> Self {
        Self {
            source,
            speed: ov.speed,
            looping: ov.looping.unwrap_or(state.is_looping()),
            yaw_offset_deg: ov.yaw_offset_deg,
            hips_y_offset: ov.hips_y_offset,
            auto_ground: ov.auto_ground,
            disable_overlays: ov.disable_overlays,
        }
    }

    fn correction(self, allow_airborne_lift: bool) -> VrmaCorrection {
        VrmaCorrection {
            yaw_offset_deg: self.yaw_offset_deg,
            hips_y_offset: self.hips_y_offset,
            auto_ground: self.auto_ground,
            allow_airborne_lift,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ActiveLayer {
    Procedural(AnimState),
    Clip {
        state: AnimState,
        binding: ResolvedBinding,
        time: f32,
    },
    Emote {
        binding: ResolvedBinding,
        time: f32,
    },
}

impl ActiveLayer {
    fn state(&self) -> AnimState {
        match *self {
            ActiveLayer::Procedural(s) => s,
            ActiveLayer::Clip { state, .. } => state,
            ActiveLayer::Emote { .. } => AnimState::Idle,
        }
    }

    fn matches_target(&self, state: AnimState, binding: Option<ResolvedBinding>) -> bool {
        match (*self, binding) {
            (ActiveLayer::Procedural(s), None) => s == state,
            (ActiveLayer::Clip { state: s, binding: b, .. }, Some(tb)) => {
                s == state && b.source == tb.source
            }
            _ => false,
        }
    }
}

pub struct AnimController {
    enabled: bool,
    cross_fade_override: Option<f32>,
    target_rig: TargetRigCache,
    upper_mask: UpperBodyMask,
    upper_action: UpperBodyActionLayer,
    bindings: [Option<ResolvedBinding>; AnimState::COUNT],
    current_state: AnimState,
    current_layer: ActiveLayer,
    requested_emote: Option<ResolvedBinding>,
    emote_retrigger: bool,
    emote_stop_requested: bool,
    blend_active: bool,
    has_last_pose: bool,
    fade_elapsed: f32,
    fade_duration: f32,
    // Full-skeleton Pose Snapshot & scratch buffers
    snap_trans: Vec<Vec3>,
    snap_rots: Vec<Quat>,
    snap_scales: Vec<Vec3>,
    last_trans: Vec<Vec3>,
    last_rots: Vec<Quat>,
    last_scales: Vec<Vec3>,
    upper_trans: Vec<Vec3>,
    upper_rots: Vec<Quat>,
    upper_scales: Vec<Vec3>,
    scratch_world: Vec<Mat4>,
    // Procedural critically damped posture weights, natural hand pose layer & eye look-at
    proc_damp: ProceduralDampState,
    hand_ctrl: HandPoseController,
    eye_ctrl: EyeLookController,
    eye_is_blinking: bool,
    // Sampled expression weights from active .vrma / .glb clip (empty when none present)
    clip_expr_weights: Vec<(StandardExpression, f32)>,
    scratch_weights: Vec<f32>,
    // State machine hysteresis & landing timer
    prev_world_pos: Option<[f64; 3]>,
    smoothed_vy: f32,
    smoothed_horiz_speed: f32,
    clip_speed_scale: f32,
    was_running: bool,
    was_walking: bool,
    was_swinging: bool,
    was_on_ground: bool,
    land_timer: f32,
    last_source_label: String,
    active_clip_count: usize,
    active_pack_vrma_count: usize,
    active_global_vrma_count: usize,
}

impl Default for AnimController {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimController {
    pub fn new() -> Self {
        Self {
            enabled: true,
            cross_fade_override: None,
            target_rig: TargetRigCache::default(),
            upper_mask: UpperBodyMask::default(),
            upper_action: UpperBodyActionLayer::default(),
            bindings: [None; AnimState::COUNT],
            current_state: AnimState::Idle,
            current_layer: ActiveLayer::Procedural(AnimState::Idle),
            requested_emote: None,
            emote_retrigger: false,
            emote_stop_requested: false,
            blend_active: false,
            has_last_pose: false,
            fade_elapsed: 0.0,
            fade_duration: DEFAULT_CROSS_FADE_SEC,
            snap_trans: Vec::new(),
            snap_rots: Vec::new(),
            snap_scales: Vec::new(),
            last_trans: Vec::new(),
            last_rots: Vec::new(),
            last_scales: Vec::new(),
            upper_trans: Vec::new(),
            upper_rots: Vec::new(),
            upper_scales: Vec::new(),
            scratch_world: Vec::new(),
            proc_damp: ProceduralDampState::default(),
            hand_ctrl: HandPoseController::default(),
            eye_ctrl: EyeLookController::new(),
            eye_is_blinking: false,
            clip_expr_weights: Vec::new(),
            scratch_weights: Vec::new(),
            prev_world_pos: None,
            smoothed_vy: 0.0,
            smoothed_horiz_speed: 0.0,
            clip_speed_scale: 1.0,
            was_running: false,
            was_walking: false,
            was_swinging: false,
            was_on_ground: true,
            land_timer: 0.0,
            last_source_label: "procedural".to_owned(),
            active_clip_count: 0,
            active_pack_vrma_count: 0,
            active_global_vrma_count: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            self.reset();
        }
    }

    pub fn current_state(&self) -> AnimState {
        self.current_state
    }

    pub fn current_source_label(&self) -> &str {
        &self.last_source_label
    }

    pub fn cross_fade_sec(&self) -> f32 {
        self.cross_fade_override.unwrap_or(DEFAULT_CROSS_FADE_SEC)
    }

    pub fn smoothed_body_yaw_deg(&self) -> f32 {
        self.proc_damp.smoothed_body_yaw_deg
    }

    pub fn rest_world_mats(&self) -> &[Mat4] {
        &self.target_rig.rest_world_mats
    }

    pub fn set_eye_blinking(&mut self, is_blinking: bool) {
        self.eye_is_blinking = is_blinking;
    }

    /// Returns Mode-B eye look-at blendshape weights when the model lacks eye bones;
    /// returns `EyeLookWeights::ZERO` when bone-driven eyes are active.
    pub fn eye_look_expressions(&self, model: &VrmModel) -> EyeLookWeights {
        if model.humanoid.has_eyes() {
            EyeLookWeights::ZERO
        } else {
            self.eye_ctrl.expression_weights()
        }
    }

    /// Returns expression weights sampled from the active `.vrma` or `.glb` clip (empty when none).
    pub fn clip_expr_weights(&self) -> &[(StandardExpression, f32)] {
        &self.clip_expr_weights
    }

    pub fn is_emote_playing(&self) -> bool {
        self.requested_emote.is_some() || matches!(self.current_layer, ActiveLayer::Emote { .. })
    }

    /// Returns the canonical query key (`pack:<file>` / `glb:<name>` / `global:<file>`) of the
    /// currently active or pending Emote, matching `UiEmoteItem.query`.
    pub fn active_emote_query(
        &self,
        model: &VrmModel,
        pack_vrma: &VrmaLibrary,
        global_vrma: &VrmaLibrary,
    ) -> Option<String> {
        let binding = self.requested_emote.or(match self.current_layer {
            ActiveLayer::Emote { binding, .. } => Some(binding),
            _ => None,
        })?;
        Some(format_source_short(
            binding.source,
            model,
            pack_vrma,
            global_vrma,
        ))
    }

    /// Starts an Emote / preview playback from Pack VRMA -> Global VRMA -> Embedded clips.
    /// Automatically interrupts back to normal locomotion on movement (`horiz_speed > 0.25`),
    /// jumping, crouching, or taking damage with a smooth `0.18s` cross-fade.
    pub fn play_emote(
        &mut self,
        query: &str,
        looping: bool,
        speed: f32,
        model: &VrmModel,
        pack_vrma: &VrmaLibrary,
        global_vrma: &VrmaLibrary,
    ) -> Result<String, String> {
        let source = resolve_clip_query_emote(
            query,
            model,
            pack_vrma,
            global_vrma,
            self.target_rig.has_humanoid,
        )?;
        let spd = if speed.is_finite() {
            speed.clamp(0.05, 8.0)
        } else {
            1.0
        };
        let binding = ResolvedBinding::from_source(source, spd, looping);
        self.requested_emote = Some(binding);
        self.emote_retrigger = true;
        self.emote_stop_requested = false;
        let mode_str = if looping { "loop" } else { "once" };
        Ok(format!(
            "{} ({mode_str}, {spd:.2}x)",
            format_source_with_layer(source, model, pack_vrma, global_vrma)
        ))
    }

    /// Stops any active Emote playback with a smooth `0.18s` cross-fade back to normal state.
    pub fn stop_emote(&mut self) -> bool {
        if self.requested_emote.is_some() || matches!(self.current_layer, ActiveLayer::Emote { .. }) {
            self.requested_emote = None;
            self.emote_retrigger = false;
            self.emote_stop_requested = true;
            true
        } else {
            false
        }
    }

    /// Hot-binds a single `AnimState` to a clip (`pack:`/`glb:`/`global:` or keyword) or `procedural`.
    pub fn bind_state(
        &mut self,
        state: AnimState,
        target: &str,
        model: &VrmModel,
        pack_vrma: &VrmaLibrary,
        global_vrma: &VrmaLibrary,
    ) -> Result<String, String> {
        let trimmed = target.trim();
        let slot = state as usize;
        if trimmed.eq_ignore_ascii_case("procedural")
            || trimmed.eq_ignore_ascii_case("proc")
            || trimmed.eq_ignore_ascii_case("none")
        {
            self.bindings[slot] = None;
            return Ok(format!("{} -> [Procedural]", state.as_key()));
        }
        let source = resolve_clip_query_bind(
            trimmed,
            model,
            pack_vrma,
            global_vrma,
            self.target_rig.has_humanoid,
        )?;
        self.bindings[slot] = Some(ResolvedBinding::from_source(source, 1.0, state.is_looping()));
        Ok(format!(
            "{} -> {}",
            state.as_key(),
            format_source_with_layer(source, model, pack_vrma, global_vrma)
        ))
    }

    pub fn reset(&mut self) {
        self.current_state = AnimState::Idle;
        self.current_layer = ActiveLayer::Procedural(AnimState::Idle);
        self.requested_emote = None;
        self.emote_retrigger = false;
        self.emote_stop_requested = false;
        self.upper_action.reset();
        self.blend_active = false;
        self.has_last_pose = false;
        self.fade_elapsed = 0.0;
        self.proc_damp.reset();
        self.hand_ctrl.reset();
        self.eye_ctrl.reset();
        self.eye_is_blinking = false;
        self.clip_expr_weights.clear();
        self.prev_world_pos = None;
        self.smoothed_vy = 0.0;
        self.smoothed_horiz_speed = 0.0;
        self.clip_speed_scale = 1.0;
        self.was_running = false;
        self.was_walking = false;
        self.was_swinging = false;
        self.was_on_ground = true;
        self.land_timer = 0.0;
        self.last_source_label = "procedural".to_owned();
    }

    /// Recomputes target rig cache and 3-layer state -> clip bindings:
    /// Layer 1: Character Pack VRMA (`pack_vrma`) / Embedded `.glb` + `pack.json`/`.anim.json` overrides
    /// Layer 2: Global VRMA (`global_vrma`)
    /// Layer 3: Procedural fallback (`None`)
    pub fn rebuild(
        &mut self,
        model: &VrmModel,
        pack_vrma: &VrmaLibrary,
        global_vrma: &VrmaLibrary,
    ) {
        self.target_rig = TargetRigCache::build(model);
        self.upper_mask = UpperBodyMask::build(model);
        self.hand_ctrl.rebuild(model, &self.target_rig.rest_world_mats);
        self.cross_fade_override = model
            .anim_overrides
            .as_ref()
            .and_then(|c| c.cross_fade_sec);
        let use_vrma = self.target_rig.has_humanoid
            && model
                .anim_overrides
                .as_ref()
                .and_then(|c| c.use_vrma)
                .unwrap_or(true);

        let pack_vrma_names: Vec<String> = pack_vrma.clips.iter().map(VrmaClip::match_name).collect();
        let embedded_names: Vec<String> = model.animations.iter().map(|c| c.name.clone()).collect();
        let global_vrma_names: Vec<String> =
            global_vrma.clips.iter().map(VrmaClip::match_name).collect();
        let has_embedded = !model.animations.is_empty();

        let mut bindings: [Option<ResolvedBinding>; AnimState::COUNT] = [None; AnimState::COUNT];
        let mut any_embedded_matched = false;

        for (slot, state) in AnimState::ALL.iter().copied().enumerate() {
            // 1. Explicit `pack.json` / `<file>.anim.json` override
            if let Some(ov) = model
                .anim_overrides
                .as_ref()
                .and_then(|c| c.states.get(&state))
            {
                match &ov.selector {
                    ClipSelector::Disabled => {
                        bindings[slot] = None;
                    }
                    ClipSelector::Index(idx) => {
                        if *idx < model.animations.len() {
                            bindings[slot] = Some(ResolvedBinding::from_override(
                                ClipSource::Embedded(*idx),
                                ov,
                                state,
                            ));
                            any_embedded_matched = true;
                        }
                    }
                    ClipSelector::Name(name) => {
                        if let Ok(src) =
                            resolve_clip_query_bind(name, model, pack_vrma, global_vrma, use_vrma)
                        {
                            if matches!(src, ClipSource::Embedded(_)) {
                                any_embedded_matched = true;
                            }
                            bindings[slot] =
                                Some(ResolvedBinding::from_override(src, ov, state));
                        }
                    }
                }
                continue;
            }

            // 2. Layer 1a: Character Pack exclusive `.vrma` matched by keyword
            if use_vrma && let Some(idx) = best_match_index(&pack_vrma_names, state) {
                bindings[slot] = Some(ResolvedBinding::from_source(
                    ClipSource::PackVrma(idx),
                    1.0,
                    state.is_looping(),
                ));
                continue;
            }

            // 3. Layer 1b: Embedded `.glb` clip matched by keyword
            if let Some(idx) = best_match_index(&embedded_names, state) {
                bindings[slot] = Some(ResolvedBinding::from_source(
                    ClipSource::Embedded(idx),
                    1.0,
                    state.is_looping(),
                ));
                any_embedded_matched = true;
                continue;
            }

            // 4. Layer 2: Global `.vrma` clip matched by keyword
            if use_vrma && let Some(idx) = best_match_index(&global_vrma_names, state) {
                bindings[slot] = Some(ResolvedBinding::from_source(
                    ClipSource::GlobalVrma(idx),
                    1.0,
                    state.is_looping(),
                ));
            }
            // Layer 3: None -> Procedural fallback
        }

        // Fallback: if Run has no direct clip, speed up Walk clip by 1.35x.
        let walk_slot = AnimState::Walk as usize;
        let run_slot = AnimState::Run as usize;
        if bindings[run_slot].is_none()
            && !model
                .anim_overrides
                .as_ref()
                .is_some_and(|c| c.states.contains_key(&AnimState::Run))
            && let Some(walk_bind) = bindings[walk_slot]
        {
            bindings[run_slot] = Some(ResolvedBinding {
                speed: walk_bind.speed * 1.35,
                looping: true,
                ..walk_bind
            });
        }

        // Fallback: if CrouchWalk has no direct clip, reuse CrouchIdle clip.
        let crouch_idle_slot = AnimState::CrouchIdle as usize;
        let crouch_walk_slot = AnimState::CrouchWalk as usize;
        if bindings[crouch_walk_slot].is_none()
            && !model
                .anim_overrides
                .as_ref()
                .is_some_and(|c| c.states.contains_key(&AnimState::CrouchWalk))
            && let Some(crouch_bind) = bindings[crouch_idle_slot]
        {
            bindings[crouch_walk_slot] = Some(crouch_bind);
        }

        // For non-humanoid `.glb` models with embedded clips, guarantee animation playback
        // even when clip names do not match keywords or some states are missing.
        if has_embedded && !self.target_rig.has_humanoid {
            let fallback_idle = bindings[AnimState::Idle as usize]
                .or(if !any_embedded_matched {
                    Some(ResolvedBinding::from_source(
                        ClipSource::Embedded(0),
                        1.0,
                        true,
                    ))
                } else {
                    bindings[walk_slot]
                });
            let fallback_move = bindings[walk_slot].or(fallback_idle);
            for (slot, state) in AnimState::ALL.iter().copied().enumerate() {
                if model
                    .anim_overrides
                    .as_ref()
                    .is_some_and(|c| c.states.contains_key(&state))
                {
                    continue;
                }
                if bindings[slot].is_none() {
                    bindings[slot] = match state {
                        AnimState::Idle
                        | AnimState::CrouchIdle
                        | AnimState::Land
                        | AnimState::Ride => fallback_idle,
                        AnimState::Walk
                        | AnimState::Run
                        | AnimState::CrouchWalk
                        | AnimState::Swim
                        | AnimState::TreadWater => fallback_move,
                        AnimState::JumpRise | AnimState::FallLoop | AnimState::Glide => {
                            fallback_move.or(fallback_idle)
                        }
                        AnimState::Attack => None,
                    };
                }
            }
        }

        self.bindings = bindings;
        self.active_clip_count = model.animations.len();
        self.active_pack_vrma_count = if use_vrma { pack_vrma.clips.len() } else { 0 };
        self.active_global_vrma_count = if use_vrma { global_vrma.clips.len() } else { 0 };
        self.reset();
    }

    pub fn binding_summary_lines(
        &self,
        model: &VrmModel,
        pack_vrma: &VrmaLibrary,
        global_vrma: &VrmaLibrary,
    ) -> Vec<String> {
        let mut lines = vec![format!(
            "§b[VRM] 動畫系統: §f{} §7| §fCross-Fade={:.2}s §7| §f專屬VRMA={} §7| §f內嵌={} §7| §f全域VRMA={}",
            if self.enabled { "開" } else { "關" },
            self.cross_fade_sec(),
            self.active_pack_vrma_count,
            self.active_clip_count,
            self.active_global_vrma_count
        )];
        let playing_label = if matches!(self.current_layer, ActiveLayer::Emote { .. }) {
            format!("emote ({})", self.last_source_label)
        } else {
            format!("{} ({})", self.current_state.as_key(), self.last_source_label)
        };
        lines.push(format!("§b[VRM] 目前播放: §f{playing_label}"));
        let mut parts = Vec::new();
        for (slot, state) in AnimState::ALL.iter().copied().enumerate() {
            let desc = match self.bindings[slot] {
                Some(b) => format_source_short(b.source, model, pack_vrma, global_vrma),
                None => "proc".to_owned(),
            };
            parts.push(format!("{}={}", state.as_key(), desc));
        }
        lines.push(format!("§7對應: {}", parts.join(" | ")));
        lines
    }

    /// Detailed 13-state diagnostic listing showing exact layer (`[Pack]` / `[Embedded]` / `[Global]` / `[Procedural]`).
    pub fn status_lines(
        &self,
        model: &VrmModel,
        pack_vrma: &VrmaLibrary,
        global_vrma: &VrmaLibrary,
    ) -> Vec<String> {
        let is_emote = matches!(self.current_layer, ActiveLayer::Emote { .. });
        let mut lines = vec![format!(
            "§b[VRM] 13 狀態動畫診斷 §7(開關={}, 專屬={}, 內嵌={}, 全域={})",
            if self.enabled { "開" } else { "關" },
            self.active_pack_vrma_count,
            self.active_clip_count,
            self.active_global_vrma_count
        )];
        if is_emote {
            lines.push(format!("§d▶ 目前正在播放 Emote: §f{}", self.last_source_label));
        } else {
            lines.push(format!(
                "§a▶ 目前狀態: §f{} §7({})",
                self.current_state.as_key(),
                self.last_source_label
            ));
        }
        for (slot, state) in AnimState::ALL.iter().copied().enumerate() {
            let is_cur = !is_emote && self.current_state == state;
            let prefix = if is_cur { "§a▶ " } else { "§7• " };
            let target = if !self.enabled {
                "§8[Procedural] (已停用外部動畫)".to_owned()
            } else {
                match self.bindings[slot] {
                    Some(b) => format_source_with_layer_colored(b.source, model, pack_vrma, global_vrma),
                    None => "§7[Procedural]".to_owned(),
                }
            };
            lines.push(format!("{prefix}§f{} §7-> {target}", state.as_key()));
        }
        lines
    }

    fn update_kinematics(&mut self, pose: &PoseInput) {
        let dt = pose.dt_sec.max(0.001);
        if let Some(prev) = self.prev_world_pos {
            let dx = pose.world_pos[0] - prev[0];
            let dy = pose.world_pos[1] - prev[1];
            let dz = pose.world_pos[2] - prev[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            if dist_sq > 16.0 || !dist_sq.is_finite() {
                self.smoothed_vy = 0.0;
                self.smoothed_horiz_speed = 0.0;
            } else {
                let raw_vy = (dy as f32) / dt;
                let raw_h = ((dx * dx + dz * dz).sqrt() as f32) / dt;
                let alpha = (dt / 0.08).clamp(0.05, 0.5);
                if raw_vy.abs() > 0.01 {
                    self.smoothed_vy += (raw_vy - self.smoothed_vy) * alpha;
                } else {
                    self.smoothed_vy *= 0.85;
                }
                self.smoothed_horiz_speed += (raw_h - self.smoothed_horiz_speed) * alpha;
            }
        }
        self.prev_world_pos = Some(pose.world_pos);
    }

    fn select_state(
        &mut self,
        pose: &PoseInput,
        dt: f32,
    ) -> (AnimState, Option<ResolvedBinding>, bool, bool) {
        let speed = pose.walk_speed;
        let h = if pose.horiz_speed > 1e-4 {
            pose.horiz_speed
        } else {
            self.smoothed_horiz_speed
        };
        let walking = if self.was_walking {
            speed > 0.04 || h > 0.25
        } else {
            speed > 0.08 || h > 0.45
        };
        let running = walking
            && (pose.sprinting
                || if self.was_running {
                    h > 4.55
                } else {
                    h > 4.95 || (speed > 0.92 && h > 4.75)
                });
        self.was_walking = walking;
        self.was_running = running;

        let swinging = detect_attack_swing(pose);
        let just_swung = swinging && !self.was_swinging;
        self.was_swinging = swinging;

        let gliding = pose.gliding;
        let swimming = !gliding && pose.swimming;
        let riding = !gliding && !swimming && pose.riding;
        let treading_water = !gliding && !swimming && !riding && pose.in_water && !pose.on_ground;
        let crouch_active = !gliding && !swimming && !riding && pose.crouching;

        // Detect landing moment with meaningful impact impulse
        if !self.was_on_ground
            && pose.on_ground
            && pose.landing_impulse > 0.15
            && !riding
            && !swimming
            && !gliding
        {
            self.land_timer = 0.18;
        } else if !pose.on_ground || riding || swimming || gliding {
            self.land_timer = 0.0;
        } else {
            self.land_timer = (self.land_timer - dt).max(0.0);
        }
        self.was_on_ground = pose.on_ground;

        // Determine base locomotion / posture state first.
        let base_state = if riding {
            AnimState::Ride
        } else if gliding {
            AnimState::Glide
        } else if swimming {
            AnimState::Swim
        } else if treading_water {
            AnimState::TreadWater
        } else if !pose.on_ground {
            if pose.is_rising || (!pose.is_falling && self.smoothed_vy > 0.35) {
                AnimState::JumpRise
            } else {
                AnimState::FallLoop
            }
        } else if self.land_timer > 0.0 && !crouch_active {
            AnimState::Land
        } else if crouch_active {
            if walking {
                AnimState::CrouchWalk
            } else {
                AnimState::CrouchIdle
            }
        } else if running {
            AnimState::Run
        } else if walking {
            AnimState::Walk
        } else {
            AnimState::Idle
        };

        // Full-body Attack is only allowed when stationary (Idle / CrouchIdle) AND an Attack clip
        // is bound. While moving, airborne, or swimming, Base Layer stays on locomotion and
        // `UpperBodyActionLayer` handles the attack overlay without interrupting leg gait.
        let is_stationary = matches!(base_state, AnimState::Idle | AnimState::CrouchIdle);
        let attack_bind = if self.enabled {
            self.bindings[AnimState::Attack as usize]
        } else {
            None
        };
        let full_body_attack = if is_stationary && attack_bind.is_some() {
            if let ActiveLayer::Clip {
                state: AnimState::Attack,
                time,
                ..
            } = self.current_layer
            {
                let finished = time >= self.last_clip_hint_duration();
                if swinging && (!finished || just_swung) {
                    true
                } else {
                    !finished && !just_swung
                }
            } else {
                swinging
            }
        } else {
            false
        };

        let state = if full_body_attack {
            AnimState::Attack
        } else {
            base_state
        };

        let binding = if self.enabled {
            if state == AnimState::Ride
                && self.target_rig.has_humanoid
                && self.bindings[state as usize].is_none()
            {
                None
            } else {
                self.bindings[state as usize]
            }
        } else {
            None
        };
        (state, binding, swinging, just_swung)
    }

    fn last_clip_hint_duration(&self) -> f32 {
        0.35
    }

    /// Evaluates the current animation state (or active Emote) with full-skeleton Pose Snapshot
    /// Cross-Fade (Cubic Ease-Out) into `(local_trans, local_rots, local_scales)`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        model: &VrmModel,
        pack_vrma: &VrmaLibrary,
        global_vrma: &VrmaLibrary,
        pose: &PoseInput,
        local_trans: &mut [Vec3],
        local_rots: &mut [Quat],
        local_scales: &mut [Vec3],
    ) {
        let n = model.nodes.len();
        self.snap_trans.resize(n, Vec3::ZERO);
        self.snap_rots.resize(n, Quat::IDENTITY);
        self.snap_scales.resize(n, Vec3::new(1.0, 1.0, 1.0));
        self.last_trans.resize(n, Vec3::ZERO);
        self.last_rots.resize(n, Quat::IDENTITY);
        self.last_scales.resize(n, Vec3::new(1.0, 1.0, 1.0));
        self.upper_trans.resize(n, Vec3::ZERO);
        self.upper_rots.resize(n, Quat::IDENTITY);
        self.upper_scales.resize(n, Vec3::new(1.0, 1.0, 1.0));
        self.scratch_world.resize(n, Mat4::IDENTITY);

        let dt = pose.dt_sec.clamp(0.0, 0.1);
        self.update_kinematics(pose);
        self.proc_damp.update(pose, model.rest_leg_length, dt);
        self.hand_ctrl.update(pose, dt);
        if pose.death_time > 0 || pose.sleeping {
            self.eye_ctrl.update(0.0, 0.0, 0.0, true, dt);
        } else {
            self.eye_ctrl.update(
                self.proc_damp.effective_head_yaw_rel_deg,
                pose.head_pitch_deg,
                pose.horiz_speed,
                self.eye_is_blinking,
                dt,
            );
        }

        // Check Emote playback & auto-interrupt conditions:
        // Moving (horiz_speed > 0.25), jumping (!on_ground), crouching, hurt/death, or special locomotion.
        let mut emote_exit_fade = false;
        let h_speed = if pose.horiz_speed > 1e-4 {
            pose.horiz_speed
        } else {
            self.smoothed_horiz_speed
        };
        let emote_interrupted = h_speed > 0.25
            || !pose.on_ground
            || pose.crouching
            || pose.sleeping
            || pose.hurt_time > 0
            || pose.death_time > 0
            || pose.swimming
            || pose.gliding
            || pose.riding;

        if self.emote_stop_requested {
            self.emote_stop_requested = false;
            self.requested_emote = None;
            self.emote_retrigger = false;
            if matches!(self.current_layer, ActiveLayer::Emote { .. }) {
                emote_exit_fade = true;
            }
        } else if self.requested_emote.is_some() {
            if emote_interrupted {
                self.requested_emote = None;
                self.emote_retrigger = false;
                if matches!(self.current_layer, ActiveLayer::Emote { .. }) {
                    emote_exit_fade = true;
                }
            } else if let ActiveLayer::Emote { binding, time } = self.current_layer
                && !self.emote_retrigger
                && !binding.looping
            {
                let dur = clip_duration(binding.source, model, pack_vrma, global_vrma).max(0.05);
                if time >= dur {
                    self.requested_emote = None;
                    emote_exit_fade = true;
                }
            }
        }

        let emote_active_binding = self.requested_emote;
        let (mut next_state, mut next_binding, swinging, just_swung) = if pose.sleeping {
            (AnimState::Idle, None, false, false)
        } else {
            self.select_state(pose, dt)
        };

        let mut handoff_attack = None;
        if let Some(emote_bind) = emote_active_binding {
            let need_switch = self.emote_retrigger
                || !matches!(
                    self.current_layer,
                    ActiveLayer::Emote { binding, .. } if binding.source == emote_bind.source
                );
            self.emote_retrigger = false;
            if need_switch {
                let dur = self.cross_fade_sec();
                if self.has_last_pose && dur > 1e-4 {
                    self.snap_trans[..n].copy_from_slice(&self.last_trans[..n]);
                    self.snap_rots[..n].copy_from_slice(&self.last_rots[..n]);
                    self.snap_scales[..n].copy_from_slice(&self.last_scales[..n]);
                    self.blend_active = true;
                    self.fade_elapsed = 0.0;
                    self.fade_duration = dur;
                } else {
                    self.blend_active = false;
                    self.fade_elapsed = 0.0;
                    self.fade_duration = dur;
                }
                self.current_layer = ActiveLayer::Emote {
                    binding: emote_bind,
                    time: 0.0,
                };
            }
            if let ActiveLayer::Emote { binding, time } = &mut self.current_layer {
                *time += dt * binding.speed;
            }
            self.clip_speed_scale = 1.0;
        } else {
            // Refine one-shot full-body Attack completion using the actual clip duration.
            if next_state == AnimState::Attack
                && let ActiveLayer::Clip {
                    state: AnimState::Attack,
                    binding,
                    time,
                } = self.current_layer
            {
                let dur = clip_duration(binding.source, model, pack_vrma, global_vrma).max(0.15);
                if time >= dur && !swinging {
                    next_state = if pose.crouching {
                        AnimState::CrouchIdle
                    } else {
                        AnimState::Idle
                    };
                    next_binding = if self.enabled {
                        self.bindings[next_state as usize]
                    } else {
                        None
                    };
                }
            }

            // Capture mid-attack time if transitioning out of a stationary full-body Attack into
            // movement, so `UpperBodyActionLayer` seamlessly continues the upper-body slash.
            handoff_attack = if next_state != AnimState::Attack {
                if let ActiveLayer::Clip {
                    state: AnimState::Attack,
                    binding,
                    time,
                } = self.current_layer
                {
                    let dur = clip_duration(binding.source, model, pack_vrma, global_vrma).max(0.15);
                    if time < dur {
                        Some((binding, time))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            self.current_state = next_state;

            let retrigger_attack = next_state == AnimState::Attack
                && matches!(
                    self.current_layer,
                    ActiveLayer::Clip {
                        state: AnimState::Attack,
                        binding,
                        time,
                    } if time >= clip_duration(binding.source, model, pack_vrma, global_vrma).max(0.15)
                );

            if !self.current_layer.matches_target(next_state, next_binding) || retrigger_attack {
                let prev_state = self.current_layer.state();
                let dur = if emote_exit_fade {
                    EMOTE_EXIT_FADE_SEC
                } else {
                    self.cross_fade_override
                        .unwrap_or_else(|| transition_duration(prev_state, next_state))
                };
                if self.has_last_pose && dur > 1e-4 {
                    // Always snapshot the actual final blended pose from the previous frame,
                    // so mid-fade interrupts (e.g. rapid crouch spam) never snap back to rest pose.
                    self.snap_trans[..n].copy_from_slice(&self.last_trans[..n]);
                    self.snap_rots[..n].copy_from_slice(&self.last_rots[..n]);
                    self.snap_scales[..n].copy_from_slice(&self.last_scales[..n]);
                    self.blend_active = true;
                    self.fade_elapsed = 0.0;
                    self.fade_duration = dur;
                } else {
                    self.blend_active = false;
                    self.fade_elapsed = 0.0;
                    self.fade_duration = dur;
                }
                self.current_layer = match next_binding {
                    Some(binding) => ActiveLayer::Clip {
                        state: next_state,
                        binding,
                        time: 0.0,
                    },
                    None => ActiveLayer::Procedural(next_state),
                };
            }

            // Advance playback timer for clip layers with locomotion speed sync & backward detection.
            if let ActiveLayer::Clip {
                state,
                binding,
                time,
            } = &mut self.current_layer
            {
                let ref_speed = match *state {
                    AnimState::Walk => Some(4.3f32),
                    AnimState::Run => Some(5.6f32),
                    AnimState::CrouchWalk => Some(1.3f32),
                    _ => None,
                };
                if let Some(ref_spd) = ref_speed {
                    let h = if pose.horiz_speed > 1e-4 {
                        pose.horiz_speed
                    } else {
                        self.smoothed_horiz_speed
                    };
                    let target_scale = if h > 1e-4 {
                        (h / ref_spd).clamp(0.45, 1.75)
                    } else {
                        1.0
                    };
                    let alpha = (dt / 0.10).clamp(0.05, 0.5);
                    self.clip_speed_scale += (target_scale - self.clip_speed_scale) * alpha;
                    let rate = binding.speed * self.clip_speed_scale;
                    if pose.local_vel[1] < -0.25 {
                        *time -= dt * rate;
                    } else {
                        *time += dt * rate;
                    }
                } else {
                    self.clip_speed_scale = 1.0;
                    *time += dt * binding.speed;
                }
            } else {
                self.clip_speed_scale = 1.0;
            }
        }

        // === Layer 1 (Base Layer): Evaluate Procedural / .vrma / embedded .glb / Emote ===
        self.last_source_label =
            format_layer_label(self.current_layer, model, pack_vrma, global_vrma);
        evaluate_layer(
            self.current_layer,
            model,
            pack_vrma,
            global_vrma,
            &self.target_rig,
            pose,
            &self.proc_damp,
            &mut self.scratch_world,
            local_trans,
            local_rots,
            local_scales,
        );

        // Sample optional expression weight tracks from the active .vrma / .glb clip.
        sample_clip_expressions(
            self.current_layer,
            model,
            pack_vrma,
            global_vrma,
            &mut self.scratch_weights,
            &mut self.clip_expr_weights,
        );

        // === Layer 2 (Additive Micro-Motion Layer): Breathing + Inertia / Impact Overlay ===
        let is_emote = matches!(self.current_layer, ActiveLayer::Emote { .. });
        let disable_overlays = matches!(
            self.current_layer,
            ActiveLayer::Clip { binding, .. } | ActiveLayer::Emote { binding, .. } if binding.disable_overlays
        );
        if !disable_overlays {
            let breath_scale = match self.current_layer {
                ActiveLayer::Procedural(_) => {
                    if pose.sleeping {
                        0.55
                    } else if pose.gliding {
                        0.35
                    } else if pose.swimming {
                        0.45
                    } else {
                        1.0
                    }
                }
                ActiveLayer::Clip { .. } | ActiveLayer::Emote { .. } => 0.65,
            };
            apply_breathing_overlay(
                model,
                &self.proc_damp,
                breath_scale,
                &self.target_rig.parent_rest_world_rots,
                local_rots,
            );

            if !is_emote && !pose.sleeping {
                let inertia_scale = match self.current_layer {
                    ActiveLayer::Procedural(_) => 1.0,
                    ActiveLayer::Clip { .. } | ActiveLayer::Emote { .. } => 0.72,
                };
                apply_inertia_and_impact_overlay(
                    model,
                    &self.proc_damp,
                    pose,
                    inertia_scale,
                    &self.target_rig.parent_rest_world_rots,
                    local_rots,
                    local_trans,
                );
            }
        }

        // Update Upper-Body Action Layer state & blend weight (0.06s fade-in, 0.12s fade-out).
        let attack_bind = if self.enabled {
            self.bindings[AnimState::Attack as usize]
        } else {
            None
        };
        let is_full_body_attack = matches!(
            self.current_layer,
            ActiveLayer::Clip {
                state: AnimState::Attack,
                ..
            }
        );
        if is_emote || is_full_body_attack || pose.gliding {
            self.upper_action.active = false;
            self.upper_action.weight = 0.0;
            self.upper_action.clip = None;
        } else if let Some((handoff_bind, handoff_time)) = handoff_attack {
            self.upper_action.active = true;
            self.upper_action.clip = Some(handoff_bind);
            self.upper_action.time = handoff_time + dt * handoff_bind.speed;
            self.upper_action.weight = 1.0;
        } else if let Some(atk_bind) = attack_bind {
            if just_swung {
                self.upper_action.active = true;
                self.upper_action.clip = Some(atk_bind);
                self.upper_action.time = 0.0;
            } else if self.upper_action.active && self.upper_action.clip.is_some() {
                self.upper_action.time += dt * atk_bind.speed;
                let dur = clip_duration(atk_bind.source, model, pack_vrma, global_vrma).max(0.15);
                if self.upper_action.time >= dur {
                    if swinging {
                        self.upper_action.time = 0.0;
                    } else {
                        self.upper_action.active = false;
                    }
                }
            } else if swinging {
                self.upper_action.active = true;
                self.upper_action.clip = Some(atk_bind);
                self.upper_action.time = 0.0;
            }
        } else {
            // No Attack clip bound: only layer vanilla arm swing when Base Layer is a `.vrma`/`.glb`
            // clip (procedural Base Layer already applies vanilla swing inside `evaluate_procedural_pose`).
            if matches!(self.current_layer, ActiveLayer::Clip { .. }) && swinging {
                self.upper_action.active = true;
                self.upper_action.clip = None;
            } else {
                self.upper_action.active = false;
            }
        }

        if self.upper_action.active {
            self.upper_action.weight =
                (self.upper_action.weight + dt / UPPER_ACTION_FADE_IN_SEC).min(1.0);
        } else {
            self.upper_action.weight =
                (self.upper_action.weight - dt / UPPER_ACTION_FADE_OUT_SEC).max(0.0);
            if self.upper_action.weight <= 1e-4 {
                self.upper_action.clip = None;
            }
        }

        // === Layer 2.5 (Upper-Body Action Layer): Layered Attack / Mining Overlay ===
        let mut upper_has_left_fingers = false;
        let mut upper_has_right_fingers = false;
        if self.upper_action.weight > 1e-4 {
            if let Some(atk_bind) = self.upper_action.clip {
                let atk_layer = ActiveLayer::Clip {
                    state: AnimState::Attack,
                    binding: atk_bind,
                    time: self.upper_action.time,
                };
                evaluate_layer(
                    atk_layer,
                    model,
                    pack_vrma,
                    global_vrma,
                    &self.target_rig,
                    pose,
                    &self.proc_damp,
                    &mut self.scratch_world,
                    &mut self.upper_trans,
                    &mut self.upper_rots,
                    &mut self.upper_scales,
                );
                for i in 0..n {
                    let mw = self.upper_mask.weight(i);
                    if mw > 0.0 {
                        let w = (self.upper_action.weight * mw).clamp(0.0, 1.0);
                        local_rots[i] = local_rots[i].slerp(self.upper_rots[i], w);
                    }
                }
                if self.upper_action.weight > 0.5 {
                    let (ul, ur) =
                        layer_has_finger_rotation_tracks(atk_layer, model, pack_vrma, global_vrma);
                    upper_has_left_fingers = ul;
                    upper_has_right_fingers = ur;
                }
            } else if matches!(self.current_layer, ActiveLayer::Clip { .. }) {
                apply_vanilla_upper_body_swing(
                    model,
                    pose,
                    self.upper_action.weight,
                    &self.target_rig.parent_rest_world_rots,
                    local_rots,
                );
            }
        }

        // === Layer 2.6 (Item-Use & Held-Item Upper-Body Overlay) ===
        if !is_emote && !pose.sleeping && !pose.gliding {
            apply_item_use_overlay(
                model,
                &self.proc_damp,
                pose,
                &self.target_rig.rest_world_mats,
                &self.target_rig.parent_rest_world_rots,
                local_rots,
            );
        }

        // === Layer 3 (Hand & Eye Layer): Independent Hand Pose + Cross-Fade + Eye Look-At ===
        let (clip_has_left_fingers, clip_has_right_fingers) =
            layer_has_finger_rotation_tracks(self.current_layer, model, pack_vrma, global_vrma);
        self.hand_ctrl.apply(
            pose.time_sec,
            !(clip_has_left_fingers || upper_has_left_fingers),
            !(clip_has_right_fingers || upper_has_right_fingers),
            local_rots,
        );

        // Blend from full-skeleton Pose Snapshot using Cubic Ease-Out.
        if self.blend_active && self.fade_duration > 1e-4 && self.fade_elapsed < self.fade_duration {
            self.fade_elapsed += dt;
            let u = (self.fade_elapsed / self.fade_duration).clamp(0.0, 1.0);
            let inv = 1.0 - u;
            let alpha = 1.0 - inv * inv * inv;
            for i in 0..n {
                local_trans[i] = self.snap_trans[i].lerp(local_trans[i], alpha);
                local_rots[i] = self.snap_rots[i].slerp(local_rots[i], alpha);
                local_scales[i] = self.snap_scales[i].lerp(local_scales[i], alpha);
            }
            if self.fade_elapsed >= self.fade_duration {
                self.blend_active = false;
            }
        } else {
            self.blend_active = false;
        }

        // Snapshot final blended local pose for pop-free transitions & mid-fade interrupts.
        self.last_trans[..n].copy_from_slice(&local_trans[..n]);
        self.last_rots[..n].copy_from_slice(&local_rots[..n]);
        self.last_scales[..n].copy_from_slice(&local_scales[..n]);
        self.has_last_pose = true;

        // Mode A: additive eye bone look-at & micro-saccade overlay applied post-cross-fade
        // so eyes remain lively during both procedural and .vrma/.glb clip playback without
        // contaminating the cross-fade snapshot.
        if model.humanoid.has_eyes() {
            self.eye_ctrl
                .apply_bones(model, &self.target_rig.parent_rest_world_rots, local_rots);
        }
    }
}

fn push_or_max_expr(out: &mut Vec<(StandardExpression, f32)>, kind: StandardExpression, w: f32) {
    let w = w.clamp(0.0, 1.0);
    if w <= 1e-4 {
        return;
    }
    if let Some((_, existing)) = out.iter_mut().find(|(k, _)| *k == kind) {
        *existing = existing.max(w);
    } else {
        out.push((kind, w));
    }
}

/// Resolves a clip query for state binding (Layer 1 Pack -> Layer 1 Embedded -> Layer 2 Global).
/// Supports optional explicit prefixes: `pack:`, `glb:`, `global:`, `vrma:`.
fn resolve_clip_query_bind(
    query: &str,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
    allow_vrma: bool,
) -> Result<ClipSource, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("請輸入動作名稱或檔名關鍵字".to_owned());
    }
    let ql = q.to_ascii_lowercase();
    if let Some(sub) = q.get(5..).filter(|_| ql.starts_with("pack:")) {
        if !allow_vrma {
            return Err("目前模型非 Humanoid，無法套用 VRMA 動作".to_owned());
        }
        return pack_vrma
            .find_by_name(sub)
            .map(ClipSource::PackVrma)
            .ok_or_else(|| format!("在角色專屬動作中找不到 '{sub}'"));
    }
    if let Some(sub) = q.get(4..).filter(|_| ql.starts_with("glb:")) {
        return find_embedded_by_name(&model.animations, sub)
            .map(ClipSource::Embedded)
            .ok_or_else(|| format!("在模型內嵌動畫中找不到 '{sub}'"));
    }
    if let Some(sub) = q.get(7..).filter(|_| ql.starts_with("global:")) {
        if !allow_vrma {
            return Err("目前模型非 Humanoid，無法套用 VRMA 動作".to_owned());
        }
        return global_vrma
            .find_by_name(sub)
            .map(ClipSource::GlobalVrma)
            .ok_or_else(|| format!("在全域動作庫中找不到 '{sub}'"));
    }
    if allow_vrma && let Some(idx) = pack_vrma.find_by_name(q) {
        return Ok(ClipSource::PackVrma(idx));
    }
    if let Some(idx) = find_embedded_by_name(&model.animations, q) {
        return Ok(ClipSource::Embedded(idx));
    }
    if allow_vrma && let Some(idx) = global_vrma.find_by_name(q) {
        return Ok(ClipSource::GlobalVrma(idx));
    }
    Err(format!(
        "找不到動作 '{q}' (已搜尋角色專屬/內嵌/全域動作庫，輸入 /vrm anim list 查看可用動作)"
    ))
}

/// Resolves a clip query for `/vrm anim play` (Pack VRMA -> Global VRMA -> Embedded).
fn resolve_clip_query_emote(
    query: &str,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
    allow_vrma: bool,
) -> Result<ClipSource, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("請輸入動作檔名關鍵字".to_owned());
    }
    let ql = q.to_ascii_lowercase();
    if ql.starts_with("pack:") || ql.starts_with("glb:") || ql.starts_with("global:") {
        return resolve_clip_query_bind(q, model, pack_vrma, global_vrma, allow_vrma);
    }
    if allow_vrma && let Some(idx) = pack_vrma.find_by_name(q) {
        return Ok(ClipSource::PackVrma(idx));
    }
    if allow_vrma && let Some(idx) = global_vrma.find_by_name(q) {
        return Ok(ClipSource::GlobalVrma(idx));
    }
    if let Some(idx) = find_embedded_by_name(&model.animations, q) {
        return Ok(ClipSource::Embedded(idx));
    }
    Err(format!(
        "找不到動作 '{q}' (輸入 /vrm anim list 查看可用動作)"
    ))
}

fn resolve_vrma_clip<'a>(
    source: ClipSource,
    pack_vrma: &'a VrmaLibrary,
    global_vrma: &'a VrmaLibrary,
) -> Option<&'a VrmaClip> {
    match source {
        ClipSource::PackVrma(idx) => pack_vrma.clips.get(idx),
        ClipSource::GlobalVrma(idx) => global_vrma.clips.get(idx),
        ClipSource::Embedded(_) => None,
    }
}

/// Samples expression weight tracks from an active `.vrma` (`VRMC_vrm_animation.expressions`)
/// or embedded `.glb` (`weights` channel). Leaves `out` empty with zero allocation when absent.
fn sample_clip_expressions(
    layer: ActiveLayer,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
    scratch_weights: &mut Vec<f32>,
    out: &mut Vec<(StandardExpression, f32)>,
) {
    out.clear();
    let (binding, time) = match layer {
        ActiveLayer::Clip { binding, time, .. } | ActiveLayer::Emote { binding, time } => {
            (binding, time)
        }
        ActiveLayer::Procedural(_) => return,
    };
    match binding.source {
        ClipSource::PackVrma(_) | ClipSource::GlobalVrma(_) => {
            let Some(vrma) = resolve_vrma_clip(binding.source, pack_vrma, global_vrma) else {
                return;
            };
            if vrma.expression_nodes.is_empty() {
                return;
            }
            let t = wrap_clip_time(time, vrma.clip.duration, binding.looping);
            for &(std_expr, node_idx) in &vrma.expression_nodes {
                for ch in &vrma.clip.channels {
                    if ch.target_node != node_idx {
                        continue;
                    }
                    match &ch.values {
                        TrackValues::Translation(vals) => {
                            let w = sample_vec3(&ch.times, vals, ch.interpolation, t).x;
                            push_or_max_expr(out, std_expr, w);
                        }
                        TrackValues::Weights {
                            values,
                            target_count,
                        } => {
                            sample_weights(
                                &ch.times,
                                values,
                                *target_count,
                                ch.interpolation,
                                t,
                                scratch_weights,
                            );
                            if let Some(&w) = scratch_weights.first() {
                                push_or_max_expr(out, std_expr, w);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        ClipSource::Embedded(idx) => {
            let Some(clip) = model.animations.get(idx) else {
                return;
            };
            let has_weights = clip
                .channels
                .iter()
                .any(|ch| matches!(ch.values, TrackValues::Weights { .. }));
            if !has_weights || model.expressions.is_empty() {
                return;
            }
            let t = wrap_clip_time(time, clip.duration, binding.looping);
            for ch in &clip.channels {
                let TrackValues::Weights {
                    values,
                    target_count,
                } = &ch.values
                else {
                    continue;
                };
                sample_weights(
                    &ch.times,
                    values,
                    *target_count,
                    ch.interpolation,
                    t,
                    scratch_weights,
                );
                for (t_idx, &w) in scratch_weights.iter().enumerate() {
                    if w <= 1e-4 {
                        continue;
                    }
                    for expr in &model.expressions {
                        if expr.binds.iter().any(|b| b.morph_target_index == t_idx)
                            && let Some(std_expr) = StandardExpression::from_preset_name(&expr.name)
                        {
                            push_or_max_expr(out, std_expr, w);
                        }
                    }
                }
            }
        }
    }
}

fn find_embedded_by_name(clips: &[GltfClip], query: &str) -> Option<usize> {
    let ql = query.trim().to_lowercase();
    if let Some(i) = clips.iter().position(|c| c.name.to_lowercase() == ql) {
        return Some(i);
    }
    clips.iter().position(|c| c.name.to_lowercase().contains(&ql))
}

fn clip_duration(
    source: ClipSource,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
) -> f32 {
    match source {
        ClipSource::Embedded(i) => model.animations.get(i).map_or(0.0, |c| c.duration),
        ClipSource::PackVrma(i) => pack_vrma.clips.get(i).map_or(0.0, |c| c.clip.duration),
        ClipSource::GlobalVrma(i) => global_vrma.clips.get(i).map_or(0.0, |c| c.clip.duration),
    }
}

fn format_source_short(
    source: ClipSource,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
) -> String {
    match source {
        ClipSource::PackVrma(i) => {
            let n = pack_vrma
                .clips
                .get(i)
                .map_or("?", |c| c.file_name.as_str());
            format!("pack:{n}")
        }
        ClipSource::Embedded(i) => {
            let n = model.animations.get(i).map_or("?", |c| c.name.as_str());
            format!("glb:{n}")
        }
        ClipSource::GlobalVrma(i) => {
            let n = global_vrma
                .clips
                .get(i)
                .map_or("?", |c| c.file_name.as_str());
            format!("global:{n}")
        }
    }
}

fn format_source_with_layer(
    source: ClipSource,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
) -> String {
    match source {
        ClipSource::PackVrma(i) => {
            if let Some(c) = pack_vrma.clips.get(i) {
                format!("[Pack] {} ({:.2}s)", c.file_name, c.clip.duration)
            } else {
                "[Pack] ?".to_owned()
            }
        }
        ClipSource::Embedded(i) => {
            if let Some(c) = model.animations.get(i) {
                format!("[Embedded] {} ({:.2}s)", c.name, c.duration)
            } else {
                "[Embedded] ?".to_owned()
            }
        }
        ClipSource::GlobalVrma(i) => {
            if let Some(c) = global_vrma.clips.get(i) {
                format!("[Global] {} ({:.2}s)", c.file_name, c.clip.duration)
            } else {
                "[Global] ?".to_owned()
            }
        }
    }
}

fn format_source_with_layer_colored(
    source: ClipSource,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
) -> String {
    match source {
        ClipSource::PackVrma(i) => {
            if let Some(c) = pack_vrma.clips.get(i) {
                format!("§e[Pack] §f{} §7({:.2}s)", c.file_name, c.clip.duration)
            } else {
                "§e[Pack] §f?".to_owned()
            }
        }
        ClipSource::Embedded(i) => {
            if let Some(c) = model.animations.get(i) {
                format!("§b[Embedded] §f{} §7({:.2}s)", c.name, c.duration)
            } else {
                "§b[Embedded] §f?".to_owned()
            }
        }
        ClipSource::GlobalVrma(i) => {
            if let Some(c) = global_vrma.clips.get(i) {
                format!("§a[Global] §f{} §7({:.2}s)", c.file_name, c.clip.duration)
            } else {
                "§a[Global] §f?".to_owned()
            }
        }
    }
}

fn format_layer_label(
    layer: ActiveLayer,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
) -> String {
    match layer {
        ActiveLayer::Procedural(_) => "procedural".to_owned(),
        ActiveLayer::Clip { binding, .. } => {
            format_source_with_layer(binding.source, model, pack_vrma, global_vrma)
        }
        ActiveLayer::Emote { binding, .. } => format!(
            "[Emote] {}",
            format_source_with_layer(binding.source, model, pack_vrma, global_vrma)
        ),
    }
}

fn layer_has_finger_rotation_tracks(
    layer: ActiveLayer,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
) -> (bool, bool) {
    let binding = match layer {
        ActiveLayer::Procedural(_) => return (false, false),
        ActiveLayer::Clip { binding, .. } | ActiveLayer::Emote { binding, .. } => binding,
    };
    match binding.source {
        ClipSource::Embedded(idx) => {
            let Some(clip) = model.animations.get(idx) else {
                return (false, false);
            };
            let mut has_left = false;
            let mut has_right = false;
            for ch in &clip.channels {
                if !matches!(ch.values, TrackValues::Rotation(_)) {
                    continue;
                }
                if !has_left && hand_bones_contains(model.humanoid.left_fingers, ch.target_node) {
                    has_left = true;
                }
                if !has_right && hand_bones_contains(model.humanoid.right_fingers, ch.target_node) {
                    has_right = true;
                }
                if has_left && has_right {
                    break;
                }
            }
            (has_left, has_right)
        }
        ClipSource::PackVrma(_) | ClipSource::GlobalVrma(_) => {
            let Some(vrma) = resolve_vrma_clip(binding.source, pack_vrma, global_vrma) else {
                return (false, false);
            };
            let mut has_left = false;
            let mut has_right = false;
            for (name, &src_node) in &vrma.humanoid_nodes {
                let is_left = is_left_finger_bone_name(name);
                let is_right = !is_left && is_right_finger_bone_name(name);
                if (!is_left || has_left) && (!is_right || has_right) {
                    continue;
                }
                let has_rot = vrma.clip.channels.iter().any(|ch| {
                    ch.target_node == src_node
                        && matches!(ch.values, TrackValues::Rotation(_))
                });
                if has_rot {
                    if is_left {
                        has_left = true;
                    } else {
                        has_right = true;
                    }
                }
                if has_left && has_right {
                    break;
                }
            }
            (has_left, has_right)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_layer(
    layer: ActiveLayer,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
    target_rig: &TargetRigCache,
    pose: &PoseInput,
    proc_damp: &ProceduralDampState,
    scratch_world: &mut [Mat4],
    local_trans: &mut [Vec3],
    local_rots: &mut [Quat],
    local_scales: &mut [Vec3],
) {
    match layer {
        ActiveLayer::Procedural(_) => {
            evaluate_procedural_pose(
                model,
                pose,
                proc_damp,
                &target_rig.parent_rest_world_rots,
                scratch_world,
                local_trans,
                local_rots,
                local_scales,
            );
        }
        ActiveLayer::Clip {
            state,
            binding,
            time,
        } => {
            evaluate_clip_binding(
                state,
                binding,
                false,
                time,
                model,
                pack_vrma,
                global_vrma,
                target_rig,
                pose,
                proc_damp,
                local_trans,
                local_rots,
                local_scales,
            );
        }
        ActiveLayer::Emote { binding, time } => {
            evaluate_clip_binding(
                AnimState::Idle,
                binding,
                true,
                time,
                model,
                pack_vrma,
                global_vrma,
                target_rig,
                pose,
                proc_damp,
                local_trans,
                local_rots,
                local_scales,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_clip_binding(
    state: AnimState,
    binding: ResolvedBinding,
    is_emote: bool,
    time: f32,
    model: &VrmModel,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
    target_rig: &TargetRigCache,
    pose: &PoseInput,
    proc_damp: &ProceduralDampState,
    local_trans: &mut [Vec3],
    local_rots: &mut [Quat],
    local_scales: &mut [Vec3],
) {
    // Reset to rest pose first so channels omitted by the clip stay grounded.
    for (i, node) in model.nodes.iter().enumerate() {
        if i < local_trans.len() {
            local_trans[i] = node.rest_translation;
        }
        if i < local_rots.len() {
            local_rots[i] = node.rest_rotation;
        }
        if i < local_scales.len() {
            local_scales[i] = node.rest_scale;
        }
    }
    match binding.source {
        ClipSource::Embedded(idx) => {
            if let Some(clip) = model.animations.get(idx) {
                evaluate_gltf_clip(
                    clip,
                    time,
                    binding.looping,
                    local_trans,
                    local_rots,
                    local_scales,
                );
            }
        }
        ClipSource::PackVrma(_) | ClipSource::GlobalVrma(_) => {
            if let Some(vrma) = resolve_vrma_clip(binding.source, pack_vrma, global_vrma) {
                evaluate_vrma_clip(
                    vrma,
                    model,
                    target_rig,
                    pose,
                    state,
                    binding.correction(is_emote),
                    proc_damp.effective_head_yaw_rel_deg,
                    time,
                    binding.looping,
                    local_trans,
                    local_rots,
                    local_scales,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vrm::build_procedural_test_avatar;

    #[test]
    fn sample_linear_step_and_cubic_spline() {
        let times = vec![0.0, 1.0];
        let lin_v = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(4.0, 2.0, -2.0)];
        assert_eq!(sample_vec3(&times, &lin_v, Interpolation::Step, 0.5), lin_v[0]);
        let mid = sample_vec3(&times, &lin_v, Interpolation::Linear, 0.5);
        assert!((mid - Vec3::new(2.0, 1.0, -1.0)).length() < 1e-5);

        // CubicSpline layout: [in0, val0, out0, in1, val1, out1]
        let spline_v = vec![
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::new(0.0, -4.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::ZERO,
        ];
        let arch = sample_vec3(&times, &spline_v, Interpolation::CubicSpline, 0.5);
        assert!((arch.y - 1.0).abs() < 1e-4);

        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_axis_angle(Vec3::Y, 1.0);
        let q_mid = sample_quat(&times, &[q0, q1], Interpolation::Linear, 0.5);
        assert!(q_mid.dot(Quat::from_axis_angle(Vec3::Y, 0.5)).abs() > 0.9999);
    }

    #[test]
    fn keyword_auto_mapping_and_override_json() {
        let names = vec![
            "Armature|IdleBreath".to_owned(),
            "RunForward".to_owned(),
            "Walk_Left".to_owned(),
            "Walking".to_owned(),
            "攻擊斬".to_owned(),
            "JumpStart".to_owned(),
        ];
        assert_eq!(best_match_index(&names, AnimState::Idle), Some(0));
        assert_eq!(best_match_index(&names, AnimState::Run), Some(1));
        assert_eq!(best_match_index(&names, AnimState::Walk), Some(3));
        assert_eq!(best_match_index(&names, AnimState::Attack), Some(4));
        assert_eq!(best_match_index(&names, AnimState::JumpRise), Some(5));

        let json = r#"{
            "cross_fade_sec": 0.2,
            "use_vrma": true,
            "states": {
                "idle": "CustomIdle",
                "walk": { "clip": 2, "speed": 1.5, "loop": true },
                "run": null,
                "jump": "procedural"
            }
        }"#;
        let cfg = AnimOverrideConfig::parse_json(json).unwrap();
        assert_eq!(cfg.cross_fade_sec, Some(0.2));
        assert_eq!(cfg.use_vrma, Some(true));
        assert_eq!(
            cfg.states[&AnimState::Idle].selector,
            ClipSelector::Name("CustomIdle".to_owned())
        );
        assert_eq!(cfg.states[&AnimState::Walk].selector, ClipSelector::Index(2));
        assert!((cfg.states[&AnimState::Walk].speed - 1.5).abs() < 1e-5);
        assert_eq!(cfg.states[&AnimState::Run].selector, ClipSelector::Disabled);
        assert_eq!(
            cfg.states[&AnimState::JumpRise].selector,
            ClipSelector::Disabled
        );
    }

    #[test]
    fn vrma_retargeting_vrm1_vrm0_and_hips_scaling() {
        let mut target = build_procedural_test_avatar();
        let target_rig = TargetRigCache::build(&target);

        let rot_src = Quat::from_axis_angle(Vec3::X, 0.5);
        let parent_rot = Quat::from_axis_angle(Vec3::Y, 0.3);
        let vrma_hips_rest = Vec3::new(0.0, 0.45, 0.0); // half of target 0.90m hips
        let vrma = VrmaClip {
            file_name: "walk.vrma".to_owned(),
            clip: GltfClip {
                name: "walk".to_owned(),
                duration: 1.0,
                channels: vec![
                    AnimChannel {
                        target_node: 0,
                        interpolation: Interpolation::Linear,
                        times: vec![0.0, 1.0],
                        values: TrackValues::Translation(vec![
                            Vec3::new(0.0, 0.50, 0.0),
                            Vec3::new(0.0, 0.50, 1.0),
                        ]),
                    },
                    AnimChannel {
                        target_node: 1,
                        interpolation: Interpolation::Linear,
                        times: vec![0.0, 1.0],
                        values: TrackValues::Rotation(vec![rot_src, rot_src]),
                    },
                ],
            },
            humanoid_nodes: BTreeMap::from([
                ("hips".to_owned(), 0usize),
                ("spine".to_owned(), 1usize),
            ]),
            expression_nodes: Vec::new(),
            rest_local_rots: vec![Quat::IDENTITY, Quat::IDENTITY],
            parent_rest_world_rots: vec![Quat::IDENTITY, parent_rot],
            hips_node: Some(0),
            hips_rest_local_trans: vrma_hips_rest,
            hips_parent_rest_world_mat: Mat4::IDENTITY,
            source_hips_height: 0.45,
            has_hips_translation: true,
            strip_root_motion_xz: true,
            start_hips_xz_delta: Vec3::ZERO,
            end_hips_xz_delta: Vec3::new(0.0, 0.0, 1.0),
        };

        let pose = PoseInput::default();
        let n = target.nodes.len();
        let mut lt = vec![Vec3::ZERO; n];
        let mut lr = vec![Quat::IDENTITY; n];
        let mut ls = vec![Vec3::new(1.0, 1.0, 1.0); n];

        evaluate_vrma_clip(
            &vrma,
            &target,
            &target_rig,
            &pose,
            AnimState::Walk,
            VrmaCorrection::default(),
            pose.head_yaw_rel_deg,
            0.5,
            true,
            &mut lt,
            &mut lr,
            &mut ls,
        );

        // Pelvis Y delta (+0.05m) scaled 2x -> +0.10m on target hips (0.90 -> 1.00m).
        let hips = target.humanoid.hips.unwrap();
        assert!((lt[hips].y - 1.00).abs() < 1e-4);
        // Root motion Z drift stripped completely at midpoint.
        assert!(lt[hips].z.abs() < 1e-4);

        // VRM 1.0 spine rotation matches p_src * rot_src * p_src^-1.
        let spine = target.humanoid.spine.unwrap();
        let expected_vrm1 = parent_rot.mul(rot_src).mul(parent_rot.conjugate()).normalize();
        assert!(lr[spine].dot(expected_vrm1).abs() > 0.9999);

        // VRM 0.x flips X and Z of canonical delta quaternion.
        target.version = VrmVersion::Vrm0;
        evaluate_vrma_clip(
            &vrma,
            &target,
            &target_rig,
            &pose,
            AnimState::Walk,
            VrmaCorrection::default(),
            pose.head_yaw_rel_deg,
            0.5,
            true,
            &mut lt,
            &mut lr,
            &mut ls,
        );
        let expected_vrm0 = Quat::from_xyzw(
            -expected_vrm1.x,
            expected_vrm1.y,
            -expected_vrm1.z,
            expected_vrm1.w,
        )
        .normalize();
        assert!(lr[spine].dot(expected_vrm0).abs() > 0.9999);
    }

    #[test]
    fn cross_fade_blends_smoothly_and_falls_back_to_procedural() {
        let mut model = build_procedural_test_avatar();
        let hips = model.humanoid.hips.unwrap();
        model.animations.push(GltfClip {
            name: "Idle".to_owned(),
            duration: 1.0,
            channels: vec![AnimChannel {
                target_node: hips,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: TrackValues::Translation(vec![
                    Vec3::new(0.0, 0.90, 0.0),
                    Vec3::new(0.0, 0.90, 0.0),
                ]),
            }],
        });
        model.animations.push(GltfClip {
            name: "Walk".to_owned(),
            duration: 1.0,
            channels: vec![AnimChannel {
                target_node: hips,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: TrackValues::Translation(vec![
                    Vec3::new(0.0, 1.10, 0.0),
                    Vec3::new(0.0, 1.10, 0.0),
                ]),
            }],
        });

        let pack_vrma = VrmaLibrary::default();
        let vrma_lib = VrmaLibrary::default();
        let mut ctrl = AnimController::new();
        ctrl.rebuild(&model, &pack_vrma, &vrma_lib);

        let n = model.nodes.len();
        let mut lt = vec![Vec3::ZERO; n];
        let mut lr = vec![Quat::IDENTITY; n];
        let mut ls = vec![Vec3::new(1.0, 1.0, 1.0); n];

        let mut pose = PoseInput::default();
        pose.on_ground = true;
        pose.dt_sec = 0.05;
        ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        assert_eq!(ctrl.current_state(), AnimState::Idle);
        assert!((lt[hips].y - 0.90).abs() < 1e-4);

        // Transition to Walk -> starts 0.15s cross-fade from 0.90 to 1.10.
        pose.walk_speed = 0.6;
        ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        assert_eq!(ctrl.current_state(), AnimState::Walk);
        // Frame 1 at t=0.0 -> 0.90, advances elapsed to 0.05.
        ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        // Frame 2 at t=0.05/0.15 -> smoothstep(1/3) = 7/27 ~= 0.259 -> blended between 0.90 and 1.10.
        assert!(lt[hips].y > 0.93 && lt[hips].y < 1.05);

        // Finish cross-fade.
        for _ in 0..4 {
            ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        }
        assert!((lt[hips].y - 1.10).abs() < 1e-4);

        // Model with no clips falls back to procedural cleanly.
        let empty_model = build_procedural_test_avatar();
        ctrl.rebuild(&empty_model, &pack_vrma, &vrma_lib);
        ctrl.evaluate(&empty_model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        assert_eq!(ctrl.current_source_label(), "procedural");
    }

    #[test]
    fn thirteen_state_cjk_and_en_keyword_matching() {
        let jp_cn_names = vec![
            "立ち".to_owned(),
            "歩き".to_owned(),
            "走る".to_owned(),
            "しゃがみ".to_owned(),
            "しゃがみ歩き".to_owned(),
            "ジャンプ".to_owned(),
            "落下".to_owned(),
            "着地".to_owned(),
            "攻撃".to_owned(),
            "泳ぎ".to_owned(),
            "浮き".to_owned(),
            "滑空".to_owned(),
            "座り".to_owned(),
        ];
        for (idx, state) in AnimState::ALL.iter().copied().enumerate() {
            assert_eq!(
                best_match_index(&jp_cn_names, state),
                Some(idx),
                "state {:?} failed to match {}",
                state,
                jp_cn_names[idx]
            );
        }

        let zh_names = vec![
            "待機".to_owned(),
            "走路".to_owned(),
            "跑步".to_owned(),
            "蹲".to_owned(),
            "蹲走".to_owned(),
            "跳".to_owned(),
            "下落".to_owned(),
            "落地".to_owned(),
            "攻擊".to_owned(),
            "游泳".to_owned(),
            "踩水".to_owned(),
            "滑翔".to_owned(),
            "騎乘".to_owned(),
        ];
        for (idx, state) in AnimState::ALL.iter().copied().enumerate() {
            assert_eq!(
                best_match_index(&zh_names, state),
                Some(idx),
                "state {:?} failed to match {}",
                state,
                zh_names[idx]
            );
        }
    }

    #[test]
    fn vrma_auto_ground_yaw_offset_and_override_fields() {
        let json = r#"{
            "states": {
                "walk": {
                    "clip": "walk.vrma",
                    "speed": 1.2,
                    "yaw_offset_deg": 180.0,
                    "hips_y_offset": 0.05,
                    "auto_ground": false,
                    "disable_overlays": true
                },
                "idle": {
                    "clip": "idle.vrma"
                }
            }
        }"#;
        let cfg = AnimOverrideConfig::parse_json(json).unwrap();
        let w = &cfg.states[&AnimState::Walk];
        assert!((w.yaw_offset_deg - 180.0).abs() < 1e-4);
        assert!((w.hips_y_offset - 0.05).abs() < 1e-4);
        assert!(!w.auto_ground);
        assert!(w.disable_overlays);
        // Backward-compatible defaults on omitted fields
        let id = &cfg.states[&AnimState::Idle];
        assert!((id.yaw_offset_deg).abs() < 1e-4);
        assert!((id.hips_y_offset).abs() < 1e-4);
        assert!(id.auto_ground);
        assert!(!id.disable_overlays);

        let target = build_procedural_test_avatar();
        let target_rig = TargetRigCache::build(&target);
        let hips = target.humanoid.hips.unwrap();
        let rest_hips_y = target.nodes[hips].rest_translation.y;

        // Sink hips by -0.15m in VRMA -> auto_ground lifts feet back to rest_min_foot_y in Walk.
        let sink_vrma = VrmaClip {
            file_name: "walk.vrma".to_owned(),
            clip: GltfClip {
                name: "walk".to_owned(),
                duration: 1.0,
                channels: vec![AnimChannel {
                    target_node: 0,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: TrackValues::Translation(vec![
                        Vec3::new(0.0, rest_hips_y - 0.15, 0.0),
                        Vec3::new(0.0, rest_hips_y - 0.15, 0.0),
                    ]),
                }],
            },
            humanoid_nodes: BTreeMap::from([("hips".to_owned(), 0usize)]),
            expression_nodes: Vec::new(),
            rest_local_rots: vec![Quat::IDENTITY],
            parent_rest_world_rots: vec![Quat::IDENTITY],
            hips_node: Some(0),
            hips_rest_local_trans: Vec3::new(0.0, rest_hips_y, 0.0),
            hips_parent_rest_world_mat: Mat4::IDENTITY,
            source_hips_height: target_rig.hips_height,
            has_hips_translation: true,
            strip_root_motion_xz: false,
            start_hips_xz_delta: Vec3::ZERO,
            end_hips_xz_delta: Vec3::ZERO,
        };

        let pose = PoseInput::default();
        let n = target.nodes.len();
        let mut lt = vec![Vec3::ZERO; n];
        let mut lr = vec![Quat::IDENTITY; n];
        let mut ls = vec![Vec3::new(1.0, 1.0, 1.0); n];

        evaluate_vrma_clip(
            &sink_vrma,
            &target,
            &target_rig,
            &pose,
            AnimState::Walk,
            VrmaCorrection::default(),
            0.0,
            0.0,
            true,
            &mut lt,
            &mut lr,
            &mut ls,
        );
        assert!(
            (lt[hips].y - rest_hips_y).abs() < 1e-3,
            "expected sunk hips lifted back to {}, got {}",
            rest_hips_y,
            lt[hips].y
        );

        // In JumpRise, auto_ground must NOT clamp hips.
        evaluate_vrma_clip(
            &sink_vrma,
            &target,
            &target_rig,
            &pose,
            AnimState::JumpRise,
            VrmaCorrection::default(),
            0.0,
            0.0,
            true,
            &mut lt,
            &mut lr,
            &mut ls,
        );
        assert!((lt[hips].y - (rest_hips_y - 0.15)).abs() < 1e-3);

        // yaw_offset_deg = 180.0 rotates hips by 180 deg around Y, and hips_y_offset shifts Y.
        evaluate_vrma_clip(
            &sink_vrma,
            &target,
            &target_rig,
            &pose,
            AnimState::Idle,
            VrmaCorrection {
                yaw_offset_deg: 180.0,
                hips_y_offset: 0.04,
                auto_ground: true,
                allow_airborne_lift: false,
            },
            0.0,
            0.0,
            true,
            &mut lt,
            &mut lr,
            &mut ls,
        );
        let q180 = Quat::from_axis_angle(Vec3::Y, std::f32::consts::PI);
        assert!(lr[hips].dot(q180).abs() > 0.999);
        assert!((lt[hips].y - (rest_hips_y + 0.04)).abs() < 1e-3);

        // Floating Idle (+0.12m) is pressed back down to rest_min_foot_y.
        let mut float_vrma = sink_vrma;
        float_vrma.clip.channels[0].values = TrackValues::Translation(vec![
            Vec3::new(0.0, rest_hips_y + 0.12, 0.0),
            Vec3::new(0.0, rest_hips_y + 0.12, 0.0),
        ]);
        evaluate_vrma_clip(
            &float_vrma,
            &target,
            &target_rig,
            &pose,
            AnimState::Idle,
            VrmaCorrection::default(),
            0.0,
            0.0,
            true,
            &mut lt,
            &mut lr,
            &mut ls,
        );
        assert!(
            (lt[hips].y - rest_hips_y).abs() < 1e-3,
            "expected floating idle hips pressed back to {}, got {}",
            rest_hips_y,
            lt[hips].y
        );
    }

    #[test]
    fn locomotion_speed_sync_and_backward_reversal() {
        let mut model = build_procedural_test_avatar();
        let hips = model.humanoid.hips.unwrap();
        model.animations.push(GltfClip {
            name: "Walk".to_owned(),
            duration: 1.0,
            channels: vec![AnimChannel {
                target_node: hips,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: TrackValues::Translation(vec![
                    Vec3::new(0.0, 0.90, 0.0),
                    Vec3::new(0.0, 1.90, 0.0),
                ]),
            }],
        });

        let pack_vrma = VrmaLibrary::default();
        let vrma_lib = VrmaLibrary::default();
        let mut ctrl = AnimController::new();
        ctrl.rebuild(&model, &pack_vrma, &vrma_lib);

        let n = model.nodes.len();
        let mut lt = vec![Vec3::ZERO; n];
        let mut lr = vec![Quat::IDENTITY; n];
        let mut ls = vec![Vec3::new(1.0, 1.0, 1.0); n];

        let mut pose = PoseInput::default();
        pose.on_ground = true;
        pose.dt_sec = 0.05;
        pose.walk_speed = 0.6;
        pose.horiz_speed = 2.15; // half of 4.3 m/s -> slows down toward 0.5x
        pose.local_vel = [0.0, 2.15];

        for _ in 0..8 {
            ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        }
        let fwd_time = match ctrl.current_layer {
            ActiveLayer::Clip { time, .. } => time,
            _ => panic!("expected Clip layer"),
        };
        assert!(fwd_time > 0.0 && fwd_time < 0.35, "expected slowed forward time, got {fwd_time}");

        // Reverse direction when backing up (`local_vel[1] < -0.25`).
        pose.local_vel = [0.0, -2.15];
        ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        let back_time = match ctrl.current_layer {
            ActiveLayer::Clip { time, .. } => time,
            _ => panic!("expected Clip layer"),
        };
        assert!(back_time < fwd_time, "expected time to decrease when walking backward");
    }

    #[test]
    fn upper_body_mask_and_layered_attack_while_running() {
        let mut model = build_procedural_test_avatar();
        let mask = UpperBodyMask::build(&model);
        let hips = model.humanoid.hips.unwrap();
        let spine = model.humanoid.spine.unwrap();
        let r_arm = model.humanoid.right_upper_arm.unwrap();
        let l_leg = model.humanoid.left_upper_leg.unwrap();

        assert_eq!(mask.weight(hips), 0.0);
        assert_eq!(mask.weight(l_leg), 0.0);
        assert!((mask.weight(spine) - 0.65).abs() < 1e-5);
        assert!((mask.weight(r_arm) - 1.0).abs() < 1e-5);

        let run_leg_rot = Quat::from_axis_angle(Vec3::X, 0.7);
        let atk_leg_rot = Quat::from_axis_angle(Vec3::X, -0.5);
        let run_arm_rot = Quat::from_axis_angle(Vec3::X, 0.1);
        let atk_arm_rot = Quat::from_axis_angle(Vec3::X, -1.2);

        model.animations.push(GltfClip {
            name: "Run".to_owned(),
            duration: 1.0,
            channels: vec![
                AnimChannel {
                    target_node: l_leg,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: TrackValues::Rotation(vec![run_leg_rot, run_leg_rot]),
                },
                AnimChannel {
                    target_node: r_arm,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: TrackValues::Rotation(vec![run_arm_rot, run_arm_rot]),
                },
            ],
        });
        model.animations.push(GltfClip {
            name: "Attack".to_owned(),
            duration: 0.25,
            channels: vec![
                AnimChannel {
                    target_node: l_leg,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 0.25],
                    values: TrackValues::Rotation(vec![atk_leg_rot, atk_leg_rot]),
                },
                AnimChannel {
                    target_node: r_arm,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 0.25],
                    values: TrackValues::Rotation(vec![atk_arm_rot, atk_arm_rot]),
                },
            ],
        });

        let pack_vrma = VrmaLibrary::default();
        let vrma_lib = VrmaLibrary::default();
        let mut ctrl = AnimController::new();
        ctrl.rebuild(&model, &pack_vrma, &vrma_lib);

        let n = model.nodes.len();
        let mut lt = vec![Vec3::ZERO; n];
        let mut lr = vec![Quat::IDENTITY; n];
        let mut ls = vec![Vec3::new(1.0, 1.0, 1.0); n];

        // Running + swinging right arm -> Base Layer stays Run, leg keeps Run rot, arm blends to Attack rot.
        let mut pose = PoseInput::default();
        pose.on_ground = true;
        pose.dt_sec = 0.04;
        pose.sprinting = true;
        pose.walk_speed = 1.0;
        pose.horiz_speed = 5.6;
        pose.local_vel = [0.0, 5.6];
        pose.vanilla_right_arm = Some([-1.5, 0.0, 0.0]);
        pose.vanilla_body_y_rot = 0.3;

        for _ in 0..3 {
            ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        }
        assert_eq!(ctrl.current_state(), AnimState::Run);
        assert!(ctrl.upper_action.weight > 0.9);
        assert!(
            lr[l_leg].dot(run_leg_rot).abs() > 0.99,
            "lower body leg must remain driven by Run clip"
        );
        assert!(
            lr[r_arm].dot(atk_arm_rot).abs() > 0.95,
            "upper body right arm must blend to Attack clip"
        );

        // Stationary Idle + swinging -> full-body Attack is allowed.
        ctrl.reset();
        let mut idle_pose = PoseInput::default();
        idle_pose.on_ground = true;
        idle_pose.dt_sec = 0.04;
        idle_pose.vanilla_right_arm = Some([-1.5, 0.0, 0.0]);
        idle_pose.vanilla_body_y_rot = 0.3;
        ctrl.evaluate(&model, &pack_vrma, &vrma_lib, &idle_pose, &mut lt, &mut lr, &mut ls);
        assert_eq!(ctrl.current_state(), AnimState::Attack);
        assert_eq!(ctrl.upper_action.weight, 0.0);

        // Procedural mode (no clips): upper_action must stay inactive to avoid double swing.
        let empty_model = build_procedural_test_avatar();
        ctrl.rebuild(&empty_model, &pack_vrma, &vrma_lib);
        ctrl.evaluate(&empty_model, &pack_vrma, &vrma_lib, &pose, &mut lt, &mut lr, &mut ls);
        assert_eq!(ctrl.upper_action.weight, 0.0);
    }
}
