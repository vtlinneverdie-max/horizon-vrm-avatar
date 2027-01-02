//! Autonomous facial expression controller ("anime expression brain").
//!
//! Drives natural aperiodic auto-blinking (asymmetric eyelid envelope, double-blink,
//! fast-head-turn linked blink), gameplay-reactive micro-expressions (idle calm smile,
//! hurt wince, death, sprint focus, attack micro-open mouth, high-speed fall surprise),
//! anti-eyelid-clipping mutual exclusion, and manual `/vrm expr` overrides with optional
//! timed smooth decay.

use crate::anim::{DampedScalar, ItemUseKind, KinematicsTracker, PoseInput, detect_attack_swing, wrap_deg};
use crate::look_at::EyeLookWeights;
use crate::vrm::{StandardExpression, VrmModel};

const BLINK_WAIT_MIN_SEC: f32 = 2.4;
const BLINK_WAIT_MAX_SEC: f32 = 5.6;
const DOUBLE_BLINK_CHANCE: f32 = 0.16;
const DOUBLE_BLINK_GAP_SEC: f32 = 0.09;

const BLINK_CLOSE_SEC: f32 = 0.045;
const BLINK_HOLD_SEC: f32 = 0.025;
const BLINK_OPEN_SEC: f32 = 0.115;
const BLINK_TOTAL_SEC: f32 = BLINK_CLOSE_SEC + BLINK_HOLD_SEC + BLINK_OPEN_SEC;

const TURN_YAW_VEL_THRESHOLD_RAD: f32 = 2.4;
const TURN_HEAD_DELTA_THRESHOLD_DEG: f32 = 25.0;
const TURN_BLINK_MIN_INTERVAL_SEC: f32 = 0.8;
const TURN_BLINK_CHANCE: f32 = 0.45;

const ATTACK_PULSE_DURATION_SEC: f32 = 0.18;
const ATTACK_PULSE_RISE_SEC: f32 = 0.03;

const MANUAL_FADE_OUT_SEC: f32 = 0.35;

/// Lightweight pure-`std` xorshift32 PRNG (avoids pulling in `rand`).
#[derive(Clone, Debug)]
struct XorShift32 {
    state: u32,
}

impl XorShift32 {
    fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9 } else { seed },
        }
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Uniform float in `[0.0, 1.0)`.
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ResolvedExpressions {
    neutral: Option<usize>,
    blink: Option<usize>,
    blink_left: Option<usize>,
    blink_right: Option<usize>,
    happy: Option<usize>,
    relaxed: Option<usize>,
    angry: Option<usize>,
    sad: Option<usize>,
    surprised: Option<usize>,
    aa: Option<usize>,
    ih: Option<usize>,
    ou: Option<usize>,
    ee: Option<usize>,
    oh: Option<usize>,
    look_left: Option<usize>,
    look_right: Option<usize>,
    look_up: Option<usize>,
    look_down: Option<usize>,
}

impl ResolvedExpressions {
    fn resolve(model: &VrmModel) -> Self {
        Self {
            neutral: model.find_expression_index(StandardExpression::Neutral),
            blink: model.find_expression_index(StandardExpression::Blink),
            blink_left: model.find_expression_index(StandardExpression::BlinkLeft),
            blink_right: model.find_expression_index(StandardExpression::BlinkRight),
            happy: model.find_expression_index(StandardExpression::Happy),
            relaxed: model.find_expression_index(StandardExpression::Relaxed),
            angry: model.find_expression_index(StandardExpression::Angry),
            sad: model.find_expression_index(StandardExpression::Sad),
            surprised: model.find_expression_index(StandardExpression::Surprised),
            aa: model.find_expression_index(StandardExpression::Aa),
            ih: model.find_expression_index(StandardExpression::Ih),
            ou: model.find_expression_index(StandardExpression::Ou),
            ee: model.find_expression_index(StandardExpression::Ee),
            oh: model.find_expression_index(StandardExpression::Oh),
            look_left: model.find_expression_index(StandardExpression::LookLeft),
            look_right: model.find_expression_index(StandardExpression::LookRight),
            look_up: model.find_expression_index(StandardExpression::LookUp),
            look_down: model.find_expression_index(StandardExpression::LookDown),
        }
    }

    fn index_of(&self, kind: StandardExpression) -> Option<usize> {
        match kind {
            StandardExpression::Neutral => self.neutral,
            StandardExpression::Blink => self.blink,
            StandardExpression::BlinkLeft => self.blink_left,
            StandardExpression::BlinkRight => self.blink_right,
            StandardExpression::Happy => self.happy,
            StandardExpression::Angry => self.angry,
            StandardExpression::Sad => self.sad,
            StandardExpression::Relaxed => self.relaxed,
            StandardExpression::Surprised => self.surprised,
            StandardExpression::Aa => self.aa,
            StandardExpression::Ih => self.ih,
            StandardExpression::Ou => self.ou,
            StandardExpression::Ee => self.ee,
            StandardExpression::Oh => self.oh,
            StandardExpression::LookUp => self.look_up,
            StandardExpression::LookDown => self.look_down,
            StandardExpression::LookLeft => self.look_left,
            StandardExpression::LookRight => self.look_right,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BlinkPhase {
    Waiting { remaining: f32 },
    Blinking { elapsed: f32, double_pending: bool },
    DoubleGap { remaining: f32 },
}

#[derive(Clone, Copy, Debug)]
struct ManualOverride {
    weight: f32,
    /// `None` = permanent until cleared; `Some(sec)` = remaining hold time before smooth fade-out.
    remaining_hold: Option<f32>,
    /// `Some(elapsed)` once hold time expires and the override is fading out over `MANUAL_FADE_OUT_SEC`.
    fade_elapsed: Option<f32>,
}

impl ManualOverride {
    fn effective_weight(&self) -> f32 {
        match self.fade_elapsed {
            None => self.weight,
            Some(elapsed) => {
                let u = (elapsed / MANUAL_FADE_OUT_SEC).clamp(0.0, 1.0);
                // Smoothstep fade-out: 1 -> 0
                let fade = 1.0 - (u * u * (3.0 - 2.0 * u));
                self.weight * fade
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExpressionController {
    resolved: ResolvedExpressions,
    auto_enabled: bool,
    rng: XorShift32,
    blink_phase: BlinkPhase,
    time_since_last_blink: f32,
    turn_blink_cooldown: f32,
    prev_head_yaw_rel_deg: Option<f32>,

    // Reactive micro-expression states
    idle_calm_w: DampedScalar,
    hurt_w: DampedScalar,
    death_w: DampedScalar,
    sleep_w: DampedScalar,
    sprint_w: DampedScalar,
    fall_w: DampedScalar,
    prev_attack_swing: bool,
    attack_pulse_elapsed: Option<f32>,

    // Mode-B blendshape eye look-at weights (used when model lacks eye bones)
    eye_look: EyeLookWeights,
    // Expression weights sampled from active .vrma / .glb animation clip
    clip_expr_weights: Vec<(StandardExpression, f32)>,

    // Per-expression manual overrides and final output weights
    manual_overrides: Vec<Option<ManualOverride>>,
    weights: Vec<f32>,
}

impl Default for ExpressionController {
    fn default() -> Self {
        Self::new()
    }
}

impl ExpressionController {
    pub fn new() -> Self {
        let mut rng = XorShift32::new(0x5A17_C0DE);
        let initial_wait = rng.range_f32(BLINK_WAIT_MIN_SEC, BLINK_WAIT_MAX_SEC);
        Self {
            resolved: ResolvedExpressions::default(),
            auto_enabled: true,
            rng,
            blink_phase: BlinkPhase::Waiting {
                remaining: initial_wait,
            },
            time_since_last_blink: initial_wait,
            turn_blink_cooldown: 0.0,
            prev_head_yaw_rel_deg: None,
            idle_calm_w: DampedScalar::default(),
            hurt_w: DampedScalar::default(),
            death_w: DampedScalar::default(),
            sleep_w: DampedScalar::default(),
            sprint_w: DampedScalar::default(),
            fall_w: DampedScalar::default(),
            prev_attack_swing: false,
            attack_pulse_elapsed: None,
            eye_look: EyeLookWeights::ZERO,
            clip_expr_weights: Vec::new(),
            manual_overrides: Vec::new(),
            weights: Vec::new(),
        }
    }

    pub fn rebuild(&mut self, model: &VrmModel) {
        self.resolved = ResolvedExpressions::resolve(model);
        let n = model.expressions.len();
        self.manual_overrides.clear();
        self.manual_overrides.resize(n, None);
        self.weights.clear();
        self.weights.resize(n, 0.0);
        self.reset();
    }

    pub fn reset(&mut self) {
        let initial_wait = self.rng.range_f32(BLINK_WAIT_MIN_SEC, BLINK_WAIT_MAX_SEC);
        self.blink_phase = BlinkPhase::Waiting {
            remaining: initial_wait,
        };
        self.time_since_last_blink = initial_wait;
        self.turn_blink_cooldown = 0.0;
        self.prev_head_yaw_rel_deg = None;

        self.idle_calm_w.reset(0.0);
        self.hurt_w.reset(0.0);
        self.death_w.reset(0.0);
        self.sleep_w.reset(0.0);
        self.sprint_w.reset(0.0);
        self.fall_w.reset(0.0);
        self.prev_attack_swing = false;
        self.attack_pulse_elapsed = None;
        self.eye_look = EyeLookWeights::ZERO;
        self.clip_expr_weights.clear();

        self.weights.fill(0.0);
    }

    pub fn set_auto_enabled(&mut self, enabled: bool) {
        self.auto_enabled = enabled;
    }

    pub fn is_auto_enabled(&self) -> bool {
        self.auto_enabled
    }

    /// Sets a manual override for `expr_idx`.
    /// - `duration_sec == None`: persists until `clear_manual()` or overwritten.
    /// - `duration_sec == Some(d)`: holds `weight` for `d` seconds, then smoothly fades out.
    pub fn set_manual(&mut self, expr_idx: usize, weight: f32, duration_sec: Option<f32>) {
        if expr_idx >= self.manual_overrides.len() {
            return;
        }
        let w = weight.clamp(0.0, 1.0);
        if w <= 1e-4 {
            self.manual_overrides[expr_idx] = None;
            return;
        }
        let hold = duration_sec.map(|d| d.max(0.0));
        let fade_elapsed = match hold {
            Some(h) if h <= 1e-4 => Some(0.0),
            _ => None,
        };
        self.manual_overrides[expr_idx] = Some(ManualOverride {
            weight: w,
            remaining_hold: hold,
            fade_elapsed,
        });
    }

    pub fn clear_manual(&mut self) {
        self.manual_overrides.fill(None);
    }

    pub fn current_weights(&self) -> &[f32] {
        &self.weights
    }

    /// Sets Mode-B blendshape eye look-at weights (called when `!model.humanoid.has_eyes()`).
    pub fn set_eye_look(&mut self, weights: EyeLookWeights) {
        self.eye_look = weights;
    }

    /// Sets expression weights sampled from the active `.vrma` / `.glb` clip for fusion.
    pub fn set_clip_expressions(&mut self, weights: &[(StandardExpression, f32)]) {
        self.clip_expr_weights.clear();
        if !weights.is_empty() {
            self.clip_expr_weights.extend_from_slice(weights);
        }
    }

    /// Returns the most recently evaluated blink weight (`0.0..=1.0`).
    pub fn current_blink_weight(&self) -> f32 {
        if let Some(bi) = self.resolved.blink {
            return self.weights.get(bi).copied().unwrap_or(0.0);
        }
        let l = self
            .resolved
            .blink_left
            .and_then(|i| self.weights.get(i).copied())
            .unwrap_or(0.0);
        let r = self
            .resolved
            .blink_right
            .and_then(|i| self.weights.get(i).copied())
            .unwrap_or(0.0);
        l.max(r)
    }

    /// Returns `(current_effective_weight, remaining_hold_sec)` if `expr_idx` has an active manual override.
    pub fn manual_info(&self, expr_idx: usize) -> Option<(f32, Option<f32>)> {
        let ov = self.manual_overrides.get(expr_idx).copied().flatten()?;
        Some((ov.effective_weight(), ov.remaining_hold))
    }

    /// Evaluates auto-blink, reactive micro-expressions, eye-override protection, and manual overrides.
    pub fn update(
        &mut self,
        model: &VrmModel,
        pose: &PoseInput,
        kinematics: &KinematicsTracker,
        dt: f32,
    ) -> &[f32] {
        let expr_count = model.expressions.len();
        if self.weights.len() != expr_count {
            self.rebuild(model);
        }
        if expr_count == 0 {
            return &self.weights;
        }

        let dt = dt.clamp(0.0, 0.1);
        self.weights.fill(0.0);

        // 1. Advance timed manual overrides (even if auto is disabled).
        self.step_manual_timers(dt);

        // 2. Compute auto reactive expressions & raw blink.
        let mut raw_blink = 0.0_f32;
        let mut hurt_blink = 0.0_f32;
        let mut death_blink = 0.0_f32;
        let mut sleep_blink = 0.0_f32;

        if self.auto_enabled {
            let is_dead = pose.death_time > 0;
            let is_hurt = pose.hurt_time > 0 && !is_dead;
            let is_sleeping = pose.sleeping && !is_dead && !is_hurt;
            let is_sprinting_focus =
                pose.sprinting && pose.horiz_speed > 3.5 && !is_dead && !is_hurt && !is_sleeping;
            let is_high_fall = kinematics.world_vel.y < -8.0
                && !pose.on_ground
                && !is_dead
                && !is_hurt
                && !is_sleeping;

            // Hurt: fast pull-up (~0.04s) when hit, gentle fade-out (~0.25s) after hurt_time ends.
            let hurt_target = if is_hurt { 1.0 } else { 0.0 };
            let hurt_smooth = if is_hurt { 0.02 } else { 0.12 };
            let hurt_w = self.hurt_w.update(hurt_target, hurt_smooth, dt).clamp(0.0, 1.0);

            // Death: hold closed eyes + sad.
            let death_target = if is_dead { 1.0 } else { 0.0 };
            let death_w = self.death_w.update(death_target, 0.04, dt).clamp(0.0, 1.0);

            // Sleeping: smooth closed eyes + gentle relaxed smile.
            let sleep_target = if is_sleeping { 1.0 } else { 0.0 };
            let sleep_w = self.sleep_w.update(sleep_target, 0.08, dt).clamp(0.0, 1.0);

            // Idle calm: gentle relaxed/happy expression, suspended during hurt/death/sleep/sprint/fall.
            let idle_target =
                if !is_dead && !is_hurt && !is_sleeping && !is_sprinting_focus && !is_high_fall {
                    1.0
                } else {
                    0.0
                };
            let idle_smooth = if is_hurt || is_dead { 0.02 } else { 0.22 };
            let idle_w = self
                .idle_calm_w
                .update(idle_target, idle_smooth, dt)
                .clamp(0.0, 1.0);

            // Sprint focus: subtle Angry (0.16).
            let sprint_target = if is_sprinting_focus { 1.0 } else { 0.0 };
            let sprint_w = self
                .sprint_w
                .update(sprint_target, 0.12, dt)
                .clamp(0.0, 1.0);

            // High-speed fall surprise.
            let fall_target = if is_high_fall { 1.0 } else { 0.0 };
            let fall_smooth = if is_high_fall { 0.08 } else { 0.15 };
            let fall_w = self.fall_w.update(fall_target, fall_smooth, dt).clamp(0.0, 1.0);

            // Attack/swing rising-edge micro-pulse (0.18s total).
            let swing_now = !is_dead && !is_hurt && detect_attack_swing(pose);
            if swing_now && !self.prev_attack_swing {
                self.attack_pulse_elapsed = Some(0.0);
            }
            self.prev_attack_swing = swing_now;

            let attack_env = if let Some(elapsed) = self.attack_pulse_elapsed {
                let next = elapsed + dt;
                if next >= ATTACK_PULSE_DURATION_SEC {
                    self.attack_pulse_elapsed = None;
                    0.0
                } else {
                    self.attack_pulse_elapsed = Some(next);
                    attack_pulse_envelope(next)
                }
            } else {
                0.0
            };

            // Apply non-blink auto expressions into self.weights.
            // Idle calm: Relaxed 0.12, fallback Happy 0.08.
            if idle_w > 1e-4 {
                if let Some(idx) = self.resolved.relaxed {
                    self.accumulate_weight(idx, 0.12 * idle_w);
                } else if let Some(idx) = self.resolved.happy {
                    self.accumulate_weight(idx, 0.08 * idle_w);
                }
            }

            // Sprint focus: Angry 0.16.
            if sprint_w > 1e-4 {
                if let Some(idx) = self.resolved.angry {
                    self.accumulate_weight(idx, 0.16 * sprint_w);
                }
            }

            // Attack pulse: Angry 0.16, Aa 0.18.
            if attack_env > 1e-4 {
                if let Some(idx) = self.resolved.angry {
                    self.accumulate_weight(idx, 0.16 * attack_env);
                }
                if let Some(idx) = self.resolved.aa {
                    self.accumulate_weight(idx, 0.18 * attack_env);
                }
            }

            // High-speed fall: Surprised 0.45, fallback Oh 0.30, fallback Aa 0.30.
            if fall_w > 1e-4 {
                if let Some(idx) = self.resolved.surprised {
                    self.accumulate_weight(idx, 0.45 * fall_w);
                } else if let Some(idx) = self.resolved.oh {
                    self.accumulate_weight(idx, 0.30 * fall_w);
                } else if let Some(idx) = self.resolved.aa {
                    self.accumulate_weight(idx, 0.30 * fall_w);
                }
            }

            // Hurt: Sad (fallback Angry) 0.45, Blink 0.85.
            if hurt_w > 1e-4 {
                if let Some(idx) = self.resolved.sad.or(self.resolved.angry) {
                    self.accumulate_weight(idx, 0.45 * hurt_w);
                }
                hurt_blink = 0.85 * hurt_w;
            }

            // Death: Sad 0.50, Blink 1.00.
            if death_w > 1e-4 {
                if let Some(idx) = self.resolved.sad {
                    self.accumulate_weight(idx, 0.50 * death_w);
                }
                death_blink = 1.0 * death_w;
            }

            // Sleeping: Relaxed 0.25, Blink 1.00.
            if sleep_w > 1e-4 {
                if let Some(idx) = self.resolved.relaxed {
                    self.accumulate_weight(idx, 0.25 * sleep_w);
                }
                sleep_blink = 1.0 * sleep_w;
            }

            // Item-use facial expressions (Eat chewing, Drink sipping, Bow/Block focus).
            if !is_dead && !is_hurt && !is_sleeping {
                match pose.item_use_kind {
                    ItemUseKind::Eat => {
                        let chew = 0.5
                            + 0.5
                                * (pose.item_use_ticks * 0.2 * std::f32::consts::TAU).sin();
                        if let Some(idx) = self.resolved.aa {
                            self.accumulate_weight(idx, 0.15 + 0.40 * chew);
                        }
                    }
                    ItemUseKind::Drink => {
                        if let Some(idx) = self
                            .resolved
                            .oh
                            .or(self.resolved.ou)
                            .or(self.resolved.aa)
                        {
                            self.accumulate_weight(idx, 0.35);
                        }
                    }
                    ItemUseKind::Bow
                    | ItemUseKind::Crossbow
                    | ItemUseKind::Block
                    | ItemUseKind::Trident => {
                        if let Some(idx) = self.resolved.angry {
                            self.accumulate_weight(idx, 0.14);
                        }
                    }
                    _ => {}
                }
            }

            // Mode-B blendshape eye look-at fallback (zeroed when model has eye bones or sleeping).
            if !is_dead && !is_sleeping {
                if self.eye_look.left > 1e-4 {
                    if let Some(idx) = self.resolved.look_left {
                        self.accumulate_weight(idx, self.eye_look.left);
                    }
                }
                if self.eye_look.right > 1e-4 {
                    if let Some(idx) = self.resolved.look_right {
                        self.accumulate_weight(idx, self.eye_look.right);
                    }
                }
                if self.eye_look.up > 1e-4 {
                    if let Some(idx) = self.resolved.look_up {
                        self.accumulate_weight(idx, self.eye_look.up);
                    }
                }
                if self.eye_look.down > 1e-4 {
                    if let Some(idx) = self.resolved.look_down {
                        self.accumulate_weight(idx, self.eye_look.down);
                    }
                }
            }

            // Advance natural auto-blink engine.
            raw_blink = self.step_auto_blink(pose, kinematics, dt, is_dead || is_hurt || is_sleeping);
        } else {
            self.prev_head_yaw_rel_deg = Some(pose.head_yaw_rel_deg);
            self.prev_attack_swing = false;
            self.attack_pulse_elapsed = None;
        }

        // 2b. Fuse expression weights from active .vrma / .glb clip (max-blend with auto layer).
        let mut clip_blink = 0.0_f32;
        let mut clip_blink_l = 0.0_f32;
        let mut clip_blink_r = 0.0_f32;
        if !self.clip_expr_weights.is_empty() {
            for i in 0..self.clip_expr_weights.len() {
                let (kind, raw_w) = self.clip_expr_weights[i];
                let w = raw_w.clamp(0.0, 1.0);
                if w <= 1e-4 {
                    continue;
                }
                match kind {
                    StandardExpression::Blink => clip_blink = clip_blink.max(w),
                    StandardExpression::BlinkLeft => clip_blink_l = clip_blink_l.max(w),
                    StandardExpression::BlinkRight => clip_blink_r = clip_blink_r.max(w),
                    other => {
                        if let Some(idx) = self.resolved.index_of(other) {
                            self.accumulate_weight(idx, w);
                        }
                    }
                }
            }
        }

        // 3. Apply manual overrides for all non-blink slots (takes priority over auto & clip for that slot).
        let blink_idx = self.resolved.blink;
        let blink_l_idx = self.resolved.blink_left;
        let blink_r_idx = self.resolved.blink_right;
        for (i, ov) in self.manual_overrides.iter().enumerate() {
            if Some(i) == blink_idx || Some(i) == blink_l_idx || Some(i) == blink_r_idx {
                continue;
            }
            if let Some(m) = ov {
                let mw = m.effective_weight();
                if m.fade_elapsed.is_some() {
                    // During fade-out, smoothly hand back to auto weight.
                    self.weights[i] = self.weights[i].max(mw);
                } else {
                    // Active manual override replaces auto value for this expression.
                    self.weights[i] = mw;
                }
            }
        }

        // 4. Anti-eyelid-clipping mutual exclusion for auto-blink.
        let happy_w = self.resolved.happy.map_or(0.0, |i| self.weights[i]);
        let relaxed_w = self.resolved.relaxed.map_or(0.0, |i| self.weights[i]);
        let sad_w = self.resolved.sad.map_or(0.0, |i| self.weights[i]);
        let surprised_w = self.resolved.surprised.map_or(0.0, |i| self.weights[i]);
        let eye_override = (happy_w + relaxed_w + sad_w * 0.5 + surprised_w * 0.6).clamp(0.0, 1.0);
        let effective_auto_blink = raw_blink * (1.0 - eye_override * 0.85);
        let auto_blink_total = effective_auto_blink
            .max(hurt_blink)
            .max(death_blink)
            .max(sleep_blink)
            .max(clip_blink);

        // 5. Write final blink weight(s), honoring manual blink overrides if present.
        if let Some(bi) = blink_idx {
            let final_w = match self.manual_overrides[bi] {
                Some(m) if m.fade_elapsed.is_none() => m.effective_weight(),
                Some(m) => auto_blink_total.max(m.effective_weight()),
                None => auto_blink_total,
            };
            self.weights[bi] = final_w.clamp(0.0, 1.0);
            // Also honor independent manual or clip BlinkLeft / BlinkRight.
            if let Some(li) = blink_l_idx {
                let w = match self.manual_overrides[li] {
                    Some(m) if m.fade_elapsed.is_none() => m.effective_weight(),
                    Some(m) => clip_blink_l.max(m.effective_weight()),
                    None => clip_blink_l,
                };
                self.weights[li] = w.clamp(0.0, 1.0);
            }
            if let Some(ri) = blink_r_idx {
                let w = match self.manual_overrides[ri] {
                    Some(m) if m.fade_elapsed.is_none() => m.effective_weight(),
                    Some(m) => clip_blink_r.max(m.effective_weight()),
                    None => clip_blink_r,
                };
                self.weights[ri] = w.clamp(0.0, 1.0);
            }
        } else {
            // Fallback for models that only define BlinkLeft + BlinkRight without Blink.
            for (opt_i, clip_side) in [(blink_l_idx, clip_blink_l), (blink_r_idx, clip_blink_r)] {
                if let Some(idx) = opt_i {
                    let base = auto_blink_total.max(clip_side);
                    let final_w = match self.manual_overrides[idx] {
                        Some(m) if m.fade_elapsed.is_none() => m.effective_weight(),
                        Some(m) => base.max(m.effective_weight()),
                        None => base,
                    };
                    self.weights[idx] = final_w.clamp(0.0, 1.0);
                }
            }
        }

        &self.weights
    }

    fn accumulate_weight(&mut self, idx: usize, w: f32) {
        if let Some(slot) = self.weights.get_mut(idx) {
            *slot = slot.max(w).clamp(0.0, 1.0);
        }
    }

    fn step_manual_timers(&mut self, dt: f32) {
        for slot in &mut self.manual_overrides {
            let Some(ov) = slot.as_mut() else {
                continue;
            };
            if let Some(fade) = ov.fade_elapsed.as_mut() {
                *fade += dt;
                if *fade >= MANUAL_FADE_OUT_SEC {
                    *slot = None;
                }
            } else if let Some(rem) = ov.remaining_hold.as_mut() {
                *rem -= dt;
                if *rem <= 0.0 {
                    let overshoot = (-*rem).max(0.0);
                    *rem = 0.0;
                    if overshoot >= MANUAL_FADE_OUT_SEC {
                        *slot = None;
                    } else {
                        ov.fade_elapsed = Some(overshoot);
                    }
                }
            }
        }
    }

    fn step_auto_blink(
        &mut self,
        pose: &PoseInput,
        kinematics: &KinematicsTracker,
        dt: f32,
        suppress_triggers: bool,
    ) -> f32 {
        let head_yaw_delta = match self.prev_head_yaw_rel_deg {
            Some(prev) => wrap_deg(pose.head_yaw_rel_deg - prev).abs(),
            None => 0.0,
        };
        self.prev_head_yaw_rel_deg = Some(pose.head_yaw_rel_deg);

        if self.turn_blink_cooldown > 0.0 {
            self.turn_blink_cooldown = (self.turn_blink_cooldown - dt).max(0.0);
        }

        match self.blink_phase {
            BlinkPhase::Waiting { mut remaining } => {
                self.time_since_last_blink += dt;
                if suppress_triggers {
                    return 0.0;
                }

                // Check fast head/body turn linked blink.
                let fast_turn = kinematics.body_yaw_vel.abs() > TURN_YAW_VEL_THRESHOLD_RAD
                    || head_yaw_delta > TURN_HEAD_DELTA_THRESHOLD_DEG;
                if fast_turn
                    && self.time_since_last_blink > TURN_BLINK_MIN_INTERVAL_SEC
                    && self.turn_blink_cooldown <= 0.0
                {
                    self.turn_blink_cooldown = TURN_BLINK_MIN_INTERVAL_SEC;
                    if self.rng.next_f32() < TURN_BLINK_CHANCE {
                        let double_pending = self.rng.next_f32() < DOUBLE_BLINK_CHANCE;
                        self.blink_phase = BlinkPhase::Blinking {
                            elapsed: 0.0,
                            double_pending,
                        };
                        self.time_since_last_blink = 0.0;
                        return blink_envelope(0.0);
                    }
                }

                remaining -= dt;
                if remaining <= 0.0 {
                    let double_pending = self.rng.next_f32() < DOUBLE_BLINK_CHANCE;
                    self.blink_phase = BlinkPhase::Blinking {
                        elapsed: 0.0,
                        double_pending,
                    };
                    self.time_since_last_blink = 0.0;
                    blink_envelope(0.0)
                } else {
                    self.blink_phase = BlinkPhase::Waiting { remaining };
                    0.0
                }
            }
            BlinkPhase::Blinking {
                elapsed,
                double_pending,
            } => {
                let next = elapsed + dt;
                if next >= BLINK_TOTAL_SEC {
                    self.time_since_last_blink = 0.0;
                    if double_pending && !suppress_triggers {
                        self.blink_phase = BlinkPhase::DoubleGap {
                            remaining: DOUBLE_BLINK_GAP_SEC,
                        };
                    } else {
                        let wait = self.rng.range_f32(BLINK_WAIT_MIN_SEC, BLINK_WAIT_MAX_SEC);
                        self.blink_phase = BlinkPhase::Waiting { remaining: wait };
                    }
                    0.0
                } else {
                    self.blink_phase = BlinkPhase::Blinking {
                        elapsed: next,
                        double_pending,
                    };
                    blink_envelope(next)
                }
            }
            BlinkPhase::DoubleGap { remaining } => {
                let next = remaining - dt;
                if suppress_triggers {
                    let wait = self.rng.range_f32(BLINK_WAIT_MIN_SEC, BLINK_WAIT_MAX_SEC);
                    self.blink_phase = BlinkPhase::Waiting { remaining: wait };
                    return 0.0;
                }
                if next <= 0.0 {
                    self.blink_phase = BlinkPhase::Blinking {
                        elapsed: 0.0,
                        double_pending: false,
                    };
                    self.time_since_last_blink = 0.0;
                    blink_envelope(0.0)
                } else {
                    self.blink_phase = BlinkPhase::DoubleGap { remaining: next };
                    0.0
                }
            }
        }
    }
}

/// Asymmetric eyelid blink envelope:
/// - Close (`0.045s`): Quadratic Ease-In (`u^2`)
/// - Hold (`0.025s`): `1.0`
/// - Open (`0.115s`): Cubic Ease-Out opening (`(1 - u)^3` for closed weight)
fn blink_envelope(t: f32) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    if t < BLINK_CLOSE_SEC {
        let u = (t / BLINK_CLOSE_SEC).clamp(0.0, 1.0);
        return u * u;
    }
    let t_after_close = t - BLINK_CLOSE_SEC;
    if t_after_close < BLINK_HOLD_SEC {
        return 1.0;
    }
    let t_open = t_after_close - BLINK_HOLD_SEC;
    if t_open < BLINK_OPEN_SEC {
        let u = (t_open / BLINK_OPEN_SEC).clamp(0.0, 1.0);
        let inv = 1.0 - u;
        return inv * inv * inv;
    }
    0.0
}

fn attack_pulse_envelope(t: f32) -> f32 {
    if t <= 0.0 || t >= ATTACK_PULSE_DURATION_SEC {
        return 0.0;
    }
    if t < ATTACK_PULSE_RISE_SEC {
        (t / ATTACK_PULSE_RISE_SEC).clamp(0.0, 1.0)
    } else {
        let u = ((t - ATTACK_PULSE_RISE_SEC) / (ATTACK_PULSE_DURATION_SEC - ATTACK_PULSE_RISE_SEC))
            .clamp(0.0, 1.0);
        let inv = 1.0 - u;
        inv * inv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vrm::{MorphTargetBind, VrmExpression, build_procedural_test_avatar};

    fn make_test_model_with_expressions() -> VrmModel {
        let mut model = build_procedural_test_avatar();
        let bind = MorphTargetBind {
            mesh_index: 0,
            morph_target_index: 0,
            weight: 1.0,
        };
        model.expressions = vec![
            VrmExpression {
                name: "blink".to_owned(),
                preset: Some("blink".to_owned()),
                binds: vec![bind.clone()],
                is_binary: false,
            },
            VrmExpression {
                name: "happy".to_owned(),
                preset: Some("happy".to_owned()),
                binds: vec![bind.clone()],
                is_binary: false,
            },
            VrmExpression {
                name: "relaxed".to_owned(),
                preset: Some("relaxed".to_owned()),
                binds: vec![bind.clone()],
                is_binary: false,
            },
            VrmExpression {
                name: "sad".to_owned(),
                preset: Some("sad".to_owned()),
                binds: vec![bind.clone()],
                is_binary: false,
            },
            VrmExpression {
                name: "angry".to_owned(),
                preset: Some("angry".to_owned()),
                binds: vec![bind.clone()],
                is_binary: false,
            },
            VrmExpression {
                name: "surprised".to_owned(),
                preset: Some("surprised".to_owned()),
                binds: vec![bind.clone()],
                is_binary: false,
            },
            VrmExpression {
                name: "aa".to_owned(),
                preset: Some("aa".to_owned()),
                binds: vec![bind],
                is_binary: false,
            },
        ];
        model
    }

    #[test]
    fn blink_envelope_is_asymmetric_and_bounded() {
        assert_eq!(blink_envelope(0.0), 0.0);
        let mid_close = blink_envelope(BLINK_CLOSE_SEC * 0.5);
        assert!((mid_close - 0.25).abs() < 1e-5);
        assert_eq!(blink_envelope(BLINK_CLOSE_SEC + 0.01), 1.0);
        let mid_open = blink_envelope(BLINK_CLOSE_SEC + BLINK_HOLD_SEC + BLINK_OPEN_SEC * 0.5);
        assert!((mid_open - 0.125).abs() < 1e-5);
        assert_eq!(blink_envelope(BLINK_TOTAL_SEC), 0.0);
    }

    #[test]
    fn eye_override_prevents_full_blink_during_happy() {
        let model = make_test_model_with_expressions();
        let mut ctrl = ExpressionController::new();
        ctrl.rebuild(&model);
        ctrl.set_manual(1, 1.0, None); // happy = 1.0
        ctrl.blink_phase = BlinkPhase::Blinking {
            elapsed: BLINK_CLOSE_SEC,
            double_pending: false,
        };
        let pose = PoseInput {
            on_ground: true,
            ..PoseInput::default()
        };
        let kin = KinematicsTracker::default();
        let weights = ctrl.update(&model, &pose, &kin, 0.01);
        assert!(weights[1] > 0.99);
        assert!(weights[0] <= 0.16, "blink should be attenuated: {}", weights[0]);
    }

    #[test]
    fn manual_timed_override_holds_then_fades_out() {
        let model = make_test_model_with_expressions();
        let mut ctrl = ExpressionController::new();
        ctrl.rebuild(&model);
        ctrl.set_auto_enabled(false);
        ctrl.set_manual(1, 0.8, Some(1.0));
        let pose = PoseInput::default();
        let kin = KinematicsTracker::default();

        // Still holding at t = 0.5s
        for _ in 0..10 {
            ctrl.update(&model, &pose, &kin, 0.05);
        }
        assert!((ctrl.current_weights()[1] - 0.8).abs() < 1e-4);

        // Past hold + fade (t = 1.5s)
        for _ in 0..20 {
            ctrl.update(&model, &pose, &kin, 0.05);
        }
        assert!(ctrl.current_weights()[1] <= 1e-4);
    }
}
