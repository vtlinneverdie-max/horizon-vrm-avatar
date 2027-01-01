//! Eye tracking & idle micro-saccade controller.
//!
//! Drives lifelike gaze behavior with two output modes:
//! - Mode A (preferred): additive local rotations on `left_eye` / `right_eye` humanoid bones
//!   when `model.humanoid.has_eyes()` is `true` (VRM 0.x `-Z` and VRM 1.0 `+Z` aligned with
//!   `apply_distributed_look_at`).
//! - Mode B (fallback): normalized `LookLeft` / `LookRight` / `LookUp` / `LookDown` weights
//!   forwarded to `ExpressionController` for blendshape-only eye rigs.

use crate::anim::{DampedScalar, wrap_deg};
use crate::math::Quat;
use crate::vrm::{VrmModel, VrmVersion};

/// Physiological eye rotation limits (strictly clamped to avoid sclera clipping / white-eye).
pub const EYE_MAX_YAW_DEG: f32 = 11.0;
pub const EYE_MAX_PITCH_UP_DEG: f32 = 7.0;
pub const EYE_MAX_PITCH_DOWN_DEG: f32 = 9.0;

/// Fast critically damped tracking (~50ms faster than head/neck follow-through).
const EYE_SMOOTH_TIME_SEC: f32 = 0.032;
/// Crisp micro-saccade step transition.
const SACCADE_SMOOTH_TIME_SEC: f32 = 0.030;

const SACCADE_WAIT_MIN_SEC: f32 = 1.6;
const SACCADE_WAIT_MAX_SEC: f32 = 4.2;
const SACCADE_MAX_YAW_DEG: f32 = 2.5;
const SACCADE_MAX_PITCH_DEG: f32 = 1.5;

const IDLE_SPEED_THRESHOLD: f32 = 0.15;
const CAMERA_MOVE_THRESHOLD_DEG: f32 = 1.8;

/// Normalized blendshape weights for Mode B (`!model.humanoid.has_eyes()`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeLookWeights {
    pub left: f32,
    pub right: f32,
    pub up: f32,
    pub down: f32,
}

impl EyeLookWeights {
    pub const ZERO: Self = Self {
        left: 0.0,
        right: 0.0,
        up: 0.0,
        down: 0.0,
    };
}

/// Lightweight pure-`std` xorshift32 PRNG.
#[derive(Clone, Debug)]
struct XorShift32 {
    state: u32,
}

impl XorShift32 {
    fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0xA3C5_9AC3 } else { seed },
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

#[derive(Clone, Debug)]
pub struct EyeLookController {
    rng: XorShift32,
    /// Current damped eye yaw in degrees: positive = looking right, negative = looking left.
    eye_yaw: DampedScalar,
    /// Current damped eye pitch in degrees: positive = looking up, negative = looking down.
    eye_pitch_up: DampedScalar,
    /// Current damped micro-saccade horizontal offset (degrees).
    saccade_yaw: DampedScalar,
    /// Current damped micro-saccade vertical offset (degrees, positive = up).
    saccade_pitch_up: DampedScalar,
    saccade_target_yaw: f32,
    saccade_target_pitch_up: f32,
    saccade_timer: f32,
    prev_head_yaw_deg: Option<f32>,
    prev_head_pitch_deg: Option<f32>,
    prev_is_blinking: bool,
}

impl Default for EyeLookController {
    fn default() -> Self {
        Self::new()
    }
}

impl EyeLookController {
    pub fn new() -> Self {
        let mut rng = XorShift32::new(0xE7E1_00C7);
        let initial_wait = rng.range_f32(SACCADE_WAIT_MIN_SEC, SACCADE_WAIT_MAX_SEC);
        Self {
            rng,
            eye_yaw: DampedScalar::default(),
            eye_pitch_up: DampedScalar::default(),
            saccade_yaw: DampedScalar::default(),
            saccade_pitch_up: DampedScalar::default(),
            saccade_target_yaw: 0.0,
            saccade_target_pitch_up: 0.0,
            saccade_timer: initial_wait,
            prev_head_yaw_deg: None,
            prev_head_pitch_deg: None,
            prev_is_blinking: false,
        }
    }

    pub fn reset(&mut self) {
        self.eye_yaw.reset(0.0);
        self.eye_pitch_up.reset(0.0);
        self.saccade_yaw.reset(0.0);
        self.saccade_pitch_up.reset(0.0);
        self.saccade_target_yaw = 0.0;
        self.saccade_target_pitch_up = 0.0;
        self.saccade_timer = self
            .rng
            .range_f32(SACCADE_WAIT_MIN_SEC, SACCADE_WAIT_MAX_SEC);
        self.prev_head_yaw_deg = None;
        self.prev_head_pitch_deg = None;
        self.prev_is_blinking = false;
    }

    /// Updates eye tracking and idle micro-saccade state.
    ///
    /// - `effective_head_yaw_rel_deg`: Minecraft convention (positive = right, negative = left).
    /// - `head_pitch_deg`: Minecraft convention (positive = down, negative = up).
    /// - `horiz_speed`: horizontal movement speed in m/s.
    /// - `is_blinking`: `true` when eyelid blink weight > 0.7.
    pub fn update(
        &mut self,
        effective_head_yaw_rel_deg: f32,
        head_pitch_deg: f32,
        horiz_speed: f32,
        is_blinking: bool,
        dt: f32,
    ) {
        let dt = dt.clamp(0.0, 0.1);
        let safe_yaw = if effective_head_yaw_rel_deg.is_finite() {
            effective_head_yaw_rel_deg
        } else {
            0.0
        };
        let safe_pitch = if head_pitch_deg.is_finite() {
            head_pitch_deg
        } else {
            0.0
        };

        let yaw_delta = match self.prev_head_yaw_deg {
            Some(prev) => wrap_deg(safe_yaw - prev),
            None => 0.0,
        };
        let pitch_delta = match self.prev_head_pitch_deg {
            Some(prev) => safe_pitch - prev,
            None => 0.0,
        };
        self.prev_head_yaw_deg = Some(safe_yaw);
        self.prev_head_pitch_deg = Some(safe_pitch);

        let camera_moving =
            yaw_delta.abs() > CAMERA_MOVE_THRESHOLD_DEG || pitch_delta.abs() > CAMERA_MOVE_THRESHOLD_DEG;
        let is_idle = horiz_speed < IDLE_SPEED_THRESHOLD && !camera_moving;

        // Blink-coupled micro-saccade reset/refresh on blink-closed rising edge.
        if is_blinking && !self.prev_is_blinking {
            if is_idle {
                if self.rng.next_f32() < 0.5 {
                    self.saccade_target_yaw = 0.0;
                    self.saccade_target_pitch_up = 0.0;
                } else {
                    self.pick_new_saccade_target();
                }
                self.saccade_timer = self
                    .rng
                    .range_f32(SACCADE_WAIT_MIN_SEC, SACCADE_WAIT_MAX_SEC);
            } else {
                self.saccade_target_yaw = 0.0;
                self.saccade_target_pitch_up = 0.0;
            }
        }
        self.prev_is_blinking = is_blinking;

        // Advance idle micro-saccade timer.
        if is_idle {
            self.saccade_timer -= dt;
            if self.saccade_timer <= 0.0 {
                self.pick_new_saccade_target();
                self.saccade_timer = self
                    .rng
                    .range_f32(SACCADE_WAIT_MIN_SEC, SACCADE_WAIT_MAX_SEC);
            }
        } else {
            self.saccade_target_yaw = 0.0;
            self.saccade_target_pitch_up = 0.0;
            self.saccade_timer = self
                .rng
                .range_f32(SACCADE_WAIT_MIN_SEC, SACCADE_WAIT_MAX_SEC);
        }

        let cur_sac_yaw = self
            .saccade_yaw
            .update(self.saccade_target_yaw, SACCADE_SMOOTH_TIME_SEC, dt);
        let cur_sac_pitch = self
            .saccade_pitch_up
            .update(self.saccade_target_pitch_up, SACCADE_SMOOTH_TIME_SEC, dt);

        // Subtle angular-velocity lead so irises dart slightly ahead of head turns.
        let (yaw_lead, pitch_up_lead) = if dt > 1e-4 && yaw_delta.abs() < 90.0 && pitch_delta.abs() < 90.0 {
            let yaw_rate = yaw_delta / dt;
            let pitch_up_rate = -pitch_delta / dt;
            (
                (yaw_rate * 0.04).clamp(-4.0, 4.0),
                (pitch_up_rate * 0.03).clamp(-3.0, 3.0),
            )
        } else {
            (0.0, 0.0)
        };

        // Map head yaw/pitch into physiological eye range + micro-saccade, strictly clamped.
        let target_yaw = (safe_yaw * 0.35 + yaw_lead + cur_sac_yaw)
            .clamp(-EYE_MAX_YAW_DEG, EYE_MAX_YAW_DEG);
        let target_pitch_up = ((-safe_pitch) * 0.25 + pitch_up_lead + cur_sac_pitch)
            .clamp(-EYE_MAX_PITCH_DOWN_DEG, EYE_MAX_PITCH_UP_DEG);

        self.eye_yaw.update(target_yaw, EYE_SMOOTH_TIME_SEC, dt);
        self.eye_pitch_up
            .update(target_pitch_up, EYE_SMOOTH_TIME_SEC, dt);

        // Hard clamp damped state to guarantee irises never overshoot orbital limits.
        self.eye_yaw.value = self
            .eye_yaw
            .value
            .clamp(-EYE_MAX_YAW_DEG, EYE_MAX_YAW_DEG);
        self.eye_pitch_up.value = self
            .eye_pitch_up
            .value
            .clamp(-EYE_MAX_PITCH_DOWN_DEG, EYE_MAX_PITCH_UP_DEG);
    }

    fn pick_new_saccade_target(&mut self) {
        // ~22% chance to gently glance back near center / camera direction.
        if self.rng.next_f32() < 0.22 {
            self.saccade_target_yaw = self.rng.range_f32(-0.6, 0.6);
            self.saccade_target_pitch_up = self.rng.range_f32(-0.4, 0.4);
        } else {
            self.saccade_target_yaw = self
                .rng
                .range_f32(-SACCADE_MAX_YAW_DEG, SACCADE_MAX_YAW_DEG);
            self.saccade_target_pitch_up = self
                .rng
                .range_f32(-SACCADE_MAX_PITCH_DEG, SACCADE_MAX_PITCH_DEG);
        }
    }

    /// Current horizontal eye angle in degrees (positive = right, negative = left).
    pub fn eye_yaw_deg(&self) -> f32 {
        self.eye_yaw
            .value
            .clamp(-EYE_MAX_YAW_DEG, EYE_MAX_YAW_DEG)
    }

    /// Current vertical eye angle in degrees (positive = up, negative = down).
    pub fn eye_pitch_up_deg(&self) -> f32 {
        self.eye_pitch_up
            .value
            .clamp(-EYE_MAX_PITCH_DOWN_DEG, EYE_MAX_PITCH_UP_DEG)
    }

    /// Mode A: applies additive local eye bone rotations to `left_eye` and `right_eye`.
    ///
    /// Matches `apply_distributed_look_at` coordinate signs for both VRM 0.x (`-Z` forward)
    /// and VRM 1.0 / Generic glTF (`+Z` forward):
    /// - Turning right (`eye_yaw_deg > 0`) => negative rotation around `+Y`.
    /// - Looking up (`eye_pitch_up_deg > 0`) => negative MC pitch => `-eye_pitch_up * sign` around `+X`.
    pub fn apply_bones(
        &self,
        model: &VrmModel,
        parent_rest_world_rots: &[Quat],
        local_rots: &mut [Quat],
    ) {
        if !model.humanoid.has_eyes() {
            return;
        }
        let sign = match model.version {
            VrmVersion::Vrm0 => -1.0,
            VrmVersion::Vrm1 | VrmVersion::GenericGltf => 1.0,
        };
        let yaw_rad = (-self.eye_yaw_deg()).to_radians();
        let pitch_rad = (-self.eye_pitch_up_deg()).to_radians() * sign;
        if yaw_rad.abs() <= 1e-5 && pitch_rad.abs() <= 1e-5 {
            return;
        }
        let delta = Quat::from_euler_yxz(yaw_rad, pitch_rad, 0.0);
        for opt_idx in [model.humanoid.left_eye, model.humanoid.right_eye] {
            if let Some(idx) = opt_idx.filter(|&i| i < local_rots.len()) {
                let p_rot = parent_rest_world_rots
                    .get(idx)
                    .copied()
                    .unwrap_or(Quat::IDENTITY);
                local_rots[idx] = crate::anim::apply_norm_delta(local_rots[idx], p_rot, delta);
            }
        }
    }

    /// Mode B: returns normalized `LookLeft`/`LookRight`/`LookUp`/`LookDown` weights
    /// (`eye_yaw / 11°`, `eye_pitch / 8°`) for models without eye bones.
    pub fn expression_weights(&self) -> EyeLookWeights {
        let norm_yaw = (self.eye_yaw_deg() / EYE_MAX_YAW_DEG).clamp(-1.0, 1.0);
        let norm_pitch = (self.eye_pitch_up_deg() / 8.0).clamp(-1.0, 1.0);
        EyeLookWeights {
            left: (-norm_yaw).max(0.0),
            right: norm_yaw.max(0.0),
            up: norm_pitch.max(0.0),
            down: (-norm_pitch).max(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::vrm::build_procedural_test_avatar;

    #[test]
    fn eye_angles_respect_physiological_limits() {
        let mut ctrl = EyeLookController::new();
        // Extreme right & up look
        for _ in 0..30 {
            ctrl.update(120.0, -85.0, 0.0, false, 0.016);
        }
        assert!(ctrl.eye_yaw_deg() <= EYE_MAX_YAW_DEG + 1e-4);
        assert!(ctrl.eye_yaw_deg() > 9.0);
        assert!(ctrl.eye_pitch_up_deg() <= EYE_MAX_PITCH_UP_DEG + 1e-4);
        assert!(ctrl.eye_pitch_up_deg() > 5.0);

        // Extreme left & down look
        for _ in 0..40 {
            ctrl.update(-120.0, 85.0, 0.0, false, 0.016);
        }
        assert!(ctrl.eye_yaw_deg() >= -EYE_MAX_YAW_DEG - 1e-4);
        assert!(ctrl.eye_yaw_deg() < -9.0);
        assert!(ctrl.eye_pitch_up_deg() >= -EYE_MAX_PITCH_DOWN_DEG - 1e-4);
        assert!(ctrl.eye_pitch_up_deg() < -7.0);
    }

    #[test]
    fn bone_rotation_matches_vrm0_and_vrm1_forward_directions() {
        let mut ctrl = EyeLookController::new();
        // Look right (+yaw) and up (-mc_pitch)
        for _ in 0..30 {
            ctrl.update(40.0, -35.0, 0.0, false, 0.016);
        }

        // VRM 1.0 faces +Z; character's right is -X, up is +Y.
        let mut model1 = build_procedural_test_avatar();
        model1.version = VrmVersion::Vrm1;
        model1.humanoid.left_eye = Some(0);
        let mut rots1 = vec![Quat::IDENTITY; model1.nodes.len()];
        ctrl.apply_bones(&model1, &[], &mut rots1);
        let fwd1 = rots1[0].rotate_vec3(Vec3::new(0.0, 0.0, 1.0));
        assert!(fwd1.x < -0.05, "VRM1 right look should steer toward -X: {:?}", fwd1);
        assert!(fwd1.y > 0.05, "VRM1 up look should steer toward +Y: {:?}", fwd1);

        // VRM 0.x faces -Z; character's right is +X, up is +Y.
        let mut model0 = build_procedural_test_avatar();
        model0.version = VrmVersion::Vrm0;
        model0.humanoid.left_eye = Some(0);
        let mut rots0 = vec![Quat::IDENTITY; model0.nodes.len()];
        ctrl.apply_bones(&model0, &[], &mut rots0);
        let fwd0 = rots0[0].rotate_vec3(Vec3::new(0.0, 0.0, -1.0));
        assert!(fwd0.x > 0.05, "VRM0 right look should steer toward +X: {:?}", fwd0);
        assert!(fwd0.y > 0.05, "VRM0 up look should steer toward +Y: {:?}", fwd0);
    }

    #[test]
    fn expression_weights_map_directions_and_clamp() {
        let mut ctrl = EyeLookController::new();
        for _ in 0..30 {
            ctrl.update(-45.0, 45.0, 0.0, false, 0.016);
        }
        let w = ctrl.expression_weights();
        assert!(w.left > 0.8 && w.right == 0.0);
        assert!(w.down > 0.8 && w.up == 0.0);
        assert!(w.left <= 1.0 && w.down <= 1.0);
    }
}
