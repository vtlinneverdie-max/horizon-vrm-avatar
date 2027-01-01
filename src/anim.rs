//! Procedural humanoid pose evaluation mapping Minecraft player state to VRM bones.

use crate::gltf_anim::{AnimController, VrmaLibrary};
use crate::math::{Mat4, Quat, Vec2, Vec3};
use crate::spring_bone::{SpringBoneState, SpringConfig};
use crate::vrm::{MAX_JOINTS, NodeConstraintKind, VrmModel, VrmVersion};

/// Applies a character-space delta rotation `delta_char` onto `local_rot` in the bone's
/// normalized (parent-rest-world-aligned) coordinate space.
///
/// Reduces identically to `delta_char.mul(local_rot)` when `parent_rest_world_rot == Quat::IDENTITY`.
#[inline]
pub(crate) fn apply_norm_delta(
    local_rot: Quat,
    parent_rest_world_rot: Quat,
    delta_char: Quat,
) -> Quat {
    parent_rest_world_rot
        .conjugate()
        .mul(delta_char)
        .mul(parent_rest_world_rot)
        .mul(local_rot)
        .normalize()
}

/// Sets a bone's local rotation to `rest_rot` rotated by character-space `delta_char` in
/// normalized bone space (parent-rest-world-aligned).
#[inline]
pub(crate) fn set_norm_pose(
    rest_rot: Quat,
    parent_rest_world_rot: Quat,
    delta_char: Quat,
) -> Quat {
    parent_rest_world_rot
        .conjugate()
        .mul(delta_char)
        .mul(parent_rest_world_rot)
        .mul(rest_rot)
        .normalize()
}

#[inline]
fn parent_rest_rot(parent_rest_world_rots: &[Quat], idx: usize) -> Quat {
    parent_rest_world_rots
        .get(idx)
        .copied()
        .unwrap_or(Quat::IDENTITY)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ItemUseKind {
    #[default]
    None,
    Eat,
    Drink,
    Block,
    Bow,
    Crossbow,
    Trident,
    Spyglass,
    Other,
}

#[derive(Clone, Copy, Debug)]
pub struct PoseInput {
    pub world_pos: [f64; 3],
    pub body_yaw_deg: f32,
    pub head_yaw_rel_deg: f32,
    pub head_pitch_deg: f32,
    pub walk_position: f32,
    pub walk_speed: f32,
    pub age_ticks: f32,
    pub crouching: bool,
    pub sprinting: bool,
    pub blocking: bool,
    pub gliding: bool,
    pub swimming: bool,
    pub in_water: bool,
    pub riding: bool,
    pub has_main_hand_item: bool,
    pub has_off_hand_item: bool,
    pub main_arm_left: bool,
    pub item_use_kind: ItemUseKind,
    pub item_use_is_offhand: bool,
    pub item_use_ticks: f32,
    pub sleeping: bool,
    pub sleep_yaw_deg: Option<f32>,
    pub hurt_time: i32,
    pub death_time: i32,
    pub on_ground: bool,
    pub local_on_ground: bool,
    pub is_rising: bool,
    pub is_falling: bool,
    pub landing_impulse: f32,
    pub horiz_speed: f32,
    /// Local-space horizontal velocity `[strafe, forward]` in m/s (`+strafe` = right, `+forward` = forward).
    pub local_vel: [f32; 2],
    /// Local-space horizontal acceleration `[lat_accel, fwd_accel]` in m/s^2.
    pub local_accel: [f32; 2],
    /// Body yaw angular velocity in rad/s (`+` = turning right).
    pub body_yaw_vel: f32,
    /// Cumulative real horizontal displacement in meters.
    pub distance_traveled: f32,
    /// World-space velocity in blocks/sec (m/s) from Horizon SDK (`deltaMovement * 20.0`).
    pub sdk_velocity: Option<[f32; 3]>,
    pub vanilla_right_arm: Option<[f32; 3]>,
    pub vanilla_left_arm: Option<[f32; 3]>,
    pub vanilla_body_y_rot: f32,
    pub time_sec: f64,
    pub dt_sec: f32,
    pub physics_enabled: bool,
    pub head_scale: f32,
    pub spring_config: SpringConfig,
}

impl Default for PoseInput {
    fn default() -> Self {
        Self {
            world_pos: [0.0; 3],
            body_yaw_deg: 0.0,
            head_yaw_rel_deg: 0.0,
            head_pitch_deg: 0.0,
            walk_position: 0.0,
            walk_speed: 0.0,
            age_ticks: 0.0,
            crouching: false,
            sprinting: false,
            blocking: false,
            gliding: false,
            swimming: false,
            in_water: false,
            riding: false,
            has_main_hand_item: false,
            has_off_hand_item: false,
            main_arm_left: false,
            item_use_kind: ItemUseKind::None,
            item_use_is_offhand: false,
            item_use_ticks: 0.0,
            sleeping: false,
            sleep_yaw_deg: None,
            hurt_time: 0,
            death_time: 0,
            on_ground: false,
            local_on_ground: false,
            is_rising: false,
            is_falling: false,
            landing_impulse: 0.0,
            horiz_speed: 0.0,
            local_vel: [0.0; 2],
            local_accel: [0.0; 2],
            body_yaw_vel: 0.0,
            distance_traveled: 0.0,
            sdk_velocity: None,
            vanilla_right_arm: None,
            vanilla_left_arm: None,
            vanilla_body_y_rot: 0.0,
            time_sec: 0.0,
            dt_sec: 0.0,
            physics_enabled: false,
            head_scale: 1.0,
            spring_config: SpringConfig::default(),
        }
    }
}

fn extract_arm_swing_delta(
    vanilla: Option<[f32; 3]>,
    walk_phase: f32,
    walk_speed: f32,
    age: f32,
    crouching: bool,
    riding: bool,
    is_right: bool,
) -> [f32; 3] {
    let Some(v) = vanilla else {
        return [0.0; 3];
    };
    let phase_off = if is_right { std::f32::consts::PI } else { 0.0 };
    let mut base_x = (walk_phase + phase_off).cos() * walk_speed;
    let bob_sign = if is_right { 1.0 } else { -1.0 };
    base_x += bob_sign * (age * 0.067).sin() * 0.05;
    let base_z = bob_sign * ((age * 0.09).cos() * 0.05 + 0.05);
    if crouching {
        base_x += 0.4;
    }
    if riding {
        base_x -= std::f32::consts::PI / 5.0;
    }
    let dx = (v[0] - base_x).clamp(-2.4, 1.2);
    let dy = v[1].clamp(-1.2, 1.2);
    let dz = (v[2] - base_z).clamp(-1.0, 1.0);
    let mag = (dx * dx + dy * dy + dz * dz).sqrt();
    if mag < 0.05 || !mag.is_finite() {
        return [0.0; 3];
    }
    let fade = ((mag - 0.05) / 0.06).clamp(0.0, 1.0);
    [dx * fade, dy * fade, dz * fade]
}

#[derive(Clone, Debug)]
pub struct GroundTracker {
    last_y: Option<f64>,
    ground_y: f64,
    on_ground: bool,
    still_sec: f32,
    active_y_sec: f32,
}

impl Default for GroundTracker {
    fn default() -> Self {
        Self {
            last_y: None,
            ground_y: 0.0,
            on_ground: true,
            still_sec: 0.0,
            active_y_sec: 0.0,
        }
    }
}

impl GroundTracker {
    const SETTLE_GROUND_SEC: f32 = 0.08;
    const LAND_CONFIRM_SEC: f32 = 0.11;
    /// Exceeds 0.5-block slabs/stairs so single step-ups do not trigger airborne pose.
    const STEP_CLEARANCE_Y: f64 = 0.55;
    const ENTER_AIRBORNE_SEC: f32 = 0.11;

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn ground_y(&self) -> f64 {
        self.ground_y
    }

    /// Infers grounded vs airborne state from vertical displacement when `reported_on_ground` is unreliable.
    pub fn update(&mut self, world_y: f64, dt_sec: f32, reported_on_ground: bool) -> bool {
        if !world_y.is_finite() {
            return self.on_ground;
        }
        if reported_on_ground {
            self.on_ground = true;
            self.ground_y = world_y;
            self.last_y = Some(world_y);
            self.still_sec = 0.0;
            self.active_y_sec = 0.0;
            return true;
        }
        let Some(prev_y) = self.last_y else {
            self.last_y = Some(world_y);
            self.ground_y = world_y;
            self.on_ground = true;
            self.still_sec = 0.0;
            self.active_y_sec = 0.0;
            return true;
        };

        let dy = world_y - prev_y;
        self.last_y = Some(world_y);
        if dy.abs() > 4.0 {
            self.reset();
            self.last_y = Some(world_y);
            self.ground_y = world_y;
            return true;
        }

        let dt = dt_sec.max(0.001);
        let moving_y = dy.abs() > 0.001 || ((dy.abs() as f32) / dt) > 0.25;
        if moving_y {
            self.still_sec = 0.0;
            self.active_y_sec += dt;
        } else {
            self.still_sec += dt;
            if self.active_y_sec > 0.0 && self.still_sec < Self::SETTLE_GROUND_SEC {
                self.active_y_sec += dt;
            }
        }

        if self.on_ground {
            let disp = (world_y - self.ground_y).abs();
            if disp > Self::STEP_CLEARANCE_Y
                || (self.active_y_sec >= Self::ENTER_AIRBORNE_SEC && disp > 0.15)
            {
                self.on_ground = false;
                self.still_sec = 0.0;
                self.active_y_sec = 0.0;
            } else if self.still_sec >= Self::SETTLE_GROUND_SEC {
                self.ground_y = world_y;
                self.active_y_sec = 0.0;
            }
        } else if self.still_sec >= Self::LAND_CONFIRM_SEC {
            self.on_ground = true;
            self.ground_y = world_y;
            self.active_y_sec = 0.0;
        }

        self.on_ground
    }
}

#[derive(Clone, Debug)]
pub struct KinematicsTracker {
    prev_pos: Option<[f64; 3]>,
    prev_yaw_deg: Option<f32>,
    fallback_vel: Vec3,
    /// Low-pass reference velocity (`tau = 0.14s`) for frame-rate-independent washout acceleration.
    slow_local_vel: Vec2,
    ground_y: f64,
    pub world_vel: Vec3,
    pub local_vel: Vec2,
    pub local_accel: Vec2,
    pub body_yaw_vel: f32,
    pub on_ground: bool,
    pub is_rising: bool,
    pub is_falling: bool,
    pub peak_fall_vy: f32,
    pub landing_impulse: f32,
    pub distance_traveled: f32,
}

impl Default for KinematicsTracker {
    fn default() -> Self {
        Self {
            prev_pos: None,
            prev_yaw_deg: None,
            fallback_vel: Vec3::ZERO,
            slow_local_vel: Vec2::ZERO,
            ground_y: 0.0,
            world_vel: Vec3::ZERO,
            local_vel: Vec2::ZERO,
            local_accel: Vec2::ZERO,
            body_yaw_vel: 0.0,
            on_ground: true,
            is_rising: false,
            is_falling: false,
            peak_fall_vy: 0.0,
            landing_impulse: 0.0,
            distance_traveled: 0.0,
        }
    }
}

impl KinematicsTracker {
    pub fn reset(&mut self) {
        let dist = self.distance_traveled;
        *self = Self::default();
        self.distance_traveled = dist;
    }

    pub fn ground_y(&self) -> f64 {
        self.ground_y
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        world_pos: [f64; 3],
        body_yaw_deg: f32,
        sdk_velocity: Option<[f32; 3]>,
        local_on_ground: bool,
        riding: bool,
        swimming: bool,
        dt_sec: f32,
    ) -> bool {
        if !world_pos[0].is_finite() || !world_pos[1].is_finite() || !world_pos[2].is_finite() {
            return self.on_ground;
        }
        let dt = dt_sec.max(0.001);

        let prev_pos = self.prev_pos;
        self.prev_pos = Some(world_pos);

        let mut teleported = false;
        let disp_vel = if let Some(prev) = prev_pos {
            let dx = (world_pos[0] - prev[0]) as f32;
            let dy = (world_pos[1] - prev[1]) as f32;
            let dz = (world_pos[2] - prev[2]) as f32;
            let step_sq = dx * dx + dy * dy + dz * dz;
            if step_sq > 64.0 || !step_sq.is_finite() {
                teleported = true;
                Vec3::ZERO
            } else {
                let horiz_step = (dx * dx + dz * dz).sqrt();
                if horiz_step.is_finite() && horiz_step < 4.0 {
                    self.distance_traveled += horiz_step;
                }
                Vec3::new(dx / dt, dy / dt, dz / dt)
            }
        } else {
            self.ground_y = world_pos[1];
            Vec3::ZERO
        };

        if teleported {
            self.fallback_vel = Vec3::ZERO;
            self.slow_local_vel = Vec2::ZERO;
            self.world_vel = Vec3::ZERO;
            self.local_vel = Vec2::ZERO;
            self.local_accel = Vec2::ZERO;
            self.body_yaw_vel = 0.0;
            self.peak_fall_vy = 0.0;
            self.landing_impulse = 0.0;
            self.ground_y = world_pos[1];
            self.prev_yaw_deg = Some(body_yaw_deg);
            self.on_ground = if riding || swimming {
                !swimming
            } else {
                local_on_ground
            };
            self.is_rising = false;
            self.is_falling = false;
            return self.on_ground;
        }

        let vel_alpha = 1.0 - (-dt * 14.0).exp();
        self.fallback_vel = self.fallback_vel.lerp(disp_vel, vel_alpha);

        let sdk_valid = sdk_velocity.and_then(|v| {
            let vec = Vec3::from_array(v);
            vec.is_finite().then_some(vec)
        });
        self.world_vel = sdk_valid.unwrap_or(self.fallback_vel);

        // Minecraft yaw=0 faces +Z, yaw=90 faces -X.
        // Local frame: forward = (-sin(yaw), cos(yaw)), right/strafe = (-cos(yaw), -sin(yaw)).
        let yaw_rad = body_yaw_deg.to_radians();
        let (sin_y, cos_y) = yaw_rad.sin_cos();
        let strafe = -self.world_vel.x * cos_y - self.world_vel.z * sin_y;
        let forward = -self.world_vel.x * sin_y + self.world_vel.z * cos_y;
        self.local_vel = Vec2::new(strafe, forward);

        // Frame-rate-independent washout derivative filter (`tau = 0.14s`):
        // avoids 20 TPS velocity-update zero-frame dilution at 60–240 FPS.
        const ACCEL_TAU: f32 = 0.14;
        let slow_alpha = 1.0 - (-dt / ACCEL_TAU).exp();
        self.slow_local_vel = Vec2::new(
            self.slow_local_vel.x + (self.local_vel.x - self.slow_local_vel.x) * slow_alpha,
            self.slow_local_vel.y + (self.local_vel.y - self.slow_local_vel.y) * slow_alpha,
        );
        let raw_ax = ((self.local_vel.x - self.slow_local_vel.x) / ACCEL_TAU).clamp(-35.0, 35.0);
        let raw_ay = ((self.local_vel.y - self.slow_local_vel.y) / ACCEL_TAU).clamp(-35.0, 35.0);
        let accel_alpha = 1.0 - (-dt * 18.0).exp();
        self.local_accel = Vec2::new(
            self.local_accel.x + (raw_ax - self.local_accel.x) * accel_alpha,
            self.local_accel.y + (raw_ay - self.local_accel.y) * accel_alpha,
        );

        if let Some(prev_yaw) = self.prev_yaw_deg {
            let mut dyaw_deg = body_yaw_deg - prev_yaw;
            while dyaw_deg > 180.0 {
                dyaw_deg -= 360.0;
            }
            while dyaw_deg <= -180.0 {
                dyaw_deg += 360.0;
            }
            let raw_yaw_vel = (dyaw_deg.to_radians() / dt).clamp(-20.0, 20.0);
            let yaw_alpha = 1.0 - (-dt * 16.0).exp();
            self.body_yaw_vel += (raw_yaw_vel - self.body_yaw_vel) * yaw_alpha;
        } else {
            self.body_yaw_vel = 0.0;
        }
        self.prev_yaw_deg = Some(body_yaw_deg);

        if riding || swimming {
            self.on_ground = !swimming;
            self.is_rising = false;
            self.is_falling = false;
            self.peak_fall_vy = 0.0;
            self.landing_impulse = 0.0;
            self.ground_y = world_pos[1];
            return self.on_ground;
        }

        let vy = self.world_vel.y;
        let prev_on_ground = self.on_ground;
        let next_on_ground = local_on_ground && vy <= 2.0;

        if !next_on_ground {
            self.is_rising = vy > 0.3;
            self.is_falling = vy < -0.5;
            if vy < self.peak_fall_vy {
                self.peak_fall_vy = vy;
            }
            self.landing_impulse *= (-dt / 0.07).exp();
            if self.landing_impulse < 0.005 {
                self.landing_impulse = 0.0;
            }
        } else {
            self.ground_y = world_pos[1];
            self.is_rising = false;
            self.is_falling = false;
            if !prev_on_ground {
                let impulse = ((-self.peak_fall_vy - 2.0) / 10.0).clamp(0.0, 1.0);
                self.landing_impulse = self.landing_impulse.max(impulse);
                self.peak_fall_vy = 0.0;
            } else {
                self.landing_impulse *= (-dt / 0.07).exp();
                if self.landing_impulse < 0.005 {
                    self.landing_impulse = 0.0;
                }
            }
        }

        self.on_ground = next_on_ground;
        self.on_ground
    }
}

/// Critically damped spring scalar (Game Programming Gems 4 `SmoothDamp`).
#[derive(Clone, Copy, Debug, Default)]
pub struct DampedScalar {
    pub value: f32,
    pub velocity: f32,
}

impl DampedScalar {
    pub fn reset(&mut self, value: f32) {
        self.value = value;
        self.velocity = 0.0;
    }

    pub fn update(&mut self, target: f32, smooth_time: f32, dt: f32) -> f32 {
        let dt = dt.clamp(0.0, 0.1);
        if dt <= 1e-6 || !target.is_finite() {
            return self.value;
        }
        let st = smooth_time.max(0.0001);
        let omega = 2.0 / st;
        let x = omega * dt;
        let exp = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x);
        let change = self.value - target;
        let temp = (self.velocity + omega * change) * dt;
        self.velocity = (self.velocity - omega * temp) * exp;
        let mut output = target + (change + temp) * exp;
        if (target - self.value > 0.0) == (output > target) {
            output = target;
            self.velocity = 0.0;
        }
        self.value = output;
        output
    }
}

/// Shortest signed angular difference in degrees wrapped to `(-180.0, 180.0]`.
pub(crate) fn wrap_deg(deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    let wrapped = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped == -180.0 { 180.0 } else { wrapped }
}

/// Critically damped spring angle tracker in degrees across the ±180° wrap seam.
fn damp_angle_deg(
    current: &mut f32,
    velocity: &mut f32,
    target: f32,
    smooth_time: f32,
    dt: f32,
) -> f32 {
    if !target.is_finite() {
        return *current;
    }
    let diff = wrap_deg(target - *current);
    let unwrapped_target = *current + diff;
    let mut scalar = DampedScalar {
        value: *current,
        velocity: *velocity,
    };
    let next = scalar.update(unwrapped_target, smooth_time, dt);
    *current = wrap_deg(next);
    *velocity = scalar.velocity;
    *current
}

/// Continuous damped posture weights, inertial locomotion dampers, distance-calibrated gait phase,
/// dynamic breathing/exertion, and body yaw lag / turn-in-place state.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProceduralDampState {
    pub crouch_w: DampedScalar,
    pub move_speed_w: DampedScalar,
    pub sprint_w: DampedScalar,
    pub air_w: DampedScalar,
    pub rise_w: DampedScalar,
    /// Damped weights for MC item-use & sleeping poses (`smooth_time ~0.06..0.10s`).
    pub bow_w: DampedScalar,
    pub block_w: DampedScalar,
    pub eat_w: DampedScalar,
    pub trident_w: DampedScalar,
    pub spyglass_w: DampedScalar,
    pub held_left_w: DampedScalar,
    pub held_right_w: DampedScalar,
    pub sleep_w: DampedScalar,
    /// Weight (`0.0..=1.0`) for rhythmic sprint-jumping / running-jump (vs vertical jump or deep fall).
    pub sprint_jump_w: DampedScalar,
    /// Smoothed normalized vertical velocity (`-1.0..=1.0`) driving continuous jump arc poses.
    pub air_vy_norm: DampedScalar,
    /// Alternates lead leg (`true` = left knee up, `false` = right knee up) across consecutive jumps.
    pub jump_lead_left: bool,
    prev_on_ground_for_jump: bool,
    air_time_sec: f32,
    /// Forward lean on acceleration/sprint & backward recoil on sudden braking (`smooth_time = 0.11s`).
    pub lean_fwd: DampedScalar,
    /// Inward lateral roll when banking through a fast turn (`smooth_time = 0.10s`).
    pub bank_roll: DampedScalar,
    /// Landing impact absorption squash (`0.06s` fast compress, `0.16s` soft rebound).
    pub land_squash: DampedScalar,
    land_squash_peak: f32,
    land_squash_hold: f32,
    /// Hurt flinch impact curve (`0.0..=1.0`, ~`0.26s` fast recoil + damped recovery).
    pub hurt_flinch: f32,
    /// Alternating flinch shoulder-dodge sign (`+1.0` or `-1.0`).
    pub hurt_flinch_dir: f32,
    hurt_flinch_elapsed: Option<f32>,
    prev_hurt_time: i32,
    /// Smooth directional locomotion weights derived from `local_vel`.
    pub back_w: DampedScalar,
    pub strafe_w: DampedScalar,
    pub strafe_dir: DampedScalar,
    /// Distance-integrated gait phase in `[0, TAU)` calibrated to `model.rest_leg_length`.
    pub gait_phase: f32,
    prev_distance_traveled: Option<f32>,
    /// Stamina/exertion factor (`0.0..=1.0`): rises during sprinting/swimming (~1.5s), decays on rest (~6.1s).
    pub exertion: f32,
    /// Phase-integrated breathing oscillator in `[0, TAU)` (never jumps on frequency change).
    pub breath_phase: f32,
    pub yaw_initialized: bool,
    pub smoothed_body_yaw_deg: f32,
    pub smoothed_body_yaw_vel: f32,
    pub effective_head_yaw_rel_deg: f32,
    /// `0.0..=1.0` progress of the current turn-in-place step.
    pub turn_in_place_phase: f32,
    /// `-1.0` = turning left, `+1.0` = turning right, `0.0` = not turning in place.
    pub turn_in_place_dir: f32,
}

impl ProceduralDampState {
    const TURN_TRIGGER_DEG: f32 = 48.0;
    const TURN_CONTINUE_DEG: f32 = 24.0;
    const TURN_SETTLE_DEG: f32 = 2.5;
    const TURN_STEP_DURATION_SEC: f32 = 0.28;
    const TURN_SMOOTH_TIME_SEC: f32 = 0.11;
    const MOVE_YAW_SMOOTH_TIME_SEC: f32 = 0.08;
    const IDLE_SPEED_THRESHOLD: f32 = 0.15;
    const BREATH_FREQ_CALM_HZ: f32 = 0.26;
    const BREATH_FREQ_EXERTED_HZ: f32 = 0.62;
    const EXERTION_RISE_SEC: f32 = 1.5;
    const HURT_FLINCH_DURATION_SEC: f32 = 0.26;
    const HURT_FLINCH_RISE_SEC: f32 = 0.045;
    const LAND_SQUASH_HOLD_SEC: f32 = 0.075;

    pub fn reset(&mut self) {
        self.crouch_w.reset(0.0);
        self.move_speed_w.reset(0.0);
        self.sprint_w.reset(0.0);
        self.air_w.reset(0.0);
        self.rise_w.reset(0.0);
        self.bow_w.reset(0.0);
        self.block_w.reset(0.0);
        self.eat_w.reset(0.0);
        self.trident_w.reset(0.0);
        self.spyglass_w.reset(0.0);
        self.held_left_w.reset(0.0);
        self.held_right_w.reset(0.0);
        self.sleep_w.reset(0.0);
        self.sprint_jump_w.reset(0.0);
        self.air_vy_norm.reset(0.0);
        self.jump_lead_left = true;
        self.prev_on_ground_for_jump = true;
        self.air_time_sec = 0.0;
        self.lean_fwd.reset(0.0);
        self.bank_roll.reset(0.0);
        self.land_squash.reset(0.0);
        self.land_squash_peak = 0.0;
        self.land_squash_hold = 0.0;
        self.hurt_flinch = 0.0;
        self.hurt_flinch_dir = 1.0;
        self.hurt_flinch_elapsed = None;
        self.prev_hurt_time = 0;
        self.back_w.reset(0.0);
        self.strafe_w.reset(0.0);
        self.strafe_dir.reset(0.0);
        self.gait_phase = 0.0;
        self.prev_distance_traveled = None;
        self.exertion = 0.0;
        self.breath_phase = 0.0;
        self.yaw_initialized = false;
        self.smoothed_body_yaw_deg = 0.0;
        self.smoothed_body_yaw_vel = 0.0;
        self.effective_head_yaw_rel_deg = 0.0;
        self.turn_in_place_phase = 0.0;
        self.turn_in_place_dir = 0.0;
    }

    pub fn update(&mut self, pose: &PoseInput, rest_leg_length: f32, dt: f32) {
        let dt_clamped = dt.clamp(0.0, 0.1);
        let gliding = !pose.sleeping && pose.gliding;
        let swimming = !pose.sleeping && !gliding && pose.swimming;
        let riding = !pose.sleeping && !gliding && !swimming && pose.riding;
        let treading_water =
            !pose.sleeping && !gliding && !swimming && !riding && pose.in_water && !pose.on_ground;
        let special_locomotion = pose.sleeping || gliding || swimming || riding;
        let crouch_target = if !special_locomotion && pose.crouching {
            1.0
        } else {
            0.0
        };
        let move_target = if special_locomotion {
            0.0
        } else {
            pose.walk_speed.clamp(0.0, 1.5)
        };
        let sprint_target = if !special_locomotion
            && pose.sprinting
            && move_target > 0.1
            && crouch_target < 0.5
        {
            1.0
        } else {
            0.0
        };
        let air_target = if !pose.on_ground && !special_locomotion && !treading_water {
            1.0
        } else {
            0.0
        };
        let rise_target = if pose.is_rising {
            1.0
        } else if pose.is_falling || pose.on_ground {
            0.0
        } else {
            self.rise_w.value
        };

        self.crouch_w.update(crouch_target, 0.08, dt_clamped);
        self.move_speed_w.update(move_target, 0.10, dt_clamped);
        self.sprint_w.update(sprint_target, 0.12, dt_clamped);
        self.air_w.update(air_target, 0.05, dt_clamped);
        self.rise_w.update(rise_target, 0.06, dt_clamped);

        let sleep_target = if pose.sleeping { 1.0 } else { 0.0 };
        self.sleep_w.update(sleep_target, 0.08, dt_clamped);

        let allow_item_use = !pose.sleeping && !gliding;
        let bow_target = if allow_item_use
            && matches!(pose.item_use_kind, ItemUseKind::Bow | ItemUseKind::Crossbow)
        {
            1.0
        } else {
            0.0
        };
        let block_target = if allow_item_use
            && (pose.item_use_kind == ItemUseKind::Block || pose.blocking)
        {
            1.0
        } else {
            0.0
        };
        let eat_target = if allow_item_use
            && matches!(pose.item_use_kind, ItemUseKind::Eat | ItemUseKind::Drink)
        {
            1.0
        } else {
            0.0
        };
        let trident_target = if allow_item_use && pose.item_use_kind == ItemUseKind::Trident {
            1.0
        } else {
            0.0
        };
        let spyglass_target = if allow_item_use && pose.item_use_kind == ItemUseKind::Spyglass {
            1.0
        } else {
            0.0
        };
        let right_has_item = if pose.main_arm_left {
            pose.has_off_hand_item
        } else {
            pose.has_main_hand_item
        };
        let left_has_item = if pose.main_arm_left {
            pose.has_main_hand_item
        } else {
            pose.has_off_hand_item
        };
        let held_right_target = if !special_locomotion && !treading_water && right_has_item {
            1.0
        } else {
            0.0
        };
        let held_left_target = if !special_locomotion && !treading_water && left_has_item {
            1.0
        } else {
            0.0
        };

        self.bow_w.update(bow_target, 0.07, dt_clamped);
        self.block_w.update(block_target, 0.06, dt_clamped);
        self.eat_w.update(eat_target, 0.07, dt_clamped);
        self.trident_w.update(trident_target, 0.07, dt_clamped);
        self.spyglass_w.update(spyglass_target, 0.07, dt_clamped);
        self.held_right_w.update(held_right_target, 0.09, dt_clamped);
        self.held_left_w.update(held_left_target, 0.09, dt_clamped);

        // Sprint-jump detection & alternating lead leg:
        // Active during airborne running hops (non-cliff fall, vy > -9.5 m/s, air_time < 0.72s).
        let vy = pose
            .sdk_velocity
            .map(|v| v[1])
            .filter(|v| v.is_finite())
            .unwrap_or(if pose.is_rising {
                6.0
            } else if pose.is_falling {
                -6.0
            } else {
                0.0
            });
        let airborne_normal = !pose.on_ground && !special_locomotion && !treading_water;
        if airborne_normal {
            if self.prev_on_ground_for_jump && (pose.is_rising || vy > 1.0) {
                self.jump_lead_left = !self.jump_lead_left;
            }
            self.air_time_sec = (self.air_time_sec + dt_clamped).min(5.0);
        } else {
            self.air_time_sec = 0.0;
        }
        self.prev_on_ground_for_jump = pose.on_ground || special_locomotion || treading_water;

        let is_running_hop = airborne_normal
            && (pose.sprinting || pose.horiz_speed > 3.4)
            && vy > -9.5
            && self.air_time_sec < 0.72;
        self.sprint_jump_w
            .update(if is_running_hop { 1.0 } else { 0.0 }, 0.06, dt_clamped);
        let vy_target = if airborne_normal {
            (vy / 8.0).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.air_vy_norm.update(vy_target, 0.055, dt_clamped);

        // Directional locomotion weights from local_vel = [strafe, forward]
        let strafe_v = pose.local_vel[0];
        let fwd_v = pose.local_vel[1];
        let local_horiz = (strafe_v * strafe_v + fwd_v * fwd_v).sqrt();
        let (back_target, strafe_target, strafe_dir_target) =
            if !special_locomotion && local_horiz > 0.15 {
                let b = if fwd_v < -0.15 {
                    ((-fwd_v - 0.15) / 0.85).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let strafe_ratio = (strafe_v.abs() / local_horiz.max(0.25)).clamp(0.0, 1.0);
                let s_t = ((strafe_ratio - 0.45) / (0.82 - 0.45)).clamp(0.0, 1.0);
                let s = s_t * s_t * (3.0 - 2.0 * s_t);
                let dir = (strafe_v / local_horiz.max(0.25)).clamp(-1.0, 1.0);
                (b, s, dir)
            } else {
                (0.0, 0.0, 0.0)
            };
        self.back_w.update(back_target, 0.09, dt_clamped);
        self.strafe_w.update(strafe_target, 0.09, dt_clamped);
        self.strafe_dir.update(strafe_dir_target, 0.09, dt_clamped);

        // Distance-integrated gait phase calibrated to model.rest_leg_length (zero foot skating).
        let frame_horiz_dist = if let Some(prev_d) = self.prev_distance_traveled {
            if pose.distance_traveled.is_finite() && pose.distance_traveled >= prev_d {
                (pose.distance_traveled - prev_d).clamp(0.0, 2.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        if pose.distance_traveled.is_finite() {
            self.prev_distance_traveled = Some(pose.distance_traveled);
        }
        if pose.on_ground && !special_locomotion && !treading_water && frame_horiz_dist > 1e-6 {
            let base_stride = (rest_leg_length * 1.45).clamp(0.75, 1.80);
            let eff_stride = (base_stride * (1.0 - 0.28 * self.back_w.value.clamp(0.0, 1.0)))
                .max(0.50);
            let phase_dir = if fwd_v < -0.15 && fwd_v.abs() >= strafe_v.abs() * 0.5 {
                -1.0
            } else {
                1.0
            };
            let d_phase = (frame_horiz_dist / eff_stride) * std::f32::consts::PI * phase_dir;
            self.gait_phase = (self.gait_phase + d_phase).rem_euclid(std::f32::consts::TAU);
        }

        // Inertial acceleration lean, turn banking, and asymmetric landing squash dampers.
        // Suppress positive sprint forward-lean bias during active braking so sudden stops produce
        // a clean, readable inertial recoil instead of being cancelled by residual sprint_w.
        let target_lean = if special_locomotion || treading_water {
            0.0
        } else {
            let brake_suppress = ((-pose.local_accel[1] - 2.0) / 8.0).clamp(0.0, 1.0);
            let sprint_bias = self.sprint_w.value.clamp(0.0, 1.0) * 0.11 * (1.0 - brake_suppress);
            (sprint_bias + pose.local_accel[1] * 0.022).clamp(-0.20, 0.28)
        };
        let lean_st = if target_lean < self.lean_fwd.value { 0.085 } else { 0.11 };
        self.lean_fwd.update(target_lean, lean_st, dt_clamped);

        let target_bank = if special_locomotion || treading_water {
            0.0
        } else {
            (-pose.body_yaw_vel * pose.horiz_speed * 0.024).clamp(-0.25, 0.25)
        };
        self.bank_roll.update(target_bank, 0.09, dt_clamped);

        if pose.on_ground && !special_locomotion && !treading_water {
            if pose.landing_impulse > 0.08 {
                // Keep continuous sprint-jump landings light and springy rather than heavy crouching.
                let hop_atten = if pose.sprinting || pose.horiz_speed > 4.2 {
                    0.55
                } else {
                    1.0
                };
                let incoming = (pose.landing_impulse * 1.15 * hop_atten).clamp(0.0, 1.0);
                if incoming > self.land_squash_peak {
                    self.land_squash_peak = incoming;
                    self.land_squash_hold = Self::LAND_SQUASH_HOLD_SEC;
                }
            }
            if self.land_squash_hold > 0.0 {
                self.land_squash_hold = (self.land_squash_hold - dt_clamped).max(0.0);
                if self.land_squash_hold <= 0.0 {
                    self.land_squash_peak = 0.0;
                }
            }
        } else {
            self.land_squash_peak = 0.0;
            self.land_squash_hold = 0.0;
        }
        let target_squash = if self.land_squash_hold > 0.0 {
            self.land_squash_peak
        } else {
            0.0
        };
        let squash_st = if target_squash > self.land_squash.value {
            0.055
        } else {
            0.16
        };
        self.land_squash.update(target_squash, squash_st, dt_clamped);

        // Hurt flinch rising-edge trigger (~0.22s fast impact + damped rebound).
        let new_hurt = pose.death_time <= 0
            && pose.hurt_time > 0
            && (self.prev_hurt_time <= 0 || pose.hurt_time > self.prev_hurt_time);
        self.prev_hurt_time = pose.hurt_time;
        if new_hurt {
            self.hurt_flinch_elapsed = Some(0.0);
            self.hurt_flinch_dir = if self.hurt_flinch_dir >= 0.0 { -1.0 } else { 1.0 };
        }
        if let Some(elapsed) = self.hurt_flinch_elapsed {
            let next = elapsed + dt_clamped;
            if next >= Self::HURT_FLINCH_DURATION_SEC {
                self.hurt_flinch_elapsed = None;
                self.hurt_flinch = 0.0;
            } else {
                self.hurt_flinch_elapsed = Some(next);
                if next <= Self::HURT_FLINCH_RISE_SEC {
                    let u = (next / Self::HURT_FLINCH_RISE_SEC).clamp(0.0, 1.0);
                    let inv = 1.0 - u;
                    self.hurt_flinch = 1.0 - inv * inv;
                } else {
                    let u = ((next - Self::HURT_FLINCH_RISE_SEC)
                        / (Self::HURT_FLINCH_DURATION_SEC - Self::HURT_FLINCH_RISE_SEC))
                        .clamp(0.0, 1.0);
                    let inv = 1.0 - u;
                    self.hurt_flinch = inv * inv;
                }
            }
        } else {
            self.hurt_flinch = 0.0;
        }

        // Exertion & phase-integrated breathing oscillator
        let actively_exerting = swimming
            || (pose.sprinting
                && !riding
                && !gliding
                && (pose.horiz_speed > 0.25 || pose.walk_speed > 0.15));
        if actively_exerting {
            self.exertion = (self.exertion + dt_clamped / Self::EXERTION_RISE_SEC).clamp(0.0, 1.0);
        } else {
            // Smooth ~6.1s recovery from 1.0 -> 0.0 so post-sprint panting remains readable.
            let decay = dt_clamped * (0.11 + 0.12 * self.exertion);
            self.exertion = (self.exertion - decay).clamp(0.0, 1.0);
        }
        let base_breath_freq = Self::BREATH_FREQ_CALM_HZ
            + (Self::BREATH_FREQ_EXERTED_HZ - Self::BREATH_FREQ_CALM_HZ) * self.exertion;
        let sleep_blend = self.sleep_w.value.clamp(0.0, 1.0);
        let breath_freq = base_breath_freq * (1.0 - sleep_blend) + 0.18 * sleep_blend;
        self.breath_phase = (self.breath_phase + dt_clamped * breath_freq * std::f32::consts::TAU)
            .rem_euclid(std::f32::consts::TAU);

        self.update_body_yaw(pose, dt_clamped, special_locomotion);
    }

    fn update_body_yaw(&mut self, pose: &PoseInput, dt: f32, special_locomotion: bool) {
        if pose.sleeping {
            let sleep_yaw = wrap_deg(pose.sleep_yaw_deg.unwrap_or(pose.body_yaw_deg));
            if !self.yaw_initialized {
                self.smoothed_body_yaw_deg = sleep_yaw;
                self.smoothed_body_yaw_vel = 0.0;
                self.yaw_initialized = true;
            } else {
                damp_angle_deg(
                    &mut self.smoothed_body_yaw_deg,
                    &mut self.smoothed_body_yaw_vel,
                    sleep_yaw,
                    0.06,
                    dt.clamp(0.0, 0.1),
                );
            }
            self.turn_in_place_phase = 0.0;
            self.turn_in_place_dir = 0.0;
            self.effective_head_yaw_rel_deg = 0.0;
            return;
        }
        let body_yaw = wrap_deg(pose.body_yaw_deg);
        let target_look_yaw = wrap_deg(pose.body_yaw_deg + pose.head_yaw_rel_deg);

        if !self.yaw_initialized {
            self.smoothed_body_yaw_deg = body_yaw;
            self.smoothed_body_yaw_vel = 0.0;
            self.turn_in_place_phase = 0.0;
            self.turn_in_place_dir = 0.0;
            self.yaw_initialized = true;
            self.effective_head_yaw_rel_deg = wrap_deg(target_look_yaw - self.smoothed_body_yaw_deg);
            return;
        }

        let dt = dt.clamp(0.0, 0.1);
        let is_idle_turn_eligible =
            pose.horiz_speed < Self::IDLE_SPEED_THRESHOLD && !special_locomotion;

        if is_idle_turn_eligible {
            let yaw_diff = wrap_deg(target_look_yaw - self.smoothed_body_yaw_deg);
            if self.turn_in_place_dir == 0.0 {
                if yaw_diff.abs() > Self::TURN_TRIGGER_DEG {
                    self.turn_in_place_dir = yaw_diff.signum();
                    self.turn_in_place_phase = 0.0;
                } else {
                    // Feet stay planted while head/neck/chest track the camera.
                    self.smoothed_body_yaw_vel = 0.0;
                }
            }

            if self.turn_in_place_dir != 0.0 {
                damp_angle_deg(
                    &mut self.smoothed_body_yaw_deg,
                    &mut self.smoothed_body_yaw_vel,
                    target_look_yaw,
                    Self::TURN_SMOOTH_TIME_SEC,
                    dt,
                );
                let remaining = wrap_deg(target_look_yaw - self.smoothed_body_yaw_deg);
                self.turn_in_place_phase += dt / Self::TURN_STEP_DURATION_SEC;

                if self.turn_in_place_phase >= 1.0 {
                    if remaining.abs() > Self::TURN_CONTINUE_DEG {
                        // Player kept rotating: take another small step in the active direction.
                        self.turn_in_place_phase %= 1.0;
                        self.turn_in_place_dir = remaining.signum();
                    } else if remaining.abs() <= Self::TURN_SETTLE_DEG {
                        self.smoothed_body_yaw_deg = target_look_yaw;
                        self.smoothed_body_yaw_vel = 0.0;
                        self.turn_in_place_phase = 0.0;
                        self.turn_in_place_dir = 0.0;
                    } else {
                        // Step foot back down while yaw finishes settling.
                        self.turn_in_place_phase = 1.0;
                    }
                } else if remaining.abs() > Self::TURN_TRIGGER_DEG
                    && remaining.signum() != self.turn_in_place_dir
                {
                    // Reversed look direction hard mid-turn.
                    self.turn_in_place_dir = remaining.signum();
                }
            }
        } else {
            // Moving or swimming/gliding/riding: smoothly follow player body_yaw_deg.
            damp_angle_deg(
                &mut self.smoothed_body_yaw_deg,
                &mut self.smoothed_body_yaw_vel,
                body_yaw,
                Self::MOVE_YAW_SMOOTH_TIME_SEC,
                dt,
            );
            self.turn_in_place_phase = 0.0;
            self.turn_in_place_dir = 0.0;
        }

        self.effective_head_yaw_rel_deg = wrap_deg(target_look_yaw - self.smoothed_body_yaw_deg);
    }
}

pub(crate) fn detect_arm_swings(pose: &PoseInput) -> (bool, bool) {
    if pose.gliding {
        return (false, false);
    }
    if pose.swimming && pose.vanilla_body_y_rot.abs() <= 0.02 {
        return (false, false);
    }
    let speed = pose.walk_speed.clamp(0.0, 1.5);
    let walk_phase = pose.walk_position * 0.6662;
    let crouch_active = !pose.swimming && !pose.riding && pose.crouching;
    let dr = extract_arm_swing_delta(
        pose.vanilla_right_arm,
        walk_phase,
        speed,
        pose.age_ticks,
        crouch_active,
        pose.riding,
        true,
    );
    let dl = extract_arm_swing_delta(
        pose.vanilla_left_arm,
        walk_phase,
        speed,
        pose.age_ticks,
        crouch_active,
        pose.riding,
        false,
    );
    let mag_r = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    let mag_l = dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2];
    let left_swing = mag_l > 0.03;
    let right_swing = mag_r > 0.03 || (!left_swing && pose.vanilla_body_y_rot.abs() > 0.08);
    (left_swing, right_swing)
}

pub(crate) fn detect_attack_swing(pose: &PoseInput) -> bool {
    let (l, r) = detect_arm_swings(pose);
    l || r
}

/// Applies vanilla MC arm swing & torso twist (captured via `Hooks::set_player_pose`) onto the
/// upper body (`spine`, `chest`, clavicles, upper/lower arms, hands) with smooth blend `weight`.
/// Used by `UpperBodyActionLayer` when playing a `.vrma`/`.glb` locomotion clip without a bound
/// `Attack` clip, so the lower body keeps running smoothly without interruption.
pub(crate) fn apply_vanilla_upper_body_swing(
    model: &VrmModel,
    pose: &PoseInput,
    weight: f32,
    parent_rest_world_rots: &[Quat],
    local_rots: &mut [Quat],
) {
    let w = weight.clamp(0.0, 1.0);
    if w <= 1e-4 || pose.gliding {
        return;
    }
    let sign = if model.version == VrmVersion::Vrm0 {
        -1.0
    } else {
        1.0
    };
    let speed = pose.walk_speed.clamp(0.0, 1.5);
    let walk_phase = pose.walk_position * 0.6662;
    let crouch_active = !pose.swimming && !pose.riding && pose.crouching;
    let delta_r = extract_arm_swing_delta(
        pose.vanilla_right_arm,
        walk_phase,
        speed,
        pose.age_ticks,
        crouch_active,
        pose.riding,
        true,
    );
    let delta_l = extract_arm_swing_delta(
        pose.vanilla_left_arm,
        walk_phase,
        speed,
        pose.age_ticks,
        crouch_active,
        pose.riding,
        false,
    );
    let body_swing_y = pose.vanilla_body_y_rot.clamp(-0.6, 0.6) * w;
    let hb = model.humanoid;

    // Spine / chest twist (weighted 0.65 on spine to preserve lower-body gait counter-twist)
    if body_swing_y.abs() > 1e-4 {
        if let Some(spine) = hb.spine.filter(|&i| i < local_rots.len()) {
            if let Some(chest) = hb.chest.filter(|&i| i < local_rots.len()) {
                local_rots[spine] = apply_norm_delta(
                    local_rots[spine],
                    parent_rest_rot(parent_rest_world_rots, spine),
                    Quat::from_axis_angle(Vec3::Y, -body_swing_y * 0.45 * 0.65),
                );
                local_rots[chest] = apply_norm_delta(
                    local_rots[chest],
                    parent_rest_rot(parent_rest_world_rots, chest),
                    Quat::from_axis_angle(Vec3::Y, -body_swing_y * 0.45),
                );
            } else {
                local_rots[spine] = apply_norm_delta(
                    local_rots[spine],
                    parent_rest_rot(parent_rest_world_rots, spine),
                    Quat::from_axis_angle(Vec3::Y, -body_swing_y * 0.65),
                );
            }
        }
    }

    // Left arm swing (only touch if left arm actually has swing delta)
    let mag_l = (delta_l[0] * delta_l[0] + delta_l[1] * delta_l[1] + delta_l[2] * delta_l[2]).sqrt();
    if mag_l > 1e-3 {
        if let Some(ls) = hb.left_shoulder.filter(|&i| i < local_rots.len()) {
            let l_atk_sh = (-delta_l[0] * 0.22).clamp(0.0, 0.24) * w;
            if l_atk_sh > 1e-4 {
                let q_ls = Quat::from_axis_angle(Vec3::Y, -l_atk_sh)
                    .mul(Quat::from_axis_angle(Vec3::Z, l_atk_sh * 0.35 * sign));
                local_rots[ls] =
                    apply_norm_delta(local_rots[ls], parent_rest_rot(parent_rest_world_rots, ls), q_ls);
            }
        }
        if let Some(lua) = hb.left_upper_arm.filter(|&i| i < local_rots.len()) {
            let q_full = Quat::from_euler_yxz(-delta_l[1], delta_l[0] * sign, -delta_l[2] * sign);
            let q_act = Quat::IDENTITY.slerp(q_full, w);
            local_rots[lua] =
                apply_norm_delta(local_rots[lua], parent_rest_rot(parent_rest_world_rots, lua), q_act);
        }
        let swing_bend = ((-delta_l[0] - 0.12) * 0.45).clamp(0.0, 0.75) * w;
        if swing_bend > 1e-3
            && let Some(lla) = hb.left_lower_arm.filter(|&i| i < local_rots.len())
        {
            local_rots[lla] = apply_norm_delta(
                local_rots[lla],
                parent_rest_rot(parent_rest_world_rots, lla),
                Quat::from_axis_angle(Vec3::X, -swing_bend * sign),
            );
        }
        let wrist_whip = (-delta_l[0] * 0.18).clamp(-0.22, 0.28) * w;
        if wrist_whip.abs() > 1e-4
            && let Some(lh) = hb.left_hand.filter(|&i| i < local_rots.len())
        {
            local_rots[lh] = apply_norm_delta(
                local_rots[lh],
                parent_rest_rot(parent_rest_world_rots, lh),
                Quat::from_axis_angle(Vec3::X, wrist_whip * sign),
            );
        }
    }

    // Right arm swing
    let mag_r = (delta_r[0] * delta_r[0] + delta_r[1] * delta_r[1] + delta_r[2] * delta_r[2]).sqrt();
    if mag_r > 1e-3 {
        if let Some(rs) = hb.right_shoulder.filter(|&i| i < local_rots.len()) {
            let r_atk_sh = (-delta_r[0] * 0.22).clamp(0.0, 0.24) * w;
            if r_atk_sh > 1e-4 {
                let q_rs = Quat::from_axis_angle(Vec3::Y, r_atk_sh)
                    .mul(Quat::from_axis_angle(Vec3::Z, -r_atk_sh * 0.35 * sign));
                local_rots[rs] =
                    apply_norm_delta(local_rots[rs], parent_rest_rot(parent_rest_world_rots, rs), q_rs);
            }
        }
        if let Some(rua) = hb.right_upper_arm.filter(|&i| i < local_rots.len()) {
            let q_full = Quat::from_euler_yxz(-delta_r[1], delta_r[0] * sign, -delta_r[2] * sign);
            let q_act = Quat::IDENTITY.slerp(q_full, w);
            local_rots[rua] =
                apply_norm_delta(local_rots[rua], parent_rest_rot(parent_rest_world_rots, rua), q_act);
        }
        let swing_bend = ((-delta_r[0] - 0.12) * 0.45).clamp(0.0, 0.75) * w;
        if swing_bend > 1e-3
            && let Some(rla) = hb.right_lower_arm.filter(|&i| i < local_rots.len())
        {
            local_rots[rla] = apply_norm_delta(
                local_rots[rla],
                parent_rest_rot(parent_rest_world_rots, rla),
                Quat::from_axis_angle(Vec3::X, -swing_bend * sign),
            );
        }
        let wrist_whip = (-delta_r[0] * 0.18).clamp(-0.22, 0.28) * w;
        if wrist_whip.abs() > 1e-4
            && let Some(rh) = hb.right_hand.filter(|&i| i < local_rots.len())
        {
            local_rots[rh] = apply_norm_delta(
                local_rots[rh],
                parent_rest_rot(parent_rest_world_rots, rh),
                Quat::from_axis_angle(Vec3::X, wrist_whip * sign),
            );
        }
    }
}

/// Upper-body overlay for Minecraft item-use actions (bow/crossbow draw, shield blocking,
/// eating/drinking, spyglass, trident charge) and subtle idle/walk held-item grip posture.
/// Compatible with both procedural and `.vrma` lower-body locomotion without locking legs.
pub(crate) fn apply_item_use_overlay(
    model: &VrmModel,
    damp: &ProceduralDampState,
    pose: &PoseInput,
    rest_world_mats: &[Mat4],
    parent_rest_world_rots: &[Quat],
    local_rots: &mut [Quat],
) {
    let bow_w = damp.bow_w.value.clamp(0.0, 1.0);
    let block_w = damp.block_w.value.clamp(0.0, 1.0);
    let eat_w = damp.eat_w.value.clamp(0.0, 1.0);
    let trident_w = damp.trident_w.value.clamp(0.0, 1.0);
    let spyglass_w = damp.spyglass_w.value.clamp(0.0, 1.0);
    let held_l_w = damp.held_left_w.value.clamp(0.0, 1.0);
    let held_r_w = damp.held_right_w.value.clamp(0.0, 1.0);

    if bow_w <= 1e-4
        && block_w <= 1e-4
        && eat_w <= 1e-4
        && trident_w <= 1e-4
        && spyglass_w <= 1e-4
        && held_l_w <= 1e-4
        && held_r_w <= 1e-4
    {
        return;
    }

    let sign = match model.version {
        VrmVersion::Vrm0 => -1.0,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 1.0,
    };
    let hb = model.humanoid;

    let lower_arm_down = |upper: usize, lower_opt: Option<usize>| -> Quat {
        let lower_z = lower_opt
            .filter(|&la| la < rest_world_mats.len() && upper < rest_world_mats.len())
            .map(|la| {
                let d = rest_world_mats[la].translation() - rest_world_mats[upper].translation();
                let len = d.length();
                if len > 1e-4 && d.x.abs() > len * 0.75 {
                    if d.x < 0.0 { 1.22 } else { -1.22 }
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        Quat::from_axis_angle(Vec3::Z, lower_z)
    };

    let blend_arm_target = |upper_opt: Option<usize>,
                            lower_opt: Option<usize>,
                            hand_opt: Option<usize>,
                            q_upper_target_rel_down: Quat,
                            elbow_bend: f32,
                            wrist_rot: Quat,
                            w: f32,
                            local_rots: &mut [Quat]| {
        if w <= 1e-4 {
            return;
        }
        let Some(ua) = upper_opt.filter(|&i| i < local_rots.len()) else {
            return;
        };
        let q_down = lower_arm_down(ua, lower_opt);
        let target_ua = set_norm_pose(
            model.nodes[ua].rest_rotation,
            parent_rest_rot(parent_rest_world_rots, ua),
            q_upper_target_rel_down.mul(q_down),
        );
        local_rots[ua] = local_rots[ua].slerp(target_ua, w).normalize();

        if let Some(la) = lower_opt.filter(|&i| i < local_rots.len()) {
            let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
            let target_la = set_norm_pose(
                model.nodes[la].rest_rotation,
                parent_rest_rot(parent_rest_world_rots, la),
                Quat::from_axis_angle(flex_axis, -elbow_bend * sign),
            );
            local_rots[la] = local_rots[la].slerp(target_la, w).normalize();
        }
        if let Some(ha) = hand_opt.filter(|&i| i < local_rots.len()) {
            let target_ha = set_norm_pose(
                model.nodes[ha].rest_rotation,
                parent_rest_rot(parent_rest_world_rots, ha),
                wrist_rot,
            );
            local_rots[ha] = local_rots[ha].slerp(target_ha, w).normalize();
        }
    };

    // Active use hand in physical left/right coordinates.
    let use_is_right = pose.item_use_is_offhand == pose.main_arm_left;
    let head_pitch_rad = pose.head_pitch_deg.to_radians().clamp(-1.05, 1.05);

    // 1. Subtle held-item posture when not actively using an item or swinging that arm.
    let active_use_w = bow_w.max(block_w).max(eat_w).max(trident_w).max(spyglass_w);
    let (l_swing, r_swing) = detect_arm_swings(pose);
    let idle_hold_scale = (1.0 - active_use_w).clamp(0.0, 1.0);
    if held_r_w > 1e-4 && !r_swing && idle_hold_scale > 1e-4 {
        let w = held_r_w * idle_hold_scale;
        if let Some(rua) = hb.right_upper_arm.filter(|&i| i < local_rots.len()) {
            let q_hold = Quat::from_axis_angle(Vec3::X, -0.14 * w * sign);
            local_rots[rua] =
                apply_norm_delta(local_rots[rua], parent_rest_rot(parent_rest_world_rots, rua), q_hold);
            if let Some(rla) = hb.right_lower_arm.filter(|&i| i < local_rots.len()) {
                let q_down = lower_arm_down(rua, Some(rla));
                let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
                local_rots[rla] = apply_norm_delta(
                    local_rots[rla],
                    parent_rest_rot(parent_rest_world_rots, rla),
                    Quat::from_axis_angle(flex_axis, -0.18 * w * sign),
                );
            }
        }
    }
    if held_l_w > 1e-4 && !l_swing && idle_hold_scale > 1e-4 {
        let w = held_l_w * idle_hold_scale;
        if let Some(lua) = hb.left_upper_arm.filter(|&i| i < local_rots.len()) {
            let q_hold = Quat::from_axis_angle(Vec3::X, -0.14 * w * sign);
            local_rots[lua] =
                apply_norm_delta(local_rots[lua], parent_rest_rot(parent_rest_world_rots, lua), q_hold);
            if let Some(lla) = hb.left_lower_arm.filter(|&i| i < local_rots.len()) {
                let q_down = lower_arm_down(lua, Some(lla));
                let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
                local_rots[lla] = apply_norm_delta(
                    local_rots[lla],
                    parent_rest_rot(parent_rest_world_rots, lla),
                    Quat::from_axis_angle(flex_axis, -0.18 * w * sign),
                );
            }
        }
    }

    // 2. Bow / Crossbow draw
    if bow_w > 1e-4 {
        let draw_t = (pose.item_use_ticks / 20.0).clamp(0.0, 1.0);
        let tremor = if draw_t > 0.9 {
            ((pose.time_sec as f32) * 38.0).sin() * 0.008 * ((draw_t - 0.9) / 0.1)
        } else {
            0.0
        };
        // The hand holding the 3D bow aims straight forward at crosshair height; opposite hand pulls string.
        let aim_is_right = use_is_right;
        let stance_dir = if aim_is_right { 1.0 } else { -1.0 };

        // Side-stance torso twist (+Y twists left, -Y twists right)
        if let Some(sp) = hb.spine.filter(|&i| i < local_rots.len()) {
            local_rots[sp] = apply_norm_delta(
                local_rots[sp],
                parent_rest_rot(parent_rest_world_rots, sp),
                Quat::from_axis_angle(Vec3::Y, -0.14 * stance_dir * bow_w),
            );
        }
        if let Some(ch) = hb.chest.filter(|&i| i < local_rots.len()) {
            local_rots[ch] = apply_norm_delta(
                local_rots[ch],
                parent_rest_rot(parent_rest_world_rots, ch),
                Quat::from_axis_angle(Vec3::Y, -0.14 * stance_dir * bow_w),
            );
        }
        if let Some(hd) = hb.head.filter(|&i| i < local_rots.len()) {
            local_rots[hd] = apply_norm_delta(
                local_rots[hd],
                parent_rest_rot(parent_rest_world_rots, hd),
                Quat::from_axis_angle(Vec3::Y, 0.25 * stance_dir * bow_w),
            );
        }

        let aim_pitch = (-1.48 + head_pitch_rad * 0.85 + tremor) * sign;
        let aim_yaw = 0.24 * stance_dir;
        let q_aim = Quat::from_axis_angle(Vec3::Y, aim_yaw)
            .mul(Quat::from_axis_angle(Vec3::X, aim_pitch));

        let pull_pitch = (-1.18 - 0.22 * draw_t + head_pitch_rad * 0.65 - tremor) * sign;
        let pull_yaw = -0.34 * stance_dir * (1.0 - 0.35 * draw_t);
        let pull_spread = -0.22 * stance_dir * draw_t * sign;
        let q_pull = Quat::from_axis_angle(Vec3::Y, pull_yaw)
            .mul(Quat::from_axis_angle(Vec3::Z, pull_spread))
            .mul(Quat::from_axis_angle(Vec3::X, pull_pitch));
        let pull_elbow = 0.85 + 0.82 * draw_t;

        if aim_is_right {
            blend_arm_target(
                hb.right_upper_arm,
                hb.right_lower_arm,
                hb.right_hand,
                q_aim,
                0.08,
                Quat::IDENTITY,
                bow_w,
                local_rots,
            );
            blend_arm_target(
                hb.left_upper_arm,
                hb.left_lower_arm,
                hb.left_hand,
                q_pull,
                pull_elbow,
                Quat::IDENTITY,
                bow_w,
                local_rots,
            );
        } else {
            blend_arm_target(
                hb.left_upper_arm,
                hb.left_lower_arm,
                hb.left_hand,
                q_aim,
                0.08,
                Quat::IDENTITY,
                bow_w,
                local_rots,
            );
            blend_arm_target(
                hb.right_upper_arm,
                hb.right_lower_arm,
                hb.right_hand,
                q_pull,
                pull_elbow,
                Quat::IDENTITY,
                bow_w,
                local_rots,
            );
        }
    }

    // 3. Shield Block (supports both main hand and offhand)
    if block_w > 1e-4 {
        let shield_is_right = use_is_right;
        let s_dir = if shield_is_right { 1.0 } else { -1.0 };

        // Slight defensive forward brace on upper torso
        if let Some(sp) = hb.spine.filter(|&i| i < local_rots.len()) {
            let q_sp = Quat::from_axis_angle(Vec3::X, 0.10 * block_w * sign)
                .mul(Quat::from_axis_angle(Vec3::Y, -0.10 * s_dir * block_w));
            local_rots[sp] =
                apply_norm_delta(local_rots[sp], parent_rest_rot(parent_rest_world_rots, sp), q_sp);
        }
        if let Some(ch) = hb.chest.filter(|&i| i < local_rots.len()) {
            local_rots[ch] = apply_norm_delta(
                local_rots[ch],
                parent_rest_rot(parent_rest_world_rots, ch),
                Quat::from_axis_angle(Vec3::X, 0.08 * block_w * sign),
            );
        }

        let q_shield = Quat::from_axis_angle(Vec3::Y, 0.52 * s_dir)
            .mul(Quat::from_axis_angle(Vec3::Z, -0.16 * s_dir * sign))
            .mul(Quat::from_axis_angle(Vec3::X, -0.88 * sign));
        let q_guard = Quat::from_axis_angle(Vec3::Z, 0.12 * s_dir * sign)
            .mul(Quat::from_axis_angle(Vec3::X, 0.18 * sign));

        if shield_is_right {
            blend_arm_target(
                hb.right_upper_arm,
                hb.right_lower_arm,
                hb.right_hand,
                q_shield,
                1.05,
                Quat::from_axis_angle(Vec3::Z, 0.25 * sign),
                block_w,
                local_rots,
            );
            blend_arm_target(
                hb.left_upper_arm,
                hb.left_lower_arm,
                hb.left_hand,
                q_guard,
                0.45,
                Quat::IDENTITY,
                block_w * 0.75,
                local_rots,
            );
        } else {
            blend_arm_target(
                hb.left_upper_arm,
                hb.left_lower_arm,
                hb.left_hand,
                q_shield,
                1.05,
                Quat::from_axis_angle(Vec3::Z, -0.25 * sign),
                block_w,
                local_rots,
            );
            blend_arm_target(
                hb.right_upper_arm,
                hb.right_lower_arm,
                hb.right_hand,
                q_guard,
                0.45,
                Quat::IDENTITY,
                block_w * 0.75,
                local_rots,
            );
        }
    }

    // 4. Eat / Drink
    if eat_w > 1e-4 {
        let is_drink = pose.item_use_kind == ItemUseKind::Drink;
        // 4 Hz chew cycle (20 MC ticks/sec => 4 Hz = ticks * 0.2 * TAU)
        let chew = if !is_drink {
            (pose.item_use_ticks * 0.2 * std::f32::consts::TAU).sin()
        } else {
            0.0
        };
        let e_dir = if use_is_right { 1.0 } else { -1.0 };
        let arm_pitch = if is_drink {
            -1.32
        } else {
            -1.02 + 0.10 * chew
        };
        let elbow = if is_drink { 1.28 } else { 1.18 + 0.12 * chew };
        let q_arm = Quat::from_axis_angle(Vec3::Y, 0.44 * e_dir)
            .mul(Quat::from_axis_angle(Vec3::Z, -0.10 * e_dir * sign))
            .mul(Quat::from_axis_angle(Vec3::X, arm_pitch * sign));
        let q_wrist = Quat::from_axis_angle(Vec3::Z, 0.22 * e_dir * sign);

        if use_is_right {
            blend_arm_target(
                hb.right_upper_arm,
                hb.right_lower_arm,
                hb.right_hand,
                q_arm,
                elbow,
                q_wrist,
                eat_w,
                local_rots,
            );
        } else {
            blend_arm_target(
                hb.left_upper_arm,
                hb.left_lower_arm,
                hb.left_hand,
                q_arm,
                elbow,
                q_wrist,
                eat_w,
                local_rots,
            );
        }

        if let Some(hd) = hb.head.filter(|&i| i < local_rots.len()) {
            let head_pitch = if is_drink {
                -0.18 * eat_w
            } else {
                0.05 * chew * eat_w
            };
            local_rots[hd] = apply_norm_delta(
                local_rots[hd],
                parent_rest_rot(parent_rest_world_rots, hd),
                Quat::from_axis_angle(Vec3::X, head_pitch * sign),
            );
        }
    }

    // 5. Spyglass
    if spyglass_w > 1e-4 {
        let s_dir = if use_is_right { 1.0 } else { -1.0 };
        let q_arm = Quat::from_axis_angle(Vec3::Y, 0.28 * s_dir)
            .mul(Quat::from_axis_angle(
                Vec3::X,
                (-1.46 + head_pitch_rad * 0.75) * sign,
            ));
        if use_is_right {
            blend_arm_target(
                hb.right_upper_arm,
                hb.right_lower_arm,
                hb.right_hand,
                q_arm,
                1.18,
                Quat::IDENTITY,
                spyglass_w,
                local_rots,
            );
        } else {
            blend_arm_target(
                hb.left_upper_arm,
                hb.left_lower_arm,
                hb.left_hand,
                q_arm,
                1.18,
                Quat::IDENTITY,
                spyglass_w,
                local_rots,
            );
        }
        if let Some(hd) = hb.head.filter(|&i| i < local_rots.len()) {
            local_rots[hd] = apply_norm_delta(
                local_rots[hd],
                parent_rest_rot(parent_rest_world_rots, hd),
                Quat::from_axis_angle(Vec3::Z, -0.08 * s_dir * spyglass_w * sign),
            );
        }
    }

    // 6. Trident charge
    if trident_w > 1e-4 {
        let charge_t = (pose.item_use_ticks / 12.0).clamp(0.0, 1.0);
        let t_dir = if use_is_right { 1.0 } else { -1.0 };
        if let Some(sp) = hb.spine.filter(|&i| i < local_rots.len()) {
            let q_sp = Quat::from_axis_angle(Vec3::X, -0.10 * charge_t * trident_w * sign)
                .mul(Quat::from_axis_angle(Vec3::Y, -0.18 * t_dir * charge_t * trident_w));
            local_rots[sp] =
                apply_norm_delta(local_rots[sp], parent_rest_rot(parent_rest_world_rots, sp), q_sp);
        }
        let q_arm = Quat::from_axis_angle(Vec3::Y, -0.22 * t_dir * charge_t)
            .mul(Quat::from_axis_angle(Vec3::Z, -0.18 * t_dir * sign))
            .mul(Quat::from_axis_angle(
                Vec3::X,
                (-2.40 - 0.25 * charge_t + head_pitch_rad * 0.45) * sign,
            ));
        if use_is_right {
            blend_arm_target(
                hb.right_upper_arm,
                hb.right_lower_arm,
                hb.right_hand,
                q_arm,
                0.55 + 0.15 * charge_t,
                Quat::IDENTITY,
                trident_w,
                local_rots,
            );
        } else {
            blend_arm_target(
                hb.left_upper_arm,
                hb.left_lower_arm,
                hb.left_hand,
                q_arm,
                0.55 + 0.15 * charge_t,
                Quat::IDENTITY,
                trident_w,
                local_rots,
            );
        }
    }
}

#[derive(Clone, Debug)]
pub struct EvaluatedAvatar {
    pub joint_matrices: Vec<[f32; 16]>,
    pub head_forward: [f32; 3],
    pub head_right: [f32; 3],
    /// Left foot position in world-oriented unscaled character space (origin at player feet).
    pub left_foot_local: [f32; 3],
    /// Right foot position in world-oriented unscaled character space (origin at player feet).
    pub right_foot_local: [f32; 3],
    /// Right hand grip position in world-oriented unscaled character space (origin at player feet).
    pub right_hand_pos_local: Option<[f32; 3]>,
    /// Right hand grip orientation quaternion `[x, y, z, w]` in world space (aligned to MC ThirdPersonRightHand).
    pub right_hand_rot_world: Option<[f32; 4]>,
    /// Left hand grip position in world-oriented unscaled character space (origin at player feet).
    pub left_hand_pos_local: Option<[f32; 3]>,
    /// Left hand grip orientation quaternion `[x, y, z, w]` in world space (aligned to MC ThirdPersonLeftHand).
    pub left_hand_rot_world: Option<[f32; 4]>,
    /// Root transform matrix (`translate(0, -min_y, 0) * root_rot`) for mesh bounds sorting.
    pub root_mat: [f32; 16],
}

/// Extracts rig-independent world-oriented palm grip position & MC-aligned quaternion `[x, y, z, w]`
/// for a VRM hand from live FK world matrices (`root_mat * world_mats[node]`).
fn extract_hand_grip(
    model: &VrmModel,
    root_mat: Mat4,
    world_mats: &[Mat4],
    hand_node: Option<usize>,
    lower_arm_node: Option<usize>,
    fingers: crate::vrm::HandBones,
    is_left: bool,
) -> (Option<[f32; 3]>, Option<[f32; 4]>) {
    let Some(h_idx) = hand_node.filter(|&i| i < world_mats.len()) else {
        return (None, None);
    };
    let hand_w = root_mat.mul(world_mats[h_idx]);
    let hand_pos = hand_w.translation();
    if !hand_pos.is_finite() {
        return (None, None);
    }

    let pos_of = |opt: Option<usize>| -> Option<Vec3> {
        opt.filter(|&i| i < world_mats.len())
            .map(|i| root_mat.mul(world_mats[i]).translation())
            .filter(|p| p.is_finite())
    };
    let mid_pos = pos_of(fingers.middle.proximal);
    let idx_pos = pos_of(fingers.index.proximal);
    let rng_pos = pos_of(fingers.ring.proximal);
    let lit_pos = pos_of(fingers.little.proximal);

    // 1. Finger direction `f_axis` (wrist -> knuckles)
    let mut f_axis = mid_pos
        .map(|mp| (mp - hand_pos).normalize_or_zero())
        .unwrap_or(Vec3::ZERO);
    if f_axis.length_sq() < 1e-6 {
        let mut sum = Vec3::ZERO;
        let mut cnt = 0.0;
        for p in [idx_pos, rng_pos, lit_pos].into_iter().flatten() {
            sum += p - hand_pos;
            cnt += 1.0;
        }
        if cnt > 0.0 {
            f_axis = (sum * (1.0 / cnt)).normalize_or_zero();
        }
    }
    if f_axis.length_sq() < 1e-6
        && let Some(la_pos) = pos_of(lower_arm_node)
    {
        f_axis = (hand_pos - la_pos).normalize_or_zero();
    }
    if f_axis.length_sq() < 1e-6 {
        let fallback_f = match (model.version, is_left) {
            (VrmVersion::Vrm0, true) => Vec3::new(-1.0, 0.0, 0.0),
            (VrmVersion::Vrm0, false) => Vec3::new(1.0, 0.0, 0.0),
            (_, true) => Vec3::new(1.0, 0.0, 0.0),
            (_, false) => Vec3::new(-1.0, 0.0, 0.0),
        };
        f_axis = hand_w.transform_dir(fallback_f).normalize_or_zero();
    }
    if f_axis.length_sq() < 1e-6 {
        return (Some(hand_pos.to_array()), None);
    }

    // 2. Across-knuckle vector `s_axis` (index -> pinky), orthogonalized to `f_axis`
    let raw_s = match (idx_pos, lit_pos) {
        (Some(i), Some(l)) => l - i,
        _ => match (idx_pos, rng_pos) {
            (Some(i), Some(r)) => r - i,
            _ => match (mid_pos, lit_pos) {
                (Some(m), Some(l)) => l - m,
                _ => {
                    let fallback_s = match model.version {
                        VrmVersion::Vrm0 => Vec3::new(0.0, 0.0, 1.0),
                        VrmVersion::Vrm1 | VrmVersion::GenericGltf => Vec3::new(0.0, 0.0, -1.0),
                    };
                    hand_w.transform_dir(fallback_s)
                }
            },
        },
    };
    let mut s_axis = (raw_s - f_axis * raw_s.dot(f_axis)).normalize_or_zero();
    if s_axis.length_sq() < 1e-6 {
        let up_ref = if f_axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        s_axis = f_axis.cross(up_ref).normalize_or_zero();
    }

    // 3. Palm normal `n_palm` & MC-aligned grip basis:
    //    y_axis = -s_axis (up out of thumb/index), z_axis = -f_axis (-Z points forward along fingers),
    //    x_axis = y_axis × z_axis (right-handed).
    let n_palm = if is_left {
        s_axis.cross(f_axis).normalize_or_zero()
    } else {
        f_axis.cross(s_axis).normalize_or_zero()
    };
    let y_axis = -s_axis;
    let z_axis = -f_axis;
    let x_axis = y_axis.cross(z_axis).normalize_or_zero();
    let y_ortho = z_axis.cross(x_axis).normalize_or_zero();

    let basis_mat = Mat4::from_cols_array([
        x_axis.x, x_axis.y, x_axis.z, 0.0,
        y_ortho.x, y_ortho.y, y_ortho.z, 0.0,
        z_axis.x, z_axis.y, z_axis.z, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);
    let rot_q = basis_mat.rotation_quat().normalize();

    // 4. Palm grip center: midpoint between wrist & middle proximal (or +0.055m along fingers),
    //    nudged slightly toward the palm interior (+0.022m) so weapon hilts sit inside the fist.
    let palm_center = if let Some(mp) = mid_pos {
        hand_pos.lerp(mp, 0.55) + n_palm * 0.022
    } else {
        hand_pos + f_axis * 0.055 + n_palm * 0.022
    };

    (Some(palm_center.to_array()), Some(rot_q.to_array()))
}

/// Evaluates node local transforms, runs the glTF/VRMA animation controller
/// (falling back to procedural poses when no clip is mapped), applies SpringBone
/// physics, and returns the GPU skinning palette (`joint_world * inverse_bind`)
/// along with the world-space head forward/right unit axes.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_avatar(
    model: &VrmModel,
    pose: &PoseInput,
    anim_ctrl: &mut AnimController,
    pack_vrma: &VrmaLibrary,
    global_vrma: &VrmaLibrary,
    springs: &mut SpringBoneState,
    world_mats: &mut Vec<Mat4>,
    local_rots: &mut Vec<Quat>,
    local_trans: &mut Vec<Vec3>,
    local_scales: &mut Vec<Vec3>,
) -> EvaluatedAvatar {
    let n = model.nodes.len();
    world_mats.resize(n, Mat4::IDENTITY);
    local_rots.resize(n, Quat::IDENTITY);
    local_trans.resize(n, Vec3::ZERO);
    local_scales.resize(n, Vec3::new(1.0, 1.0, 1.0));

    // Evaluate glTF / VRMA animation state machine with cross-fade (procedural fallback).
    // This also updates `ProceduralDampState`'s smoothed body yaw and turn-in-place state.
    anim_ctrl.evaluate(
        model,
        pack_vrma,
        global_vrma,
        pose,
        local_trans,
        local_rots,
        local_scales,
    );

    let facing_offset = match model.version {
        VrmVersion::Vrm0 => std::f32::consts::PI,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 0.0,
    };
    let root_yaw = (-anim_ctrl.smoothed_body_yaw_deg()).to_radians() + facing_offset;
    let root_rot = Quat::from_axis_angle(Vec3::Y, root_yaw);

    let hb = model.humanoid;

    // Forward kinematics pass (character space)
    compute_world_matrices(
        model,
        local_trans,
        local_rots,
        local_scales,
        hb.head,
        pose.head_scale,
        world_mats,
    );

    // VRM 1.0 VRMC_node_constraint pass (runs unconditionally before SpringBone & skinning)
    if !model.node_constraints.is_empty() {
        evaluate_node_constraints(
            model,
            anim_ctrl.rest_world_mats(),
            local_trans,
            local_rots,
            local_scales,
            hb.head,
            pose.head_scale,
            world_mats,
        );
    }

    // Run SpringBone secondary animation in world-oriented space
    if pose.physics_enabled && !model.spring_chains.is_empty() {
        let char_world_origin = Vec3::new(
            pose.world_pos[0] as f32,
            pose.world_pos[1] as f32,
            pose.world_pos[2] as f32,
        );
        let world_vel = pose.sdk_velocity.map(Vec3::from_array).unwrap_or_else(|| {
            let yaw = pose.body_yaw_deg.to_radians();
            let (sin_y, cos_y) = yaw.sin_cos();
            let strafe = pose.local_vel[0];
            let forward = pose.local_vel[1];
            Vec3::new(
                -strafe * cos_y - forward * sin_y,
                if pose.is_falling { -6.0 } else { 0.0 },
                -strafe * sin_y + forward * cos_y,
            )
        });
        springs.step(
            model,
            char_world_origin,
            root_rot,
            world_vel,
            pose.gliding,
            pose.time_sec,
            pose.dt_sec,
            pose.spring_config,
            local_trans,
            local_rots,
            world_mats,
        );
        // Re-evaluate final FK after spring rotations were applied
        compute_world_matrices(
            model,
            local_trans,
            local_rots,
            local_scales,
            hb.head,
            pose.head_scale,
            world_mats,
        );
    }

    // Build GPU skinning palette rotated into Minecraft world yaw (origin stays at player feet)
    let root_mat = Mat4::from_trs(Vec3::new(0.0, -model.min_y, 0.0), root_rot, Vec3::new(1.0, 1.0, 1.0));
    let mut palette = Vec::with_capacity(MAX_JOINTS);

    let mut head_skin_mat: Option<Mat4> = None;
    if let Some(skin) = model.skins.first() {
        for (i, &joint_node) in skin.joints.iter().take(MAX_JOINTS).enumerate() {
            let wm = world_mats.get(joint_node).copied().unwrap_or(Mat4::IDENTITY);
            let ibm = skin.inverse_bind_matrices.get(i).copied().unwrap_or(Mat4::IDENTITY);
            let skin_mat = root_mat.mul(wm.mul(ibm));
            if hb.head == Some(joint_node) {
                head_skin_mat = Some(skin_mat);
            }
            palette.push(skin_mat.to_cols_array());
        }
    }
    if palette.is_empty() {
        palette.push(root_mat.to_cols_array());
    }
    while palette.len() < MAX_JOINTS {
        palette.push(Mat4::IDENTITY.to_cols_array());
    }

    // Extract unified world-space head forward & right unit vectors.
    // VRM 0.x faces local -Z (character right = +X); VRM 1.0 / GenericGltf faces +Z (right = -X).
    // Using `root_mat * wm_head * ibm_head` cancels any non-identity bind-pose bone rotation.
    let head_world_mat = head_skin_mat.unwrap_or_else(|| {
        hb.head
            .and_then(|idx| world_mats.get(idx).copied())
            .map(|wm| root_mat.mul(wm))
            .unwrap_or(root_mat)
    });
    let (local_fwd, local_right) = match model.version {
        VrmVersion::Vrm0 => (Vec3::new(0.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 0.0)),
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => {
            (Vec3::new(0.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 0.0))
        }
    };
    let mut head_forward = head_world_mat.transform_dir(local_fwd).normalize_or_zero();
    if head_forward.length_sq() < 1e-6 {
        head_forward = root_mat.transform_dir(local_fwd).normalize_or_zero();
    }
    if head_forward.length_sq() < 1e-6 {
        head_forward = Vec3::new(0.0, 0.0, 1.0);
    }
    let mut head_right = head_world_mat.transform_dir(local_right).normalize_or_zero();
    if head_right.length_sq() < 1e-6 {
        head_right = root_mat.transform_dir(local_right).normalize_or_zero();
    }
    if head_right.length_sq() < 1e-6 {
        head_right = Vec3::new(-1.0, 0.0, 0.0);
    }

    let foot_pos = |opt_node: Option<usize>| -> [f32; 3] {
        opt_node
            .and_then(|idx| world_mats.get(idx).copied())
            .map(|wm| {
                let p = root_mat.mul(wm).translation();
                if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() {
                    p.to_array()
                } else {
                    [0.0, 0.0, 0.0]
                }
            })
            .unwrap_or([0.0, 0.0, 0.0])
    };
    let left_foot_local = foot_pos(hb.left_foot);
    let right_foot_local = foot_pos(hb.right_foot);

    let (right_hand_pos_local, right_hand_rot_world) = extract_hand_grip(
        model,
        root_mat,
        world_mats,
        hb.right_hand,
        hb.right_lower_arm,
        hb.right_fingers,
        false,
    );
    let (left_hand_pos_local, left_hand_rot_world) = extract_hand_grip(
        model,
        root_mat,
        world_mats,
        hb.left_hand,
        hb.left_lower_arm,
        hb.left_fingers,
        true,
    );

    EvaluatedAvatar {
        joint_matrices: palette,
        head_forward: head_forward.to_array(),
        head_right: head_right.to_array(),
        left_foot_local,
        right_foot_local,
        right_hand_pos_local,
        right_hand_rot_world,
        left_hand_pos_local,
        left_hand_rot_world,
        root_mat: root_mat.to_cols_array(),
    }
}

/// Distributes look-at yaw across `chest` (15%), `upper_chest` (15%), `neck` (25%), and `head`
/// (45%) with renormalization when optional bones are absent, and pitch across `neck` (30%) and
/// `head` (70%).
pub(crate) fn apply_distributed_look_at(
    model: &VrmModel,
    yaw_rad: f32,
    pitch_rad: f32,
    include_chest: bool,
    parent_rest_world_rots: &[Quat],
    local_rots: &mut [Quat],
) {
    let hb = model.humanoid;
    let chest = if include_chest {
        hb.chest.filter(|&i| i < local_rots.len())
    } else {
        None
    };
    let upper_chest = if include_chest {
        hb.upper_chest.filter(|&i| i < local_rots.len())
    } else {
        None
    };
    let neck = hb.neck.filter(|&i| i < local_rots.len());
    let head = hb.head.filter(|&i| i < local_rots.len());

    let w_chest = if chest.is_some() { 0.15 } else { 0.0 };
    let w_upper = if upper_chest.is_some() { 0.15 } else { 0.0 };
    let w_neck = if neck.is_some() { 0.25 } else { 0.0 };
    let w_head = if head.is_some() { 0.45 } else { 0.0 };
    let w_sum = w_chest + w_upper + w_neck + w_head;

    if w_sum > 1e-4 {
        let inv = 1.0 / w_sum;
        if let Some(c) = chest {
            let hy = yaw_rad * (w_chest * inv);
            local_rots[c] = apply_norm_delta(
                local_rots[c],
                parent_rest_rot(parent_rest_world_rots, c),
                Quat::from_axis_angle(Vec3::Y, hy),
            );
        }
        if let Some(uc) = upper_chest {
            let hy = yaw_rad * (w_upper * inv);
            local_rots[uc] = apply_norm_delta(
                local_rots[uc],
                parent_rest_rot(parent_rest_world_rots, uc),
                Quat::from_axis_angle(Vec3::Y, hy),
            );
        }
        if let Some(nk) = neck {
            let hy = yaw_rad * (w_neck * inv);
            let hp = if head.is_some() {
                pitch_rad * 0.30
            } else {
                pitch_rad
            };
            local_rots[nk] = apply_norm_delta(
                local_rots[nk],
                parent_rest_rot(parent_rest_world_rots, nk),
                Quat::from_euler_yxz(hy, hp, 0.0),
            );
        }
        if let Some(hd) = head {
            let hy = yaw_rad * (w_head * inv);
            let hp = if neck.is_some() {
                pitch_rad * 0.70
            } else {
                pitch_rad
            };
            local_rots[hd] = apply_norm_delta(
                local_rots[hd],
                parent_rest_rot(parent_rest_world_rots, hd),
                Quat::from_euler_yxz(hy, hp, 0.0),
            );
        }
    }
}

/// Applies multi-segment additive breathing and post-sprint panting across the upper-body chain
/// (`spine`, `chest`, `upper_chest`, `left/right_shoulder`, `left/right_upper_arm`, and gaze-stabilizing `head`).
/// Safe to layer on top of both procedural poses (`scale = 1.0`) and `.vrma` / embedded clips (`scale = 0.65`).
pub(crate) fn apply_breathing_overlay(
    model: &VrmModel,
    damp: &ProceduralDampState,
    scale: f32,
    parent_rest_world_rots: &[Quat],
    local_rots: &mut [Quat],
) {
    let scale = scale.max(0.0);
    let ex = damp.exertion.clamp(0.0, 1.0);
    let amp = (1.0 + 1.35 * ex) * scale;
    if amp <= 1e-4 {
        return;
    }

    let sign = match model.version {
        VrmVersion::Vrm0 => -1.0,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 1.0,
    };

    let b = damp.breath_phase.sin();
    // Subtle phase lag down the kinematic chain for organic secondary motion.
    let b_shoulder = (damp.breath_phase - 0.15).sin();
    let b_arm = (damp.breath_phase - 0.30).sin();

    // Post-sprint idle fatigue forward lean (~+0.06 * exertion rad across spine + chest),
    // smoothly ramping in above exertion > 0.25 and straightening back up as exertion decays.
    let idle_pant_w = (1.0 - (damp.move_speed_w.value / 0.20).clamp(0.0, 1.0))
        * (1.0 - damp.crouch_w.value.clamp(0.0, 1.0))
        * (1.0 - damp.air_w.value.clamp(0.0, 1.0))
        * (1.0 - damp.sprint_w.value.clamp(0.0, 1.0));
    let fatigue_ramp = ((ex - 0.25) / 0.15).clamp(0.0, 1.0);
    let fatigue_smooth = fatigue_ramp * fatigue_ramp * (3.0 - 2.0 * fatigue_ramp);
    let fatigue_lean = 0.06 * ex * fatigue_smooth * idle_pant_w * scale;

    let hb = model.humanoid;
    let spine_idx = hb.spine.filter(|&i| i < local_rots.len());
    let chest_idx = hb.chest.filter(|&i| i < local_rots.len());
    let upper_idx = hb.upper_chest.filter(|&i| i < local_rots.len());
    let mut torso_pitch_acc = 0.0_f32;

    let (spine_fatigue, chest_fatigue) = match (spine_idx.is_some(), chest_idx.is_some()) {
        (true, true) => (fatigue_lean * 0.55, fatigue_lean * 0.45),
        (true, false) => (fatigue_lean, 0.0),
        (false, true) => (0.0, fatigue_lean),
        (false, false) => (0.0, 0.0),
    };

    // Spine: subtle backward arch on inhale (-0.022 rad * amp) + post-sprint fatigue lean.
    if let Some(s) = spine_idx {
        let p = -0.022 * amp * b;
        local_rots[s] = apply_norm_delta(
            local_rots[s],
            parent_rest_rot(parent_rest_world_rots, s),
            Quat::from_axis_angle(Vec3::X, (p + spine_fatigue) * sign),
        );
        torso_pitch_acc += p;
    }

    // Chest + UpperChest: combined -0.032 rad * amp chest expansion + fatigue lean on chest.
    match (chest_idx, upper_idx) {
        (Some(c), Some(uc)) => {
            let p_c = -0.018 * amp * b;
            let p_uc = -0.014 * amp * b;
            local_rots[c] = apply_norm_delta(
                local_rots[c],
                parent_rest_rot(parent_rest_world_rots, c),
                Quat::from_axis_angle(Vec3::X, (p_c + chest_fatigue) * sign),
            );
            local_rots[uc] = apply_norm_delta(
                local_rots[uc],
                parent_rest_rot(parent_rest_world_rots, uc),
                Quat::from_axis_angle(Vec3::X, p_uc * sign),
            );
            torso_pitch_acc += p_c + p_uc;
        }
        (Some(c), None) => {
            let p_c = -0.032 * amp * b;
            local_rots[c] = apply_norm_delta(
                local_rots[c],
                parent_rest_rot(parent_rest_world_rots, c),
                Quat::from_axis_angle(Vec3::X, (p_c + chest_fatigue) * sign),
            );
            torso_pitch_acc += p_c;
        }
        (None, Some(uc)) => {
            let p_uc = -0.032 * amp * b;
            local_rots[uc] = apply_norm_delta(
                local_rots[uc],
                parent_rest_rot(parent_rest_world_rots, uc),
                Quat::from_axis_angle(Vec3::X, p_uc * sign),
            );
            torso_pitch_acc += p_uc;
        }
        (None, None) => {}
    }

    // Clavicles / shoulders: upward lift along character Z on inhale (~0.042 rad * amp).
    let sh_lift = 0.042 * amp * b_shoulder;
    if let Some(ls) = hb.left_shoulder.filter(|&i| i < local_rots.len()) {
        local_rots[ls] = apply_norm_delta(
            local_rots[ls],
            parent_rest_rot(parent_rest_world_rots, ls),
            Quat::from_axis_angle(Vec3::Z, sh_lift * sign),
        );
    }
    if let Some(rs) = hb.right_shoulder.filter(|&i| i < local_rots.len()) {
        local_rots[rs] = apply_norm_delta(
            local_rots[rs],
            parent_rest_rot(parent_rest_world_rots, rs),
            Quat::from_axis_angle(Vec3::Z, -sh_lift * sign),
        );
    }

    // Upper arms: subtle outward abduction (~0.024 rad * amp) following ribcage expansion.
    let arm_abduct = 0.024 * amp * b_arm;
    if let Some(lua) = hb.left_upper_arm.filter(|&i| i < local_rots.len()) {
        local_rots[lua] = apply_norm_delta(
            local_rots[lua],
            parent_rest_rot(parent_rest_world_rots, lua),
            Quat::from_axis_angle(Vec3::Z, arm_abduct * sign),
        );
    }
    if let Some(rua) = hb.right_upper_arm.filter(|&i| i < local_rots.len()) {
        local_rots[rua] = apply_norm_delta(
            local_rots[rua],
            parent_rest_rot(parent_rest_world_rots, rua),
            Quat::from_axis_angle(Vec3::Z, -arm_abduct * sign),
        );
    }

    // Head: light 40% counter-pitch so gaze stays comfortable while keeping natural breathing nod.
    if let Some(hd) = hb.head.filter(|&i| i < local_rots.len())
        && torso_pitch_acc.abs() > 1e-5
    {
        let head_comp = -torso_pitch_acc * 0.40;
        local_rots[hd] = apply_norm_delta(
            local_rots[hd],
            parent_rest_rot(parent_rest_world_rots, hd),
            Quat::from_axis_angle(Vec3::X, head_comp * sign),
        );
    }
}

/// Applies additive locomotion inertia (acceleration/braking lean, fast-turn banking),
/// landing impact squash, and hurt flinch recoil on top of either procedural poses (`scale = 1.0`)
/// or external `.vrma`/`.glb` animation clips (`scale = 0.72`).
pub(crate) fn apply_inertia_and_impact_overlay(
    model: &VrmModel,
    damp: &ProceduralDampState,
    pose: &PoseInput,
    scale: f32,
    parent_rest_world_rots: &[Quat],
    local_rots: &mut [Quat],
    local_trans: &mut [Vec3],
) {
    let scale = scale.max(0.0);
    if scale <= 1e-4 {
        return;
    }

    let sign = match model.version {
        VrmVersion::Vrm0 => -1.0,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 1.0,
    };

    let gliding = pose.gliding;
    let swimming = !gliding && pose.swimming;
    let riding = !gliding && !swimming && pose.riding;
    let treading_water = !gliding && !swimming && !riding && pose.in_water && !pose.on_ground;
    let special_loco = gliding || swimming || riding || treading_water;

    let crouch_w = damp.crouch_w.value.clamp(0.0, 1.0);
    let air_w = damp.air_w.value.clamp(0.0, 1.0);
    let grounded_w = if special_loco { 0.0 } else { 1.0 - air_w };
    let loco_scale = if special_loco { 0.0 } else { scale };

    let eff_lean = damp.lean_fwd.value * (1.0 - 0.5 * air_w) * loco_scale;
    let eff_bank = damp.bank_roll.value * (1.0 - 0.6 * crouch_w) * (1.0 - 0.4 * air_w) * loco_scale;
    // `-eff_bank * sign` around +Z tilts +Y inward toward the turn direction for both VRM 0.x and 1.0.
    let bank_z = -eff_bank * sign;
    let squash = damp.land_squash.value.clamp(0.0, 1.0) * grounded_w * loco_scale;

    let flinch_scale = if gliding || swimming {
        scale * 0.5
    } else {
        scale
    };
    let flinch = damp.hurt_flinch.clamp(0.0, 1.0) * flinch_scale;
    let flinch_dir = if damp.hurt_flinch_dir >= 0.0 { 1.0 } else { -1.0 };

    if eff_lean.abs() <= 1e-5
        && bank_z.abs() <= 1e-5
        && squash <= 1e-5
        && flinch <= 1e-5
    {
        return;
    }

    let hb = model.humanoid;

    // 1. Pelvis: inward banking roll (55%) and landing impact hip drop (-0.16m * squash).
    if let Some(hips) = hb.hips.filter(|&i| i < local_rots.len() && i < local_trans.len()) {
        let p_hips = parent_rest_rot(parent_rest_world_rots, hips);
        if squash > 1e-5 {
            local_trans[hips] += p_hips.conjugate().rotate_vec3(Vec3::new(0.0, -0.16 * squash, 0.0));
        }
        if bank_z.abs() > 1e-5 {
            local_rots[hips] = apply_norm_delta(
                local_rots[hips],
                p_hips,
                Quat::from_axis_angle(Vec3::Z, bank_z * 0.55),
            );
        }
    }

    // 2. Torso chain (spine / chest / upper_chest):
    //    - Acceleration/braking lean (50% / 35% / 15%, renormalized if optional bones absent)
    //    - Turn banking roll (30% / 15%)
    //    - Landing squash forward nod (+0.20 rad * squash)
    //    - Hurt flinch quick backward recoil (-0.18 rad total across torso + head) & slight dodge twist
    let spine_idx = hb.spine.filter(|&i| i < local_rots.len());
    let chest_idx = hb.chest.filter(|&i| i < local_rots.len());
    let upper_idx = hb.upper_chest.filter(|&i| i < local_rots.len());

    let (s_lean_k, c_lean_k, uc_lean_k) = match (spine_idx.is_some(), chest_idx.is_some(), upper_idx.is_some()) {
        (true, true, true) => (0.50, 0.35, 0.15),
        (true, true, false) => (0.59, 0.41, 0.0),
        (true, false, true) => (0.77, 0.0, 0.23),
        (true, false, false) => (1.0, 0.0, 0.0),
        (false, true, true) => (0.0, 0.70, 0.30),
        (false, true, false) => (0.0, 1.0, 0.0),
        (false, false, true) => (0.0, 0.0, 1.0),
        (false, false, false) => (0.0, 0.0, 0.0),
    };

    if let Some(s) = spine_idx {
        let s_squash = if chest_idx.is_some() { 0.11 } else { 0.20 } * squash;
        let s_flinch_pitch = if chest_idx.is_some() { -0.10 } else { -0.18 } * flinch;
        let s_pitch = (eff_lean * s_lean_k + s_squash + s_flinch_pitch) * sign;
        let s_bank = if chest_idx.is_some() { 0.30 } else { 0.45 } * bank_z;
        let s_flinch_yaw = flinch_dir * 0.07 * flinch;
        if s_pitch.abs() > 1e-5 || s_bank.abs() > 1e-5 || s_flinch_yaw.abs() > 1e-5 {
            let q = Quat::from_axis_angle(Vec3::Y, s_flinch_yaw)
                .mul(Quat::from_axis_angle(Vec3::Z, s_bank))
                .mul(Quat::from_axis_angle(Vec3::X, s_pitch));
            local_rots[s] =
                apply_norm_delta(local_rots[s], parent_rest_rot(parent_rest_world_rots, s), q);
        }
    }
    if let Some(c) = chest_idx {
        let c_pitch = (eff_lean * c_lean_k + 0.09 * squash - 0.09 * flinch) * sign;
        let c_roll = bank_z * 0.15 + flinch_dir * 0.08 * flinch * sign;
        let c_yaw = flinch_dir * 0.09 * flinch;
        if c_pitch.abs() > 1e-5 || c_roll.abs() > 1e-5 || c_yaw.abs() > 1e-5 {
            let q = Quat::from_axis_angle(Vec3::Y, c_yaw)
                .mul(Quat::from_axis_angle(Vec3::Z, c_roll))
                .mul(Quat::from_axis_angle(Vec3::X, c_pitch));
            local_rots[c] =
                apply_norm_delta(local_rots[c], parent_rest_rot(parent_rest_world_rots, c), q);
        }
    }
    if let Some(uc) = upper_idx {
        let uc_pitch = (eff_lean * uc_lean_k) * sign;
        if uc_pitch.abs() > 1e-5 {
            local_rots[uc] = apply_norm_delta(
                local_rots[uc],
                parent_rest_rot(parent_rest_world_rots, uc),
                Quat::from_axis_angle(Vec3::X, uc_pitch),
            );
        }
    }

    // 3. Head: gaze stabilization against lean & banking, slight landing nod, and crisp hurt recoil.
    if let Some(hd) = hb.head.filter(|&i| i < local_rots.len()) {
        let head_pitch = (-eff_lean * 0.75 + 0.06 * squash - 0.07 * flinch) * sign;
        let head_roll = -bank_z * 0.35 - flinch_dir * 0.06 * flinch * sign;
        let head_yaw = -flinch_dir * 0.07 * flinch;
        if head_pitch.abs() > 1e-5 || head_roll.abs() > 1e-5 || head_yaw.abs() > 1e-5 {
            let q = Quat::from_axis_angle(Vec3::Y, head_yaw)
                .mul(Quat::from_axis_angle(Vec3::Z, head_roll))
                .mul(Quat::from_axis_angle(Vec3::X, head_pitch));
            local_rots[hd] =
                apply_norm_delta(local_rots[hd], parent_rest_rot(parent_rest_world_rots, hd), q);
        }
    }

    // 4. Arms & shoulders: outward balance spread on landing squash + defensive tuck/shrug on hurt flinch.
    if flinch > 1e-5 {
        if let Some(ls) = hb.left_shoulder.filter(|&i| i < local_rots.len()) {
            local_rots[ls] = apply_norm_delta(
                local_rots[ls],
                parent_rest_rot(parent_rest_world_rots, ls),
                Quat::from_axis_angle(Vec3::Z, 0.06 * flinch * sign),
            );
        }
        if let Some(rs) = hb.right_shoulder.filter(|&i| i < local_rots.len()) {
            local_rots[rs] = apply_norm_delta(
                local_rots[rs],
                parent_rest_rot(parent_rest_world_rots, rs),
                Quat::from_axis_angle(Vec3::Z, -0.06 * flinch * sign),
            );
        }
    }
    if squash > 1e-5 || flinch > 1e-5 {
        let arm_spread = 0.26 * squash - 0.10 * flinch;
        let arm_tuck_x = -0.14 * flinch;
        if let Some(lua) = hb.left_upper_arm.filter(|&i| i < local_rots.len()) {
            let q = Quat::from_axis_angle(Vec3::X, arm_tuck_x * sign)
                .mul(Quat::from_axis_angle(Vec3::Z, arm_spread * sign));
            local_rots[lua] =
                apply_norm_delta(local_rots[lua], parent_rest_rot(parent_rest_world_rots, lua), q);
        }
        if let Some(rua) = hb.right_upper_arm.filter(|&i| i < local_rots.len()) {
            let q = Quat::from_axis_angle(Vec3::X, arm_tuck_x * sign)
                .mul(Quat::from_axis_angle(Vec3::Z, -arm_spread * sign));
            local_rots[rua] =
                apply_norm_delta(local_rots[rua], parent_rest_rot(parent_rest_world_rots, rua), q);
        }
    }

    // 5. Legs & ankles: deep knee absorption + thigh/ankle compensation on landing squash.
    if squash > 1e-5 {
        let thigh_q = Quat::from_axis_angle(Vec3::X, -0.42 * squash * sign);
        let knee_q = Quat::from_axis_angle(Vec3::X, 0.80 * squash * sign);
        let foot_q = Quat::from_axis_angle(Vec3::X, -0.38 * squash * sign);
        if let Some(lul) = hb.left_upper_leg.filter(|&i| i < local_rots.len()) {
            local_rots[lul] =
                apply_norm_delta(local_rots[lul], parent_rest_rot(parent_rest_world_rots, lul), thigh_q);
        }
        if let Some(rul) = hb.right_upper_leg.filter(|&i| i < local_rots.len()) {
            local_rots[rul] =
                apply_norm_delta(local_rots[rul], parent_rest_rot(parent_rest_world_rots, rul), thigh_q);
        }
        if let Some(lll) = hb.left_lower_leg.filter(|&i| i < local_rots.len()) {
            local_rots[lll] =
                apply_norm_delta(local_rots[lll], parent_rest_rot(parent_rest_world_rots, lll), knee_q);
        }
        if let Some(rll) = hb.right_lower_leg.filter(|&i| i < local_rots.len()) {
            local_rots[rll] =
                apply_norm_delta(local_rots[rll], parent_rest_rot(parent_rest_world_rots, rll), knee_q);
        }
        if let Some(lf) = hb.left_foot.filter(|&i| i < local_rots.len()) {
            local_rots[lf] =
                apply_norm_delta(local_rots[lf], parent_rest_rot(parent_rest_world_rots, lf), foot_q);
        }
        if let Some(rf) = hb.right_foot.filter(|&i| i < local_rots.len()) {
            local_rots[rf] =
                apply_norm_delta(local_rots[rf], parent_rest_rot(parent_rest_world_rots, rf), foot_q);
        }
    }
}

/// Pure-math 2D sagittal-plane 2-Bone Analytic Leg IK solver.
///
/// - `target_z_fwd`: foot horizontal offset forward from hip (`+` forward, `-` backward).
/// - `target_y_from_hip`: foot vertical offset from hip (`< 0` below hip).
/// - `l1`, `l2`: thigh and shin lengths (`l1 + l2 = leg_len`).
///
/// Returns `(thigh_pitch, knee_bend)` in un-signed coordinates (`thigh_pitch > 0` = backward,
/// `< 0` = forward; `knee_bend >= 0` = shin bends backward). Multiply both by `sign` for VRM 0.x/1.0.
fn solve_leg_ik_2d(target_z_fwd: f32, target_y_from_hip: f32, l1: f32, l2: f32) -> (f32, f32) {
    let l1 = l1.max(0.05);
    let l2 = l2.max(0.05);
    let leg_len = l1 + l2;
    let raw_d = target_z_fwd.hypot(target_y_from_hip);
    // Upper clamp `0.992 * leg_len` preserves a natural slight knee flexion and prevents 0° locked legs.
    let d = raw_d.clamp(0.15 * leg_len, 0.992 * leg_len);
    let alpha = if raw_d > 1e-5 {
        target_z_fwd.atan2(-target_y_from_hip)
    } else {
        0.0
    };
    let cos_knee = ((d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
    let knee_bend = cos_knee.acos();
    let cos_beta = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let beta = cos_beta.acos();
    let thigh_pitch = -(alpha + beta);
    (thigh_pitch, knee_bend)
}

#[inline]
fn smoothstep01(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluates a single leg's biomechanical D-shaped gait trajectory, 2-Bone IK joint angles,
/// world-level ankle compensation, and realistic heel-strike / flat-stance / toe-off foot roll.
///
/// Returns `(thigh_pitch, knee_bend, ankle_pitch, toe_pitch)` in un-signed coordinates.
#[allow(clippy::too_many_arguments)]
fn evaluate_leg_gait_ik(
    u: f32,
    stance_ratio: f32,
    stride_front: f32,
    stride_back: f32,
    lift_peak: f32,
    push_lift: f32,
    hip_height: f32,
    l1: f32,
    l2: f32,
    sprint_w: f32,
    roll_scale: f32,
) -> (f32, f32, f32, f32) {
    let push_amp = 0.32 + 0.13 * sprint_w;
    let (z_fwd, y_lift, foot_roll_offset, toe_pitch) = if u < stance_ratio {
        // Stance phase: foot sweeps smoothly backward while planted flat on the floor.
        let t = (u / stance_ratio).clamp(0.0, 1.0);
        let z = stride_front - (stride_front + stride_back) * t;
        let lift = if t > 0.80 {
            push_lift * smoothstep01(0.80, 1.0, t)
        } else {
            0.0
        };
        let (roll, toe) = if t < 0.14 {
            let k = 1.0 - smoothstep01(0.0, 0.14, t);
            (-0.14 * k, 0.0)
        } else if t <= 0.78 {
            // Full weight-bearing stance: sole 100% level on the floor.
            (0.0, 0.0)
        } else {
            // Heel-off / toe-off push: ankle plantarflexes while toes dorsiflex against ground.
            let k = smoothstep01(0.78, 1.0, t);
            (push_amp * k, -push_amp * k)
        };
        (z, lift, roll, toe)
    } else {
        // Swing phase: smoothstep forward return with front-mid asymmetric high knee-tuck arc.
        let t = ((u - stance_ratio) / (1.0 - stance_ratio).max(1e-4)).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        let z = -stride_back + (stride_front + stride_back) * s;
        // Asymmetric bell peaking at t = 1.35 / (1.35 + 2.20) ≈ 0.38 (normalized to peak 1.0).
        const BELL_PEAK: f32 = 0.094842;
        let bell = (t.powf(1.35) * (1.0 - t).powf(2.20) / BELL_PEAK).clamp(0.0, 1.0);
        let carry = push_lift * (1.0 - t).powf(2.5);
        let lift = carry + (lift_peak - carry).max(0.0) * bell;
        let roll = if t < 0.25 {
            let k = smoothstep01(0.0, 0.25, t);
            push_amp + (0.15 - push_amp) * k
        } else if t < 0.75 {
            0.15
        } else {
            let k = smoothstep01(0.75, 1.0, t);
            0.15 + (-0.14 - 0.15) * k
        };
        let toe = if t < 0.20 {
            -push_amp * (1.0 - smoothstep01(0.0, 0.20, t))
        } else {
            0.0
        };
        (z, lift, roll, toe)
    };

    let target_y_from_hip = -hip_height + y_lift;
    let (thigh_pitch, knee_bend) = solve_leg_ik_2d(z_fwd, target_y_from_hip, l1, l2);
    // Exact world-level compensation: thigh_pitch + knee_bend + ankle_level == 0.
    let ankle_level = -(thigh_pitch + knee_bend);
    let ankle_pitch = ankle_level + foot_roll_offset * roll_scale;
    (thigh_pitch, knee_bend, ankle_pitch, toe_pitch * roll_scale)
}

/// Procedural humanoid fallback pose mapping Minecraft player state directly to VRM bones.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_procedural_pose(
    model: &VrmModel,
    pose: &PoseInput,
    damp: &ProceduralDampState,
    parent_rest_world_rots: &[Quat],
    world_mats: &mut [Mat4],
    local_trans: &mut [Vec3],
    local_rots: &mut [Quat],
    local_scales: &mut [Vec3],
) {
    for (i, node) in model.nodes.iter().enumerate() {
        local_rots[i] = node.rest_rotation;
        local_trans[i] = node.rest_translation;
        local_scales[i] = node.rest_scale;
    }

    // Minecraft yaw=0 faces +Z. VRM 1.0 faces +Z; VRM 0.x faces -Z (needs 180 deg turn).
    let sign = match model.version {
        VrmVersion::Vrm0 => -1.0,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 1.0,
    };

    // Sleeping supine pose takes priority over locomotion when `sleep_w > 0.01`.
    let sleep_w = damp.sleep_w.value.clamp(0.0, 1.0);
    if sleep_w > 0.01 {
        let hb = model.humanoid;
        compute_world_matrices(
            model,
            local_trans,
            local_rots,
            local_scales,
            hb.head,
            pose.head_scale,
            world_mats,
        );
        let lower_arm_down = |upper: usize, lower_opt: Option<usize>| -> Quat {
            let lower_z = lower_opt
                .map(|la| {
                    let d = world_mats[la].translation() - world_mats[upper].translation();
                    let len = d.length();
                    if len > 1e-4 && d.x.abs() > len * 0.75 {
                        if d.x < 0.0 { 1.22 } else { -1.22 }
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            Quat::from_axis_angle(Vec3::Z, lower_z)
        };

        if let Some(hips) = hb.hips {
            let p_hips = parent_rest_rot(parent_rest_world_rots, hips);
            let drop_y = (model.rest_hips_y - 0.18).max(0.0) * sleep_w;
            local_trans[hips] += p_hips.conjugate().rotate_vec3(Vec3::new(0.0, -drop_y, 0.0));
            local_rots[hips] = apply_norm_delta(
                local_rots[hips],
                p_hips,
                Quat::from_axis_angle(Vec3::X, -std::f32::consts::FRAC_PI_2 * sleep_w * sign),
            );
        }
        if let Some(hd) = hb.head {
            let q_hd = Quat::from_axis_angle(Vec3::Y, 0.12 * sleep_w)
                .mul(Quat::from_axis_angle(Vec3::Z, 0.06 * sleep_w * sign));
            local_rots[hd] =
                apply_norm_delta(local_rots[hd], parent_rest_rot(parent_rest_world_rots, hd), q_hd);
        }
        if let Some(lua) = hb.left_upper_arm {
            let q_down = lower_arm_down(lua, hb.left_lower_arm);
            let q_sleep = Quat::from_axis_angle(Vec3::Z, 0.14 * sleep_w * sign)
                .mul(Quat::from_axis_angle(Vec3::X, -0.06 * sleep_w * sign));
            local_rots[lua] = apply_norm_delta(
                local_rots[lua],
                parent_rest_rot(parent_rest_world_rots, lua),
                q_sleep.mul(q_down),
            );
            if let Some(lla) = hb.left_lower_arm {
                let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
                local_rots[lla] = apply_norm_delta(
                    local_rots[lla],
                    parent_rest_rot(parent_rest_world_rots, lla),
                    Quat::from_axis_angle(flex_axis, -0.22 * sleep_w * sign),
                );
            }
        }
        if let Some(rua) = hb.right_upper_arm {
            let q_down = lower_arm_down(rua, hb.right_lower_arm);
            let q_sleep = Quat::from_axis_angle(Vec3::Z, -0.14 * sleep_w * sign)
                .mul(Quat::from_axis_angle(Vec3::X, -0.06 * sleep_w * sign));
            local_rots[rua] = apply_norm_delta(
                local_rots[rua],
                parent_rest_rot(parent_rest_world_rots, rua),
                q_sleep.mul(q_down),
            );
            if let Some(rla) = hb.right_lower_arm {
                let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
                local_rots[rla] = apply_norm_delta(
                    local_rots[rla],
                    parent_rest_rot(parent_rest_world_rots, rla),
                    Quat::from_axis_angle(flex_axis, -0.22 * sleep_w * sign),
                );
            }
        }
        if let Some(lul) = hb.left_upper_leg {
            let q = Quat::from_axis_angle(Vec3::Z, 0.04 * sleep_w * sign)
                .mul(Quat::from_axis_angle(Vec3::X, -0.06 * sleep_w * sign));
            local_rots[lul] =
                apply_norm_delta(local_rots[lul], parent_rest_rot(parent_rest_world_rots, lul), q);
        }
        if let Some(rul) = hb.right_upper_leg {
            let q = Quat::from_axis_angle(Vec3::Z, -0.04 * sleep_w * sign)
                .mul(Quat::from_axis_angle(Vec3::X, -0.04 * sleep_w * sign));
            local_rots[rul] =
                apply_norm_delta(local_rots[rul], parent_rest_rot(parent_rest_world_rots, rul), q);
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = apply_norm_delta(
                local_rots[lll],
                parent_rest_rot(parent_rest_world_rots, lll),
                Quat::from_axis_angle(Vec3::X, 0.12 * sleep_w * sign),
            );
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = apply_norm_delta(
                local_rots[rll],
                parent_rest_rot(parent_rest_world_rots, rll),
                Quat::from_axis_angle(Vec3::X, 0.08 * sleep_w * sign),
            );
        }
        if let Some(lf) = hb.left_foot {
            local_rots[lf] = apply_norm_delta(
                local_rots[lf],
                parent_rest_rot(parent_rest_world_rots, lf),
                Quat::from_axis_angle(Vec3::X, 0.22 * sleep_w * sign),
            );
        }
        if let Some(rf) = hb.right_foot {
            local_rots[rf] = apply_norm_delta(
                local_rots[rf],
                parent_rest_rot(parent_rest_world_rots, rf),
                Quat::from_axis_angle(Vec3::X, 0.22 * sleep_w * sign),
            );
        }
        return;
    }

    // Continuous damped weights for smooth transitions
    let crouch_w = damp.crouch_w.value.clamp(0.0, 1.0);
    let speed = damp.move_speed_w.value.clamp(0.0, 1.5);
    let sprint_w = damp.sprint_w.value.clamp(0.0, 1.0);
    let air_w = damp.air_w.value.clamp(0.0, 1.0);
    let rise_w = damp.rise_w.value.clamp(0.0, 1.0);
    let fall_w = 1.0 - rise_w;
    let back_w = damp.back_w.value.clamp(0.0, 1.0);
    let strafe_w = damp.strafe_w.value.clamp(0.0, 1.0);
    let strafe_dir = damp.strafe_dir.value.clamp(-1.0, 1.0);

    // Distance-calibrated gait phase drives procedural locomotion; vanilla walk_phase stays for swing extraction.
    let gait_phase = damp.gait_phase;
    let gait_cos = gait_phase.cos();
    let gait_sin = gait_phase.sin();
    let vanilla_walk_phase = pose.walk_position * 0.6662;

    let gliding = pose.gliding;
    let swimming = !gliding && pose.swimming;
    let riding = !gliding && !swimming && pose.riding;
    let treading_water = !gliding && !swimming && !riding && pose.in_water && !pose.on_ground;
    let crouch_active = !gliding && !swimming && !riding && pose.crouching;
    let grounded_w = if !gliding && !swimming && !riding && !treading_water {
        1.0 - air_w
    } else {
        0.0
    };
    let squash = if !gliding && !swimming && !riding && !treading_water {
        damp.land_squash.value.clamp(0.0, 1.0) * grounded_w
    } else {
        0.0
    };
    let walk_grounded = speed * grounded_w;
    let move_w = walk_grounded.min(1.0);
    let swing = gait_cos * walk_grounded;

    // Backward-walk subtle counter-lean + sustained athletic forward lean while sprinting
    // (`sprint_lean = 0.16` + `apply_inertia_and_impact_overlay`'s `sprint_bias = 0.11` => `~0.27 rad` total).
    let back_lean = -0.07 * back_w * move_w;
    let sprint_lean = 0.16 * sprint_w * move_w * (1.0 - back_w) * (1.0 - 0.5 * strafe_w);
    let run_torso_lean = back_lean + sprint_lean;

    let turn_step_wave = if damp.turn_in_place_dir.abs() > 0.5
        && damp.turn_in_place_phase > 0.0
        && damp.turn_in_place_phase < 1.0
    {
        (damp.turn_in_place_phase * std::f32::consts::PI).sin().max(0.0)
    } else {
        0.0
    };
    let turn_step_w = turn_step_wave
        * grounded_w
        * (1.0 - (pose.horiz_speed / 0.15).clamp(0.0, 1.0))
        * (1.0 - 0.35 * crouch_w);
    let leg_len = model.rest_leg_length.clamp(0.45, 1.40);
    let gait_pelvis_y = (-(gait_phase * 2.0).cos() * (0.016 + 0.012 * sprint_w)
        - (0.018 + 0.037 * sprint_w))
        * leg_len
        * move_w;
    let pelvis_bob = gait_pelvis_y + 0.015 * turn_step_w;
    // Relaxed idle weight-shift weight (fades smoothly to 0 on walk, crouch, landing, air, or turn-in-place).
    let idle_move_fade = 1.0 - (speed / 0.25).clamp(0.0, 1.0);
    let idle_w = grounded_w
        * (1.0 - crouch_w)
        * (1.0 - squash)
        * idle_move_fade
        * (1.0 - turn_step_w * 0.85);
    // Slow 8.5s contrapposto weight-shift cycle (+1.0 = weight on left leg, -1.0 = weight on right leg).
    let sway_phase = (pose.time_sec as f32) * (std::f32::consts::TAU / 8.5);
    let weight_shift = sway_phase.sin();
    let idle_hip_x = weight_shift * 0.022 * idle_w * sign;
    let idle_hip_roll = weight_shift * 0.042 * idle_w * sign;
    let idle_hip_yaw = weight_shift * 0.04 * idle_w;

    // +Y yaw advances the right hip forward (twists left) for both VRM 0.x and VRM 1.0 (do NOT multiply by `sign`).
    let strafe_pelvis_yaw = -strafe_dir * 0.22 * strafe_w * move_w;
    let pelvis_yaw = (if walk_grounded > 1e-4 {
        swing * (0.14 + 0.08 * sprint_w) * (1.0 - 0.55 * strafe_w)
    } else {
        0.0
    }) + strafe_pelvis_yaw
        + idle_hip_yaw;
    let arm_amp = (0.42 + 0.12 * sprint_w) * (1.0 - 0.40 * strafe_w);
    let arm_pitch = swing * arm_amp * sign;
    let sprint_arm_bias = 0.08 * sprint_w * move_w * (1.0 - back_w) * sign;

    let body_swing_y = if gliding {
        0.0
    } else {
        pose.vanilla_body_y_rot.clamp(-0.45, 0.45)
    };
    let allow_swing_extract = !gliding && (!swimming || pose.vanilla_body_y_rot.abs() > 0.02);
    let delta_r = if allow_swing_extract {
        extract_arm_swing_delta(
            pose.vanilla_right_arm,
            vanilla_walk_phase,
            pose.walk_speed.clamp(0.0, 1.5),
            pose.age_ticks,
            crouch_active,
            riding,
            true,
        )
    } else {
        [0.0; 3]
    };
    let delta_l = if allow_swing_extract {
        extract_arm_swing_delta(
            pose.vanilla_left_arm,
            vanilla_walk_phase,
            pose.walk_speed.clamp(0.0, 1.5),
            pose.age_ticks,
            crouch_active,
            riding,
            false,
        )
    } else {
        [0.0; 3]
    };

    let hb = model.humanoid;

    if let Some(hips) = hb.hips {
        let p_hips = parent_rest_rot(parent_rest_world_rots, hips);
        if gliding {
            local_rots[hips] = apply_norm_delta(
                local_rots[hips],
                p_hips,
                Quat::from_axis_angle(Vec3::X, 1.12 * sign),
            );
        } else if swimming {
            let swim_body_pitch =
                (1.35 + (pose.head_pitch_deg.to_radians() * 0.55).clamp(-0.55, 0.55)) * sign;
            local_trans[hips] += p_hips.conjugate().rotate_vec3(Vec3::new(0.0, -0.35, 0.0));
            local_rots[hips] = apply_norm_delta(
                local_rots[hips],
                p_hips,
                Quat::from_axis_angle(Vec3::X, swim_body_pitch),
            );
        } else if riding {
            local_trans[hips] += p_hips.conjugate().rotate_vec3(Vec3::new(0.0, -0.36, 0.0));
        } else {
            // Continuous crouch hip drop (landing squash drop is applied in `apply_inertia_and_impact_overlay`).
            let hip_offset_char = Vec3::new(
                idle_hip_x,
                pelvis_bob - 0.006 * idle_w - 0.11 * crouch_w,
                0.0,
            );
            local_trans[hips] += p_hips.conjugate().rotate_vec3(hip_offset_char);
            if pelvis_yaw.abs() > 1e-5 || idle_hip_roll.abs() > 1e-5 {
                let q_hips = Quat::from_axis_angle(Vec3::Y, pelvis_yaw)
                    .mul(Quat::from_axis_angle(Vec3::Z, idle_hip_roll));
                local_rots[hips] = apply_norm_delta(local_rots[hips], p_hips, q_hips);
            }
        }
    }
    if let Some(spine) = hb.spine {
        if gliding {
            if let Some(chest) = hb.chest {
                local_rots[spine] = apply_norm_delta(
                    local_rots[spine],
                    parent_rest_rot(parent_rest_world_rots, spine),
                    Quat::from_axis_angle(Vec3::X, -0.07 * sign),
                );
                local_rots[chest] = apply_norm_delta(
                    local_rots[chest],
                    parent_rest_rot(parent_rest_world_rots, chest),
                    Quat::from_axis_angle(Vec3::X, -0.05 * sign),
                );
            } else {
                local_rots[spine] = apply_norm_delta(
                    local_rots[spine],
                    parent_rest_rot(parent_rest_world_rots, spine),
                    Quat::from_axis_angle(Vec3::X, -0.12 * sign),
                );
            }
        } else if swimming {
            local_rots[spine] = apply_norm_delta(
                local_rots[spine],
                parent_rest_rot(parent_rest_world_rots, spine),
                Quat::from_axis_angle(Vec3::X, -0.10 * sign),
            );
            if let Some(chest) = hb.chest {
                local_rots[chest] = apply_norm_delta(
                    local_rots[chest],
                    parent_rest_rot(parent_rest_world_rots, chest),
                    Quat::from_axis_angle(Vec3::X, -0.05 * sign),
                );
            }
        } else if let Some(chest) = hb.chest {
            let has_upper_chest = hb.upper_chest.is_some();
            let (s_roll_k, c_roll_k, uc_roll_k) = if has_upper_chest {
                (-0.40, -0.35, -0.25)
            } else {
                (-0.45, -0.55, 0.0)
            };
            let (s_lean_k, c_lean_k, uc_lean_k) = if has_upper_chest {
                (0.50, 0.35, 0.15)
            } else {
                (0.59, 0.41, 0.0)
            };
            let spine_twist =
                Quat::from_axis_angle(Vec3::Y, -pelvis_yaw * 0.50 - body_swing_y * 0.45);
            let spine_pitch = (0.20 * crouch_w + run_torso_lean * s_lean_k) * sign;
            let q_spine = spine_twist
                .mul(Quat::from_axis_angle(Vec3::Z, idle_hip_roll * s_roll_k))
                .mul(Quat::from_axis_angle(Vec3::X, spine_pitch));
            local_rots[spine] = apply_norm_delta(
                local_rots[spine],
                parent_rest_rot(parent_rest_world_rots, spine),
                q_spine,
            );

            let chest_twist =
                Quat::from_axis_angle(Vec3::Y, -pelvis_yaw * 0.45 - body_swing_y * 0.40);
            let chest_pitch = (0.12 * crouch_w + run_torso_lean * c_lean_k) * sign;
            let q_chest = chest_twist
                .mul(Quat::from_axis_angle(Vec3::Z, idle_hip_roll * c_roll_k))
                .mul(Quat::from_axis_angle(Vec3::X, chest_pitch));
            local_rots[chest] = apply_norm_delta(
                local_rots[chest],
                parent_rest_rot(parent_rest_world_rots, chest),
                q_chest,
            );

            if let Some(uc) = hb.upper_chest {
                let uc_roll = idle_hip_roll * uc_roll_k;
                let uc_pitch = (run_torso_lean * uc_lean_k) * sign;
                if uc_roll.abs() > 1e-5 || uc_pitch.abs() > 1e-5 {
                    let q_uc = Quat::from_axis_angle(Vec3::Z, uc_roll)
                        .mul(Quat::from_axis_angle(Vec3::X, uc_pitch));
                    local_rots[uc] = apply_norm_delta(
                        local_rots[uc],
                        parent_rest_rot(parent_rest_world_rots, uc),
                        q_uc,
                    );
                }
            }
        } else {
            let spine_twist =
                Quat::from_axis_angle(Vec3::Y, -pelvis_yaw * 0.85 - body_swing_y * 0.85);
            let spine_pitch = (0.30 * crouch_w + run_torso_lean) * sign;
            let q_spine = spine_twist
                .mul(Quat::from_axis_angle(Vec3::Z, -idle_hip_roll * 0.90))
                .mul(Quat::from_axis_angle(Vec3::X, spine_pitch));
            local_rots[spine] = apply_norm_delta(
                local_rots[spine],
                parent_rest_rot(parent_rest_world_rots, spine),
                q_spine,
            );
        }
    }
    // Detect horizontal T-pose arms in rest space before applying upper-body look-at yaw
    // so large chest/upper_chest yaw rotations never trigger false T-pose arm popping.
    compute_world_matrices(
        model,
        local_trans,
        local_rots,
        local_scales,
        hb.head,
        pose.head_scale,
        world_mats,
    );

    // Distributed upper-body & head look-at using decoupled effective yaw (chest 15%, upper_chest 15%, neck 25%, head 45%).
    {
        let base_hy = (-damp.effective_head_yaw_rel_deg).to_radians().clamp(-1.35, 1.35);
        let base_hp = pose.head_pitch_deg.to_radians().clamp(-1.1, 1.1) * sign;
        let (hy, hp) = if swimming {
            (
                base_hy.clamp(-0.9, 0.9),
                (-0.85 + pose.head_pitch_deg.to_radians() * 0.35).clamp(-1.15, 0.6) * sign,
            )
        } else if gliding {
            (base_hy, (base_hp - 0.55 * sign).clamp(-1.1, 1.1))
        } else {
            let pitch_comp = (-0.24 * crouch_w - back_lean * 0.85 - sprint_lean * 0.78) * sign;
            (base_hy, (base_hp + pitch_comp).clamp(-1.1, 1.1))
        };
        apply_distributed_look_at(
            model,
            hy,
            hp,
            !swimming && !gliding,
            parent_rest_world_rots,
            local_rots,
        );
    }
    let arm_swing_scale = if gliding || swimming || riding {
        0.0
    } else if treading_water {
        0.45
    } else {
        1.0 - 0.65 * air_w
    };

    // Clavicles (left_shoulder / right_shoulder): follow arm swing protraction/retraction & vertical bob,
    // plus forward protraction during attack/mining swings.
    if !gliding && !riding {
        let sh_yaw_amp = (0.08 + 0.06 * sprint_w) * walk_grounded.min(1.25) * arm_swing_scale;
        let sh_lift_amp = (0.03 + 0.02 * sprint_w) * walk_grounded.min(1.25) * arm_swing_scale;
        let l_atk_sh = (-delta_l[0] * 0.22).clamp(0.0, 0.24);
        let r_atk_sh = (-delta_r[0] * 0.22).clamp(0.0, 0.24);
        if let Some(ls) = hb.left_shoulder.filter(|&i| i < local_rots.len()) {
            let yaw = -gait_cos * sh_yaw_amp - l_atk_sh;
            let lift = (gait_sin * sh_lift_amp + l_atk_sh * 0.35) * sign;
            if yaw.abs() > 1e-4 || lift.abs() > 1e-4 {
                let q_ls = Quat::from_axis_angle(Vec3::Y, yaw)
                    .mul(Quat::from_axis_angle(Vec3::Z, lift));
                local_rots[ls] = apply_norm_delta(
                    local_rots[ls],
                    parent_rest_rot(parent_rest_world_rots, ls),
                    q_ls,
                );
            }
        }
        if let Some(rs) = hb.right_shoulder.filter(|&i| i < local_rots.len()) {
            let yaw = -gait_cos * sh_yaw_amp + r_atk_sh;
            let lift = (gait_sin * sh_lift_amp - r_atk_sh * 0.35) * sign;
            if yaw.abs() > 1e-4 || lift.abs() > 1e-4 {
                let q_rs = Quat::from_axis_angle(Vec3::Y, yaw)
                    .mul(Quat::from_axis_angle(Vec3::Z, lift));
                local_rots[rs] = apply_norm_delta(
                    local_rots[rs],
                    parent_rest_rot(parent_rest_world_rots, rs),
                    q_rs,
                );
            }
        }
    }

    let lower_arm_down = |upper: usize, lower_opt: Option<usize>| -> Quat {
        let lower_z = lower_opt
            .map(|la| {
                let d = world_mats[la].translation() - world_mats[upper].translation();
                let len = d.length();
                if len > 1e-4 && d.x.abs() > len * 0.75 {
                    if d.x < 0.0 { 1.22 } else { -1.22 }
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        Quat::from_axis_angle(Vec3::Z, lower_z)
    };
    let apply_elbow_bend = |lower_arm_opt: Option<usize>, q_down: Quat, bend: f32, local_rots: &mut [Quat]| {
        if bend > 1e-3
            && let Some(la) = lower_arm_opt
        {
            let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
            local_rots[la] = apply_norm_delta(
                local_rots[la],
                parent_rest_rot(parent_rest_world_rots, la),
                Quat::from_axis_angle(flex_axis, -bend * sign),
            );
        }
    };
    let swim_t = (pose.walk_position * 0.55 + (pose.time_sec as f32) * 3.8) % std::f32::consts::TAU;
    let tread_paddle = (pose.time_sec as f32 * 4.2).sin() * 0.25;
    let glide_flutter_l = ((pose.time_sec as f32) * 3.2).sin() * 0.03;
    let glide_flutter_r = ((pose.time_sec as f32) * 3.2 + 0.45).sin() * 0.03;

    // Airborne arm posture:
    // - Running-jump (`sj_w`): compact tucked arms swinging contralaterally with the lifted knee (no wide spread).
    // - Vertical jump / deep fall (`1 - sj_w`): gentle upward lift on rise, outward balance spread on deep fall.
    let sj_w = damp.sprint_jump_w.value.clamp(0.0, 1.0);
    let vy_n = damp.air_vy_norm.value.clamp(-1.0, 1.0);
    let sj_up = ((vy_n + 0.15) / 1.15).clamp(0.0, 1.0);
    let sj_apex = (1.0 - vy_n.abs()).clamp(0.0, 1.0);
    let sj_down = ((-vy_n - 0.10) / 0.90).clamp(0.0, 1.0);
    let sj_lead_arm_pitch = (-0.36 * sj_up - 0.20 * sj_apex - 0.10 * sj_down) * sign;
    let sj_trail_arm_pitch = (0.28 * sj_up + 0.15 * sj_apex + 0.06 * sj_down) * sign;
    let (sj_l_arm_pitch, sj_r_arm_pitch, sj_l_elbow, sj_r_elbow) = if damp.jump_lead_left {
        // Left knee lifts -> right arm drives forward, left arm stays back.
        (sj_trail_arm_pitch, sj_lead_arm_pitch, 0.76, 0.88)
    } else {
        (sj_lead_arm_pitch, sj_trail_arm_pitch, 0.88, 0.76)
    };

    let base_air_arm_pitch = (-0.30 * rise_w - 0.14 * fall_w) * sign;
    let air_l_arm_pitch = (base_air_arm_pitch * (1.0 - sj_w) + sj_l_arm_pitch * sj_w) * air_w;
    let air_r_arm_pitch = (base_air_arm_pitch * (1.0 - sj_w) + sj_r_arm_pitch * sj_w) * air_w;
    let base_air_spread = 0.14 * rise_w + 0.48 * fall_w;
    let air_arm_spread = (base_air_spread * (1.0 - sj_w) + 0.06 * sj_w) * air_w;
    let base_air_elbow = 0.28 * rise_w + 0.30 * fall_w;
    let air_l_elbow_bend = (base_air_elbow * (1.0 - sj_w) + sj_l_elbow * sj_w) * air_w;
    let air_r_elbow_bend = (base_air_elbow * (1.0 - sj_w) + sj_r_elbow * sj_w) * air_w;
    let strafe_arm_spread = 0.16 * strafe_w * move_w;
    let arm_inward_yaw = 0.11 * (sprint_w * move_w * arm_swing_scale + sj_w * air_w).min(1.0);

    // Relaxed idle arms: slight forward/outward angle, 0.16..0.22 rad natural elbow bend,
    // inward wrist relaxation, and phase-lagged secondary sway from weight shift & breathing.
    let arm_sway = (sway_phase - 0.65).sin();
    let arm_breath = (damp.breath_phase - 0.45).sin() * (1.0 + 0.5 * damp.exertion);
    let idle_l_arm_pitch = (-0.055 + 0.018 * arm_sway + 0.010 * arm_breath) * idle_w * sign;
    let idle_r_arm_pitch = (-0.055 - 0.018 * arm_sway + 0.010 * arm_breath) * idle_w * sign;
    let idle_l_arm_spread = (0.055 + 0.016 * (-arm_sway).max(0.0) + 0.008 * arm_breath) * idle_w;
    let idle_r_arm_spread = (0.055 + 0.016 * arm_sway.max(0.0) + 0.008 * arm_breath) * idle_w;
    let idle_l_elbow = (0.19 + 0.022 * arm_sway + 0.008 * arm_breath).clamp(0.16, 0.22) * idle_w;
    let idle_r_elbow = (0.19 - 0.022 * arm_sway + 0.008 * arm_breath).clamp(0.16, 0.22) * idle_w;
    // Steady natural elbow bend while running (0.86..0.98 rad) instead of wide open/close flapping.
    let walk_l_elbow = (0.26 + 0.60 * sprint_w + gait_cos.max(0.0) * (0.10 + 0.02 * sprint_w))
        * move_w
        + 0.10 * grounded_w * (1.0 - idle_w) * (1.0 - move_w)
        + 0.24 * squash;
    let walk_r_elbow = (0.26 + 0.60 * sprint_w + (-gait_cos).max(0.0) * (0.10 + 0.02 * sprint_w))
        * move_w
        + 0.10 * grounded_w * (1.0 - idle_w) * (1.0 - move_w)
        + 0.24 * squash;

    // Gentle phase-lagged wrist follow-through (~0.45 rad delay behind upper-arm swing).
    let wrist_lag = (gait_phase - 0.45).cos() * speed.min(1.25) * grounded_w * arm_swing_scale;
    let wrist_amp = 0.07 + 0.03 * sprint_w;

    if let Some(lua) = hb.left_upper_arm {
        let p_lua = parent_rest_rot(parent_rest_world_rots, lua);
        let q_down = lower_arm_down(lua, hb.left_lower_arm);
        let q_act = Quat::from_euler_yxz(-delta_l[1], delta_l[0] * sign, -delta_l[2] * sign);
        let swing_bend = ((-delta_l[0] - 0.12) * 0.45).clamp(0.0, 0.75);
        let swing_mag_l = (delta_l[0] * delta_l[0] + delta_l[1] * delta_l[1] + delta_l[2] * delta_l[2]).sqrt();
        let idle_hand_l = idle_w * (1.0 - (swing_mag_l / 0.25).clamp(0.0, 1.0));
        if gliding {
            let q_glide = Quat::from_axis_angle(Vec3::Z, (0.28 + glide_flutter_l) * sign)
                .mul(Quat::from_axis_angle(Vec3::X, (0.45 + glide_flutter_l * 0.7) * sign));
            local_rots[lua] = apply_norm_delta(local_rots[lua], p_lua, q_act.mul(q_glide).mul(q_down));
            apply_elbow_bend(hb.left_lower_arm, q_down, 0.25_f32.max(swing_bend), local_rots);
        } else if swimming {
            let stroke_x = (-1.75 - 0.85 * swim_t.cos()) * sign;
            let stroke_spread = 0.35 + 0.65 * swim_t.sin().max(0.0);
            let q_swim = Quat::from_axis_angle(Vec3::Z, stroke_spread * sign)
                .mul(Quat::from_axis_angle(Vec3::X, stroke_x));
            local_rots[lua] = apply_norm_delta(local_rots[lua], p_lua, q_act.mul(q_swim).mul(q_down));
            let elbow = (0.35 + 0.30 * swim_t.sin().max(0.0)).max(swing_bend);
            apply_elbow_bend(hb.left_lower_arm, q_down, elbow, local_rots);
        } else if riding {
            let q_ride = Quat::from_axis_angle(Vec3::X, -0.45 * sign);
            local_rots[lua] = apply_norm_delta(local_rots[lua], p_lua, q_act.mul(q_ride).mul(q_down));
            apply_elbow_bend(hb.left_lower_arm, q_down, 0.35_f32.max(swing_bend), local_rots);
        } else if treading_water {
            let q_tread = Quat::from_axis_angle(Vec3::Z, (0.28 + tread_paddle * 0.35) * sign)
                .mul(Quat::from_axis_angle(Vec3::X, (-0.30 + tread_paddle) * sign));
            local_rots[lua] = apply_norm_delta(local_rots[lua], p_lua, q_act.mul(q_tread).mul(q_down));
            apply_elbow_bend(hb.left_lower_arm, q_down, 0.25_f32.max(swing_bend), local_rots);
        } else {
            let total_spread_l = air_arm_spread + idle_l_arm_spread + strafe_arm_spread;
            let q_walk = Quat::from_axis_angle(Vec3::Y, -arm_inward_yaw)
                .mul(Quat::from_axis_angle(Vec3::Z, total_spread_l * sign))
                .mul(Quat::from_axis_angle(
                    Vec3::X,
                    -arm_pitch * arm_swing_scale
                        + sprint_arm_bias * arm_swing_scale
                        + air_l_arm_pitch
                        + idle_l_arm_pitch,
                ));
            local_rots[lua] = apply_norm_delta(local_rots[lua], p_lua, q_act.mul(q_walk).mul(q_down));
            let base_elbow = idle_l_elbow + walk_l_elbow;
            apply_elbow_bend(
                hb.left_lower_arm,
                q_down,
                swing_bend.max(air_l_elbow_bend).max(base_elbow),
                local_rots,
            );
            if let Some(lh) = hb.left_hand {
                let p_lh = parent_rest_rot(parent_rest_world_rots, lh);
                if idle_hand_l > 1e-4 {
                    let q_idle_h = Quat::from_axis_angle(Vec3::Z, -0.08 * idle_hand_l * sign)
                        .mul(Quat::from_axis_angle(Vec3::X, -0.04 * idle_hand_l * sign));
                    local_rots[lh] = apply_norm_delta(local_rots[lh], p_lh, q_idle_h);
                }
                let wrist_whip_l = wrist_lag * wrist_amp + (-delta_l[0] * 0.18).clamp(-0.22, 0.28);
                if wrist_whip_l.abs() > 1e-4 {
                    let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
                    local_rots[lh] = apply_norm_delta(
                        local_rots[lh],
                        p_lh,
                        Quat::from_axis_angle(flex_axis, wrist_whip_l * sign),
                    );
                }
            }
        }
    }
    if let Some(rua) = hb.right_upper_arm {
        let p_rua = parent_rest_rot(parent_rest_world_rots, rua);
        let q_down = lower_arm_down(rua, hb.right_lower_arm);
        let q_act = Quat::from_euler_yxz(-delta_r[1], delta_r[0] * sign, -delta_r[2] * sign);
        let swing_bend = ((-delta_r[0] - 0.12) * 0.45).clamp(0.0, 0.75);
        let swing_mag_r = (delta_r[0] * delta_r[0] + delta_r[1] * delta_r[1] + delta_r[2] * delta_r[2]).sqrt();
        let idle_hand_r = idle_w * (1.0 - (swing_mag_r / 0.25).clamp(0.0, 1.0));
        if gliding {
            let q_glide = Quat::from_axis_angle(Vec3::Z, -(0.28 + glide_flutter_r) * sign)
                .mul(Quat::from_axis_angle(Vec3::X, (0.45 + glide_flutter_r * 0.7) * sign));
            local_rots[rua] = apply_norm_delta(local_rots[rua], p_rua, q_act.mul(q_glide).mul(q_down));
            apply_elbow_bend(hb.right_lower_arm, q_down, 0.25_f32.max(swing_bend), local_rots);
        } else if swimming {
            let stroke_x = (-1.75 - 0.85 * swim_t.cos()) * sign;
            let stroke_spread = 0.35 + 0.65 * swim_t.sin().max(0.0);
            let q_swim = Quat::from_axis_angle(Vec3::Z, -stroke_spread * sign)
                .mul(Quat::from_axis_angle(Vec3::X, stroke_x));
            local_rots[rua] = apply_norm_delta(local_rots[rua], p_rua, q_act.mul(q_swim).mul(q_down));
            let elbow = (0.35 + 0.30 * swim_t.sin().max(0.0)).max(swing_bend);
            apply_elbow_bend(hb.right_lower_arm, q_down, elbow, local_rots);
        } else if riding {
            let q_ride = Quat::from_axis_angle(Vec3::X, -0.45 * sign);
            local_rots[rua] = apply_norm_delta(local_rots[rua], p_rua, q_act.mul(q_ride).mul(q_down));
            apply_elbow_bend(hb.right_lower_arm, q_down, 0.35_f32.max(swing_bend), local_rots);
        } else if treading_water {
            let q_tread = Quat::from_axis_angle(Vec3::Z, (-0.28 - tread_paddle * 0.35) * sign)
                .mul(Quat::from_axis_angle(Vec3::X, (-0.30 - tread_paddle) * sign));
            local_rots[rua] = apply_norm_delta(local_rots[rua], p_rua, q_act.mul(q_tread).mul(q_down));
            apply_elbow_bend(hb.right_lower_arm, q_down, 0.25_f32.max(swing_bend), local_rots);
        } else {
            let total_spread_r = air_arm_spread + idle_r_arm_spread + strafe_arm_spread;
            let q_walk = Quat::from_axis_angle(Vec3::Y, arm_inward_yaw)
                .mul(Quat::from_axis_angle(Vec3::Z, -total_spread_r * sign))
                .mul(Quat::from_axis_angle(
                    Vec3::X,
                    arm_pitch * arm_swing_scale
                        + sprint_arm_bias * arm_swing_scale
                        + air_r_arm_pitch
                        + idle_r_arm_pitch,
                ));
            local_rots[rua] = apply_norm_delta(local_rots[rua], p_rua, q_act.mul(q_walk).mul(q_down));
            let base_elbow = idle_r_elbow + walk_r_elbow;
            apply_elbow_bend(
                hb.right_lower_arm,
                q_down,
                swing_bend.max(air_r_elbow_bend).max(base_elbow),
                local_rots,
            );
            if let Some(rh) = hb.right_hand {
                let p_rh = parent_rest_rot(parent_rest_world_rots, rh);
                if idle_hand_r > 1e-4 {
                    let q_idle_h = Quat::from_axis_angle(Vec3::Z, 0.08 * idle_hand_r * sign)
                        .mul(Quat::from_axis_angle(Vec3::X, -0.04 * idle_hand_r * sign));
                    local_rots[rh] = apply_norm_delta(local_rots[rh], p_rh, q_idle_h);
                }
                let wrist_whip_r = -wrist_lag * wrist_amp + (-delta_r[0] * 0.18).clamp(-0.22, 0.28);
                if wrist_whip_r.abs() > 1e-4 {
                    let flex_axis = q_down.conjugate().rotate_vec3(Vec3::X);
                    local_rots[rh] = apply_norm_delta(
                        local_rots[rh],
                        p_rh,
                        Quat::from_axis_angle(flex_axis, wrist_whip_r * sign),
                    );
                }
            }
        }
    }

    // Legs: gliding, riding, swimming, treading water, or continuous 2-Bone IK grounded walk/run/crouch + airborne JumpRise/FallLoop
    if gliding {
        let glide_leg_wave = ((pose.time_sec as f32) * 2.6).sin() * 0.025;
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = apply_norm_delta(
                local_rots[lul],
                parent_rest_rot(parent_rest_world_rots, lul),
                Quat::from_axis_angle(Vec3::X, (0.10 - 0.06 + glide_leg_wave) * sign),
            );
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = apply_norm_delta(
                local_rots[rul],
                parent_rest_rot(parent_rest_world_rots, rul),
                Quat::from_axis_angle(Vec3::X, (0.10 + 0.06 - glide_leg_wave) * sign),
            );
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = apply_norm_delta(
                local_rots[lll],
                parent_rest_rot(parent_rest_world_rots, lll),
                Quat::from_axis_angle(Vec3::X, (0.18 + glide_leg_wave * 0.5) * sign),
            );
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = apply_norm_delta(
                local_rots[rll],
                parent_rest_rot(parent_rest_world_rots, rll),
                Quat::from_axis_angle(Vec3::X, (0.28 - glide_leg_wave * 0.5) * sign),
            );
        }
        if let Some(lf) = hb.left_foot {
            local_rots[lf] = apply_norm_delta(
                local_rots[lf],
                parent_rest_rot(parent_rest_world_rots, lf),
                Quat::from_axis_angle(Vec3::X, 0.35 * sign),
            );
        }
        if let Some(rf) = hb.right_foot {
            local_rots[rf] = apply_norm_delta(
                local_rots[rf],
                parent_rest_rot(parent_rest_world_rots, rf),
                Quat::from_axis_angle(Vec3::X, 0.35 * sign),
            );
        }
    } else if riding {
        if let Some(lul) = hb.left_upper_leg {
            let q = Quat::from_axis_angle(Vec3::Y, 0.20)
                .mul(Quat::from_axis_angle(Vec3::X, -1.38 * sign));
            local_rots[lul] =
                apply_norm_delta(local_rots[lul], parent_rest_rot(parent_rest_world_rots, lul), q);
        }
        if let Some(rul) = hb.right_upper_leg {
            let q = Quat::from_axis_angle(Vec3::Y, -0.20)
                .mul(Quat::from_axis_angle(Vec3::X, -1.38 * sign));
            local_rots[rul] =
                apply_norm_delta(local_rots[rul], parent_rest_rot(parent_rest_world_rots, rul), q);
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = apply_norm_delta(
                local_rots[lll],
                parent_rest_rot(parent_rest_world_rots, lll),
                Quat::from_axis_angle(Vec3::X, 1.18 * sign),
            );
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = apply_norm_delta(
                local_rots[rll],
                parent_rest_rot(parent_rest_world_rots, rll),
                Quat::from_axis_angle(Vec3::X, 1.18 * sign),
            );
        }
        if let Some(lf) = hb.left_foot {
            local_rots[lf] = apply_norm_delta(
                local_rots[lf],
                parent_rest_rot(parent_rest_world_rots, lf),
                Quat::from_axis_angle(Vec3::X, 0.15 * sign),
            );
        }
        if let Some(rf) = hb.right_foot {
            local_rots[rf] = apply_norm_delta(
                local_rots[rf],
                parent_rest_rot(parent_rest_world_rots, rf),
                Quat::from_axis_angle(Vec3::X, 0.15 * sign),
            );
        }
    } else if swimming {
        let kick_phase = pose.walk_position * 0.9 + (pose.time_sec as f32) * 7.5;
        let kick = kick_phase.sin() * 0.38;
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = apply_norm_delta(
                local_rots[lul],
                parent_rest_rot(parent_rest_world_rots, lul),
                Quat::from_axis_angle(Vec3::X, (0.15 + kick) * sign),
            );
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = apply_norm_delta(
                local_rots[rul],
                parent_rest_rot(parent_rest_world_rots, rul),
                Quat::from_axis_angle(Vec3::X, (0.15 - kick) * sign),
            );
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = apply_norm_delta(
                local_rots[lll],
                parent_rest_rot(parent_rest_world_rots, lll),
                Quat::from_axis_angle(Vec3::X, (0.25 + (-kick).max(0.0) * 0.45) * sign),
            );
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = apply_norm_delta(
                local_rots[rll],
                parent_rest_rot(parent_rest_world_rots, rll),
                Quat::from_axis_angle(Vec3::X, (0.25 + kick.max(0.0) * 0.45) * sign),
            );
        }
    } else if treading_water {
        let tread = (pose.time_sec as f32 * 5.0).sin() * 0.32;
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = apply_norm_delta(
                local_rots[lul],
                parent_rest_rot(parent_rest_world_rots, lul),
                Quat::from_axis_angle(Vec3::X, (-0.22 + tread) * sign),
            );
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = apply_norm_delta(
                local_rots[rul],
                parent_rest_rot(parent_rest_world_rots, rul),
                Quat::from_axis_angle(Vec3::X, (-0.22 - tread) * sign),
            );
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = apply_norm_delta(
                local_rots[lll],
                parent_rest_rot(parent_rest_world_rots, lll),
                Quat::from_axis_angle(Vec3::X, (0.45 + (-tread).max(0.0) * 0.45) * sign),
            );
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = apply_norm_delta(
                local_rots[rll],
                parent_rest_rot(parent_rest_world_rots, rll),
                Quat::from_axis_angle(Vec3::X, (0.45 + tread.max(0.0) * 0.45) * sign),
            );
        }
    } else {
        let crouch_thigh = (-0.52 * crouch_w) * sign;
        let crouch_knee = 1.00 * crouch_w;
        let crouch_foot = (-0.48 * crouch_w) * sign;
        let stride_scale = 1.0 - 0.35 * crouch_w;

        // Turn-in-place subtle footwork: outer leg lifts ~0.18 rad with knee bend, inner foot pads lightly.
        let (turn_l_thigh, turn_r_thigh, turn_l_knee, turn_r_knee, turn_l_foot, turn_r_foot) =
            if turn_step_w > 1e-4 {
                let outer_thigh = -0.18 * turn_step_w * sign;
                let outer_knee = 0.34 * turn_step_w;
                let outer_foot = 0.10 * turn_step_w * sign;
                let inner_thigh = -0.04 * turn_step_w * sign;
                let inner_knee = 0.10 * turn_step_w;
                let inner_foot = 0.12 * turn_step_w * sign;
                if damp.turn_in_place_dir > 0.0 {
                    // Right turn: left foot is outer, right foot is inner pivot.
                    (
                        outer_thigh,
                        inner_thigh,
                        outer_knee,
                        inner_knee,
                        outer_foot,
                        inner_foot,
                    )
                } else {
                    // Left turn: right foot is outer, left foot is inner pivot.
                    (
                        inner_thigh,
                        outer_thigh,
                        inner_knee,
                        outer_knee,
                        inner_foot,
                        outer_foot,
                    )
                }
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

        // Natural relaxed idle stance: loaded leg soft (~0.04 rad knee), unloaded leg slightly
        // relaxed outward with ~0.10 rad knee flexion, ankles compensated to keep soles planted.
        let left_relax = 0.5 - 0.5 * weight_shift;
        let right_relax = 0.5 + 0.5 * weight_shift;
        let idle_l_knee = (0.04 + 0.06 * left_relax) * idle_w;
        let idle_r_knee = (0.04 + 0.06 * right_relax) * idle_w;
        let idle_l_thigh = (-0.02 - 0.05 * left_relax) * idle_w * sign;
        let idle_r_thigh = (-0.02 - 0.05 * right_relax) * idle_w * sign;
        let idle_l_abduct = (0.015 + 0.035 * left_relax) * idle_w * sign;
        let idle_r_abduct = -(0.015 + 0.035 * right_relax) * idle_w * sign;
        let idle_l_turnout = (0.03 + 0.05 * left_relax) * idle_w;
        let idle_r_turnout = -(0.03 + 0.05 * right_relax) * idle_w;
        let idle_l_foot_pitch = -(idle_l_thigh + idle_l_knee * sign);
        let idle_r_foot_pitch = -(idle_r_thigh + idle_r_knee * sign);

        // 2-Bone Analytic Leg IK + realistic D-shaped foot trajectory for walking/sprinting.
        // Offset left cycle by +0.5 so right foot strikes forward at gait_phase = 0 (matching contralateral arm swing & pelvis yaw).
        let u_r = (gait_phase / std::f32::consts::TAU).rem_euclid(1.0);
        let u_l = (u_r + 0.5).rem_euclid(1.0);
        let stance_ratio = 0.56 + (0.42 - 0.56) * sprint_w;
        let stride_mod = move_w * (1.0 - 0.28 * back_w) * (1.0 - 0.45 * strafe_w) * stride_scale;
        let stride_half = (0.26 + 0.16 * sprint_w) * leg_len * stride_mod;
        let lift_peak = (0.13 + 0.19 * sprint_w) * leg_len * move_w * (1.0 - 0.30 * strafe_w) * stride_scale;
        let push_lift = 0.03 * leg_len * stride_mod;
        let hip_height = (leg_len + gait_pelvis_y - 0.11 * crouch_w).max(0.35 * leg_len);
        let l1 = leg_len * 0.50;
        let l2 = leg_len * 0.50;
        let roll_scale = move_w * (1.0 - 0.55 * strafe_w) * (1.0 - 0.40 * crouch_w);
        let (ik_l_thigh, ik_l_knee, ik_l_ankle, ik_l_toe) = evaluate_leg_gait_ik(
            u_l,
            stance_ratio,
            stride_half,
            stride_half,
            lift_peak,
            push_lift,
            hip_height,
            l1,
            l2,
            sprint_w,
            roll_scale,
        );
        let (ik_r_thigh, ik_r_knee, ik_r_ankle, ik_r_toe) = evaluate_leg_gait_ik(
            u_r,
            stance_ratio,
            stride_half,
            stride_half,
            lift_peak,
            push_lift,
            hip_height,
            l1,
            l2,
            sprint_w,
            roll_scale,
        );

        let gait_w = smoothstep01(0.0, 0.22, walk_grounded);
        let stand_l_thigh = crouch_thigh + turn_l_thigh + idle_l_thigh;
        let stand_r_thigh = crouch_thigh + turn_r_thigh + idle_r_thigh;
        let stand_l_knee = (crouch_knee + turn_l_knee + idle_l_knee).min(1.75);
        let stand_r_knee = (crouch_knee + turn_r_knee + idle_r_knee).min(1.75);
        let stand_l_foot = crouch_foot + turn_l_foot + idle_l_foot_pitch;
        let stand_r_foot = crouch_foot + turn_r_foot + idle_r_foot_pitch;

        let g_left_thigh = stand_l_thigh * (1.0 - gait_w) + (ik_l_thigh * sign) * gait_w;
        let g_right_thigh = stand_r_thigh * (1.0 - gait_w) + (ik_r_thigh * sign) * gait_w;
        let g_left_knee = (stand_l_knee * (1.0 - gait_w) + ik_l_knee * gait_w).min(1.95);
        let g_right_knee = (stand_r_knee * (1.0 - gait_w) + ik_r_knee * gait_w).min(1.95);
        let g_left_foot = stand_l_foot * (1.0 - gait_w) + (ik_l_ankle * sign) * gait_w;
        let g_right_foot = stand_r_foot * (1.0 - gait_w) + (ik_r_ankle * sign) * gait_w;

        // Airborne legs:
        // - Running-jump (`sj_w`): upward lead-knee drive on takeoff + soft trailing tuck (alternating legs, no scissors).
        // - Vertical jump / deep fall (`1 - sj_w`): mild tucked JumpRise vs balanced FallLoop.
        let sj_lead_thigh = (-0.82 * sj_up - 0.56 * sj_apex - 0.28 * sj_down) * sign;
        let sj_trail_thigh = (0.34 * sj_up + 0.16 * sj_apex + 0.04 * sj_down) * sign;
        let sj_lead_knee = 1.18 * sj_up + 0.88 * sj_apex + 0.36 * sj_down;
        let sj_trail_knee = 0.42 * sj_up + 0.72 * sj_apex + 0.62 * sj_down;
        let sj_lead_foot = (0.28 * sj_up + 0.16 * sj_apex - 0.10 * sj_down) * sign;
        let sj_trail_foot = (0.36 * sj_up + 0.26 * sj_apex + 0.14 * sj_down) * sign;
        let (sj_l_thigh, sj_r_thigh, sj_l_knee, sj_r_knee, sj_l_foot, sj_r_foot) =
            if damp.jump_lead_left {
                (
                    sj_lead_thigh,
                    sj_trail_thigh,
                    sj_lead_knee,
                    sj_trail_knee,
                    sj_lead_foot,
                    sj_trail_foot,
                )
            } else {
                (
                    sj_trail_thigh,
                    sj_lead_thigh,
                    sj_trail_knee,
                    sj_lead_knee,
                    sj_trail_foot,
                    sj_lead_foot,
                )
            };

        let base_air_l_thigh = (-0.46 * rise_w - 0.24 * fall_w) * sign;
        let base_air_r_thigh = (0.18 * rise_w + 0.12 * fall_w) * sign;
        let base_air_l_knee = 0.74 * rise_w + 0.52 * fall_w;
        let base_air_r_knee = 0.42 * rise_w + 0.44 * fall_w;

        let air_left_thigh = base_air_l_thigh * (1.0 - sj_w) + sj_l_thigh * sj_w;
        let air_right_thigh = base_air_r_thigh * (1.0 - sj_w) + sj_r_thigh * sj_w;
        let air_left_knee = base_air_l_knee * (1.0 - sj_w) + sj_l_knee * sj_w;
        let air_right_knee = base_air_r_knee * (1.0 - sj_w) + sj_r_knee * sj_w;
        let air_leg_spread = 0.10 * fall_w * (1.0 - sj_w) * air_w;

        let left_thigh = g_left_thigh * (1.0 - air_w) + air_left_thigh * air_w;
        let right_thigh = g_right_thigh * (1.0 - air_w) + air_right_thigh * air_w;
        let left_knee = g_left_knee * (1.0 - air_w) + air_left_knee * air_w;
        let right_knee = g_right_knee * (1.0 - air_w) + air_right_knee * air_w;

        // Lateral leg stride during strafing (with slight outward base spread to avoid thigh clipping).
        let strafe_leg_swing = gait_cos * speed.min(1.2) * 0.22 * strafe_w * grounded_w;
        let strafe_leg_base = 0.06 * strafe_w * move_w;
        let left_hip_z = (idle_l_abduct - idle_hip_roll + (strafe_leg_base + strafe_leg_swing) * sign)
            * (1.0 - air_w)
            - air_leg_spread * sign;
        let right_hip_z = (idle_r_abduct - idle_hip_roll + (-strafe_leg_base + strafe_leg_swing) * sign)
            * (1.0 - air_w)
            + air_leg_spread * sign;

        if let Some(lul) = hb.left_upper_leg {
            let q = Quat::from_axis_angle(Vec3::Y, idle_l_turnout * (1.0 - air_w))
                .mul(Quat::from_axis_angle(Vec3::Z, left_hip_z))
                .mul(Quat::from_axis_angle(Vec3::X, left_thigh));
            local_rots[lul] =
                apply_norm_delta(local_rots[lul], parent_rest_rot(parent_rest_world_rots, lul), q);
        }
        if let Some(rul) = hb.right_upper_leg {
            let q = Quat::from_axis_angle(Vec3::Y, idle_r_turnout * (1.0 - air_w))
                .mul(Quat::from_axis_angle(Vec3::Z, right_hip_z))
                .mul(Quat::from_axis_angle(Vec3::X, right_thigh));
            local_rots[rul] =
                apply_norm_delta(local_rots[rul], parent_rest_rot(parent_rest_world_rots, rul), q);
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = apply_norm_delta(
                local_rots[lll],
                parent_rest_rot(parent_rest_world_rots, lll),
                Quat::from_axis_angle(Vec3::X, left_knee * sign),
            );
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = apply_norm_delta(
                local_rots[rll],
                parent_rest_rot(parent_rest_world_rots, rll),
                Quat::from_axis_angle(Vec3::X, right_knee * sign),
            );
        }

        let left_foot_pitch = g_left_foot * (1.0 - air_w) + sj_l_foot * sj_w * air_w;
        let right_foot_pitch = g_right_foot * (1.0 - air_w) + sj_r_foot * sj_w * air_w;
        let left_foot_roll = -idle_l_abduct * (1.0 - air_w);
        let right_foot_roll = -idle_r_abduct * (1.0 - air_w);
        if (left_foot_pitch.abs() > 1e-4 || left_foot_roll.abs() > 1e-4)
            && let Some(lf) = hb.left_foot
        {
            let q = Quat::from_axis_angle(Vec3::Z, left_foot_roll)
                .mul(Quat::from_axis_angle(Vec3::X, left_foot_pitch));
            local_rots[lf] =
                apply_norm_delta(local_rots[lf], parent_rest_rot(parent_rest_world_rots, lf), q);
        }
        if (right_foot_pitch.abs() > 1e-4 || right_foot_roll.abs() > 1e-4)
            && let Some(rf) = hb.right_foot
        {
            let q = Quat::from_axis_angle(Vec3::Z, right_foot_roll)
                .mul(Quat::from_axis_angle(Vec3::X, right_foot_pitch));
            local_rots[rf] =
                apply_norm_delta(local_rots[rf], parent_rest_rot(parent_rest_world_rots, rf), q);
        }
        let left_toe_pitch = ik_l_toe * gait_w * (1.0 - air_w);
        let right_toe_pitch = ik_r_toe * gait_w * (1.0 - air_w);
        if left_toe_pitch.abs() > 1e-4
            && let Some(lt) = hb.left_toes.filter(|&i| i < local_rots.len())
        {
            local_rots[lt] = apply_norm_delta(
                local_rots[lt],
                parent_rest_rot(parent_rest_world_rots, lt),
                Quat::from_axis_angle(Vec3::X, left_toe_pitch * sign),
            );
        }
        if right_toe_pitch.abs() > 1e-4
            && let Some(rt) = hb.right_toes.filter(|&i| i < local_rots.len())
        {
            local_rots[rt] = apply_norm_delta(
                local_rots[rt],
                parent_rest_rot(parent_rest_world_rots, rt),
                Quat::from_axis_angle(Vec3::X, right_toe_pitch * sign),
            );
        }
    }
}

/// Evaluates VRM 1.0 `VRMC_node_constraint` (`Rotation`, `Roll`, `Aim`) in topologically sorted
/// dependency order, updating each constrained node's subtree in `world_mats` immediately so
/// chained constraints observe fresh world transforms.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_node_constraints(
    model: &VrmModel,
    rest_world_mats: &[Mat4],
    local_trans: &[Vec3],
    local_rots: &mut [Quat],
    local_scales: &[Vec3],
    head_node: Option<usize>,
    head_scale: f32,
    world_mats: &mut [Mat4],
) {
    if model.node_constraints.is_empty() {
        return;
    }
    let n = model.nodes.len();
    let mut stack: Vec<usize> = Vec::with_capacity(16);

    for constraint in &model.node_constraints {
        let dst = constraint.dst_node;
        if dst >= n || dst >= local_rots.len() || dst >= world_mats.len() {
            continue;
        }
        let dst_rest_local = model.nodes[dst].rest_rotation.normalize();
        let dst_parent_world_rot = model.nodes[dst]
            .parent
            .and_then(|p| world_mats.get(p))
            .map(|m| m.rotation_quat())
            .unwrap_or(Quat::IDENTITY);

        match constraint.kind {
            NodeConstraintKind::Rotation { source, weight } => {
                if source >= n || source >= local_rots.len() || weight <= 1e-6 {
                    continue;
                }
                let src_rest_local = model.nodes[source].rest_rotation.normalize();
                let src_delta = src_rest_local.conjugate().mul(local_rots[source]).normalize();
                let target_local = dst_rest_local.mul(src_delta).normalize();
                local_rots[dst] = dst_rest_local.slerp(target_local, weight);
            }
            NodeConstraintKind::Roll {
                source,
                axis,
                weight,
            } => {
                if source >= n || source >= world_mats.len() || weight <= 1e-6 {
                    continue;
                }
                let dst_rest_world_rot = rest_world_mats
                    .get(dst)
                    .map(|m| m.rotation_quat())
                    .unwrap_or(Quat::IDENTITY);
                let src_rest_world_rot = rest_world_mats
                    .get(source)
                    .map(|m| m.rotation_quat())
                    .unwrap_or(Quat::IDENTITY);
                let src_world_rot = world_mats[source].rotation_quat();
                let dst_cur_rest_world_rot = dst_parent_world_rot.mul(dst_rest_local).normalize();
                let delta_src = dst_cur_rest_world_rot
                    .conjugate()
                    .mul(src_world_rot)
                    .mul(src_rest_world_rot.conjugate())
                    .mul(dst_rest_world_rot)
                    .normalize();
                let axis_v = axis.as_vec3();
                let rotated_axis = delta_src.rotate_vec3(axis_v);
                let from_to = Quat::from_rotation_arc(axis_v, rotated_axis);
                let twist = from_to.conjugate().mul(delta_src).normalize();
                let target_local = dst_rest_local.mul(twist).normalize();
                local_rots[dst] = dst_rest_local.slerp(target_local, weight);
            }
            NodeConstraintKind::Aim {
                source,
                axis,
                weight,
            } => {
                if source >= n || source >= world_mats.len() || weight <= 1e-6 {
                    continue;
                }
                let dst_rest_in_parent_world = dst_parent_world_rot.mul(dst_rest_local).normalize();
                let from_vec = dst_rest_in_parent_world
                    .rotate_vec3(axis.as_vec3())
                    .normalize_or_zero();
                let to_vec = (world_mats[source].translation() - world_mats[dst].translation())
                    .normalize_or_zero();
                if from_vec.length_sq() > 1e-6 && to_vec.length_sq() > 1e-6 {
                    let aim_delta_world = Quat::from_rotation_arc(from_vec, to_vec);
                    let target_world_rot = aim_delta_world
                        .mul(dst_rest_in_parent_world)
                        .normalize();
                    let target_local = dst_parent_world_rot
                        .conjugate()
                        .mul(target_world_rot)
                        .normalize();
                    local_rots[dst] = dst_rest_local.slerp(target_local, weight);
                }
            }
        }

        update_subtree_world_matrices(
            model,
            dst,
            local_trans,
            local_rots,
            local_scales,
            head_node,
            head_scale,
            world_mats,
            &mut stack,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn update_subtree_world_matrices(
    model: &VrmModel,
    root_idx: usize,
    local_trans: &[Vec3],
    local_rots: &[Quat],
    local_scales: &[Vec3],
    head_node: Option<usize>,
    head_scale: f32,
    world_mats: &mut [Mat4],
    stack: &mut Vec<usize>,
) {
    let apply_head = (head_scale - 1.0).abs() > 1e-4;
    stack.clear();
    stack.push(root_idx);
    while let Some(idx) = stack.pop() {
        if idx >= model.nodes.len() || idx >= world_mats.len() {
            continue;
        }
        let base_scale = local_scales
            .get(idx)
            .copied()
            .unwrap_or(model.nodes[idx].rest_scale);
        let scale = if apply_head && head_node == Some(idx) {
            base_scale * head_scale
        } else {
            base_scale
        };
        let local = Mat4::from_trs(local_trans[idx], local_rots[idx], scale);
        world_mats[idx] = match model.nodes[idx].parent {
            Some(p) if p < world_mats.len() => world_mats[p].mul(local),
            _ => local,
        };
        for &child in &model.nodes[idx].children {
            if child < model.nodes.len() {
                stack.push(child);
            }
        }
    }
}

fn compute_world_matrices(
    model: &VrmModel,
    local_trans: &[Vec3],
    local_rots: &[Quat],
    local_scales: &[Vec3],
    head_node: Option<usize>,
    head_scale: f32,
    world_mats: &mut [Mat4],
) {
    let apply_head = (head_scale - 1.0).abs() > 1e-4;
    for &idx in &model.topo_order {
        let base_scale = local_scales
            .get(idx)
            .copied()
            .unwrap_or(model.nodes[idx].rest_scale);
        let scale = if apply_head && head_node == Some(idx) {
            base_scale * head_scale
        } else {
            base_scale
        };
        let local = Mat4::from_trs(local_trans[idx], local_rots[idx], scale);
        world_mats[idx] = match model.nodes[idx].parent {
            Some(p) if p < world_mats.len() => world_mats[p].mul(local),
            _ => local,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ground_tracker_stays_grounded_on_flat_and_half_slab() {
        let mut gt = GroundTracker::default();
        for _ in 0..20 {
            assert!(gt.update(64.0, 1.0 / 60.0, false));
        }
        // Single-tick 0.5-block slab step up should stay grounded and settle.
        assert!(gt.update(64.5, 1.0 / 60.0, false));
        for _ in 0..10 {
            assert!(gt.update(64.5, 1.0 / 60.0, false));
        }
    }

    #[test]
    fn ground_tracker_detects_stepped_20tps_jump_and_landing() {
        let mut gt = GroundTracker::default();
        let dt = 1.0 / 120.0; // High FPS with repeated Y values between 20 TPS ticks
        assert!(gt.update(64.0, dt, false));

        let mut went_airborne = false;
        let ticks = [64.0, 64.42, 64.75, 65.0, 65.17, 65.25, 65.17, 64.9, 64.4, 64.0];
        for &y in &ticks {
            // 6 rendered frames per 0.05s game tick
            for _ in 0..6 {
                if !gt.update(y, dt, false) {
                    went_airborne = true;
                }
            }
        }
        assert!(went_airborne);

        // Settle after landing (~0.12s)
        let mut grounded = false;
        for _ in 0..20 {
            grounded = gt.update(64.0, dt, false);
        }
        assert!(grounded);
    }

    #[test]
    fn ground_tracker_detects_smooth_jump_and_landing() {
        let mut gt = GroundTracker::default();
        let dt = 1.0 / 60.0;
        assert!(gt.update(10.0, dt, false));

        let mut went_airborne = false;
        for i in 1..=24 {
            let t = i as f64 * dt as f64;
            let y = 10.0 + (8.0 * t - 16.0 * t * t).max(0.0);
            if !gt.update(y, dt, false) {
                went_airborne = true;
            }
        }
        assert!(went_airborne);

        let mut grounded = false;
        for _ in 0..10 {
            grounded = gt.update(10.0, dt, false);
        }
        assert!(grounded);
    }

    #[test]
    fn body_yaw_lag_and_turn_in_place_behavior() {
        assert!((wrap_deg(370.0) - 10.0).abs() < 1e-4);
        assert!((wrap_deg(-190.0) - 170.0).abs() < 1e-4);

        let mut damp = ProceduralDampState::default();
        let mut pose = PoseInput {
            body_yaw_deg: 0.0,
            head_yaw_rel_deg: 0.0,
            on_ground: true,
            horiz_speed: 0.0,
            ..PoseInput::default()
        };
        damp.update(&pose, 0.85, 1.0 / 60.0);
        assert!((damp.smoothed_body_yaw_deg - 0.0).abs() < 1e-4);

        // Within ±48° while idle: feet stay planted, effective_head_yaw_rel reflects full delta.
        pose.head_yaw_rel_deg = 42.0;
        for _ in 0..15 {
            damp.update(&pose, 0.85, 1.0 / 60.0);
        }
        assert!((damp.smoothed_body_yaw_deg - 0.0).abs() < 1e-3);
        assert_eq!(damp.turn_in_place_dir, 0.0);
        assert!((damp.effective_head_yaw_rel_deg - 42.0).abs() < 1e-3);

        // Exceeding 48° triggers right turn-in-place (+1.0) and catches up within ~0.35s.
        pose.head_yaw_rel_deg = 60.0;
        damp.update(&pose, 0.85, 1.0 / 60.0);
        assert_eq!(damp.turn_in_place_dir, 1.0);

        for _ in 0..35 {
            damp.update(&pose, 0.85, 1.0 / 60.0);
        }
        assert!((damp.smoothed_body_yaw_deg - 60.0).abs() < 3.0);
        assert_eq!(damp.turn_in_place_dir, 0.0);

        // Moving smoothly follows body_yaw_deg across the ±180° seam.
        pose.horiz_speed = 4.3;
        pose.body_yaw_deg = 175.0;
        pose.head_yaw_rel_deg = 0.0;
        damp.smoothed_body_yaw_deg = -175.0;
        for _ in 0..10 {
            damp.update(&pose, 0.85, 1.0 / 60.0);
        }
        // Should move across ±180° (staying near ±180°, never swinging through 0°).
        assert!(damp.smoothed_body_yaw_deg.abs() > 170.0);
    }

    #[test]
    fn exertion_and_integrated_breath_phase_continuity() {
        let mut damp = ProceduralDampState::default();
        let dt = 1.0 / 60.0;
        let mut pose = PoseInput {
            on_ground: true,
            sprinting: true,
            horiz_speed: 5.6,
            walk_speed: 1.0,
            ..PoseInput::default()
        };

        // Sprint for 1.6s: exertion reaches 1.0 and phase advances smoothly without jumps.
        let mut prev_phase = damp.breath_phase;
        for _ in 0..96 {
            damp.update(&pose, 0.85, dt);
            let mut dphase = damp.breath_phase - prev_phase;
            if dphase < 0.0 {
                dphase += std::f32::consts::TAU;
            }
            assert!(dphase > 0.0 && dphase < 0.1, "phase jump detected: {dphase}");
            prev_phase = damp.breath_phase;
        }
        assert!((damp.exertion - 1.0).abs() < 1e-4);

        // Stop sprinting: exertion recovers smoothly to 0.0 within ~6.5s without phase jump.
        pose.sprinting = false;
        pose.horiz_speed = 0.0;
        pose.walk_speed = 0.0;
        for _ in 0..390 {
            damp.update(&pose, 0.85, dt);
            let mut dphase = damp.breath_phase - prev_phase;
            if dphase < 0.0 {
                dphase += std::f32::consts::TAU;
            }
            assert!(dphase > 0.0 && dphase < 0.1, "phase jump on recovery: {dphase}");
            prev_phase = damp.breath_phase;
        }
        assert!(damp.exertion < 0.01, "exertion did not decay: {}", damp.exertion);
    }

    #[test]
    fn gait_phase_inertial_lean_banking_and_landing_squash() {
        let mut damp = ProceduralDampState::default();
        let dt = 1.0 / 60.0;
        let leg_len = 0.85_f32;
        let mut pose = PoseInput {
            on_ground: true,
            sprinting: true,
            horiz_speed: 5.6,
            walk_speed: 1.0,
            local_vel: [0.0, 5.6],
            local_accel: [0.0, 4.0],
            body_yaw_vel: 1.8,
            distance_traveled: 0.0,
            ..PoseInput::default()
        };

        // Prime initial distance, then advance 1 stride forward.
        damp.update(&pose, leg_len, dt);
        let stride = (leg_len * 1.45).clamp(0.75, 1.80);
        for i in 1..=20 {
            pose.distance_traveled = stride * (i as f32 / 20.0);
            damp.update(&pose, leg_len, dt);
        }
        assert!(
            (damp.gait_phase - std::f32::consts::PI).abs() < 0.05,
            "expected ~PI after 1 stride, got {}",
            damp.gait_phase
        );
        assert!(damp.lean_fwd.value > 0.10, "expected forward lean: {}", damp.lean_fwd.value);
        assert!(damp.bank_roll.value < -0.05, "expected inward right bank: {}", damp.bank_roll.value);

        // Moving backward reverses gait phase and activates back_w.
        pose.sprinting = false;
        pose.local_vel = [0.0, -2.5];
        pose.local_accel = [0.0, -5.0];
        pose.body_yaw_vel = 0.0;
        let phase_before_back = damp.gait_phase;
        pose.distance_traveled += 0.25;
        damp.update(&pose, leg_len, dt);
        assert!(damp.gait_phase < phase_before_back);

        // Landing impulse compresses squash rapidly and rebounds smoothly.
        pose.landing_impulse = 0.85;
        for _ in 0..5 {
            damp.update(&pose, leg_len, dt);
        }
        let peak_squash = damp.land_squash.value;
        assert!(peak_squash > 0.35, "expected strong squash compression: {peak_squash}");
        pose.landing_impulse = 0.0;
        for _ in 0..35 {
            damp.update(&pose, leg_len, dt);
        }
        assert!(damp.land_squash.value < peak_squash * 0.25);

        // Hurt rising edge triggers a ~0.22s flinch curve that peaks quickly and decays cleanly.
        pose.hurt_time = 10;
        damp.update(&pose, leg_len, dt);
        damp.update(&pose, leg_len, dt);
        damp.update(&pose, leg_len, dt);
        assert!(damp.hurt_flinch > 0.7, "expected crisp hurt flinch peak: {}", damp.hurt_flinch);
        for _ in 0..15 {
            pose.hurt_time = (pose.hurt_time - 1).max(0);
            damp.update(&pose, leg_len, dt);
        }
        assert!(damp.hurt_flinch < 1e-4, "expected hurt flinch to settle: {}", damp.hurt_flinch);
    }

    #[test]
    fn gliding_zeros_walk_and_sprint_weights() {
        let mut damp = ProceduralDampState::default();
        let dt = 1.0 / 60.0;
        let mut pose = PoseInput {
            on_ground: true,
            sprinting: true,
            walk_speed: 1.0,
            horiz_speed: 5.6,
            ..PoseInput::default()
        };
        for _ in 0..30 {
            damp.update(&pose, 0.85, dt);
        }
        assert!(damp.move_speed_w.value > 0.8);
        assert!(damp.sprint_w.value > 0.8);

        pose.gliding = true;
        pose.on_ground = false;
        for _ in 0..45 {
            damp.update(&pose, 0.85, dt);
        }
        assert!(damp.move_speed_w.value < 0.02, "walk weight leaked into glide: {}", damp.move_speed_w.value);
        assert!(damp.sprint_w.value < 0.02, "sprint weight leaked into glide: {}", damp.sprint_w.value);
    }

    #[test]
    fn two_bone_leg_ik_and_flat_stance_ankle_compensation() {
        let leg_len = 0.85_f32;
        let l1 = leg_len * 0.50;
        let l2 = leg_len * 0.50;

        // Forward kinematics check on reachable target.
        let tz = 0.22_f32;
        let ty = -0.78_f32;
        let (thigh, knee) = solve_leg_ik_2d(tz, ty, l1, l2);
        assert!(knee > 0.2, "knee should never lock to 0: {knee}");
        let z_fk = -l1 * thigh.sin() - l2 * (thigh + knee).sin();
        let y_fk = -l1 * thigh.cos() - l2 * (thigh + knee).cos();
        assert!((z_fk - tz).abs() < 1e-4, "FK z mismatch: {z_fk} vs {tz}");
        assert!((y_fk - ty).abs() < 1e-4, "FK y mismatch: {y_fk} vs {ty}");

        // Over-extended target is clamped to 0.992 * leg_len so knee stays softly bent.
        let (_, min_knee) = solve_leg_ik_2d(0.0, -leg_len * 1.2, l1, l2);
        assert!(min_knee > 0.20, "max-reach knee should stay softly bent: {min_knee}");

        // Mid-stance foot sole must be 100% world-level: thigh + knee + ankle == 0.
        let (st_thigh, st_knee, st_ankle, st_toe) = evaluate_leg_gait_ik(
            0.20, // mid-stance for stance_ratio = 0.42
            0.42,
            0.42 * leg_len,
            0.42 * leg_len,
            0.32 * leg_len,
            0.03 * leg_len,
            0.94 * leg_len,
            l1,
            l2,
            1.0,
            1.0,
        );
        assert!((st_thigh + st_knee + st_ankle).abs() < 1e-5, "mid-stance foot not flat");
        assert!(st_toe.abs() < 1e-5);

        // Sprint swing peak (t ≈ 0.38 -> u ≈ 0.42 + 0.38 * 0.58 = 0.64) produces high knee tuck.
        let (_, sw_knee, _, _) = evaluate_leg_gait_ik(
            0.64,
            0.42,
            0.42 * leg_len,
            0.42 * leg_len,
            0.32 * leg_len,
            0.03 * leg_len,
            0.94 * leg_len,
            l1,
            l2,
            1.0,
            1.0,
        );
        assert!(sw_knee > 1.30, "expected athletic sprint knee tuck, got {sw_knee}");
    }

    #[test]
    fn non_identity_rest_pose_lowers_arms_downward() {
        use crate::gltf_anim::TargetRigCache;
        use crate::vrm::build_procedural_test_avatar;

        let mut model = build_procedural_test_avatar();
        model.version = VrmVersion::Vrm1;
        let lua = model.humanoid.left_upper_arm.expect("left_upper_arm");
        let lla = model.humanoid.left_lower_arm.expect("left_lower_arm");
        let chest = model.humanoid.chest.expect("chest");

        // Simulate a Blender-exported VRM 1.0 rig with ~90° rest rotations on the shoulder/arm chain:
        // chest rotated +90° around X, leftUpperArm counter-rotated -90° around X so T-pose arm still points +X in world.
        let r_chest = Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2);
        let r_lua = Quat::from_axis_angle(Vec3::Z, -std::f32::consts::FRAC_PI_2);
        model.nodes[chest].rest_rotation = r_chest;
        model.nodes[lua].rest_rotation = r_lua;
        // Put leftLowerArm along local +Y of rotated leftUpperArm so in world space it points +X (T-pose).
        let lua_world_rest = r_chest.mul(r_lua).normalize();
        model.nodes[lla].rest_translation =
            lua_world_rest.conjugate().rotate_vec3(Vec3::new(0.28, 0.0, 0.0));

        let rig = TargetRigCache::build(&model);
        let pose = PoseInput {
            on_ground: true,
            ..PoseInput::default()
        };
        let damp = ProceduralDampState::default();
        let n = model.nodes.len();
        let mut world_mats = vec![Mat4::IDENTITY; n];
        let mut local_trans = vec![Vec3::ZERO; n];
        let mut local_rots = vec![Quat::IDENTITY; n];
        let mut local_scales = vec![Vec3::new(1.0, 1.0, 1.0); n];

        evaluate_procedural_pose(
            &model,
            &pose,
            &damp,
            &rig.parent_rest_world_rots,
            &mut world_mats,
            &mut local_trans,
            &mut local_rots,
            &mut local_scales,
        );
        compute_world_matrices(
            &model,
            &local_trans,
            &local_rots,
            &local_scales,
            model.humanoid.head,
            1.0,
            &mut world_mats,
        );

        let arm_dir = (world_mats[lla].translation() - world_mats[lua].translation())
            .normalize_or_zero();
        assert!(
            arm_dir.y < -0.80,
            "Blender 90°-rest arm should hang down toward -Y, got {:?}",
            arm_dir
        );
    }

    #[test]
    fn node_constraints_rotation_roll_and_aim() {
        use crate::gltf_anim::TargetRigCache;
        use crate::vrm::{
            AimAxis, NodeConstraint, NodeConstraintKind, RollAxis, build_procedural_test_avatar,
        };

        let mut model = build_procedural_test_avatar();
        let hips = model.humanoid.hips.expect("hips");

        // Append 5 test nodes under hips:
        // src_rot, dst_rot (Rotation 0.5), src_roll, dst_roll (Roll X 0.5), aim_target, dst_aim (Aim +X 1.0)
        let add_child = |m: &mut VrmModel, name: &str, parent: usize, t: Vec3, r: Quat| -> usize {
            let idx = m.nodes.len();
            m.nodes.push(crate::vrm::VrmNode {
                name: name.to_owned(),
                parent: Some(parent),
                children: Vec::new(),
                rest_translation: t,
                rest_rotation: r,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            });
            m.nodes[parent].children.push(idx);
            m.topo_order.push(idx);
            idx
        };

        let src_rot = add_child(&mut model, "src_rot", hips, Vec3::ZERO, Quat::IDENTITY);
        let dst_rot = add_child(&mut model, "dst_rot", hips, Vec3::ZERO, Quat::IDENTITY);
        let src_roll = add_child(&mut model, "src_roll", hips, Vec3::new(0.2, 0.0, 0.0), Quat::IDENTITY);
        let dst_roll = add_child(&mut model, "dst_roll", hips, Vec3::new(0.1, 0.0, 0.0), Quat::IDENTITY);
        let aim_target = add_child(&mut model, "aim_target", hips, Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY);
        let dst_aim = add_child(&mut model, "dst_aim", hips, Vec3::ZERO, Quat::IDENTITY);

        model.node_constraints = vec![
            NodeConstraint {
                dst_node: dst_rot,
                kind: NodeConstraintKind::Rotation {
                    source: src_rot,
                    weight: 0.5,
                },
            },
            NodeConstraint {
                dst_node: dst_roll,
                kind: NodeConstraintKind::Roll {
                    source: src_roll,
                    axis: RollAxis::X,
                    weight: 0.5,
                },
            },
            NodeConstraint {
                dst_node: dst_aim,
                kind: NodeConstraintKind::Aim {
                    source: aim_target,
                    axis: AimAxis::PositiveX,
                    weight: 1.0,
                },
            },
        ];

        let rig = TargetRigCache::build(&model);
        let n = model.nodes.len();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|nd| nd.rest_translation).collect();
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|nd| nd.rest_rotation).collect();
        let local_scales: Vec<Vec3> = model.nodes.iter().map(|nd| nd.rest_scale).collect();
        let mut world_mats = vec![Mat4::IDENTITY; n];

        // 1. Rotation source rotated +60° around Y -> dst_rot should rotate +30° around Y.
        local_rots[src_rot] = Quat::from_axis_angle(Vec3::Y, 60.0_f32.to_radians());
        // 2. Roll source twisted +80° around X AND bent +40° around Z -> dst_roll should only extract ~+40° X twist.
        local_rots[src_roll] = Quat::from_axis_angle(Vec3::Z, 40.0_f32.to_radians())
            .mul(Quat::from_axis_angle(Vec3::X, 80.0_f32.to_radians()))
            .normalize();

        compute_world_matrices(
            &model,
            &local_trans,
            &local_rots,
            &local_scales,
            model.humanoid.head,
            1.0,
            &mut world_mats,
        );
        evaluate_node_constraints(
            &model,
            &rig.rest_world_mats,
            &local_trans,
            &mut local_rots,
            &local_scales,
            model.humanoid.head,
            1.0,
            &mut world_mats,
        );

        let expected_rot = Quat::from_axis_angle(Vec3::Y, 30.0_f32.to_radians());
        assert!(
            local_rots[dst_rot].dot(expected_rot).abs() > 0.999,
            "Rotation constraint mismatch: {:?} vs {:?}",
            local_rots[dst_rot],
            expected_rot
        );

        // Roll dst should keep +X axis unchanged (pure X twist) and rotate +Y by ~40° around X.
        let roll_x = local_rots[dst_roll].rotate_vec3(Vec3::X);
        assert!(
            (roll_x - Vec3::X).length() < 1e-4,
            "Roll constraint should only twist around X, got X={:?}",
            roll_x
        );
        let roll_y = local_rots[dst_roll].rotate_vec3(Vec3::Y);
        let expected_roll_y = Quat::from_axis_angle(Vec3::X, 40.0_f32.to_radians()).rotate_vec3(Vec3::Y);
        assert!(
            (roll_y - expected_roll_y).length() < 0.05,
            "Roll constraint twist angle mismatch: {:?} vs {:?}",
            roll_y,
            expected_roll_y
        );

        // Aim dst (+X) should now point directly toward aim_target (+Y).
        let aim_dir = world_mats[dst_aim].transform_dir(Vec3::X).normalize_or_zero();
        assert!(
            (aim_dir - Vec3::Y).length() < 1e-4,
            "Aim constraint should align +X to +Y, got {:?}",
            aim_dir
        );
    }
}
