//! Procedural humanoid pose evaluation mapping Minecraft player state to VRM bones.

use crate::gltf_anim::{AnimController, VrmaLibrary};
use crate::math::{Mat4, Quat, Vec3};
use crate::spring_bone::{SpringBoneState, SpringConfig};
use crate::vrm::{MAX_JOINTS, VrmModel, VrmVersion};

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
    pub gliding: bool,
    pub swimming: bool,
    pub in_water: bool,
    pub riding: bool,
    pub on_ground: bool,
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
            gliding: false,
            swimming: false,
            in_water: false,
            riding: false,
            on_ground: false,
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

pub(crate) fn detect_attack_swing(pose: &PoseInput) -> bool {
    if pose.gliding {
        return false;
    }
    if pose.swimming && pose.vanilla_body_y_rot.abs() <= 0.02 {
        return false;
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
    mag_r > 0.03 || mag_l > 0.03 || pose.vanilla_body_y_rot.abs() > 0.08
}

/// Evaluates node local transforms, runs the glTF/VRMA animation controller
/// (falling back to procedural poses when no clip is mapped), applies SpringBone
/// physics, and returns the GPU skinning palette (`joint_world * inverse_bind`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_avatar(
    model: &VrmModel,
    pose: &PoseInput,
    anim_ctrl: &mut AnimController,
    vrma_lib: &VrmaLibrary,
    springs: &mut SpringBoneState,
    world_mats: &mut Vec<Mat4>,
    local_rots: &mut Vec<Quat>,
    local_trans: &mut Vec<Vec3>,
    local_scales: &mut Vec<Vec3>,
) -> Vec<[f32; 16]> {
    let n = model.nodes.len();
    world_mats.resize(n, Mat4::IDENTITY);
    local_rots.resize(n, Quat::IDENTITY);
    local_trans.resize(n, Vec3::ZERO);
    local_scales.resize(n, Vec3::new(1.0, 1.0, 1.0));

    let facing_offset = match model.version {
        VrmVersion::Vrm0 => std::f32::consts::PI,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 0.0,
    };
    let root_yaw = (-pose.body_yaw_deg).to_radians() + facing_offset;
    let root_rot = Quat::from_axis_angle(Vec3::Y, root_yaw);

    // Evaluate glTF / VRMA animation state machine with 0.15s cross-fade (procedural fallback).
    anim_ctrl.evaluate(model, vrma_lib, pose, local_trans, local_rots, local_scales);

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

    // Run SpringBone secondary animation in world-oriented space
    if pose.physics_enabled && !model.spring_chains.is_empty() {
        let char_world_origin = Vec3::new(
            pose.world_pos[0] as f32,
            pose.world_pos[1] as f32,
            pose.world_pos[2] as f32,
        );
        springs.step(
            model,
            char_world_origin,
            root_rot,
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

    if let Some(skin) = model.skins.first() {
        for (i, &joint_node) in skin.joints.iter().take(MAX_JOINTS).enumerate() {
            let wm = world_mats.get(joint_node).copied().unwrap_or(Mat4::IDENTITY);
            let ibm = skin.inverse_bind_matrices.get(i).copied().unwrap_or(Mat4::IDENTITY);
            palette.push(root_mat.mul(wm.mul(ibm)).to_cols_array());
        }
    }
    if palette.is_empty() {
        palette.push(root_mat.to_cols_array());
    }
    while palette.len() < MAX_JOINTS {
        palette.push(Mat4::IDENTITY.to_cols_array());
    }
    palette
}

/// Procedural humanoid fallback pose mapping Minecraft player state directly to VRM bones.
pub(crate) fn evaluate_procedural_pose(
    model: &VrmModel,
    pose: &PoseInput,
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

    // Subtle idle breathing, walk swing, and posture priority
    let speed = pose.walk_speed.clamp(0.0, 1.5);
    let walk_phase = pose.walk_position * 0.6662;
    let swing = walk_phase.cos() * speed;
    let walk_sin = walk_phase.sin() * speed;
    let gliding = pose.gliding;
    let swimming = !gliding && pose.swimming;
    let riding = !gliding && !swimming && pose.riding;
    let treading_water = !gliding && !swimming && !riding && pose.in_water && !pose.on_ground;
    let crouch_active = !gliding && !swimming && !riding && pose.crouching;
    let walk_grounded = if pose.on_ground && !gliding && !swimming && !riding && !treading_water {
        speed
    } else {
        0.0
    };
    let pelvis_bob = (-(walk_phase * 2.0).cos() * 0.048 - 0.015) * walk_grounded.min(1.25);
    // +Y yaw advances the right hip forward for both VRM 0.x and VRM 1.0 (do NOT multiply by `sign`).
    let pelvis_yaw = if walk_grounded > 0.0 {
        swing * 0.16
    } else {
        0.0
    };
    let breath = (pose.time_sec as f32 * 2.1).sin() * 0.015;
    let leg_pitch = swing * 0.85 * sign;
    let arm_pitch = swing * 0.70 * sign;

    let body_swing_y = if gliding {
        0.0
    } else {
        pose.vanilla_body_y_rot.clamp(-0.45, 0.45)
    };
    let allow_swing_extract = !gliding && (!swimming || pose.vanilla_body_y_rot.abs() > 0.02);
    let delta_r = if allow_swing_extract {
        extract_arm_swing_delta(
            pose.vanilla_right_arm,
            walk_phase,
            speed,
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
            walk_phase,
            speed,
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
        if gliding {
            local_rots[hips] = local_rots[hips].mul(Quat::from_axis_angle(Vec3::X, 1.25 * sign));
        } else if swimming {
            let swim_body_pitch =
                (1.35 + (pose.head_pitch_deg.to_radians() * 0.55).clamp(-0.55, 0.55)) * sign;
            local_trans[hips].y -= 0.35;
            local_rots[hips] =
                local_rots[hips].mul(Quat::from_axis_angle(Vec3::X, swim_body_pitch));
        } else if riding {
            local_trans[hips].y -= 0.36;
        } else {
            local_trans[hips].y += pelvis_bob;
            if pelvis_yaw.abs() > 1e-5 {
                local_rots[hips] = local_rots[hips].mul(Quat::from_axis_angle(Vec3::Y, pelvis_yaw));
            }
            if crouch_active {
                // Only lower hips vertically; torso lean belongs on spine/chest so legs stay planted.
                local_trans[hips].y -= 0.11;
            }
        }
    }
    if let Some(spine) = hb.spine {
        if swimming {
            local_rots[spine] = local_rots[spine].mul(Quat::from_axis_angle(Vec3::X, -0.10 * sign));
            if let Some(chest) = hb.chest {
                local_rots[chest] =
                    local_rots[chest].mul(Quat::from_axis_angle(Vec3::X, -0.05 * sign));
            }
        } else if let Some(chest) = hb.chest {
            let spine_twist =
                Quat::from_axis_angle(Vec3::Y, -pelvis_yaw * 0.55 - body_swing_y * 0.45);
            let spine_pitch = (breath + if crouch_active { 0.20 } else { 0.0 }) * sign;
            local_rots[spine] = local_rots[spine]
                .mul(spine_twist)
                .mul(Quat::from_axis_angle(Vec3::X, spine_pitch));

            let chest_twist =
                Quat::from_axis_angle(Vec3::Y, -pelvis_yaw * 0.55 - body_swing_y * 0.40);
            let chest_pitch = if crouch_active { 0.12 * sign } else { 0.0 };
            local_rots[chest] = local_rots[chest]
                .mul(chest_twist)
                .mul(Quat::from_axis_angle(Vec3::X, chest_pitch));
        } else {
            let spine_twist =
                Quat::from_axis_angle(Vec3::Y, -pelvis_yaw * 0.85 - body_swing_y * 0.85);
            let spine_pitch = (breath + if crouch_active { 0.30 } else { 0.0 }) * sign;
            local_rots[spine] = local_rots[spine]
                .mul(spine_twist)
                .mul(Quat::from_axis_angle(Vec3::X, spine_pitch));
        }
    }
    if let Some(head) = hb.head {
        let base_hy = (-pose.head_yaw_rel_deg).to_radians().clamp(-1.2, 1.2);
        let base_hp = pose.head_pitch_deg.to_radians().clamp(-1.1, 1.1) * sign;
        let (hy, hp) = if swimming {
            (
                base_hy.clamp(-0.9, 0.9),
                (-0.85 + pose.head_pitch_deg.to_radians() * 0.35).clamp(-1.15, 0.6) * sign,
            )
        } else if gliding {
            (base_hy, (base_hp - 0.55 * sign).clamp(-1.1, 1.1))
        } else if crouch_active {
            (base_hy, (base_hp - 0.24 * sign).clamp(-1.1, 1.1))
        } else {
            (base_hy, base_hp)
        };
        local_rots[head] = local_rots[head].mul(Quat::from_euler_yxz(hy, hp, 0.0));
    }

    // Detect horizontal T-pose arms in rest space and lower them naturally to the sides.
    // Checking |d.x| > len * 0.75 is invariant to X-axis pitch (e.g. crouching/elytra glide).
    compute_world_matrices(
        model,
        local_trans,
        local_rots,
        local_scales,
        hb.head,
        pose.head_scale,
        world_mats,
    );
    let arm_swing_scale = if gliding || swimming || riding {
        0.0
    } else if treading_water || !pose.on_ground {
        0.45
    } else {
        1.0
    };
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
            local_rots[la] = Quat::from_axis_angle(flex_axis, -bend * sign)
                .mul(local_rots[la])
                .normalize();
        }
    };
    let swim_t = (pose.walk_position * 0.55 + (pose.time_sec as f32) * 3.8) % std::f32::consts::TAU;
    let tread_paddle = (pose.time_sec as f32 * 4.2).sin() * 0.25;

    if let Some(lua) = hb.left_upper_arm {
        let q_down = lower_arm_down(lua, hb.left_lower_arm);
        let q_act = Quat::from_euler_yxz(-delta_l[1], delta_l[0] * sign, -delta_l[2] * sign);
        let swing_bend = ((-delta_l[0] - 0.12) * 0.45).clamp(0.0, 0.75);
        if swimming {
            let stroke_x = (-1.75 - 0.85 * swim_t.cos()) * sign;
            let stroke_spread = 0.35 + 0.65 * swim_t.sin().max(0.0);
            let q_swim = Quat::from_axis_angle(Vec3::Z, stroke_spread * sign)
                .mul(Quat::from_axis_angle(Vec3::X, stroke_x));
            local_rots[lua] = q_act.mul(q_swim.mul(q_down.mul(local_rots[lua]))).normalize();
            let elbow = (0.35 + 0.30 * swim_t.sin().max(0.0)).max(swing_bend);
            apply_elbow_bend(hb.left_lower_arm, q_down, elbow, local_rots);
        } else if riding {
            let q_ride = Quat::from_axis_angle(Vec3::X, -0.45 * sign);
            local_rots[lua] = q_act.mul(q_ride.mul(q_down.mul(local_rots[lua]))).normalize();
            apply_elbow_bend(hb.left_lower_arm, q_down, 0.35_f32.max(swing_bend), local_rots);
        } else if treading_water {
            let q_tread = Quat::from_axis_angle(Vec3::Z, (0.28 + tread_paddle * 0.35) * sign)
                .mul(Quat::from_axis_angle(Vec3::X, (-0.30 + tread_paddle) * sign));
            local_rots[lua] = q_act.mul(q_tread.mul(q_down.mul(local_rots[lua]))).normalize();
            apply_elbow_bend(hb.left_lower_arm, q_down, 0.25_f32.max(swing_bend), local_rots);
        } else {
            let q_walk = Quat::from_axis_angle(Vec3::X, -arm_pitch * arm_swing_scale);
            local_rots[lua] = q_act.mul(q_walk.mul(q_down.mul(local_rots[lua]))).normalize();
            apply_elbow_bend(hb.left_lower_arm, q_down, swing_bend, local_rots);
        }
    }
    if let Some(rua) = hb.right_upper_arm {
        let q_down = lower_arm_down(rua, hb.right_lower_arm);
        let q_act = Quat::from_euler_yxz(-delta_r[1], delta_r[0] * sign, -delta_r[2] * sign);
        let swing_bend = ((-delta_r[0] - 0.12) * 0.45).clamp(0.0, 0.75);
        if swimming {
            let stroke_x = (-1.75 - 0.85 * swim_t.cos()) * sign;
            let stroke_spread = 0.35 + 0.65 * swim_t.sin().max(0.0);
            let q_swim = Quat::from_axis_angle(Vec3::Z, -stroke_spread * sign)
                .mul(Quat::from_axis_angle(Vec3::X, stroke_x));
            local_rots[rua] = q_act.mul(q_swim.mul(q_down.mul(local_rots[rua]))).normalize();
            let elbow = (0.35 + 0.30 * swim_t.sin().max(0.0)).max(swing_bend);
            apply_elbow_bend(hb.right_lower_arm, q_down, elbow, local_rots);
        } else if riding {
            let q_ride = Quat::from_axis_angle(Vec3::X, -0.45 * sign);
            local_rots[rua] = q_act.mul(q_ride.mul(q_down.mul(local_rots[rua]))).normalize();
            apply_elbow_bend(hb.right_lower_arm, q_down, 0.35_f32.max(swing_bend), local_rots);
        } else if treading_water {
            let q_tread = Quat::from_axis_angle(Vec3::Z, (-0.28 - tread_paddle * 0.35) * sign)
                .mul(Quat::from_axis_angle(Vec3::X, (-0.30 - tread_paddle) * sign));
            local_rots[rua] = q_act.mul(q_tread.mul(q_down.mul(local_rots[rua]))).normalize();
            apply_elbow_bend(hb.right_lower_arm, q_down, 0.25_f32.max(swing_bend), local_rots);
        } else {
            let q_walk = Quat::from_axis_angle(Vec3::X, arm_pitch * arm_swing_scale);
            local_rots[rua] = q_act.mul(q_walk.mul(q_down.mul(local_rots[rua]))).normalize();
            apply_elbow_bend(hb.right_lower_arm, q_down, swing_bend, local_rots);
        }
    }

    // Legs: riding, swimming, treading water, airborne tuck, or walk/crouch
    if riding {
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = Quat::from_axis_angle(Vec3::Y, 0.20)
                .mul(Quat::from_axis_angle(Vec3::X, -1.38 * sign))
                .mul(local_rots[lul])
                .normalize();
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = Quat::from_axis_angle(Vec3::Y, -0.20)
                .mul(Quat::from_axis_angle(Vec3::X, -1.38 * sign))
                .mul(local_rots[rul])
                .normalize();
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = local_rots[lll].mul(Quat::from_axis_angle(Vec3::X, 1.18 * sign));
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = local_rots[rll].mul(Quat::from_axis_angle(Vec3::X, 1.18 * sign));
        }
        if let Some(lf) = hb.left_foot {
            local_rots[lf] = local_rots[lf].mul(Quat::from_axis_angle(Vec3::X, 0.15 * sign));
        }
        if let Some(rf) = hb.right_foot {
            local_rots[rf] = local_rots[rf].mul(Quat::from_axis_angle(Vec3::X, 0.15 * sign));
        }
    } else if swimming {
        let kick_phase = pose.walk_position * 0.9 + (pose.time_sec as f32) * 7.5;
        let kick = kick_phase.sin() * 0.38;
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] =
                local_rots[lul].mul(Quat::from_axis_angle(Vec3::X, (0.15 + kick) * sign));
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] =
                local_rots[rul].mul(Quat::from_axis_angle(Vec3::X, (0.15 - kick) * sign));
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = local_rots[lll].mul(Quat::from_axis_angle(
                Vec3::X,
                (0.25 + (-kick).max(0.0) * 0.45) * sign,
            ));
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = local_rots[rll].mul(Quat::from_axis_angle(
                Vec3::X,
                (0.25 + kick.max(0.0) * 0.45) * sign,
            ));
        }
    } else if treading_water {
        let tread = (pose.time_sec as f32 * 5.0).sin() * 0.32;
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] =
                local_rots[lul].mul(Quat::from_axis_angle(Vec3::X, (-0.22 + tread) * sign));
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] =
                local_rots[rul].mul(Quat::from_axis_angle(Vec3::X, (-0.22 - tread) * sign));
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = local_rots[lll].mul(Quat::from_axis_angle(
                Vec3::X,
                (0.45 + (-tread).max(0.0) * 0.45) * sign,
            ));
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = local_rots[rll].mul(Quat::from_axis_angle(
                Vec3::X,
                (0.45 + tread.max(0.0) * 0.45) * sign,
            ));
        }
    } else if !pose.on_ground && !gliding {
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = local_rots[lul].mul(Quat::from_axis_angle(Vec3::X, -0.55 * sign));
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = local_rots[rul].mul(Quat::from_axis_angle(Vec3::X, 0.28 * sign));
        }
        if let Some(lll) = hb.left_lower_leg {
            local_rots[lll] = local_rots[lll].mul(Quat::from_axis_angle(Vec3::X, 0.95 * sign));
        }
        if let Some(rll) = hb.right_lower_leg {
            local_rots[rll] = local_rots[rll].mul(Quat::from_axis_angle(Vec3::X, 0.75 * sign));
        }
    } else {
        let crouch_thigh = if crouch_active { -0.52 * sign } else { 0.0 };
        let crouch_knee = if crouch_active { 1.00 } else { 0.0 };
        let crouch_foot = if crouch_active { -0.48 * sign } else { 0.0 };
        let stride_scale = if crouch_active { 0.65 } else { 1.0 };

        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = local_rots[lul]
                .mul(Quat::from_axis_angle(Vec3::X, crouch_thigh + leg_pitch * stride_scale));
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = local_rots[rul]
                .mul(Quat::from_axis_angle(Vec3::X, crouch_thigh - leg_pitch * stride_scale));
        }
        if let Some(lll) = hb.left_lower_leg {
            let left_knee = (crouch_knee
                + (walk_sin.max(0.0) * 0.85 + swing.max(0.0) * 0.45) * stride_scale)
                .min(1.55);
            local_rots[lll] = local_rots[lll].mul(Quat::from_axis_angle(Vec3::X, left_knee * sign));
        }
        if let Some(rll) = hb.right_lower_leg {
            let right_knee = (crouch_knee
                + ((-walk_sin).max(0.0) * 0.85 + (-swing).max(0.0) * 0.45) * stride_scale)
                .min(1.55);
            local_rots[rll] =
                local_rots[rll].mul(Quat::from_axis_angle(Vec3::X, right_knee * sign));
        }
        if crouch_active {
            if let Some(lf) = hb.left_foot {
                local_rots[lf] = local_rots[lf].mul(Quat::from_axis_angle(Vec3::X, crouch_foot));
            }
            if let Some(rf) = hb.right_foot {
                local_rots[rf] = local_rots[rf].mul(Quat::from_axis_angle(Vec3::X, crouch_foot));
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
}
