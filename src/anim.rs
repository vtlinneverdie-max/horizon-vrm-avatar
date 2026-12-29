//! Procedural humanoid pose evaluation mapping Minecraft player state to VRM bones.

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
    pub crouching: bool,
    pub gliding: bool,
    pub on_ground: bool,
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
            crouching: false,
            gliding: false,
            on_ground: false,
            time_sec: 0.0,
            dt_sec: 0.0,
            physics_enabled: false,
            head_scale: 1.0,
            spring_config: SpringConfig::default(),
        }
    }
}

/// Evaluates node local transforms, world matrices, SpringBone physics, and returns
/// the GPU skinning palette (`joint_world * inverse_bind`) for `skin_index = 0`.
pub fn evaluate_avatar(
    model: &VrmModel,
    pose: &PoseInput,
    springs: &mut SpringBoneState,
    world_mats: &mut Vec<Mat4>,
    local_rots: &mut Vec<Quat>,
    local_trans: &mut Vec<Vec3>,
) -> Vec<[f32; 16]> {
    let n = model.nodes.len();
    world_mats.resize(n, Mat4::IDENTITY);
    local_rots.resize(n, Quat::IDENTITY);
    local_trans.resize(n, Vec3::ZERO);

    for (i, node) in model.nodes.iter().enumerate() {
        local_rots[i] = node.rest_rotation;
        local_trans[i] = node.rest_translation;
    }

    // Minecraft yaw=0 faces +Z. VRM 1.0 faces +Z; VRM 0.x faces -Z (needs 180 deg turn).
    let facing_offset = match model.version {
        VrmVersion::Vrm0 => std::f32::consts::PI,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 0.0,
    };
    let sign = match model.version {
        VrmVersion::Vrm0 => -1.0,
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => 1.0,
    };
    let root_yaw = (-pose.body_yaw_deg).to_radians() + facing_offset;
    let root_rot = Quat::from_axis_angle(Vec3::Y, root_yaw);

    // Subtle idle breathing & walk swing
    let speed = pose.walk_speed.clamp(0.0, 1.5);
    let swing = (pose.walk_position * 0.6662).cos() * speed;
    let breath = (pose.time_sec as f32 * 2.1).sin() * 0.015;
    let leg_pitch = swing * 0.85 * sign;
    let arm_pitch = swing * 0.70 * sign;

    let hb = model.humanoid;

    if let Some(hips) = hb.hips {
        if pose.crouching {
            local_trans[hips].y -= 0.14;
            local_rots[hips] = local_rots[hips].mul(Quat::from_axis_angle(Vec3::X, 0.25 * sign));
        }
        if pose.gliding {
            local_rots[hips] = local_rots[hips].mul(Quat::from_axis_angle(Vec3::X, 1.25 * sign));
        }
    }
    if let Some(spine) = hb.spine {
        local_rots[spine] = local_rots[spine].mul(Quat::from_axis_angle(Vec3::X, breath * sign));
    }
    if let Some(head) = hb.head {
        let hy = (-pose.head_yaw_rel_deg).to_radians().clamp(-1.2, 1.2);
        let hp = pose.head_pitch_deg.to_radians().clamp(-1.1, 1.1) * sign;
        local_rots[head] = local_rots[head].mul(Quat::from_euler_yxz(hy, hp, 0.0));
    }

    // Detect horizontal T-pose arms in rest space and lower them naturally to the sides.
    // Checking |d.x| > len * 0.75 is invariant to X-axis pitch (e.g. crouching/elytra glide).
    compute_world_matrices(
        model,
        local_trans,
        local_rots,
        hb.head,
        pose.head_scale,
        world_mats,
    );
    let arm_swing_scale = if pose.gliding { 0.0 } else { 1.0 };
    if let Some(lua) = hb.left_upper_arm {
        let lower_z = hb
            .left_lower_arm
            .map(|lla| {
                let d = world_mats[lla].translation() - world_mats[lua].translation();
                let len = d.length();
                if len > 1e-4 && d.x.abs() > len * 0.75 {
                    if d.x < 0.0 { 1.22 } else { -1.22 }
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let q_down = Quat::from_axis_angle(Vec3::Z, lower_z);
        let q_swing = Quat::from_axis_angle(Vec3::X, -arm_pitch * arm_swing_scale);
        local_rots[lua] = q_swing.mul(q_down.mul(local_rots[lua])).normalize();
    }
    if let Some(rua) = hb.right_upper_arm {
        let lower_z = hb
            .right_lower_arm
            .map(|rla| {
                let d = world_mats[rla].translation() - world_mats[rua].translation();
                let len = d.length();
                if len > 1e-4 && d.x.abs() > len * 0.75 {
                    if d.x < 0.0 { 1.22 } else { -1.22 }
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let q_down = Quat::from_axis_angle(Vec3::Z, lower_z);
        let q_swing = Quat::from_axis_angle(Vec3::X, arm_pitch * arm_swing_scale);
        local_rots[rua] = q_swing.mul(q_down.mul(local_rots[rua])).normalize();
    }

    // Legs walk swing & airborne tuck
    if !pose.on_ground && !pose.gliding {
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = local_rots[lul].mul(Quat::from_axis_angle(Vec3::X, 0.22 * sign));
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = local_rots[rul].mul(Quat::from_axis_angle(Vec3::X, -0.18 * sign));
        }
    } else {
        if let Some(lul) = hb.left_upper_leg {
            local_rots[lul] = local_rots[lul].mul(Quat::from_axis_angle(Vec3::X, leg_pitch));
        }
        if let Some(rul) = hb.right_upper_leg {
            local_rots[rul] = local_rots[rul].mul(Quat::from_axis_angle(Vec3::X, -leg_pitch));
        }
        if let Some(lll) = hb.left_lower_leg {
            let knee = (-leg_pitch).max(0.0) * 0.65;
            local_rots[lll] = local_rots[lll].mul(Quat::from_axis_angle(Vec3::X, -knee * sign));
        }
        if let Some(rll) = hb.right_lower_leg {
            let knee = leg_pitch.max(0.0) * 0.65;
            local_rots[rll] = local_rots[rll].mul(Quat::from_axis_angle(Vec3::X, -knee * sign));
        }
    }

    // Forward kinematics pass (character space)
    compute_world_matrices(
        model,
        local_trans,
        local_rots,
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

fn compute_world_matrices(
    model: &VrmModel,
    local_trans: &[Vec3],
    local_rots: &[Quat],
    head_node: Option<usize>,
    head_scale: f32,
    world_mats: &mut [Mat4],
) {
    let apply_head = (head_scale - 1.0).abs() > 1e-4;
    for &idx in &model.topo_order {
        let scale = if apply_head && head_node == Some(idx) {
            model.nodes[idx].rest_scale * head_scale
        } else {
            model.nodes[idx].rest_scale
        };
        let local = Mat4::from_trs(local_trans[idx], local_rots[idx], scale);
        world_mats[idx] = match model.nodes[idx].parent {
            Some(p) if p < world_mats.len() => world_mats[p].mul(local),
            _ => local,
        };
    }
}
