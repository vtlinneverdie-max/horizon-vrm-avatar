//! Stabilized fixed-timestep Verlet SpringBone solver with exact capsule colliders
//! and init-overlap exclusion (skirt, hair, bangs, earrings, ribbons).

use crate::math::{Mat4, Quat, Vec3};
use crate::vrm::{ColliderShape, VrmModel};

const FIXED_DT: f32 = 1.0 / 120.0;
const MAX_FRAME_DT: f32 = 0.05;
const MAX_SUBSTEPS: u32 = 4;

#[derive(Clone, Copy, Debug)]
pub struct SpringConfig {
    pub stiffness_scale: f32,
    pub drag_scale: f32,
    pub gravity_scale: f32,
}

impl Default for SpringConfig {
    fn default() -> Self {
        Self {
            stiffness_scale: 1.0,
            drag_scale: 1.0,
            gravity_scale: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum WorldCollider {
    Sphere { center: Vec3, radius: f32 },
    Capsule { head: Vec3, tail: Vec3, radius: f32 },
}

fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-8 {
        return a;
    }
    let t = (p - a).dot(ab) / len_sq;
    a + ab * t.clamp(0.0, 1.0)
}

fn collider_closest_point(p: Vec3, col: &WorldCollider) -> (Vec3, f32) {
    match *col {
        WorldCollider::Sphere { center, radius } => (center, radius),
        WorldCollider::Capsule { head, tail, radius } => {
            (closest_point_on_segment(p, head, tail), radius)
        }
    }
}

fn approx_uniform_scale(mat: Mat4) -> f32 {
    let sx = mat.transform_dir(Vec3::X).length();
    let sy = mat.transform_dir(Vec3::Y).length();
    let sz = mat.transform_dir(Vec3::Z).length();
    ((sx + sy + sz) / 3.0).max(0.01)
}

fn clamp_dir_angle(dir: Vec3, rest_dir: Vec3, max_angle: f32) -> Vec3 {
    let d = dir.normalize_or_zero();
    let r = rest_dir.normalize_or_zero();
    if d.length_sq() < 1e-6 || r.length_sq() < 1e-6 {
        return r;
    }
    let dot = d.dot(r).clamp(-1.0, 1.0);
    let min_cos = max_angle.cos();
    if dot >= min_cos {
        return d;
    }
    let angle = dot.acos();
    let axis = r.cross(d);
    let axis = if axis.length_sq() > 1e-8 {
        axis.normalize_or_zero()
    } else {
        let mut ortho = Vec3::X.cross(r);
        if ortho.length_sq() < 1e-6 {
            ortho = Vec3::Z.cross(r);
        }
        ortho.normalize_or_zero()
    };
    let clamped_angle = angle.min(max_angle);
    Quat::from_axis_angle(axis, clamped_angle)
        .rotate_vec3(r)
        .normalize_or_zero()
}

fn max_swing_angle_for_bone(bone_length: f32) -> f32 {
    if bone_length < 0.08 {
        let t = ((bone_length - 0.02) / 0.06).clamp(0.0, 1.0);
        0.45 + t * (0.65 - 0.45)
    } else {
        1.13
    }
}

#[derive(Clone, Debug)]
struct JointRuntime {
    prev_tail: Vec3,
    curr_tail: Vec3,
    bone_axis: Vec3,
    bone_length: f32,
    ignored_colliders: Vec<bool>,
    initialized: bool,
}

impl Default for JointRuntime {
    fn default() -> Self {
        Self {
            prev_tail: Vec3::ZERO,
            curr_tail: Vec3::ZERO,
            bone_axis: Vec3::new(0.0, -1.0, 0.0),
            bone_length: 0.07,
            ignored_colliders: Vec::new(),
            initialized: false,
        }
    }
}

#[derive(Default)]
pub struct SpringBoneState {
    chains: Vec<Vec<JointRuntime>>,
    last_origin: Vec3,
    has_origin: bool,
    accumulator: f32,
}

impl SpringBoneState {
    pub fn reset(&mut self) {
        self.chains.clear();
        self.has_origin = false;
        self.accumulator = 0.0;
    }

    /// Advances all SpringBone chains using a 120 Hz fixed-timestep accumulator and writes
    /// interpolated local rotations into `local_rots`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        model: &VrmModel,
        char_origin: Vec3,
        root_rot: Quat,
        dt_sec: f32,
        config: SpringConfig,
        local_trans: &[Vec3],
        local_rots: &mut [Quat],
        world_mats: &mut [Mat4],
    ) {
        let root_mat = Mat4::from_trs(char_origin, root_rot, Vec3::new(1.0, 1.0, 1.0));

        // Guard against teleports (> 3m jump in a single frame resets spring velocity).
        let teleported = self.has_origin && (char_origin - self.last_origin).length_sq() > 9.0;
        let is_hitch = !dt_sec.is_finite() || dt_sec > 0.1;
        self.last_origin = char_origin;
        self.has_origin = true;

        if self.chains.len() != model.spring_chains.len() {
            self.chains = model
                .spring_chains
                .iter()
                .map(|c| vec![JointRuntime::default(); c.joints.len()])
                .collect();
        }

        // Precompute collider world positions & scaled radii (supports exact capsules).
        let world_colliders: Vec<WorldCollider> = model
            .spring_colliders
            .iter()
            .map(|col| {
                let node_world = root_mat.mul(
                    world_mats
                        .get(col.node)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY),
                );
                let scale = approx_uniform_scale(node_world);
                match col.shape {
                    ColliderShape::Sphere { offset, radius } => WorldCollider::Sphere {
                        center: node_world.transform_point(offset),
                        radius: radius * scale,
                    },
                    ColliderShape::Capsule {
                        offset,
                        tail,
                        radius,
                    } => WorldCollider::Capsule {
                        head: node_world.transform_point(offset),
                        tail: node_world.transform_point(tail),
                        radius: radius * scale,
                    },
                }
            })
            .collect();

        // Initialize uninitialized/teleported joints and exclude colliders already overlapping in rest pose.
        for (c_idx, chain) in model.spring_chains.iter().enumerate() {
            let states = &mut self.chains[c_idx];
            for (j_idx, joint) in chain.joints.iter().enumerate() {
                let node_idx = joint.node;
                if node_idx >= model.nodes.len() {
                    continue;
                }
                let state = &mut states[j_idx];
                if !state.initialized || teleported {
                    let parent_idx = model.nodes[node_idx].parent;
                    let parent_world = parent_idx
                        .and_then(|p| world_mats.get(p).copied())
                        .unwrap_or(Mat4::IDENTITY);
                    let node_world_char = parent_world.mul(Mat4::from_trs(
                        local_trans[node_idx],
                        local_rots[node_idx],
                        model.nodes[node_idx].rest_scale,
                    ));
                    let node_world = root_mat.mul(node_world_char);
                    let head_pos = node_world.translation();
                    let node_world_scale = approx_uniform_scale(node_world);

                    let (axis, len) = if let Some(&child) = model.nodes[node_idx].children.first() {
                        let ct = model.nodes[child].rest_translation;
                        let l = ct.length();
                        if l > 1e-4 {
                            (ct * (1.0 / l), l)
                        } else {
                            let nt = model.nodes[node_idx].rest_translation;
                            let nl = nt.length();
                            let a = if nl > 1e-4 {
                                nt * (1.0 / nl)
                            } else {
                                Vec3::new(0.0, -1.0, 0.0)
                            };
                            (a, 0.07)
                        }
                    } else {
                        let nt = model.nodes[node_idx].rest_translation;
                        let nl = nt.length();
                        let a = if nl > 1e-4 {
                            nt * (1.0 / nl)
                        } else {
                            Vec3::new(0.0, -1.0, 0.0)
                        };
                        (a, 0.07)
                    };

                    state.bone_axis = axis;
                    state.bone_length = len;
                    let parent_world_rot = root_rot.mul(parent_world.rotation_quat()).normalize();
                    let rest_world_dir = parent_world_rot
                        .mul(model.nodes[node_idx].rest_rotation)
                        .rotate_vec3(state.bone_axis)
                        .normalize_or_zero();
                    let effective_len = state.bone_length * node_world_scale;
                    let init_tail = head_pos + rest_world_dir * effective_len;
                    state.prev_tail = init_tail;
                    state.curr_tail = init_tail;
                    state.ignored_colliders = chain
                        .collider_indices
                        .iter()
                        .map(|&col_idx| {
                            if let Some(col) = world_colliders.get(col_idx) {
                                let (c_tail, col_r) = collider_closest_point(init_tail, col);
                                let (c_head, _) = collider_closest_point(head_pos, col);
                                let thresh = col_r + joint.hit_radius + 0.005;
                                (init_tail - c_tail).length() < thresh
                                    || (head_pos - c_head).length() < thresh
                            } else {
                                false
                            }
                        })
                        .collect();
                    state.initialized = true;
                } else if is_hitch {
                    // Decay velocity cleanly on hitch frames to prevent energy spikes.
                    state.prev_tail = state.prev_tail + (state.curr_tail - state.prev_tail) * 0.65;
                }
            }
        }

        let frame_dt = if dt_sec.is_finite() {
            dt_sec.clamp(0.0, MAX_FRAME_DT)
        } else {
            FIXED_DT
        };
        if teleported || is_hitch {
            self.accumulator = 0.0;
        } else {
            self.accumulator =
                (self.accumulator + frame_dt).min(FIXED_DT * (MAX_SUBSTEPS as f32 + 0.5));
        }

        let s = FIXED_DT * 60.0;
        let s2 = s * s;
        let mut steps = 0u32;

        while self.accumulator >= FIXED_DT && steps < MAX_SUBSTEPS {
            self.accumulator -= FIXED_DT;
            steps += 1;

            for (c_idx, chain) in model.spring_chains.iter().enumerate() {
                let states = &mut self.chains[c_idx];
                for (j_idx, joint) in chain.joints.iter().enumerate() {
                    let node_idx = joint.node;
                    if node_idx >= model.nodes.len() {
                        continue;
                    }
                    let state = &mut states[j_idx];
                    let parent_idx = model.nodes[node_idx].parent;
                    let parent_world = parent_idx
                        .and_then(|p| world_mats.get(p).copied())
                        .unwrap_or(Mat4::IDENTITY);
                    let node_world_char = parent_world.mul(Mat4::from_trs(
                        local_trans[node_idx],
                        local_rots[node_idx],
                        model.nodes[node_idx].rest_scale,
                    ));
                    let node_world = root_mat.mul(node_world_char);
                    let head_pos = node_world.translation();
                    let node_world_scale = approx_uniform_scale(node_world);
                    let effective_len = state.bone_length * node_world_scale;

                    let parent_world_rot = root_rot.mul(parent_world.rotation_quat()).normalize();
                    let rest_world_dir = parent_world_rot
                        .mul(model.nodes[node_idx].rest_rotation)
                        .rotate_vec3(state.bone_axis)
                        .normalize_or_zero();
                    let rest_tail = head_pos + rest_world_dir * effective_len;

                    // Damping floor scaled cleanly from 60 Hz reference to 120 Hz substep.
                    let short_t = ((0.08 - state.bone_length) / 0.06).clamp(0.0, 1.0);
                    let min_drag = if state.bone_length < 0.08 {
                        0.25 + short_t * 0.35
                    } else {
                        0.18
                    };
                    let eff_drag_60 =
                        (joint.drag_force.max(min_drag) * config.drag_scale).clamp(0.05, 0.98);
                    let retention = (1.0 - eff_drag_60).powf(s);

                    // Velocity clamp to prevent overshoot on sudden motion.
                    let mut inertia = (state.curr_tail - state.prev_tail) * retention;
                    let max_inertia = effective_len * 0.35;
                    let inertia_len = inertia.length();
                    if inertia_len > max_inertia && inertia_len > 1e-6 {
                        inertia = inertia * (max_inertia / inertia_len);
                    }

                    // Length-invariant stiffness and gravity forces.
                    let k_ang_60 = (joint.stiffness * config.stiffness_scale * 0.12).clamp(0.0, 0.45);
                    let stiffness_force = (rest_tail - state.curr_tail) * (k_ang_60 * s2);
                    let gravity_force = joint.gravity_dir
                        * (joint.gravity_power * config.gravity_scale * 0.08 * effective_len * s2);
                    let mut next_tail = state.curr_tail + inertia + stiffness_force + gravity_force;

                    // Length constraint + max angular deflection clamp.
                    let max_angle = max_swing_angle_for_bone(state.bone_length);
                    let raw_dir = (next_tail - head_pos).normalize_or_zero();
                    let dir = if raw_dir.length_sq() > 1e-6 {
                        raw_dir
                    } else {
                        rest_world_dir
                    };
                    let dir = clamp_dir_angle(dir, rest_world_dir, max_angle);
                    next_tail = head_pos + dir * effective_len;

                    // Collider push-out (skipping colliders that overlapped at rest init).
                    let mut collided = false;
                    for (ci, &col_idx) in chain.collider_indices.iter().enumerate() {
                        if state.ignored_colliders.get(ci).copied().unwrap_or(false) {
                            continue;
                        }
                        if let Some(col) = world_colliders.get(col_idx) {
                            let (col_pos, col_r) = collider_closest_point(next_tail, col);
                            let min_dist = col_r + joint.hit_radius;
                            let diff = next_tail - col_pos;
                            let dist = diff.length();
                            if dist < min_dist {
                                let push_dir = if dist > 1e-5 {
                                    diff * (1.0 / dist)
                                } else {
                                    rest_world_dir
                                };
                                let pushed = col_pos + push_dir * min_dist;
                                let re_dir = (pushed - head_pos).normalize_or_zero();
                                if re_dir.length_sq() > 1e-6 {
                                    let clamped =
                                        clamp_dir_angle(re_dir, rest_world_dir, max_angle);
                                    next_tail = head_pos + clamped * effective_len;
                                    collided = true;
                                }
                            }
                        }
                    }

                    // Commit state with inelastic bounce damping on contact.
                    if next_tail.is_finite() {
                        let mut new_prev = state.curr_tail;
                        if collided {
                            new_prev = new_prev + (next_tail - new_prev) * 0.4;
                        }
                        state.prev_tail = new_prev;
                        state.curr_tail = next_tail;
                    }

                    // Apply rotation immediately so child joints follow within the same substep.
                    let target_world_dir = (state.curr_tail - head_pos).normalize_or_zero();
                    let delta_world = Quat::from_rotation_arc(rest_world_dir, target_world_dir);
                    let final_world_rot = delta_world
                        .mul(parent_world_rot.mul(model.nodes[node_idx].rest_rotation))
                        .normalize();
                    local_rots[node_idx] = parent_world_rot
                        .conjugate()
                        .mul(final_world_rot)
                        .normalize();

                    world_mats[node_idx] = parent_world.mul(Mat4::from_trs(
                        local_trans[node_idx],
                        local_rots[node_idx],
                        model.nodes[node_idx].rest_scale,
                    ));
                }
            }
        }

        // Always apply interpolated pose (critical when 0 substeps run on >120 FPS frames).
        let alpha = (self.accumulator / FIXED_DT).clamp(0.0, 1.0);
        for (c_idx, chain) in model.spring_chains.iter().enumerate() {
            let states = &self.chains[c_idx];
            for (j_idx, joint) in chain.joints.iter().enumerate() {
                let node_idx = joint.node;
                if node_idx >= model.nodes.len() {
                    continue;
                }
                let state = &states[j_idx];
                let parent_idx = model.nodes[node_idx].parent;
                let parent_world = parent_idx
                    .and_then(|p| world_mats.get(p).copied())
                    .unwrap_or(Mat4::IDENTITY);
                let node_world_char = parent_world.mul(Mat4::from_trs(
                    local_trans[node_idx],
                    local_rots[node_idx],
                    model.nodes[node_idx].rest_scale,
                ));
                let node_world = root_mat.mul(node_world_char);
                let head_pos = node_world.translation();

                let parent_world_rot = root_rot.mul(parent_world.rotation_quat()).normalize();
                let rest_world_dir = parent_world_rot
                    .mul(model.nodes[node_idx].rest_rotation)
                    .rotate_vec3(state.bone_axis)
                    .normalize_or_zero();

                let interp_tail = state.prev_tail + (state.curr_tail - state.prev_tail) * alpha;
                let raw_dir = (interp_tail - head_pos).normalize_or_zero();
                let dir = if raw_dir.length_sq() > 1e-6 {
                    raw_dir
                } else {
                    rest_world_dir
                };
                let max_angle = max_swing_angle_for_bone(state.bone_length);
                let dir = clamp_dir_angle(dir, rest_world_dir, max_angle);

                let delta_world = Quat::from_rotation_arc(rest_world_dir, dir);
                let final_world_rot = delta_world
                    .mul(parent_world_rot.mul(model.nodes[node_idx].rest_rotation))
                    .normalize();
                local_rots[node_idx] = parent_world_rot
                    .conjugate()
                    .mul(final_world_rot)
                    .normalize();

                world_mats[node_idx] = parent_world.mul(Mat4::from_trs(
                    local_trans[node_idx],
                    local_rots[node_idx],
                    model.nodes[node_idx].rest_scale,
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vrm::{
        AlphaMode, HumanoidBones, SpringChain, SpringCollider, SpringJoint, VrmMaterial, VrmModel,
        VrmNode, VrmTexture, VrmVersion, build_procedural_test_avatar,
    };

    fn compute_fk(
        model: &VrmModel,
        local_trans: &[Vec3],
        local_rots: &[Quat],
        world_mats: &mut [Mat4],
    ) {
        for &idx in &model.topo_order {
            let local = Mat4::from_trs(
                local_trans[idx],
                local_rots[idx],
                model.nodes[idx].rest_scale,
            );
            world_mats[idx] = match model.nodes[idx].parent {
                Some(p) => world_mats[p].mul(local),
                None => local,
            };
        }
    }

    #[test]
    fn spring_bone_stays_finite_under_motion() {
        let model = build_procedural_test_avatar();
        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();

        compute_fk(&model, &local_trans, &local_rots, &mut world_mats);

        for frame in 0..30 {
            let x = frame as f32 * 0.12;
            springs.step(
                &model,
                Vec3::new(x, 64.0, 0.0),
                Quat::IDENTITY,
                1.0 / 60.0,
                SpringConfig::default(),
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
        }
        for q in &local_rots {
            assert!(q.length_sq().is_finite());
        }
    }

    #[test]
    fn short_bone_with_overlapping_collider_stays_calm() {
        let nodes = vec![
            VrmNode {
                name: "head".to_owned(),
                parent: None,
                children: vec![1],
                rest_translation: Vec3::new(0.0, 1.5, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
            VrmNode {
                name: "bang_root".to_owned(),
                parent: Some(0),
                children: vec![2],
                rest_translation: Vec3::new(0.0, 0.05, 0.05),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
            VrmNode {
                name: "bang_tip".to_owned(),
                parent: Some(1),
                children: Vec::new(),
                rest_translation: Vec3::new(0.0, -0.03, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
        ];
        let model = VrmModel {
            name: "short_bang_test".to_owned(),
            version: VrmVersion::Vrm1,
            nodes,
            topo_order: vec![0, 1, 2],
            skins: Vec::new(),
            meshes: Vec::new(),
            materials: vec![VrmMaterial {
                alpha_mode: AlphaMode::Opaque,
                ..Default::default()
            }],
            textures: vec![VrmTexture::white_1x1()],
            humanoid: HumanoidBones::default(),
            spring_colliders: vec![SpringCollider {
                node: 0,
                shape: ColliderShape::Sphere {
                    offset: Vec3::new(0.0, 0.04, 0.02),
                    radius: 0.12,
                },
            }],
            spring_chains: vec![SpringChain {
                name: "bangs".to_owned(),
                joints: vec![SpringJoint {
                    node: 1,
                    stiffness: 1.8,
                    gravity_power: 0.1,
                    gravity_dir: Vec3::new(0.0, -1.0, 0.0),
                    drag_force: 0.0,
                    hit_radius: 0.02,
                }],
                collider_indices: vec![0],
                center_node: None,
            }],
            height_meters: 1.6,
            min_y: 0.0,
        };

        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();
        compute_fk(&model, &local_trans, &local_rots, &mut world_mats);

        let mut prev_dir = Vec3::new(0.0, -1.0, 0.0);
        let mut max_step_angle = 0.0f32;
        for frame in 0..120 {
            let dt = if frame == 40 { 0.25 } else { 1.0 / 240.0 };
            springs.step(
                &model,
                Vec3::ZERO,
                Quat::IDENTITY,
                dt,
                SpringConfig::default(),
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
            let cur_dir = local_rots[1]
                .rotate_vec3(Vec3::new(0.0, -1.0, 0.0))
                .normalize_or_zero();
            let angle = prev_dir.dot(cur_dir).clamp(-1.0, 1.0).acos();
            if frame > 0 {
                max_step_angle = max_step_angle.max(angle);
            }
            let total_dev = Vec3::new(0.0, -1.0, 0.0)
                .dot(cur_dir)
                .clamp(-1.0, 1.0)
                .acos();
            assert!(
                total_dev < 0.55,
                "short bang bone deflected too far: {total_dev}"
            );
            prev_dir = cur_dir;
        }
        assert!(
            max_step_angle < 0.05,
            "short bang bone oscillated sharply: {max_step_angle}"
        );
    }

    #[test]
    fn capsule_collider_pushes_out_using_segment_distance() {
        let col = WorldCollider::Capsule {
            head: Vec3::new(0.0, 0.0, 0.0),
            tail: Vec3::new(0.0, 1.0, 0.0),
            radius: 0.1,
        };
        let (pt, r) = collider_closest_point(Vec3::new(0.05, 0.25, 0.0), &col);
        assert!((r - 0.1).abs() < 1e-6);
        assert!((pt.x - 0.0).abs() < 1e-6);
        assert!((pt.y - 0.25).abs() < 1e-6);
        assert!((pt.z - 0.0).abs() < 1e-6);

        let (pt_end, _) = collider_closest_point(Vec3::new(0.0, 1.5, 0.0), &col);
        assert!((pt_end.y - 1.0).abs() < 1e-6);
    }
}
