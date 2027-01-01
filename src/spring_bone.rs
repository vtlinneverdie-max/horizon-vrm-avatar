//! Stabilized fixed-timestep Verlet SpringBone solver with exact capsule colliders
//! and init-overlap exclusion (skirt, hair, bangs, earrings, ribbons).

use crate::math::{Mat4, Quat, Vec3};
use crate::vrm::{ColliderShape, SpringChain, SpringCollider, VrmModel};

const FIXED_DT: f32 = 1.0 / 120.0;
const MAX_FRAME_DT: f32 = 0.05;
const MAX_SUBSTEPS: u32 = 4;

#[derive(Clone, Copy, Debug)]
pub struct SpringConfig {
    pub stiffness_scale: f32,
    pub drag_scale: f32,
    pub gravity_scale: f32,
    pub wind_scale: f32,
}

impl Default for SpringConfig {
    fn default() -> Self {
        Self {
            stiffness_scale: 1.0,
            drag_scale: 1.0,
            gravity_scale: 1.0,
            wind_scale: 1.0,
        }
    }
}

fn compute_rest_world_mats(model: &VrmModel) -> Vec<Mat4> {
    let mut world = vec![Mat4::IDENTITY; model.nodes.len()];
    for &idx in &model.topo_order {
        if idx >= model.nodes.len() {
            continue;
        }
        let local = model.nodes[idx].rest_local_matrix();
        world[idx] = match model.nodes[idx].parent {
            Some(p) if p < world.len() => world[p].mul(local),
            _ => local,
        };
    }
    world
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BodyColliderZone {
    Leg,
    Torso,
    Arm,
}

fn model_has_colliders_on(model: &VrmModel, nodes: &[Option<usize>]) -> bool {
    model
        .spring_colliders
        .iter()
        .any(|col| nodes.contains(&Some(col.node)))
}

fn build_bone_capsule(
    model: &VrmModel,
    rest_world: &[Mat4],
    start_node: usize,
    end_node_opt: Option<usize>,
    fallback_dir: Option<Vec3>,
    start_frac: f32,
    end_frac: f32,
    radius_ratio: f32,
    min_r: f32,
    max_r: f32,
) -> Option<SpringCollider> {
    if start_node >= model.nodes.len() {
        return None;
    }
    let node_scale = approx_uniform_scale(rest_world[start_node]);
    let mut d = if let Some(end_node) = end_node_opt
        && end_node < model.nodes.len()
    {
        if model.nodes[end_node].parent == Some(start_node) {
            model.nodes[end_node].rest_translation
        } else {
            rest_world[start_node]
                .inverse_trs()
                .transform_point(rest_world[end_node].translation())
        }
    } else {
        Vec3::ZERO
    };
    if !d.is_finite() || d.length() * node_scale < 0.05 {
        d = fallback_dir? * (1.0 / node_scale);
    }
    let world_len = (d.length() * node_scale).clamp(0.12, 0.75);
    let offset = d * start_frac;
    let tail = d * end_frac;
    let world_radius = (world_len * radius_ratio).clamp(min_r, max_r);
    let radius = world_radius / node_scale;
    Some(SpringCollider {
        node: start_node,
        shape: ColliderShape::Capsule {
            offset,
            tail,
            radius,
        },
    })
}

fn auto_body_colliders_with_zones(model: &VrmModel) -> Vec<(SpringCollider, BodyColliderZone)> {
    let hb = model.humanoid;
    let rest_world = compute_rest_world_mats(model);
    let mut out = Vec::with_capacity(7);

    // 1. Left & right thighs (offset 14% below hip joint so they never overlap pelvis/skirt waist)
    if !model_has_colliders_on(model, &[hb.left_upper_leg, hb.right_upper_leg]) {
        let fallback = Vec3::new(0.0, -(model.height_meters * 0.24).clamp(0.25, 0.55), 0.0);
        for (upper_opt, lower_opt) in [
            (hb.left_upper_leg, hb.left_lower_leg),
            (hb.right_upper_leg, hb.right_lower_leg),
        ] {
            if let Some(upper) = upper_opt
                && let Some(col) = build_bone_capsule(
                    model,
                    &rest_world,
                    upper,
                    lower_opt,
                    Some(fallback),
                    0.14,
                    0.96,
                    0.145,
                    0.042,
                    0.078,
                )
            {
                out.push((col, BodyColliderZone::Leg));
            }
        }
    }

    // 2. Left & right calves (lower_leg -> foot)
    if !model_has_colliders_on(model, &[hb.left_lower_leg, hb.right_lower_leg]) {
        let fallback = Vec3::new(0.0, -(model.height_meters * 0.22).clamp(0.22, 0.50), 0.0);
        for (lower_opt, foot_opt) in [
            (hb.left_lower_leg, hb.left_foot),
            (hb.right_lower_leg, hb.right_foot),
        ] {
            if let Some(lower) = lower_opt
                && let Some(col) = build_bone_capsule(
                    model,
                    &rest_world,
                    lower,
                    foot_opt,
                    Some(fallback),
                    0.06,
                    1.0,
                    0.115,
                    0.032,
                    0.060,
                )
            {
                out.push((col, BodyColliderZone::Leg));
            }
        }
    }

    // 3. Upper torso (spine/chest -> upper_chest/neck) for long hair & capes only (never skirts!)
    if !model_has_colliders_on(model, &[hb.spine, hb.chest, hb.upper_chest])
        && let Some(torso_base) = hb.spine.or(hb.chest).or(hb.upper_chest)
    {
        let top = if Some(torso_base) == hb.spine {
            hb.upper_chest.or(hb.chest).or(hb.neck)
        } else {
            hb.neck.or(hb.head)
        };
        let fallback = Vec3::new(0.0, (model.height_meters * 0.20).clamp(0.18, 0.42), 0.0);
        if let Some(col) = build_bone_capsule(
            model,
            &rest_world,
            torso_base,
            top,
            Some(fallback),
            0.05,
            0.90,
            0.24,
            0.075,
            0.11,
        ) {
            out.push((col, BodyColliderZone::Torso));
        }
    }

    // 4. Left & right upper arms (upper_arm -> lower_arm)
    if !model_has_colliders_on(model, &[hb.left_upper_arm, hb.right_upper_arm]) {
        for (upper_opt, lower_opt) in [
            (hb.left_upper_arm, hb.left_lower_arm),
            (hb.right_upper_arm, hb.right_lower_arm),
        ] {
            if let Some(upper) = upper_opt
                && let Some(col) = build_bone_capsule(
                    model,
                    &rest_world,
                    upper,
                    lower_opt,
                    None,
                    0.10,
                    0.92,
                    0.15,
                    0.036,
                    0.068,
                )
            {
                out.push((col, BodyColliderZone::Arm));
            }
        }
    }

    out
}

/// Generates missing full-body capsule colliders (thighs, calves, torso, upper arms)
/// from Humanoid bones so skirts, coats, and long hair do not clip through limbs or back.
pub fn auto_body_colliders(model: &VrmModel) -> Vec<SpringCollider> {
    auto_body_colliders_with_zones(model)
        .into_iter()
        .map(|(col, _)| col)
        .collect()
}

fn is_bust_name(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("bust") || lower.contains("breast") || lower.contains("boob")
}

fn is_bangs_name(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("bang")
        || lower.contains("maegami")
        || lower.contains("front_hair")
        || lower.contains("fronthair")
        || s.contains("前髪")
        || s.contains("刘海")
        || s.contains("瀏海")
}

fn is_ribbon_or_tail_name(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("ribbon") || lower.contains("tail")
}

fn is_cape_or_scarf_name(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("cape")
        || lower.contains("scarf")
        || lower.contains("cloak")
        || lower.contains("mantle")
}

fn is_skirt_cloth_name(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("skirt")
        || lower.contains("coat")
        || lower.contains("dress")
        || lower.contains("cloth")
        || lower.contains("hem")
        || lower.contains("apron")
}

fn is_lower_cloth_name(s: &str) -> bool {
    is_skirt_cloth_name(s) || is_ribbon_or_tail_name(s) || is_cape_or_scarf_name(s)
}

fn chain_is_short_bangs(
    model: &VrmModel,
    chain: &SpringChain,
    rest_world: &[Mat4],
    head_y: f32,
) -> bool {
    if is_bangs_name(&chain.name)
        || chain.joints.iter().any(|j| {
            model
                .nodes
                .get(j.node)
                .is_some_and(|n| is_bangs_name(&n.name))
        })
    {
        return true;
    }
    let min_joint_y = chain
        .joints
        .iter()
        .filter_map(|j| rest_world.get(j.node).map(|m| m.translation().y))
        .fold(f32::INFINITY, f32::min);
    // Very short chains staying entirely at or above head/chin level (bangs, ahoge, earrings)
    chain.joints.len() <= 2 && min_joint_y >= head_y - 0.10
}

fn chain_accepts_auto_zone(
    model: &VrmModel,
    chain: &SpringChain,
    zone: BodyColliderZone,
    is_partial_static: bool,
    rest_world: &[Mat4],
    hips_y: f32,
    chest_y: f32,
    head_y: f32,
) -> bool {
    if is_bust_name(&chain.name) {
        return false;
    }
    if !chain.joints.is_empty()
        && chain.joints.iter().all(|j| {
            model
                .nodes
                .get(j.node)
                .is_some_and(|n| is_bust_name(&n.name))
        })
    {
        return false;
    }
    if chain_is_short_bangs(model, chain, rest_world, head_y) {
        return false;
    }

    let is_lower_cloth = is_lower_cloth_name(&chain.name)
        || chain.joints.iter().any(|j| {
            model
                .nodes
                .get(j.node)
                .is_some_and(|n| is_lower_cloth_name(&n.name))
        });
    let is_skirt_cloth = is_skirt_cloth_name(&chain.name)
        || chain.joints.iter().any(|j| {
            model
                .nodes
                .get(j.node)
                .is_some_and(|n| is_skirt_cloth_name(&n.name))
        });
    let is_ribbon_or_tail = is_ribbon_or_tail_name(&chain.name)
        || chain.joints.iter().any(|j| {
            model
                .nodes
                .get(j.node)
                .is_some_and(|n| is_ribbon_or_tail_name(&n.name))
        });
    let is_cape_or_scarf = is_cape_or_scarf_name(&chain.name)
        || chain.joints.iter().any(|j| {
            model
                .nodes
                .get(j.node)
                .is_some_and(|n| is_cape_or_scarf_name(&n.name))
        });
    let min_joint_y = chain
        .joints
        .iter()
        .filter_map(|j| rest_world.get(j.node).map(|m| m.translation().y))
        .fold(f32::INFINITY, f32::min);

    match zone {
        BodyColliderZone::Leg => {
            if is_partial_static || is_ribbon_or_tail {
                return false;
            }
            is_skirt_cloth || is_cape_or_scarf || min_joint_y <= hips_y + 0.12
        }
        BodyColliderZone::Torso => {
            // Never attach Torso capsule to skirts/dresses/coats (prevents waist ballooning).
            if is_partial_static || is_skirt_cloth {
                return false;
            }
            is_cape_or_scarf
                || (!is_lower_cloth && (min_joint_y <= chest_y + 0.18 || chain.joints.len() >= 3))
        }
        BodyColliderZone::Arm => {
            if is_partial_static {
                return false;
            }
            !is_lower_cloth && (min_joint_y <= head_y - 0.05 || chain.joints.len() >= 3)
        }
    }
}

fn chain_has_static_cloth_siblings(
    model: &VrmModel,
    chain: &SpringChain,
    all_spring_nodes: &std::collections::HashSet<usize>,
) -> bool {
    let is_cloth = is_lower_cloth_name(&chain.name)
        || chain.joints.iter().any(|j| {
            model
                .nodes
                .get(j.node)
                .is_some_and(|n| is_lower_cloth_name(&n.name))
        });
    if !is_cloth {
        return false;
    }
    let Some(root_joint) = chain.joints.first() else {
        return false;
    };
    let Some(parent_idx) = model.nodes.get(root_joint.node).and_then(|n| n.parent) else {
        return false;
    };
    model.nodes[parent_idx].children.iter().any(|&child| {
        !all_spring_nodes.contains(&child)
            && model
                .nodes
                .get(child)
                .is_some_and(|n| is_lower_cloth_name(&n.name))
    })
}

#[derive(Clone, Copy, Debug)]
struct SimFrame {
    world_to_sim: Mat4,
    sim_to_world: Mat4,
    sim_scale: f32,
    uses_root_fallback: bool,
}

#[derive(Clone, Copy, Debug)]
enum WorldCollider {
    Sphere { center: Vec3, radius: f32 },
    Capsule { head: Vec3, tail: Vec3, radius: f32 },
    Plane { point: Vec3, normal: Vec3 },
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
        WorldCollider::Plane { point, normal } => {
            let signed_dist = (p - point).dot(normal);
            (p - normal * signed_dist, 0.0)
        }
    }
}

/// Computes initial-tangent effective clearance radius for a collider on a joint.
/// - Sphere / Capsule: returns full `col_r` if not overlapping at rest, otherwise shrinks
///   to `(init_dist - hit_radius - 0.002).max(0.0)` so nearby colliders remain active on limb motion.
/// - Plane: returns `0.0` if on positive side, or a negative offset shift if initially behind the plane.
fn initial_effective_radius(p: Vec3, col: &WorldCollider, hit_radius: f32) -> f32 {
    match *col {
        WorldCollider::Sphere { .. } | WorldCollider::Capsule { .. } => {
            let (closest, col_r) = collider_closest_point(p, col);
            let init_dist = (p - closest).length();
            if init_dist < col_r + hit_radius {
                (init_dist - hit_radius - 0.002).max(0.0)
            } else {
                col_r
            }
        }
        WorldCollider::Plane { point, normal } => {
            let signed_dist = (p - point).dot(normal);
            if signed_dist < hit_radius {
                if signed_dist < -0.25 {
                    f32::NEG_INFINITY
                } else {
                    signed_dist - hit_radius - 0.002
                }
            } else {
                0.0
            }
        }
    }
}

/// Resolves hard positional push-out for a world-space tail point against a collider.
/// Returns `Some((pushed_world_pos, outward_normal_world))` when penetrating.
fn resolve_collider_push(
    p: Vec3,
    col: &WorldCollider,
    eff_r: f32,
    hit_radius: f32,
    fallback_dir: Vec3,
) -> Option<(Vec3, Vec3)> {
    match *col {
        WorldCollider::Sphere { .. } | WorldCollider::Capsule { .. } => {
            if eff_r <= 0.005 {
                return None;
            }
            let (col_pos, _) = collider_closest_point(p, col);
            let min_dist = eff_r + hit_radius;
            let diff = p - col_pos;
            let dist = diff.length();
            if dist < min_dist {
                let push_dir = if dist > 1e-5 {
                    diff * (1.0 / dist)
                } else {
                    fallback_dir
                };
                Some((col_pos + push_dir * min_dist, push_dir))
            } else {
                None
            }
        }
        WorldCollider::Plane { point, normal } => {
            if !eff_r.is_finite() {
                return None;
            }
            let min_dist = hit_radius + eff_r;
            let signed_dist = (p - point).dot(normal);
            if signed_dist < min_dist {
                Some((p + normal * (min_dist - signed_dist), normal))
            } else {
                None
            }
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

fn soft_clamp_vec3(v: Vec3, max_len: f32) -> Vec3 {
    if max_len <= 1e-6 {
        return Vec3::ZERO;
    }
    let len = v.length();
    if len <= 1e-6 {
        return Vec3::ZERO;
    }
    let clamped_len = max_len * (len / max_len).tanh();
    v * (clamped_len / len)
}

fn max_swing_angle_for_joint(
    bone_length: f32,
    j_idx: usize,
    chain_len: usize,
    is_partial_static: bool,
) -> f32 {
    let mut limit = if bone_length < 0.08 {
        let t = ((bone_length - 0.02) / 0.06).clamp(0.0, 1.0);
        0.40 + t * 0.20
    } else {
        0.95
    };
    if chain_len > 2 {
        limit = limit.min((1.05 / (chain_len as f32).sqrt()).clamp(0.18, 0.95));
    }
    if is_partial_static {
        let frac = if chain_len > 1 {
            (j_idx as f32 / (chain_len - 1) as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Conservative progressive swing (0.16 rad root -> 0.26 rad tip) for interleaved/healed cloth rigs.
        let partial_limit = 0.16 + frac * 0.10;
        limit = limit.min(partial_limit);
    }
    limit
}

#[derive(Clone, Debug)]
struct JointRuntime {
    prev_tail: Vec3,
    curr_tail: Vec3,
    bone_axis: Vec3,
    bone_length: f32,
    collider_eff_radii: Vec<f32>,
    last_hit_leg: bool,
    initialized: bool,
}

impl Default for JointRuntime {
    fn default() -> Self {
        Self {
            prev_tail: Vec3::ZERO,
            curr_tail: Vec3::ZERO,
            bone_axis: Vec3::new(0.0, -1.0, 0.0),
            bone_length: 0.07,
            collider_eff_radii: Vec::new(),
            last_hit_leg: false,
            initialized: false,
        }
    }
}

#[derive(Default)]
pub struct SpringBoneState {
    chains: Vec<Vec<JointRuntime>>,
    auto_colliders: Vec<SpringCollider>,
    collider_is_leg: Vec<bool>,
    chain_colliders: Vec<Vec<usize>>,
    chain_partial_static: Vec<bool>,
    chain_is_cloth: Vec<bool>,
    colliders_built: bool,
    last_origin: Vec3,
    has_origin: bool,
    prev_root_rot: Quat,
    has_prev_root_rot: bool,
    accumulator: f32,
}

impl SpringBoneState {
    pub fn reset(&mut self) {
        self.chains.clear();
        self.auto_colliders.clear();
        self.collider_is_leg.clear();
        self.chain_colliders.clear();
        self.chain_partial_static.clear();
        self.chain_is_cloth.clear();
        self.colliders_built = false;
        self.has_origin = false;
        self.prev_root_rot = Quat::IDENTITY;
        self.has_prev_root_rot = false;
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
        world_vel: Vec3,
        gliding: bool,
        time_sec: f64,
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
        let frame_delta_origin = if self.has_origin && !teleported {
            char_origin - self.last_origin
        } else {
            Vec3::ZERO
        };

        // Shortest-path character root rotation delta for centrifugal turning inertia.
        // Note: `last_origin` and `prev_root_rot` are only committed when at least 1 physics
        // substep runs (or on teleport/hitch/init) so >120 FPS frames never drop turning inertia.
        let norm_root_rot = root_rot.normalize();
        let delta_rot = if self.has_prev_root_rot && !teleported && !is_hitch {
            let mut dq = self.prev_root_rot.conjugate().mul(norm_root_rot).normalize();
            if dq.w < 0.0 {
                dq = Quat::from_xyzw(-dq.x, -dq.y, -dq.z, -dq.w);
            }
            const MAX_ROT_ANGLE: f32 = 0.85;
            let angle = 2.0 * dq.w.clamp(-1.0, 1.0).acos();
            if angle > MAX_ROT_ANGLE {
                let axis = Vec3::new(dq.x, dq.y, dq.z).normalize_or_zero();
                if axis.length_sq() > 1e-6 {
                    Quat::from_axis_angle(axis, MAX_ROT_ANGLE)
                } else {
                    Quat::IDENTITY
                }
            } else {
                dq
            }
        } else {
            Quat::IDENTITY
        };
        let delta_rot_angle = 2.0 * delta_rot.w.clamp(-1.0, 1.0).acos();
        let delta_rot_axis_world = if delta_rot_angle > 1e-5 {
            let axis_root = Vec3::new(delta_rot.x, delta_rot.y, delta_rot.z).normalize_or_zero();
            norm_root_rot.rotate_vec3(axis_root).normalize_or_zero()
        } else {
            Vec3::ZERO
        };

        if !self.colliders_built || self.chains.len() != model.spring_chains.len() {
            self.chains = model
                .spring_chains
                .iter()
                .map(|c| vec![JointRuntime::default(); c.joints.len()])
                .collect();
            let mut all_spring_nodes = std::collections::HashSet::new();
            for chain in &model.spring_chains {
                for j in &chain.joints {
                    all_spring_nodes.insert(j.node);
                }
            }
            self.chain_partial_static = model
                .spring_chains
                .iter()
                .map(|chain| {
                    chain.has_healed_siblings
                        || chain_has_static_cloth_siblings(model, chain, &all_spring_nodes)
                })
                .collect();
            self.chain_is_cloth = model
                .spring_chains
                .iter()
                .map(|chain| {
                    is_lower_cloth_name(&chain.name)
                        || chain.joints.iter().any(|j| {
                            model
                                .nodes
                                .get(j.node)
                                .is_some_and(|n| is_lower_cloth_name(&n.name))
                        })
                })
                .collect();
            let auto_with_zones = auto_body_colliders_with_zones(model);
            self.auto_colliders = auto_with_zones.iter().map(|(c, _)| c.clone()).collect();
            let hb = model.humanoid;
            let leg_nodes = [
                hb.left_upper_leg,
                hb.right_upper_leg,
                hb.left_lower_leg,
                hb.right_lower_leg,
                hb.left_foot,
                hb.right_foot,
            ];
            self.collider_is_leg = model
                .spring_colliders
                .iter()
                .map(|c| leg_nodes.contains(&Some(c.node)))
                .chain(
                    auto_with_zones
                        .iter()
                        .map(|(_, zone)| *zone == BodyColliderZone::Leg),
                )
                .collect();
            let rest_world = compute_rest_world_mats(model);
            let hips_y = hb
                .hips
                .and_then(|h| rest_world.get(h))
                .map(|m| m.translation().y)
                .unwrap_or(model.min_y + model.height_meters * 0.55);
            let chest_y = hb
                .chest
                .or(hb.upper_chest)
                .or(hb.spine)
                .and_then(|n| rest_world.get(n))
                .map(|m| m.translation().y)
                .unwrap_or(hips_y + model.height_meters * 0.22);
            let head_y = hb
                .head
                .and_then(|n| rest_world.get(n))
                .map(|m| m.translation().y)
                .unwrap_or(hips_y + model.height_meters * 0.36);
            let base_count = model.spring_colliders.len();
            self.chain_colliders = model
                .spring_chains
                .iter()
                .enumerate()
                .map(|(c_idx, chain)| {
                    let mut indices = chain.collider_indices.clone();
                    let is_partial = self.chain_partial_static[c_idx];
                    for (a_idx, (_, zone)) in auto_with_zones.iter().enumerate() {
                        if chain_accepts_auto_zone(
                            model,
                            chain,
                            *zone,
                            is_partial,
                            &rest_world,
                            hips_y,
                            chest_y,
                            head_y,
                        ) {
                            indices.push(base_count + a_idx);
                        }
                    }
                    indices
                })
                .collect();
            self.colliders_built = true;
        }

        // Precompute per-chain simulation frames (center_node space when valid, else character-root space).
        let chain_frames: Vec<SimFrame> = model
            .spring_chains
            .iter()
            .map(|chain| {
                let center = chain
                    .center_node
                    .filter(|&c| c < world_mats.len() && !chain.joints.iter().any(|j| j.node == c));
                if let Some(c) = center {
                    let sim_to_world = root_mat.mul(world_mats[c]);
                    let world_to_sim = sim_to_world.inverse_trs();
                    let sim_scale = approx_uniform_scale(world_to_sim);
                    SimFrame {
                        world_to_sim,
                        sim_to_world,
                        sim_scale,
                        uses_root_fallback: false,
                    }
                } else {
                    SimFrame {
                        world_to_sim: root_mat.inverse_trs(),
                        sim_to_world: root_mat,
                        sim_scale: 1.0,
                        uses_root_fallback: true,
                    }
                }
            })
            .collect();

        // Precompute collider world positions & scaled radii (supports exact capsules + auto thigh capsules).
        let world_colliders: Vec<WorldCollider> = model
            .spring_colliders
            .iter()
            .chain(self.auto_colliders.iter())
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
                    ColliderShape::Plane { offset, normal } => {
                        let world_n = node_world.transform_dir(normal).normalize_or_zero();
                        WorldCollider::Plane {
                            point: node_world.transform_point(offset),
                            normal: if world_n.length_sq() > 1e-6 {
                                world_n
                            } else {
                                Vec3::Y
                            },
                        }
                    }
                }
            })
            .collect();

        // Initialize uninitialized/teleported joints using pure Rest-Pose colliders & tail positions
        // so `collider_eff_radii` is 100% immune to dynamic idle lean, stride, or crouch poses.
        let needs_any_init = teleported
            || self
                .chains
                .iter()
                .any(|states| states.iter().any(|s| !s.initialized));
        let rest_init_data = if needs_any_init {
            let rest_world = compute_rest_world_mats(model);
            let rest_colliders: Vec<WorldCollider> = model
                .spring_colliders
                .iter()
                .chain(self.auto_colliders.iter())
                .map(|col| {
                    let node_world = rest_world.get(col.node).copied().unwrap_or(Mat4::IDENTITY);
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
                        ColliderShape::Plane { offset, normal } => {
                            let world_n = node_world.transform_dir(normal).normalize_or_zero();
                            WorldCollider::Plane {
                                point: node_world.transform_point(offset),
                                normal: if world_n.length_sq() > 1e-6 {
                                    world_n
                                } else {
                                    Vec3::Y
                                },
                            }
                        }
                    }
                })
                .collect();
            Some((rest_world, rest_colliders))
        } else {
            None
        };

        for (c_idx, chain) in model.spring_chains.iter().enumerate() {
            let sim = chain_frames[c_idx];
            let eff_cols = &self.chain_colliders[c_idx];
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
                    let head_sim = sim.world_to_sim.transform_point(head_pos);
                    let raw_rest_sim = sim.world_to_sim.transform_dir(rest_world_dir).normalize_or_zero();
                    let rest_dir_sim = if raw_rest_sim.length_sq() > 1e-6 {
                        raw_rest_sim
                    } else {
                        Vec3::new(0.0, -1.0, 0.0)
                    };
                    let effective_len_sim = effective_len * sim.sim_scale;
                    let init_tail_sim = head_sim + rest_dir_sim * effective_len_sim;
                    state.prev_tail = init_tail_sim;
                    state.curr_tail = init_tail_sim;

                    // Sample clearance radii strictly in Rest Pose so dynamic animations never skew them.
                    let (init_tail_rest, rest_cols_ref) = if let Some((ref rw, ref rc)) = rest_init_data {
                        let rest_node = rw.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
                        let rest_parent = parent_idx
                            .and_then(|p| rw.get(p).copied())
                            .unwrap_or(Mat4::IDENTITY);
                        let rest_head = rest_node.translation();
                        let rest_scale = approx_uniform_scale(rest_node);
                        let rest_dir = rest_parent
                            .rotation_quat()
                            .mul(model.nodes[node_idx].rest_rotation)
                            .rotate_vec3(state.bone_axis)
                            .normalize_or_zero();
                        let dir = if rest_dir.length_sq() > 1e-6 {
                            rest_dir
                        } else {
                            Vec3::new(0.0, -1.0, 0.0)
                        };
                        (rest_head + dir * (state.bone_length * rest_scale), rc.as_slice())
                    } else {
                        (sim.sim_to_world.transform_point(init_tail_sim), world_colliders.as_slice())
                    };
                    state.collider_eff_radii = eff_cols
                        .iter()
                        .map(|&col_idx| {
                            if let Some(col) = rest_cols_ref.get(col_idx) {
                                initial_effective_radius(init_tail_rest, col, joint.hit_radius)
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    state.last_hit_leg = false;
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
        let planned_steps = ((self.accumulator / FIXED_DT).floor() as u32).min(MAX_SUBSTEPS);
        let sub_fraction = if planned_steps > 0 {
            1.0 / (planned_steps as f32)
        } else {
            0.0
        };
        let root_inv_rot = root_rot.conjugate();
        let local_fwd = match model.version {
            crate::vrm::VrmVersion::Vrm0 => Vec3::new(0.0, 0.0, -1.0),
            crate::vrm::VrmVersion::Vrm1 | crate::vrm::VrmVersion::GenericGltf => Vec3::Z,
        };
        let char_fwd_world_raw = norm_root_rot.rotate_vec3(local_fwd);
        let char_fwd_h = Vec3::new(char_fwd_world_raw.x, 0.0, char_fwd_world_raw.z)
            .normalize_or_zero();
        let horiz_vel_speed = if world_vel.is_finite() {
            Vec3::new(world_vel.x, 0.0, world_vel.z).length()
        } else {
            0.0
        };
        let fwd_speed = if world_vel.is_finite() {
            world_vel.x * char_fwd_h.x + world_vel.z * char_fwd_h.z
        } else {
            0.0
        };
        let is_backing_up = fwd_speed < -0.15;
        let mut steps = 0u32;

        while self.accumulator >= FIXED_DT && steps < MAX_SUBSTEPS {
            self.accumulator -= FIXED_DT;
            steps += 1;

            for (c_idx, chain) in model.spring_chains.iter().enumerate() {
                let sim = chain_frames[c_idx];
                let eff_cols = &self.chain_colliders[c_idx];
                let is_partial_static = self.chain_partial_static[c_idx];
                let is_cloth_chain = self.chain_is_cloth.get(c_idx).copied().unwrap_or(false);
                let chain_len = chain.joints.len();
                let states = &mut self.chains[c_idx];

                // Per-substep rotational inertia transform in this chain's simulation space.
                // Rotating `prev_tail` forward by `step_rot_sim` around the character origin makes
                // `curr_tail - prev_tail` lag behind the turn with an outward centrifugal arc.
                let rot_inertia_scale = (if sim.uses_root_fallback { 0.68 } else { 0.45 })
                    * if is_partial_static { 0.45 } else { 1.0 };
                let step_rot_angle = delta_rot_angle * sub_fraction * rot_inertia_scale;
                let (step_rot_sim, pivot_sim) = if step_rot_angle > 1e-5
                    && delta_rot_axis_world.length_sq() > 1e-6
                {
                    let axis_sim = sim
                        .world_to_sim
                        .transform_dir(delta_rot_axis_world)
                        .normalize_or_zero();
                    if axis_sim.length_sq() > 1e-6 {
                        (
                            Quat::from_axis_angle(axis_sim, step_rot_angle),
                            sim.world_to_sim.transform_point(char_origin),
                        )
                    } else {
                        (Quat::IDENTITY, Vec3::ZERO)
                    }
                } else {
                    (Quat::IDENTITY, Vec3::ZERO)
                };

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

                    let head_sim = sim.world_to_sim.transform_point(head_pos);
                    let raw_rest_sim = sim.world_to_sim.transform_dir(rest_world_dir).normalize_or_zero();
                    let rest_dir_sim = if raw_rest_sim.length_sq() > 1e-6 {
                        raw_rest_sim
                    } else {
                        Vec3::new(0.0, -1.0, 0.0)
                    };
                    let effective_len_sim = effective_len * sim.sim_scale;
                    let rest_tail_sim = head_sim + rest_dir_sim * effective_len_sim;

                    // Preserve authored drag (capped at 0.95) with stable min_drag floor (0.12..0.22)
                    // to eliminate long oscillation near colliders without flattening cloth volume.
                    let short_t = ((0.06 - state.bone_length) / 0.04).clamp(0.0, 1.0);
                    let min_drag = 0.12 + short_t * 0.10;
                    let eff_drag_60 =
                        (joint.drag_force.max(min_drag) * config.drag_scale).clamp(0.05, 0.95);
                    let retention = (1.0 - eff_drag_60).powf(s);

                    // Inject turning centrifugal inertia before Verlet velocity + soft saturation.
                    let effective_prev_tail = if step_rot_angle > 1e-5 {
                        pivot_sim + step_rot_sim.rotate_vec3(state.prev_tail - pivot_sim)
                    } else {
                        state.prev_tail
                    };
                    let max_inertia = effective_len_sim * 0.45;
                    let inertia = soft_clamp_vec3(
                        (state.curr_tail - effective_prev_tail) * retention,
                        max_inertia,
                    );

                    // Soft-clamped trailing root-motion inertia when simulating in character-root space.
                    // Attenuated as steady horizontal velocity rises so it never double-stacks with airflow.
                    let root_trail = if sim.uses_root_fallback {
                        let mut raw_trail =
                            root_inv_rot.rotate_vec3(-frame_delta_origin * sub_fraction);
                        if is_backing_up {
                            let fwd_comp = raw_trail.dot(local_fwd);
                            if fwd_comp > 0.0 {
                                raw_trail -= local_fwd * (fwd_comp * 0.75);
                            }
                        }
                        let airflow_atten = 1.0 - (horiz_vel_speed / 4.5).clamp(0.0, 1.0) * 0.80;
                        let trail_scale = 0.36
                            * airflow_atten
                            * (1.0 - eff_drag_60 * 0.45)
                            * if is_partial_static { 0.35 } else { 1.0 };
                        let max_trail =
                            effective_len_sim * if is_partial_static { 0.08 } else { 0.20 };
                        soft_clamp_vec3(raw_trail * trail_scale, max_trail)
                    } else {
                        Vec3::ZERO
                    };

                    // Preserve authored stiffness (safety-capped at 2.5) to keep umbrella skirt volume,
                    // paired with balanced gravity (`0.095 * s^2`) and subtle ambient breeze.
                    let norm_stiff = joint.stiffness.clamp(0.0, 2.5);
                    let k_ang_60 = (norm_stiff * config.stiffness_scale * 0.16).clamp(0.0, 0.58);
                    let stiffness_force = (rest_tail_sim - state.curr_tail) * (k_ang_60 * s);
                    let gravity_dir_sim = sim
                        .world_to_sim
                        .transform_dir(joint.gravity_dir)
                        .normalize_or_zero();
                    let gravity_force = gravity_dir_sim
                        * (joint.gravity_power * config.gravity_scale * 0.095 * effective_len_sim * s2);
                    let wind_force = if config.wind_scale > 1e-4 {
                        let t = (time_sec as f32) + (steps as f32) * FIXED_DT;
                        // Continuous cloth/skirt chains use a smooth traveling-wave phase so adjacent
                        // strips billow together without stretching like rubber; hair strands stagger more.
                        let phase = if is_cloth_chain {
                            c_idx as f32 * 0.25 + j_idx as f32 * 0.45
                        } else {
                            c_idx as f32 * 1.7 + j_idx as f32 * 0.6
                        };
                        let gust = 0.55
                            + 0.45
                                * (t * 0.52 + c_idx as f32 * if is_cloth_chain { 0.12 } else { 0.41 })
                                    .sin()
                                * (t * 0.27 + 1.1).cos();
                        let wind_world = Vec3::new(
                            (t * 0.90 + phase).sin() * 0.62
                                + (t * 2.65 + phase * 1.9).sin() * 0.38,
                            (t * 1.85 + phase * 1.1).cos() * 0.16,
                            (t * 0.72 + phase + 1.57).cos() * 0.62
                                + (t * 2.25 + phase * 1.6 + 0.8).cos() * 0.38,
                        );
                        let short_atten = if state.bone_length < 0.08 { 0.35 } else { 1.0 };
                        let partial_atten = if is_partial_static { 0.35 } else { 1.0 };
                        let wind_dir_sim = sim.world_to_sim.transform_dir(wind_world);
                        wind_dir_sim
                            * (config.wind_scale
                                * gust
                                * short_atten
                                * partial_atten
                                * 0.012
                                * effective_len_sim
                                * s2)
                    } else {
                        Vec3::ZERO
                    };

                    // Balanced velocity airflow (~0.5..0.9x gravity while sprinting -> natural 15°~28° trail),
                    // stronger only during elytra gliding or high-speed falling (`world_vel.y < -4.5`).
                    let airflow_force = if world_vel.is_finite()
                        && (world_vel.length_sq() > 0.04 || gliding)
                    {
                        let air_vel = -world_vel;
                        let mut air_h = Vec3::new(air_vel.x, 0.0, air_vel.z);
                        let mut back_flare_world = Vec3::ZERO;
                        if is_backing_up && !gliding && char_fwd_h.length_sq() > 1e-6 {
                            let air_fwd = air_h.dot(char_fwd_h);
                            if air_fwd > 0.0 {
                                air_h -= char_fwd_h * (air_fwd * 0.85);
                                let radial = Vec3::new(
                                    head_pos.x - char_origin.x,
                                    0.0,
                                    head_pos.z - char_origin.z,
                                )
                                .normalize_or_zero();
                                let back_strength = ((-fwd_speed) / 4.5).clamp(0.0, 1.0);
                                back_flare_world = radial * (0.045 * back_strength);
                            }
                        }
                        let h_speed = air_h.length();
                        let (h_cap, h_coeff, lift_k) = if gliding {
                            (0.24, 0.0080, 0.20)
                        } else {
                            (0.088, 0.0032, 0.14)
                        };
                        let mut air_world = if h_speed > 0.20 {
                            let h_raw = h_speed * h_speed * h_coeff;
                            let h_mag = h_cap * (h_raw / h_cap).tanh();
                            let h_dir = air_h * (1.0 / h_speed);
                            h_dir * h_mag + Vec3::new(0.0, h_mag * lift_k, 0.0)
                        } else {
                            Vec3::ZERO
                        };
                        air_world += back_flare_world;
                        // Updraft only when falling fast (world_vel.y < -4.5 m/s)
                        if world_vel.y < -4.5 {
                            let fall_speed = -world_vel.y - 4.5;
                            let up_cap = 0.38;
                            let up_raw = fall_speed * fall_speed * 0.008;
                            let up_mag = up_cap * (up_raw / up_cap).tanh();
                            let t = (time_sec as f32) + (steps as f32) * FIXED_DT;
                            let phase = c_idx as f32 * 1.7 + j_idx as f32 * 0.6;
                            let flutter = up_mag * 0.14;
                            air_world += Vec3::new(
                                (t * 6.5 + phase).sin() * flutter,
                                up_mag,
                                (t * 5.8 + phase + 1.2).cos() * flutter,
                            );
                        }
                        let short_atten = if state.bone_length < 0.08 { 0.35 } else { 1.0 };
                        let partial_atten = if is_partial_static { 0.35 } else { 1.0 };
                        let air_sim = sim.world_to_sim.transform_dir(air_world);
                        air_sim * (short_atten * partial_atten * effective_len_sim * s2)
                    } else {
                        Vec3::ZERO
                    };

                    let mut next_tail = state.curr_tail
                        + inertia
                        + root_trail
                        + stiffness_force
                        + gravity_force
                        + wind_force
                        + airflow_force;

                    // Project to bone length before collision iterations.
                    let raw_dir = (next_tail - head_sim).normalize_or_zero();
                    let mut dir = if raw_dir.length_sq() > 1e-6 {
                        raw_dir
                    } else {
                        rest_dir_sim
                    };
                    next_tail = head_sim + dir * effective_len_sim;

                    // Clean 2-round smooth collision push-out in world space.
                    let mut collided = false;
                    let mut hit_leg = false;
                    let mut contact_normal_sim = Vec3::ZERO;
                    for _iter in 0..2 {
                        let mut iter_hit = false;
                        for (ci, &col_idx) in eff_cols.iter().enumerate() {
                            let eff_r = state.collider_eff_radii.get(ci).copied().unwrap_or(0.0);
                            if let Some(col) = world_colliders.get(col_idx) {
                                let next_tail_world = sim.sim_to_world.transform_point(next_tail);
                                if let Some((pushed_world, push_normal_world)) =
                                    resolve_collider_push(
                                        next_tail_world,
                                        col,
                                        eff_r,
                                        joint.hit_radius,
                                        rest_world_dir,
                                    )
                                {
                                    let pushed_sim =
                                        sim.world_to_sim.transform_point(pushed_world);
                                    let re_dir = (pushed_sim - head_sim).normalize_or_zero();
                                    if re_dir.length_sq() > 1e-6 {
                                        if is_cloth_chain {
                                            let smooth =
                                                (dir * 0.35 + re_dir * 0.65).normalize_or_zero();
                                            dir = if smooth.length_sq() > 1e-6 {
                                                smooth
                                            } else {
                                                re_dir
                                            };
                                        } else {
                                            dir = re_dir;
                                        }
                                        next_tail = head_sim + dir * effective_len_sim;
                                        contact_normal_sim += sim
                                            .world_to_sim
                                            .transform_dir(push_normal_world)
                                            .normalize_or_zero();
                                        collided = true;
                                        iter_hit = true;
                                        if self
                                            .collider_is_leg
                                            .get(col_idx)
                                            .copied()
                                            .unwrap_or(false)
                                        {
                                            hit_leg = true;
                                        }
                                    }
                                }
                            }
                        }
                        if !iter_hit {
                            break;
                        }
                    }

                    // Chain-length/partial-static aware angular clamp.
                    let max_angle = max_swing_angle_for_joint(
                        state.bone_length,
                        j_idx,
                        chain_len,
                        is_partial_static,
                    );
                    dir = clamp_dir_angle(dir, rest_dir_sim, max_angle);
                    next_tail = head_sim + dir * effective_len_sim;

                    // Gentle normal projection if angular clamp still leaves leg penetration (no bounce tug-of-war).
                    for (ci, &col_idx) in eff_cols.iter().enumerate() {
                        if !self
                            .collider_is_leg
                            .get(col_idx)
                            .copied()
                            .unwrap_or(false)
                        {
                            continue;
                        }
                        let eff_r = state.collider_eff_radii.get(ci).copied().unwrap_or(0.0);
                        if let Some(col) = world_colliders.get(col_idx) {
                            let next_tail_world = sim.sim_to_world.transform_point(next_tail);
                            if let Some((pushed_world, push_normal_world)) = resolve_collider_push(
                                next_tail_world,
                                col,
                                eff_r,
                                joint.hit_radius,
                                rest_world_dir,
                            ) {
                                let pushed_sim = sim.world_to_sim.transform_point(pushed_world);
                                let re_dir = (pushed_sim - head_sim).normalize_or_zero();
                                if re_dir.length_sq() > 1e-6 {
                                    let blended = (dir * 0.60 + re_dir * 0.40).normalize_or_zero();
                                    dir = if blended.length_sq() > 1e-6 {
                                        blended
                                    } else {
                                        re_dir
                                    };
                                    dir = clamp_dir_angle(dir, rest_dir_sim, (max_angle * 1.08).min(0.80));
                                    next_tail = head_sim + dir * effective_len_sim;
                                    contact_normal_sim += sim
                                        .world_to_sim
                                        .transform_dir(push_normal_world)
                                        .normalize_or_zero();
                                    collided = true;
                                    hit_leg = true;
                                }
                            }
                        }
                    }

                    // Commit state: zero normal velocity (`v_n = 0`, zero bounce!) and 0.65 tangential slide.
                    if next_tail.is_finite() {
                        let mut new_prev = state.curr_tail;
                        if collided {
                            let v = next_tail - state.curr_tail;
                            let n = contact_normal_sim.normalize_or_zero();
                            let v_kept = if n.length_sq() > 1e-6 {
                                let v_n = v.dot(n);
                                let v_t = v - n * v_n;
                                v_t * 0.65
                            } else {
                                v * 0.45
                            };
                            new_prev = next_tail - v_kept;
                        }
                        state.prev_tail = new_prev;
                        state.curr_tail = next_tail;
                        state.last_hit_leg = hit_leg;
                    }

                    // Apply rotation immediately so child joints follow within the same substep.
                    let curr_tail_world = sim.sim_to_world.transform_point(state.curr_tail);
                    let target_world_dir = (curr_tail_world - head_pos).normalize_or_zero();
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

        // Only commit origin & rotation baselines when at least 1 substep ran (or on init/teleport/hitch)
        // so high-refresh frames (144/240Hz) where `steps == 0` accumulate turning & motion inertia cleanly.
        if steps > 0 || teleported || is_hitch || !self.has_origin {
            self.last_origin = char_origin;
            self.has_origin = true;
        }
        if steps > 0 || teleported || is_hitch || !self.has_prev_root_rot {
            self.prev_root_rot = norm_root_rot;
            self.has_prev_root_rot = true;
        }

        // Always apply interpolated pose (critical when 0 substeps run on >120 FPS frames).
        let alpha = (self.accumulator / FIXED_DT).clamp(0.0, 1.0);
        for (c_idx, chain) in model.spring_chains.iter().enumerate() {
            let sim = chain_frames[c_idx];
            let is_partial_static = self.chain_partial_static[c_idx];
            let chain_len = chain.joints.len();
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

                let interp_tail_sim = state.prev_tail + (state.curr_tail - state.prev_tail) * alpha;
                let interp_tail_world = sim.sim_to_world.transform_point(interp_tail_sim);
                let raw_dir = (interp_tail_world - head_pos).normalize_or_zero();
                let dir = if raw_dir.length_sq() > 1e-6 {
                    raw_dir
                } else {
                    rest_world_dir
                };
                let base_max_angle = max_swing_angle_for_joint(
                    state.bone_length,
                    j_idx,
                    chain_len,
                    is_partial_static,
                );
                let max_angle = if state.last_hit_leg {
                    (base_max_angle * 1.08).min(0.80)
                } else {
                    base_max_angle
                };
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
                Vec3::new(7.2, 0.0, 0.0),
                false,
                frame as f64 / 60.0,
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
            humanoid_map: std::collections::BTreeMap::new(),
            animations: Vec::new(),
            anim_overrides: None,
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
                has_healed_siblings: false,
            }],
            node_constraints: Vec::new(),
            expressions: Vec::new(),
            height_meters: 1.6,
            min_y: 0.0,
            rest_hips_y: 0.9,
            rest_leg_length: 0.85,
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
                Vec3::ZERO,
                false,
                frame as f64 / 240.0,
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

    #[test]
    fn center_node_ignores_world_translation() {
        let nodes = vec![
            VrmNode {
                name: "hips".to_owned(),
                parent: None,
                children: vec![1, 3],
                rest_translation: Vec3::new(0.0, 1.0, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
            VrmNode {
                name: "centered_root".to_owned(),
                parent: Some(0),
                children: vec![2],
                rest_translation: Vec3::new(-0.1, -0.1, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
            VrmNode {
                name: "centered_tip".to_owned(),
                parent: Some(1),
                children: Vec::new(),
                rest_translation: Vec3::new(0.0, -0.25, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
            VrmNode {
                name: "world_root".to_owned(),
                parent: Some(0),
                children: vec![4],
                rest_translation: Vec3::new(0.1, -0.1, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
            VrmNode {
                name: "world_tip".to_owned(),
                parent: Some(3),
                children: Vec::new(),
                rest_translation: Vec3::new(0.0, -0.25, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
        ];
        let model = VrmModel {
            name: "center_test".to_owned(),
            version: VrmVersion::Vrm1,
            nodes,
            topo_order: vec![0, 1, 2, 3, 4],
            skins: Vec::new(),
            meshes: Vec::new(),
            materials: vec![VrmMaterial {
                alpha_mode: AlphaMode::Opaque,
                ..Default::default()
            }],
            textures: vec![VrmTexture::white_1x1()],
            humanoid: HumanoidBones::default(),
            humanoid_map: std::collections::BTreeMap::new(),
            animations: Vec::new(),
            anim_overrides: None,
            spring_colliders: Vec::new(),
            spring_chains: vec![
                SpringChain {
                    name: "centered".to_owned(),
                    joints: vec![SpringJoint {
                        node: 1,
                        stiffness: 0.8,
                        gravity_power: 0.0,
                        gravity_dir: Vec3::new(0.0, -1.0, 0.0),
                        drag_force: 0.25,
                        hit_radius: 0.02,
                    }],
                    collider_indices: Vec::new(),
                    center_node: Some(0),
                    has_healed_siblings: false,
                },
                SpringChain {
                    name: "world".to_owned(),
                    joints: vec![SpringJoint {
                        node: 3,
                        stiffness: 0.8,
                        gravity_power: 0.0,
                        gravity_dir: Vec3::new(0.0, -1.0, 0.0),
                        drag_force: 0.25,
                        hit_radius: 0.02,
                    }],
                    collider_indices: Vec::new(),
                    center_node: None,
                    has_healed_siblings: false,
                },
            ],
            node_constraints: Vec::new(),
            expressions: Vec::new(),
            height_meters: 1.6,
            min_y: 0.0,
            rest_hips_y: 0.9,
            rest_leg_length: 0.85,
        };

        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();
        let cfg = SpringConfig {
            wind_scale: 0.0,
            ..Default::default()
        };
        let rest_dir = Vec3::new(0.0, -1.0, 0.0);
        let mut max_world_dev = 0.0f32;
        for frame in 0..20 {
            compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
            springs.step(
                &model,
                Vec3::new(frame as f32 * 0.25, 0.0, 0.0),
                Quat::IDENTITY,
                Vec3::ZERO,
                false,
                frame as f64 / 60.0,
                1.0 / 60.0,
                cfg,
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
            let world_dir = local_rots[3].rotate_vec3(rest_dir).normalize_or_zero();
            let world_dev = rest_dir.dot(world_dir).clamp(-1.0, 1.0).acos();
            max_world_dev = max_world_dev.max(world_dev);
        }
        let centered_dir = local_rots[1].rotate_vec3(rest_dir).normalize_or_zero();
        let centered_dev = rest_dir.dot(centered_dir).clamp(-1.0, 1.0).acos();
        assert!(
            centered_dev < 1e-3,
            "center_node chain deflected unexpectedly: {centered_dev}"
        );
        assert!(
            max_world_dev > 0.05,
            "world-space chain should deflect under fast translation: {max_world_dev}"
        );
    }

    #[test]
    fn wind_gently_sways_chain_when_stationary() {
        let model = build_procedural_test_avatar();
        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();
        let cfg = SpringConfig {
            wind_scale: 1.5,
            ..Default::default()
        };
        let target_node = model.spring_chains.last().unwrap().joints[0].node;
        let rest_dir = Vec3::new(0.0, -1.0, 0.0);
        let mut max_dev = 0.0f32;
        for frame in 0..90 {
            compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
            springs.step(
                &model,
                Vec3::ZERO,
                Quat::IDENTITY,
                Vec3::ZERO,
                false,
                frame as f64 / 60.0,
                1.0 / 60.0,
                cfg,
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
            let cur_dir = local_rots[target_node]
                .rotate_vec3(rest_dir)
                .normalize_or_zero();
            let dev = rest_dir.dot(cur_dir).clamp(-1.0, 1.0).acos();
            assert!(dev.is_finite());
            max_dev = max_dev.max(dev);
        }
        assert!(
            max_dev > 0.005 && max_dev < 0.5,
            "wind should sway gently: max_dev={max_dev}"
        );
    }

    #[test]
    fn auto_body_colliders_generated_when_missing_and_prevent_clipping() {
        let mut model = build_procedural_test_avatar();

        model.spring_colliders.clear();
        for chain in &mut model.spring_chains {
            chain.collider_indices.clear();
        }
        let auto = auto_body_colliders(&model);
        assert!(
            auto.len() >= 5,
            "expected thighs + calves + torso (+ arms) auto colliders, got {}",
            auto.len()
        );

        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();
        let l_uleg = model.humanoid.left_upper_leg.unwrap();
        let skirt_front = model
            .spring_chains
            .iter()
            .find(|c| c.name == "SkirtF")
            .unwrap()
            .joints[0]
            .node;
        let cfg = SpringConfig {
            wind_scale: 0.0,
            ..Default::default()
        };

        // Initialize in rest pose
        compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
        springs.step(
            &model,
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::ZERO,
            false,
            0.0,
            1.0 / 60.0,
            cfg,
            &local_trans,
            &mut local_rots,
            &mut world_mats,
        );

        // Swing left thigh forward into the front skirt panel
        local_rots[l_uleg] = Quat::from_axis_angle(Vec3::X, -0.85);
        for frame in 1..=20 {
            compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
            springs.step(
                &model,
                Vec3::ZERO,
                Quat::IDENTITY,
                Vec3::ZERO,
                false,
                frame as f64 / 60.0,
                1.0 / 60.0,
                cfg,
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
        }
        let skirt_dir = local_rots[skirt_front]
            .rotate_vec3(Vec3::new(0.0, -1.0, 0.0))
            .normalize_or_zero();
        assert!(
            skirt_dir.z > 0.05,
            "front skirt should be pushed outward (+Z) by auto thigh capsule, got {skirt_dir:?}"
        );
    }

    #[test]
    fn partial_static_skirt_siblings_detected_and_clamped() {
        let mut model = build_procedural_test_avatar();
        model.spring_colliders.clear();
        for chain in &mut model.spring_chains {
            chain.collider_indices.clear();
        }
        let hips = model.humanoid.hips.unwrap();
        let static_strip = model.nodes.len();
        model.nodes.push(VrmNode {
            name: "SkirtStatic_0".to_owned(),
            parent: Some(hips),
            children: Vec::new(),
            rest_translation: Vec3::new(0.05, -0.02, -0.10),
            rest_rotation: Quat::IDENTITY,
            rest_scale: Vec3::new(1.0, 1.0, 1.0),
        });
        model.nodes[hips].children.push(static_strip);
        model.topo_order.push(static_strip);

        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();
        let skirt_back = model
            .spring_chains
            .iter()
            .find(|c| c.name == "SkirtB")
            .unwrap()
            .joints[0]
            .node;
        let l_uleg = model.humanoid.left_upper_leg.unwrap();
        let cfg = SpringConfig {
            wind_scale: 0.0,
            ..Default::default()
        };

        // Sprint forward while swinging thigh backward
        for frame in 0..30 {
            local_rots[l_uleg] = Quat::from_axis_angle(Vec3::X, 0.85);
            compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
            springs.step(
                &model,
                Vec3::new(0.0, 0.0, frame as f32 * 0.10),
                Quat::IDENTITY,
                Vec3::ZERO,
                false,
                frame as f64 / 60.0,
                1.0 / 60.0,
                cfg,
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
        }

        let back_idx = model
            .spring_chains
            .iter()
            .position(|c| c.name == "SkirtB")
            .unwrap();
        assert!(springs.chain_partial_static[back_idx]);
        assert!(
            springs.chain_colliders[back_idx].is_empty(),
            "partial-static skirt chain should skip auto thigh colliders"
        );
        let dir = local_rots[skirt_back]
            .rotate_vec3(Vec3::new(0.0, -1.0, 0.0))
            .normalize_or_zero();
        let angle = dir.dot(Vec3::new(0.0, -1.0, 0.0)).clamp(-1.0, 1.0).acos();
        assert!(
            angle <= 0.21,
            "partial-static skirt root joint angle {angle} should stay within ~0.20 rad"
        );
    }

    #[test]
    fn soft_clamp_vec3_is_smooth_and_bounded() {
        assert_eq!(soft_clamp_vec3(Vec3::ZERO, 1.0), Vec3::ZERO);
        assert_eq!(soft_clamp_vec3(Vec3::X, 0.0), Vec3::ZERO);

        let small = soft_clamp_vec3(Vec3::new(0.05, 0.0, 0.0), 1.0);
        assert!((small.x - 0.05).abs() < 1e-3);

        let large = soft_clamp_vec3(Vec3::new(10.0, 0.0, 0.0), 0.5);
        assert!(large.length() <= 0.5 + 1e-6);
        assert!(large.length() > 0.49);
    }

    #[test]
    fn root_rotation_injects_centrifugal_lag_and_aftershock() {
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
                name: "ponytail_root".to_owned(),
                parent: Some(0),
                children: vec![2],
                rest_translation: Vec3::new(0.0, 0.0, -0.20),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
            VrmNode {
                name: "ponytail_tip".to_owned(),
                parent: Some(1),
                children: Vec::new(),
                rest_translation: Vec3::new(0.0, -0.35, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            },
        ];
        let model = VrmModel {
            name: "spin_test".to_owned(),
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
            humanoid_map: std::collections::BTreeMap::new(),
            animations: Vec::new(),
            anim_overrides: None,
            spring_colliders: Vec::new(),
            spring_chains: vec![SpringChain {
                name: "ponytail".to_owned(),
                joints: vec![SpringJoint {
                    node: 1,
                    stiffness: 0.6,
                    gravity_power: 0.0,
                    gravity_dir: Vec3::new(0.0, -1.0, 0.0),
                    drag_force: 0.08,
                    hit_radius: 0.02,
                }],
                collider_indices: Vec::new(),
                center_node: None,
                has_healed_siblings: false,
            }],
            node_constraints: Vec::new(),
            expressions: Vec::new(),
            height_meters: 1.6,
            min_y: 0.0,
            rest_hips_y: 0.9,
            rest_leg_length: 0.85,
        };

        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();
        let cfg = SpringConfig {
            wind_scale: 0.0,
            ..Default::default()
        };

        // Frame 0: initialize at yaw = 0
        compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
        springs.step(
            &model,
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::ZERO,
            false,
            0.0,
            1.0 / 60.0,
            cfg,
            &local_trans,
            &mut local_rots,
            &mut world_mats,
        );

        // Spin CCW (+Y) for 10 frames; trailing ponytail (-Z) must lag toward +X and fling outward (-Z)
        let mut max_lag_x = 0.0f32;
        let mut min_outward_z = 0.0f32;
        for frame in 1..=10 {
            let yaw = frame as f32 * 0.22;
            compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
            springs.step(
                &model,
                Vec3::ZERO,
                Quat::from_axis_angle(Vec3::Y, yaw),
                Vec3::ZERO,
                false,
                frame as f64 / 60.0,
                1.0 / 60.0,
                cfg,
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
            let dir = local_rots[1]
                .rotate_vec3(Vec3::new(0.0, -1.0, 0.0))
                .normalize_or_zero();
            assert!(dir.is_finite());
            max_lag_x = max_lag_x.max(dir.x);
            min_outward_z = min_outward_z.min(dir.z);
        }
        assert!(
            max_lag_x > 0.08,
            "ponytail should visibly lag toward +X on CCW turn, got max_lag_x={max_lag_x}"
        );
        assert!(
            min_outward_z < -0.005,
            "ponytail should fling outward (-Z) from centrifugal arc, got min_outward_z={min_outward_z}"
        );

        // Sudden 180-degree snap must remain finite and bounded
        compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
        springs.step(
            &model,
            Vec3::ZERO,
            Quat::from_axis_angle(Vec3::Y, 10.0 * 0.22 + std::f32::consts::PI),
            Vec3::ZERO,
            false,
            11.0 / 60.0,
            1.0 / 60.0,
            cfg,
            &local_trans,
            &mut local_rots,
            &mut world_mats,
        );
        assert!(local_rots[1].length_sq().is_finite());
    }

    #[test]
    fn plane_collider_and_initial_overlap_clearance_work() {
        let plane = WorldCollider::Plane {
            point: Vec3::new(0.0, 0.0, 0.0),
            normal: Vec3::Z,
        };
        let eff = initial_effective_radius(Vec3::new(0.0, 0.0, 0.1), &plane, 0.02);
        assert!((eff - 0.0).abs() < 1e-6);
        let pushed = resolve_collider_push(Vec3::new(0.0, 0.0, -0.05), &plane, eff, 0.02, Vec3::Z);
        let (pos, n) = pushed.expect("point behind plane must be pushed out");
        assert!((pos.z - 0.02).abs() < 1e-5);
        assert!((n.z - 1.0).abs() < 1e-5);

        // Initial overlap shrinks effective radius instead of disabling collider
        let sphere = WorldCollider::Sphere {
            center: Vec3::ZERO,
            radius: 0.12,
        };
        let shrunk = initial_effective_radius(Vec3::new(0.0, 0.0, 0.08), &sphere, 0.02);
        assert!(shrunk > 0.05 && shrunk < 0.06, "got shrunk={shrunk}");
        assert!(
            resolve_collider_push(Vec3::new(0.0, 0.0, 0.04), &sphere, shrunk, 0.02, Vec3::Z)
                .is_some()
        );
    }

    #[test]
    fn falling_updraft_lifts_spring_chain() {
        let model = build_procedural_test_avatar();
        let mut springs = SpringBoneState::default();
        let mut world_mats = vec![Mat4::IDENTITY; model.nodes.len()];
        let mut local_rots: Vec<Quat> = model.nodes.iter().map(|n| n.rest_rotation).collect();
        let local_trans: Vec<Vec3> = model.nodes.iter().map(|n| n.rest_translation).collect();
        let target_node = model.spring_chains.last().unwrap().joints[0].node;
        let cfg = SpringConfig {
            wind_scale: 0.0,
            ..Default::default()
        };

        for frame in 0..30 {
            compute_fk(&model, &local_trans, &local_rots, &mut world_mats);
            springs.step(
                &model,
                Vec3::new(0.0, 100.0 - frame as f32 * 0.25, 0.0),
                Quat::IDENTITY,
                Vec3::new(0.0, -14.0, 0.0),
                false,
                frame as f64 / 60.0,
                1.0 / 60.0,
                cfg,
                &local_trans,
                &mut local_rots,
                &mut world_mats,
            );
        }
        let dir = local_rots[target_node]
            .rotate_vec3(Vec3::new(0.0, -1.0, 0.0))
            .normalize_or_zero();
        assert!(
            dir.y > -0.95,
            "falling updraft should lift hanging chain upward, got dir={dir:?}"
        );
    }
}
