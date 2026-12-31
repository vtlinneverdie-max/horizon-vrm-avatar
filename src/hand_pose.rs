//! Procedural natural hand & 30-finger pose system (`HandPoseRig` + `HandPoseController`).
//!
//! Automatically derives palm-ward curl and spread axes in each finger bone's local space from the
//! model's rest pose, guaranteeing anatomically correct curling across VRM 0.x, VRM 1.0, VRoid,
//! and converted MMD/anime rigs.

use crate::anim::{DampedScalar, ItemUseKind, PoseInput, detect_arm_swings};
use crate::math::{Mat4, Quat, Vec3};
use crate::vrm::{FingerBones, HandBones, VrmModel, VrmVersion};

/// High-level hand gesture presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HandGesture {
    /// Classic anime graceful progressive curl from index to pinky (idle/walk/run default).
    #[default]
    Relaxed,
    /// Clenched fist during attack/mining arm swings.
    Fist,
    /// Cylindrical grip for holding items, blocking, or riding.
    HoldItem,
    /// Pinch / half-grip for drawing a bowstring.
    BowString,
    /// Slightly opened hand for balance while jumping, falling, gliding, or crouching.
    OpenBalance,
    /// Gently cupped, fingers brought together for swimming strokes.
    Swim,
}

/// Target curl `[proximal, intermediate, distal]` (rad) and proximal spread (rad) for all 5 digits:
/// `[thumb, index, middle, ring, little]`.
#[derive(Clone, Copy, Debug)]
struct HandPoseTargets {
    curl: [[f32; 3]; 5],
    spread: [f32; 5],
    breath_scale: f32,
}

impl HandGesture {
    fn targets(self) -> HandPoseTargets {
        match self {
            HandGesture::Relaxed => HandPoseTargets {
                curl: [
                    [0.14, 0.16, 0.18], // thumb (gentle natural curve, clears palm)
                    [0.18, 0.24, 0.16], // index
                    [0.26, 0.34, 0.22], // middle
                    [0.36, 0.44, 0.28], // ring
                    [0.46, 0.54, 0.34], // little
                ],
                spread: [0.0, -0.045, -0.008, 0.025, 0.055],
                breath_scale: 1.0,
            },
            HandGesture::Fist => HandPoseTargets {
                curl: [
                    [0.42, 0.55, 0.55], // thumb wrapped outside curled fingers
                    [1.15, 1.35, 0.95], // index
                    [1.15, 1.35, 0.95], // middle
                    [1.15, 1.35, 0.95], // ring
                    [1.15, 1.35, 0.95], // little
                ],
                spread: [0.0; 5],
                breath_scale: 0.2,
            },
            HandGesture::HoldItem => HandPoseTargets {
                curl: [
                    [0.32, 0.38, 0.30], // thumb opposing grip
                    [0.75, 0.95, 0.65], // index
                    [0.75, 0.95, 0.65], // middle
                    [0.75, 0.95, 0.65], // ring
                    [0.75, 0.95, 0.65], // little
                ],
                spread: [0.0, -0.015, 0.0, 0.010, 0.020],
                breath_scale: 0.4,
            },
            HandGesture::BowString => HandPoseTargets {
                // Pinching/hooking bowstring with index & middle, ring/little half-curled.
                curl: [
                    [0.24, 0.30, 0.25], // thumb
                    [0.55, 0.85, 0.70], // index hook
                    [0.58, 0.88, 0.72], // middle hook
                    [0.45, 0.60, 0.45], // ring
                    [0.50, 0.65, 0.48], // little
                ],
                spread: [0.0, -0.02, 0.0, 0.02, 0.04],
                breath_scale: 0.3,
            },
            HandGesture::OpenBalance => HandPoseTargets {
                // Relaxed * 0.45 with slightly wider natural spread.
                curl: [
                    [0.06, 0.07, 0.08],
                    [0.18 * 0.45, 0.24 * 0.45, 0.16 * 0.45],
                    [0.26 * 0.45, 0.34 * 0.45, 0.22 * 0.45],
                    [0.36 * 0.45, 0.44 * 0.45, 0.28 * 0.45],
                    [0.46 * 0.45, 0.54 * 0.45, 0.34 * 0.45],
                ],
                spread: [0.0, -0.085, -0.015, 0.045, 0.100],
                breath_scale: 1.0,
            },
            HandGesture::Swim => HandPoseTargets {
                // Gently cupped and brought together for water strokes.
                curl: [
                    [0.18, 0.14, 0.12],
                    [0.12, 0.16, 0.12],
                    [0.14, 0.18, 0.14],
                    [0.16, 0.20, 0.15],
                    [0.18, 0.22, 0.16],
                ],
                spread: [0.0, 0.015, 0.0, -0.010, -0.025],
                breath_scale: 0.5,
            },
        }
    }
}

/// Precomputed local-space curl & spread axes for one phalanx bone.
#[derive(Clone, Copy, Debug)]
struct PhalanxRig {
    node: usize,
    curl_axis_local: Vec3,
    spread_axis_local: Vec3,
}

#[derive(Clone, Copy, Debug, Default)]
struct FingerRig {
    phalanxes: [Option<PhalanxRig>; 3],
}

/// Precomputed local-space finger axes for one hand (`[thumb, index, middle, ring, little]`).
#[derive(Clone, Copy, Debug, Default)]
struct SideHandRig {
    digits: [FingerRig; 5],
    bone_count: usize,
}

/// Rest-pose-derived local-space curl & spread rig for both hands.
#[derive(Clone, Copy, Debug, Default)]
pub struct HandPoseRig {
    left: SideHandRig,
    right: SideHandRig,
}

impl HandPoseRig {
    pub fn build(model: &VrmModel, rest_world_mats: &[Mat4]) -> Self {
        let hb = model.humanoid;
        let left = build_side_rig(
            model,
            rest_world_mats,
            hb.left_hand,
            hb.left_lower_arm,
            hb.left_fingers,
            true,
        );
        let right = build_side_rig(
            model,
            rest_world_mats,
            hb.right_hand,
            hb.right_lower_arm,
            hb.right_fingers,
            false,
        );
        Self { left, right }
    }

    pub fn has_left(&self) -> bool {
        self.left.bone_count > 0
    }

    pub fn has_right(&self) -> bool {
        self.right.bone_count > 0
    }
}

fn node_world_pos(rest_world_mats: &[Mat4], idx: Option<usize>) -> Option<Vec3> {
    idx.and_then(|i| rest_world_mats.get(i).map(|m| m.translation()))
}

fn build_side_rig(
    model: &VrmModel,
    rest_world_mats: &[Mat4],
    hand_node: Option<usize>,
    lower_arm_node: Option<usize>,
    fingers: HandBones,
    is_left: bool,
) -> SideHandRig {
    if fingers.count() == 0 {
        return SideHandRig::default();
    }

    let hand_pos = node_world_pos(rest_world_mats, hand_node);
    let idx_pos = node_world_pos(rest_world_mats, fingers.index.proximal);
    let mid_pos = node_world_pos(rest_world_mats, fingers.middle.proximal);
    let rng_pos = node_world_pos(rest_world_mats, fingers.ring.proximal);
    let lit_pos = node_world_pos(rest_world_mats, fingers.little.proximal);

    // 1. Hand forward vector `f`: wrist -> middle proximal (with fallbacks).
    let fallback_f = match (model.version, is_left) {
        (VrmVersion::Vrm0, true) => Vec3::new(-1.0, 0.0, 0.0),
        (VrmVersion::Vrm0, false) => Vec3::new(1.0, 0.0, 0.0),
        (_, true) => Vec3::new(1.0, 0.0, 0.0),
        (_, false) => Vec3::new(-1.0, 0.0, 0.0),
    };
    let mut f = Vec3::ZERO;
    if let Some(hp) = hand_pos {
        if let Some(mp) = mid_pos {
            f = (mp - hp).normalize_or_zero();
        }
        if f.length_sq() < 1e-6 {
            let mut sum = Vec3::ZERO;
            let mut cnt = 0.0;
            for p in [idx_pos, rng_pos, lit_pos].into_iter().flatten() {
                sum = sum + (p - hp);
                cnt += 1.0;
            }
            if cnt > 0.0 {
                f = (sum * (1.0 / cnt)).normalize_or_zero();
            }
        }
        if f.length_sq() < 1e-6
            && let Some(la_pos) = node_world_pos(rest_world_mats, lower_arm_node)
        {
            f = (hp - la_pos).normalize_or_zero();
        }
    }
    if f.length_sq() < 1e-6 {
        f = fallback_f;
    }

    // 2. Across-knuckle vector `s`: index proximal -> little proximal (orthogonalized to `f`).
    let fallback_s = match model.version {
        VrmVersion::Vrm0 => Vec3::new(0.0, 0.0, 1.0),
        VrmVersion::Vrm1 | VrmVersion::GenericGltf => Vec3::new(0.0, 0.0, -1.0),
    };
    let raw_s = match (idx_pos, lit_pos) {
        (Some(i), Some(l)) => l - i,
        _ => match (idx_pos, rng_pos) {
            (Some(i), Some(r)) => r - i,
            _ => match (mid_pos, lit_pos) {
                (Some(m), Some(l)) => l - m,
                _ => match (idx_pos, mid_pos) {
                    (Some(i), Some(m)) => m - i,
                    _ => fallback_s,
                },
            },
        },
    };
    let mut s = (raw_s - f * raw_s.dot(f)).normalize_or_zero();
    if s.length_sq() < 1e-6 {
        s = (fallback_s - f * fallback_s.dot(f)).normalize_or_zero();
    }
    if s.length_sq() < 1e-6 {
        s = Vec3::Z;
    }

    // 3. Universal chirality identity (invariant to VRM 0.x/1.0, T-pose, A-pose, or hand roll):
    //    - Left hand:  n_palm = normalize(s × f), curl_axis = f × n_palm = +s
    //    - Right hand: n_palm = normalize(f × s), curl_axis = f × n_palm = -s
    //    - Spread axis (both hands): spread_axis = normalize(f × s), so +angle fans toward little finger.
    let n_palm = if is_left {
        s.cross(f).normalize_or_zero()
    } else {
        f.cross(s).normalize_or_zero()
    };
    let finger_curl_world = f.cross(n_palm).normalize_or_zero();
    let finger_spread_world = f.cross(s).normalize_or_zero();

    // 4. Thumb axis: curls diagonally toward palm + across toward little finger (opposition).
    let thumb_dir_world = {
        let p0 = node_world_pos(rest_world_mats, fingers.thumb.proximal);
        let p1 = node_world_pos(rest_world_mats, fingers.thumb.intermediate)
            .or_else(|| node_world_pos(rest_world_mats, fingers.thumb.distal));
        let d = match (p0, p1) {
            (Some(a), Some(b)) => (b - a).normalize_or_zero(),
            _ => Vec3::ZERO,
        };
        if d.length_sq() > 1e-6 {
            d
        } else {
            (f * 0.75 - s * 0.66).normalize_or_zero()
        }
    };
    let thumb_oppose_dir = (n_palm * 0.65 + s * 0.76).normalize_or_zero();
    let mut thumb_curl_world = thumb_dir_world.cross(thumb_oppose_dir).normalize_or_zero();
    if thumb_curl_world.length_sq() < 1e-6 {
        thumb_curl_world = finger_curl_world;
    }

    let mut out = SideHandRig::default();
    let digit_bones: [FingerBones; 5] = [
        fingers.thumb,
        fingers.index,
        fingers.middle,
        fingers.ring,
        fingers.little,
    ];

    for (d_idx, fb) in digit_bones.iter().enumerate() {
        let curl_w = if d_idx == 0 {
            thumb_curl_world
        } else {
            finger_curl_world
        };
        let nodes = [fb.proximal, fb.intermediate, fb.distal];
        for (p_idx, node_opt) in nodes.into_iter().enumerate() {
            if let Some(node) = node_opt
                && node < rest_world_mats.len()
            {
                let world_rot = rest_world_mats[node].rotation_quat().normalize();
                let inv_rot = world_rot.conjugate();
                let curl_local = inv_rot.rotate_vec3(curl_w).normalize_or_zero();
                let spread_local = inv_rot.rotate_vec3(finger_spread_world).normalize_or_zero();
                if curl_local.length_sq() > 1e-6 {
                    out.digits[d_idx].phalanxes[p_idx] = Some(PhalanxRig {
                        node,
                        curl_axis_local: curl_local,
                        spread_axis_local: if spread_local.length_sq() > 1e-6 {
                            spread_local
                        } else {
                            Vec3::Y
                        },
                    });
                    out.bone_count += 1;
                }
            }
        }
    }

    out
}

#[derive(Clone, Copy, Debug, Default)]
struct SideHandState {
    gesture: HandGesture,
    curl: [[DampedScalar; 3]; 5],
    spread: [DampedScalar; 5],
    breath_scale: DampedScalar,
    initialized: bool,
}

impl SideHandState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn update(&mut self, target_gesture: HandGesture, dt: f32) {
        self.gesture = target_gesture;
        let t = target_gesture.targets();
        if !self.initialized {
            for d in 0..5 {
                for p in 0..3 {
                    self.curl[d][p].reset(t.curl[d][p]);
                }
                self.spread[d].reset(t.spread[d]);
            }
            self.breath_scale.reset(t.breath_scale);
            self.initialized = true;
            return;
        }
        // Smooth damped transition (~0.10s) between hand gestures.
        const SMOOTH_TIME: f32 = 0.065; // ~0.10-0.15s visual settle
        for d in 0..5 {
            for p in 0..3 {
                self.curl[d][p].update(t.curl[d][p], SMOOTH_TIME, dt);
            }
            self.spread[d].update(t.spread[d], SMOOTH_TIME, dt);
        }
        self.breath_scale.update(t.breath_scale, 0.10, dt);
    }

    fn apply(&self, rig: &SideHandRig, time_sec: f64, local_rots: &mut [Quat]) {
        if rig.bone_count == 0 {
            return;
        }
        const BREATH_OMEGA: f32 = 2.1; // matches procedural torso breath frequency
        const BREATH_AMP: f32 = 0.03;
        let breath_amp = BREATH_AMP * self.breath_scale.value.clamp(0.0, 1.0);
        let t = time_sec as f32;

        for (d_idx, finger_rig) in rig.digits.iter().enumerate() {
            // Phase-staggered micro-breathing from index (1) to little (4) with 0.15s delay per finger.
            let phase_delay = if d_idx == 0 {
                0.0
            } else {
                (d_idx - 1) as f32 * 0.15
            };
            let finger_breath_w = if d_idx == 0 { 0.45 } else { 1.0 };
            let breath_wave = ((t - phase_delay) * BREATH_OMEGA).sin() * breath_amp * finger_breath_w;

            for (p_idx, phalanx_opt) in finger_rig.phalanxes.iter().enumerate() {
                let Some(phalanx) = phalanx_opt else {
                    continue;
                };
                if phalanx.node >= local_rots.len() {
                    continue;
                }
                // Slightly stronger micro-relaxation toward the fingertips.
                let phalanx_breath_scale = match p_idx {
                    0 => 0.55,
                    1 => 0.85,
                    _ => 1.0,
                };
                let curl_angle = (self.curl[d_idx][p_idx].value + breath_wave * phalanx_breath_scale)
                    .clamp(-0.15, 1.65);
                let mut q_delta = Quat::from_axis_angle(phalanx.curl_axis_local, curl_angle);
                if p_idx == 0 {
                    let spread_angle = self.spread[d_idx].value;
                    if spread_angle.abs() > 1e-4 {
                        q_delta = Quat::from_axis_angle(phalanx.spread_axis_local, spread_angle)
                            .mul(q_delta);
                    }
                }
                local_rots[phalanx.node] = local_rots[phalanx.node].mul(q_delta).normalize();
            }
        }
    }
}

/// Independent left/right hand gesture controller with smooth damping and micro-breathing.
#[derive(Clone, Debug, Default)]
pub struct HandPoseController {
    rig: HandPoseRig,
    left: SideHandState,
    right: SideHandState,
}

impl HandPoseController {
    pub fn rebuild(&mut self, model: &VrmModel, rest_world_mats: &[Mat4]) {
        self.rig = HandPoseRig::build(model, rest_world_mats);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    /// Selects independent left/right hand gestures from `PoseInput` and advances damped weights.
    pub fn update(&mut self, pose: &PoseInput, dt: f32) {
        if pose.sleeping {
            self.left.update(HandGesture::Relaxed, dt);
            self.right.update(HandGesture::Relaxed, dt);
            return;
        }

        let base = if pose.swimming {
            HandGesture::Swim
        } else if pose.riding {
            HandGesture::HoldItem
        } else if !pose.on_ground || pose.gliding || pose.crouching {
            HandGesture::OpenBalance
        } else {
            HandGesture::Relaxed
        };

        let (left_swing, right_swing) = detect_arm_swings(pose);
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
        let use_is_right = pose.item_use_is_offhand == pose.main_arm_left;

        let (left_gesture, right_gesture) =
            if matches!(pose.item_use_kind, ItemUseKind::Bow | ItemUseKind::Crossbow) {
                if use_is_right {
                    (HandGesture::BowString, HandGesture::HoldItem)
                } else {
                    (HandGesture::HoldItem, HandGesture::BowString)
                }
            } else {
                let left_g = if left_swing {
                    if left_has_item {
                        HandGesture::HoldItem
                    } else {
                        HandGesture::Fist
                    }
                } else if left_has_item
                    || (pose.blocking && !use_is_right)
                    || (pose.item_use_kind != ItemUseKind::None && !use_is_right)
                {
                    HandGesture::HoldItem
                } else {
                    base
                };
                let right_g = if right_swing {
                    if right_has_item {
                        HandGesture::HoldItem
                    } else {
                        HandGesture::Fist
                    }
                } else if right_has_item
                    || (pose.blocking && use_is_right)
                    || (pose.item_use_kind != ItemUseKind::None && use_is_right)
                {
                    HandGesture::HoldItem
                } else {
                    base
                };
                (left_g, right_g)
            };

        self.left.update(left_gesture, dt);
        self.right.update(right_gesture, dt);
    }

    /// Applies the hand layer to `local_rots` for each hand enabled by `(apply_left, apply_right)`.
    pub fn apply(
        &self,
        time_sec: f64,
        apply_left: bool,
        apply_right: bool,
        local_rots: &mut [Quat],
    ) {
        if apply_left && self.rig.has_left() {
            self.left.apply(&self.rig.left, time_sec, local_rots);
        }
        if apply_right && self.rig.has_right() {
            self.right.apply(&self.rig.right, time_sec, local_rots);
        }
    }
}

/// Returns `true` if `node_idx` belongs to any finger bone in `hand`.
pub fn hand_bones_contains(hand: HandBones, node_idx: usize) -> bool {
    let digits = [hand.thumb, hand.index, hand.middle, hand.ring, hand.little];
    digits.iter().any(|f| {
        f.proximal == Some(node_idx)
            || f.intermediate == Some(node_idx)
            || f.distal == Some(node_idx)
    })
}

/// Returns `true` if a canonical VRM 1.0 humanoid bone name is a left-hand finger bone.
pub fn is_left_finger_bone_name(name: &str) -> bool {
    name.starts_with("leftThumb")
        || name.starts_with("leftIndex")
        || name.starts_with("leftMiddle")
        || name.starts_with("leftRing")
        || name.starts_with("leftLittle")
}

/// Returns `true` if a canonical VRM 1.0 humanoid bone name is a right-hand finger bone.
pub fn is_right_finger_bone_name(name: &str) -> bool {
    name.starts_with("rightThumb")
        || name.starts_with("rightIndex")
        || name.starts_with("rightMiddle")
        || name.starts_with("rightRing")
        || name.starts_with("rightLittle")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vrm::{HumanoidBones, VrmNode};

    fn make_hand_test_model(version: VrmVersion) -> (VrmModel, Vec<Mat4>) {
        let sign = match version {
            VrmVersion::Vrm0 => -1.0,
            _ => 1.0,
        };
        // Build minimal left & right hand with index/middle/little/thumb proximals in T-pose.
        // VRM 1.0: left = +X, front = +Z; VRM 0.x: left = -X, front = -Z.
        let mut nodes = Vec::new();
        let mut mats = Vec::new();
        let push_node = |nodes: &mut Vec<VrmNode>, mats: &mut Vec<Mat4>, pos: Vec3| -> usize {
            let idx = nodes.len();
            nodes.push(VrmNode {
                name: format!("n{idx}"),
                parent: None,
                children: Vec::new(),
                rest_translation: pos,
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::new(1.0, 1.0, 1.0),
            });
            mats.push(Mat4::from_trs(pos, Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)));
            idx
        };

        let mut hb = HumanoidBones::default();
        // Left hand
        hb.left_hand = Some(push_node(&mut nodes, &mut mats, Vec3::new(0.5 * sign, 1.0, 0.0)));
        hb.left_fingers.index.proximal = Some(push_node(
            &mut nodes,
            &mut mats,
            Vec3::new(0.6 * sign, 1.0, 0.04 * sign),
        ));
        hb.left_fingers.middle.proximal = Some(push_node(
            &mut nodes,
            &mut mats,
            Vec3::new(0.6 * sign, 1.0, 0.0),
        ));
        hb.left_fingers.little.proximal = Some(push_node(
            &mut nodes,
            &mut mats,
            Vec3::new(0.6 * sign, 1.0, -0.04 * sign),
        ));
        // Right hand
        hb.right_hand = Some(push_node(&mut nodes, &mut mats, Vec3::new(-0.5 * sign, 1.0, 0.0)));
        hb.right_fingers.index.proximal = Some(push_node(
            &mut nodes,
            &mut mats,
            Vec3::new(-0.6 * sign, 1.0, 0.04 * sign),
        ));
        hb.right_fingers.middle.proximal = Some(push_node(
            &mut nodes,
            &mut mats,
            Vec3::new(-0.6 * sign, 1.0, 0.0),
        ));
        hb.right_fingers.little.proximal = Some(push_node(
            &mut nodes,
            &mut mats,
            Vec3::new(-0.6 * sign, 1.0, -0.04 * sign),
        ));

        let mut model = crate::vrm::build_procedural_test_avatar();
        model.version = version;
        model.nodes = nodes;
        model.humanoid = hb;
        (model, mats)
    }

    #[test]
    fn curl_always_bends_fingers_toward_palm_for_vrm0_and_vrm1() {
        for version in [VrmVersion::Vrm0, VrmVersion::Vrm1] {
            let (model, mats) = make_hand_test_model(version);
            let rig = HandPoseRig::build(&model, &mats);
            let sign = match version {
                VrmVersion::Vrm0 => -1.0,
                _ => 1.0,
            };

            // Left middle finger extends along (+sign, 0, 0); positive curl must bend it toward -Y (palm).
            let left_mid = rig.left.digits[2].phalanxes[0].unwrap();
            let q_l = Quat::from_axis_angle(left_mid.curl_axis_local, 0.5);
            let bent_l = q_l.rotate_vec3(Vec3::new(sign, 0.0, 0.0));
            assert!(bent_l.y < -0.4, "Left finger bent wrong way for {version:?}: {bent_l:?}");

            // Right middle finger extends along (-sign, 0, 0); positive curl must bend it toward -Y (palm).
            let right_mid = rig.right.digits[2].phalanxes[0].unwrap();
            let q_r = Quat::from_axis_angle(right_mid.curl_axis_local, 0.5);
            let bent_r = q_r.rotate_vec3(Vec3::new(-sign, 0.0, 0.0));
            assert!(bent_r.y < -0.4, "Right finger bent wrong way for {version:?}: {bent_r:?}");
        }
    }
}
