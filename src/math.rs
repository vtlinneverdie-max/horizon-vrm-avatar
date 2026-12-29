//! Pure-`std` 3D math primitives (column-major matrices, right-handed Y-up).

use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub const fn from_array(a: [f32; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self * (1.0 / len)
        } else {
            Self::ZERO
        }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        self + (rhs - self) * t
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Vec4 {
    fn default() -> Self {
        Self::new(0.0, 0.0, 0.0, 1.0)
    }
}

impl Vec4 {
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }
}

/// Unit quaternion stored as `(x, y, z, w)` matching glTF ordering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    pub const fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    pub const fn from_array(a: [f32; 4]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
            w: a[3],
        }
    }

    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    pub fn length_sq(self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    pub fn normalize(self) -> Self {
        let len = self.length_sq().sqrt();
        if len > 1e-6 && len.is_finite() {
            let inv = 1.0 / len;
            Self::from_xyzw(self.x * inv, self.y * inv, self.z * inv, self.w * inv)
        } else {
            Self::IDENTITY
        }
    }

    pub fn conjugate(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, self.w)
    }

    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        let axis = axis.normalize_or_zero();
        if axis.length_sq() < 1e-6 {
            return Self::IDENTITY;
        }
        let half = angle_rad * 0.5;
        let (s, c) = half.sin_cos();
        Self::from_xyzw(axis.x * s, axis.y * s, axis.z * s, c).normalize()
    }

    pub fn from_euler_yxz(yaw: f32, pitch: f32, roll: f32) -> Self {
        let qy = Self::from_axis_angle(Vec3::Y, yaw);
        let qx = Self::from_axis_angle(Vec3::X, pitch);
        let qz = Self::from_axis_angle(Vec3::Z, roll);
        qy.mul(qx).mul(qz).normalize()
    }

    /// Shortest-arc quaternion rotating normalized vector `from` onto `to`.
    pub fn from_rotation_arc(from: Vec3, to: Vec3) -> Self {
        let f = from.normalize_or_zero();
        let t = to.normalize_or_zero();
        if f.length_sq() < 1e-6 || t.length_sq() < 1e-6 {
            return Self::IDENTITY;
        }
        let dot = f.dot(t);
        if dot > 0.999_99 {
            return Self::IDENTITY;
        }
        if dot < -0.999_99 {
            let mut ortho = Vec3::X.cross(f);
            if ortho.length_sq() < 1e-6 {
                ortho = Vec3::Z.cross(f);
            }
            return Self::from_axis_angle(ortho, std::f32::consts::PI);
        }
        let c = f.cross(t);
        Self::from_xyzw(c.x, c.y, c.z, 1.0 + dot).normalize()
    }

    pub fn mul(self, rhs: Self) -> Self {
        Self::from_xyzw(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    pub fn slerp(self, mut rhs: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mut dot = self.dot(rhs);
        if dot < 0.0 {
            rhs = Self::from_xyzw(-rhs.x, -rhs.y, -rhs.z, -rhs.w);
            dot = -dot;
        }
        if dot > 0.9995 {
            return Self::from_xyzw(
                self.x + (rhs.x - self.x) * t,
                self.y + (rhs.y - self.y) * t,
                self.z + (rhs.z - self.z) * t,
                self.w + (rhs.w - self.w) * t,
            )
            .normalize();
        }
        let theta_0 = dot.clamp(-1.0, 1.0).acos();
        let sin_theta_0 = theta_0.sin();
        if sin_theta_0.abs() < 1e-6 {
            return self.normalize();
        }
        let theta = theta_0 * t;
        let sin_theta = theta.sin();
        let s0 = theta.cos() - dot * sin_theta / sin_theta_0;
        let s1 = sin_theta / sin_theta_0;
        Self::from_xyzw(
            self.x * s0 + rhs.x * s1,
            self.y * s0 + rhs.y * s1,
            self.z * s0 + rhs.z * s1,
            self.w * s0 + rhs.w * s1,
        )
        .normalize()
    }

    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }
}

/// Column-major 4x4 transformation matrix (`m[col][row]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    pub const fn from_cols_array(a: [f32; 16]) -> Self {
        Self {
            cols: [
                [a[0], a[1], a[2], a[3]],
                [a[4], a[5], a[6], a[7]],
                [a[8], a[9], a[10], a[11]],
                [a[12], a[13], a[14], a[15]],
            ],
        }
    }

    pub const fn to_cols_array(self) -> [f32; 16] {
        [
            self.cols[0][0],
            self.cols[0][1],
            self.cols[0][2],
            self.cols[0][3],
            self.cols[1][0],
            self.cols[1][1],
            self.cols[1][2],
            self.cols[1][3],
            self.cols[2][0],
            self.cols[2][1],
            self.cols[2][2],
            self.cols[2][3],
            self.cols[3][0],
            self.cols[3][1],
            self.cols[3][2],
            self.cols[3][3],
        ]
    }

    pub fn from_trs(t: Vec3, r: Quat, s: Vec3) -> Self {
        let q = r.normalize();
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        Self {
            cols: [
                [(1.0 - (yy + zz)) * s.x, (xy + wz) * s.x, (xz - wy) * s.x, 0.0],
                [(xy - wz) * s.y, (1.0 - (xx + zz)) * s.y, (yz + wx) * s.y, 0.0],
                [(xz + wy) * s.z, (yz - wx) * s.z, (1.0 - (xx + yy)) * s.z, 0.0],
                [t.x, t.y, t.z, 1.0],
            ],
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                out[c][r] = self.cols[0][r] * rhs.cols[c][0]
                    + self.cols[1][r] * rhs.cols[c][1]
                    + self.cols[2][r] * rhs.cols[c][2]
                    + self.cols[3][r] * rhs.cols[c][3];
            }
        }
        Self { cols: out }
    }

    pub fn translation(self) -> Vec3 {
        Vec3::new(self.cols[3][0], self.cols[3][1], self.cols[3][2])
    }

    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.cols[0][0] * p.x + self.cols[1][0] * p.y + self.cols[2][0] * p.z + self.cols[3][0],
            self.cols[0][1] * p.x + self.cols[1][1] * p.y + self.cols[2][1] * p.z + self.cols[3][1],
            self.cols[0][2] * p.x + self.cols[1][2] * p.y + self.cols[2][2] * p.z + self.cols[3][2],
        )
    }

    pub fn transform_dir(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.cols[0][0] * v.x + self.cols[1][0] * v.y + self.cols[2][0] * v.z,
            self.cols[0][1] * v.x + self.cols[1][1] * v.y + self.cols[2][1] * v.z,
            self.cols[0][2] * v.x + self.cols[1][2] * v.y + self.cols[2][2] * v.z,
        )
    }

    /// Decomposes a standard affine TRS matrix into `(translation, rotation, scale)`.
    pub fn decompose_trs(self) -> (Vec3, Quat, Vec3) {
        let t = self.translation();
        let c0 = Vec3::new(self.cols[0][0], self.cols[0][1], self.cols[0][2]);
        let c1 = Vec3::new(self.cols[1][0], self.cols[1][1], self.cols[1][2]);
        let c2 = Vec3::new(self.cols[2][0], self.cols[2][1], self.cols[2][2]);

        let sx = c0.length();
        let sy = c1.length();
        let sz = c2.length();
        let s = Vec3::new(
            if sx > 1e-6 { sx } else { 1.0 },
            if sy > 1e-6 { sy } else { 1.0 },
            if sz > 1e-6 { sz } else { 1.0 },
        );

        let m00 = c0.x / s.x;
        let m10 = c0.y / s.x;
        let m20 = c0.z / s.x;
        let m01 = c1.x / s.y;
        let m11 = c1.y / s.y;
        let m21 = c1.z / s.y;
        let m02 = c2.x / s.z;
        let m12 = c2.y / s.z;
        let m22 = c2.z / s.z;

        let trace = m00 + m11 + m22;
        let q = if trace > 0.0 {
            let k = (trace + 1.0).sqrt() * 2.0;
            Quat::from_xyzw((m21 - m12) / k, (m02 - m20) / k, (m10 - m01) / k, 0.25 * k)
        } else if m00 > m11 && m00 > m22 {
            let k = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Quat::from_xyzw(0.25 * k, (m01 + m10) / k, (m02 + m20) / k, (m21 - m12) / k)
        } else if m11 > m22 {
            let k = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Quat::from_xyzw((m01 + m10) / k, 0.25 * k, (m12 + m21) / k, (m02 - m20) / k)
        } else {
            let k = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Quat::from_xyzw((m02 + m20) / k, (m12 + m21) / k, 0.25 * k, (m10 - m01) / k)
        };
        (t, q.normalize(), s)
    }

    /// Extract normalized rotation quaternion (ignoring scale).
    pub fn rotation_quat(self) -> Quat {
        self.decompose_trs().1
    }

    /// Compute the inverse of a rigid-body TRS matrix (works for non-zero uniform/non-uniform scale).
    pub fn inverse_trs(self) -> Self {
        let (t, r, s) = self.decompose_trs();
        let inv_r = r.conjugate();
        let inv_s = Vec3::new(1.0 / s.x, 1.0 / s.y, 1.0 / s.z);
        let inv_t_rot = inv_r.rotate_vec3(-t);
        let inv_t = Vec3::new(inv_t_rot.x * inv_s.x, inv_t_rot.y * inv_s.y, inv_t_rot.z * inv_s.z);
        let r_mat = Self::from_trs(Vec3::ZERO, inv_r, Vec3::new(1.0, 1.0, 1.0));
        let s_mat = Self::from_trs(Vec3::ZERO, Quat::IDENTITY, inv_s);
        let mut out = s_mat.mul(r_mat);
        out.cols[3][0] = inv_t.x;
        out.cols[3][1] = inv_t.y;
        out.cols[3][2] = inv_t.z;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat4_trs_roundtrip() {
        let t = Vec3::new(1.5, -2.0, 3.25);
        let r = Quat::from_euler_yxz(0.6, -0.35, 0.2);
        let s = Vec3::new(1.0, 1.0, 1.0);
        let m = Mat4::from_trs(t, r, s);
        let inv = m.inverse_trs();
        let p = Vec3::new(0.4, 1.7, -0.9);
        let round = inv.transform_point(m.transform_point(p));
        assert!((round.x - p.x).abs() < 1e-4);
        assert!((round.y - p.y).abs() < 1e-4);
        assert!((round.z - p.z).abs() < 1e-4);
    }

    #[test]
    fn quat_rotation_arc() {
        let a = Vec3::new(0.0, -1.0, 0.0);
        let b = Vec3::new(0.5, -0.8, 0.3).normalize_or_zero();
        let q = Quat::from_rotation_arc(a, b);
        let rotated = q.rotate_vec3(a);
        assert!((rotated - b).length() < 1e-4);
    }

    #[test]
    fn vec3_lerp_clamps_and_interpolates() {
        let a = Vec3::new(0.0, 2.0, -4.0);
        let b = Vec3::new(10.0, 6.0, 4.0);
        assert_eq!(a.lerp(b, -0.5), a);
        assert_eq!(a.lerp(b, 1.5), b);
        let mid = a.lerp(b, 0.25);
        assert!((mid - Vec3::new(2.5, 3.0, -2.0)).length() < 1e-5);
    }

    #[test]
    fn quat_slerp_shortest_arc() {
        let q0 = Quat::from_axis_angle(Vec3::Y, 0.2);
        let q1 = Quat::from_axis_angle(Vec3::Y, 1.0);
        // Negated quaternion represents the same orientation in the opposite hemisphere.
        let q1_neg = Quat::from_xyzw(-q1.x, -q1.y, -q1.z, -q1.w);
        let mid_pos = q0.slerp(q1, 0.5);
        let mid_neg = q0.slerp(q1_neg, 0.5);
        let expected = Quat::from_axis_angle(Vec3::Y, 0.6);
        assert!(mid_pos.dot(expected).abs() > 0.9999);
        assert!(mid_neg.dot(expected).abs() > 0.9999);
        // Very close quaternions use linear fallback cleanly.
        let q_near = Quat::from_axis_angle(Vec3::Y, 0.2005);
        let near_mid = q0.slerp(q_near, 0.5);
        assert!((near_mid.length_sq() - 1.0).abs() < 1e-5);
    }
}
