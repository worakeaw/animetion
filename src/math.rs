//! Compact 3D vector/matrix math, easing, and camera/lighting transforms.
use std::ops::{Add, Mul, Sub};

#[derive(Copy, Clone, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[inline(always)]
pub const fn v3(x: f32, y: f32, z: f32) -> Vec3 { Vec3 { x, y, z } }

impl Vec3 {
    #[inline(always)] pub fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline(always)] pub fn cross(self, o: Self) -> Self {
        v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline(always)] pub fn len(self) -> f32 { self.dot(self).sqrt() }
    #[inline(always)] pub fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-8 { self * (1.0 / l) } else { self }
    }
    #[inline(always)] pub fn rot_y(self, yaw_deg: f32) -> Self {
        if yaw_deg.abs() < 1e-4 { return self; }
        let (s, c) = yaw_deg.to_radians().sin_cos();
        v3(self.x * c + self.z * s, self.y, -self.x * s + self.z * c)
    }
}

impl Add for Vec3 { type Output = Self; #[inline(always)] fn add(self, o: Self) -> Self { v3(self.x + o.x, self.y + o.y, self.z + o.z) } }
impl Sub for Vec3 { type Output = Self; #[inline(always)] fn sub(self, o: Self) -> Self { v3(self.x - o.x, self.y - o.y, self.z - o.z) } }
impl Mul<f32> for Vec3 { type Output = Self; #[inline(always)] fn mul(self, s: f32) -> Self { v3(self.x * s, self.y * s, self.z * s) } }

#[derive(Copy, Clone, Debug)]
pub struct Mat4(pub [[f32; 4]; 4]);

impl Mat4 {
    #[inline(always)]
    pub fn mul_mat(&self, b: &Mat4) -> Mat4 {
        let mut r = [[0.0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                r[i][j] = self.0[i][0] * b.0[0][j] + self.0[i][1] * b.0[1][j]
                        + self.0[i][2] * b.0[2][j] + self.0[i][3] * b.0[3][j];
            }
        }
        Mat4(r)
    }
    #[inline(always)]
    pub fn mul_v3_dir(&self, v: Vec3) -> Vec3 {
        v3(
            self.0[0][0] * v.x + self.0[0][1] * v.y + self.0[0][2] * v.z,
            self.0[1][0] * v.x + self.0[1][1] * v.y + self.0[1][2] * v.z,
            self.0[2][0] * v.x + self.0[2][1] * v.y + self.0[2][2] * v.z,
        )
    }
    #[inline(always)]
    pub fn mul_v3_proj(&self, p: Vec3) -> (f32, f32, f32, f32) {
        let m = &self.0;
        (
            m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
            m[3][0] * p.x + m[3][1] * p.y + m[3][2] * p.z + m[3][3],
        )
    }
}

#[inline(always)] pub fn ease_in_out(t: f32) -> f32 { let u = t.clamp(0.0, 1.0); u * u * (3.0 - 2.0 * u) }
#[inline(always)] pub fn lerpf(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }

pub fn look_at(eye: Vec3, target: Vec3) -> Mat4 {
    let f = (target - eye).norm();
    let mut r = f.cross(v3(0.0, 1.0, 0.0)).norm();
    if r.len() < 1e-5 { r = v3(1.0, 0.0, 0.0); }
    let u = r.cross(f);
    Mat4([
        [r.x,  r.y,  r.z,  -r.dot(eye)],
        [u.x,  u.y,  u.z,  -u.dot(eye)],
        [-f.x, -f.y, -f.z,  f.dot(eye)],
        [0.0,  0.0,  0.0,   1.0],
    ])
}

pub fn perspective(focal_mm: f32, w: usize, h: usize, near: f32, far: f32) -> Mat4 {
    let aspect = w as f32 / h as f32;
    let tan_hx = (36.0 / (2.0 * focal_mm)).atan().tan();
    let tan_hy = tan_hx / aspect;
    Mat4([
        [1.0 / tan_hx, 0.0, 0.0, 0.0],
        [0.0, 1.0 / tan_hy, 0.0, 0.0],
        [0.0, 0.0, -(far + near) / (far - near), -(2.0 * far * near) / (far - near)],
        [0.0, 0.0, -1.0, 0.0],
    ])
}

pub fn ortho(l: f32, r: f32, b: f32, t: f32, n: f32, f: f32) -> Mat4 {
    Mat4([
        [2.0 / (r - l), 0.0, 0.0, -(r + l) / (r - l)],
        [0.0, 2.0 / (t - b), 0.0, -(t + b) / (t - b)],
        [0.0, 0.0, -2.0 / (f - n), -(f + n) / (f - n)],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

pub fn sun_dir(azimuth_deg: f32, elevation_deg: f32) -> Vec3 {
    let (saz, caz) = azimuth_deg.to_radians().sin_cos();
    let (sel, cel) = elevation_deg.to_radians().sin_cos();
    v3(cel * saz, sel, cel * caz).norm()
}
