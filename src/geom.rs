//! Concise procedural primitives, Medieval Modular Kit & articulated humanoid_v1 Knight builder.
use std::f32::consts::TAU;
use crate::math::{v3, Vec3};
use crate::raster::Tri;

pub const SEM_GROUND: u8 = 1;
pub const SEM_ROAD: u8 = 2;
pub const SEM_WATER: u8 = 3;
pub const SEM_WALL: u8 = 4;
pub const SEM_ROOF: u8 = 5;
pub const SEM_TOWER: u8 = 6;
pub const SEM_DOOR: u8 = 7;
pub const SEM_PROP: u8 = 8;
pub const SEM_FOLIAGE: u8 = 9;
pub const SEM_CHAR: u8 = 10;
pub const SEM_WEAPON: u8 = 11;
pub const SEM_SHIELD: u8 = 12;

const BOX_F: [(usize, usize, usize); 12] = [
    (4,5,6),(4,6,7),(1,0,3),(1,3,2),(5,1,2),(5,2,6),
    (0,4,7),(0,7,3),(7,6,2),(7,2,3),(0,1,5),(0,5,4),
];

pub struct MeshBuilder {
    pub tris: Vec<Tri>,
}

impl MeshBuilder {
    pub fn with_capacity(n: usize) -> Self { Self { tris: Vec::with_capacity(n) } }

    #[inline(always)]
    pub fn tri(&mut self, v0: Vec3, v1: Vec3, v2: Vec3, color: [f32; 3], sem: u8, inst: u16) {
        self.tris.push(Tri { v0, v1, v2, color, sem, inst });
    }

    pub fn add_box(&mut self, c: Vec3, s: Vec3, color: [f32; 3], sem: u8, inst: u16, yaw_deg: f32) {
        let (hx, hy, hz) = (s.x * 0.5, s.y * 0.5, s.z * 0.5);
        let pts = [
            v3(-hx,-hy,-hz), v3(hx,-hy,-hz), v3(hx,hy,-hz), v3(-hx,hy,-hz),
            v3(-hx,-hy, hz), v3(hx,-hy, hz), v3(hx,hy, hz), v3(-hx,hy, hz),
        ].map(|p| p.rot_y(yaw_deg) + c);
        for (a, b, d) in BOX_F {
            self.tri(pts[a], pts[b], pts[d], color, sem, inst);
        }
    }

    pub fn add_tiled_plane(&mut self, cx: f32, y: f32, cz: f32, w: f32, d: f32, nx: usize, nz: usize,
                           color: [f32; 3], sem: u8, inst: u16, jitter: f32) {
        let (dx, dz) = (w / nx as f32, d / nz as f32);
        let (x0, z0) = (cx - w * 0.5, cz - d * 0.5);
        for ix in 0..nx {
            for iz in 0..nz {
                let (ax, az) = (x0 + ix as f32 * dx, z0 + iz as f32 * dz);
                let (bx, bz) = (ax + dx, az + dz);
                let (p00, p10, p11, p01) = (v3(ax, y, az), v3(bx, y, az), v3(bx, y, bz), v3(ax, y, bz));
                let k = 1.0 + (((ix * 7 + iz * 13) % 5) as f32 - 2.0) * jitter;
                let col = [(color[0] * k).min(1.0), (color[1] * k).min(1.0), (color[2] * k).min(1.0)];
                self.tri(p00, p01, p11, col, sem, inst);
                self.tri(p00, p11, p10, col, sem, inst);
            }
        }
    }

    pub fn add_pitched_roof(&mut self, c: Vec3, w: f32, h: f32, d: f32, color: [f32; 3], sem: u8, inst: u16, yaw_deg: f32) {
        let (hx, hz) = (w * 0.5, d * 0.5);
        let p = [
            v3(-hx, 0.0, -hz), v3(hx, 0.0, -hz), v3(hx, 0.0, hz), v3(-hx, 0.0, hz),
            v3(0.0, h, -hz), v3(0.0, h, hz),
        ].map(|q| q.rot_y(yaw_deg) + c);
        for (a, b, d) in [(0,3,5),(0,5,4),(1,4,5),(1,5,2),(3,2,5),(0,4,1)] {
            self.tri(p[a], p[b], p[d], color, sem, inst);
        }
    }

    pub fn add_cylinder(&mut self, base: Vec3, r0: f32, r1: f32, h: f32, color: [f32; 3], sem: u8, inst: u16, segs: usize) {
        let top_c = v3(base.x, base.y + h, base.z);
        for i in 0..segs {
            let j = (i + 1) % segs;
            let (s0, c0) = (TAU * i as f32 / segs as f32).sin_cos();
            let (s1, c1) = (TAU * j as f32 / segs as f32).sin_cos();
            let b0 = v3(base.x + r0 * c0, base.y, base.z + r0 * s0);
            let b1 = v3(base.x + r0 * c1, base.y, base.z + r0 * s1);
            let t0 = v3(base.x + r1 * c0, base.y + h, base.z + r1 * s0);
            let t1 = v3(base.x + r1 * c1, base.y + h, base.z + r1 * s1);
            if r1 > 1e-4 {
                self.tri(b0, t0, t1, color, sem, inst);
                self.tri(b0, t1, b1, color, sem, inst);
                self.tri(t0, t1, top_c, color, sem, inst);
            } else {
                self.tri(b0, t0, b1, color, sem, inst);
            }
        }
    }

    pub fn add_limb(&mut self, p0: Vec3, p1: Vec3, r0: f32, r1: f32, color: [f32; 3], sem: u8, inst: u16, segs: usize) {
        let d = p1 - p0;
        let len = d.len();
        if len < 1e-4 { return; }
        let u = d * (1.0 / len);
        let ref_v = if u.y.abs() < 0.9 { v3(0.0, 1.0, 0.0) } else { v3(1.0, 0.0, 0.0) };
        let ax = ref_v.cross(u).norm();
        let ay = u.cross(ax);
        let mut r0p = [Vec3::default(); 12];
        let mut r1p = [Vec3::default(); 12];
        let n = segs.min(12);
        for i in 0..n {
            let (sa, ca) = (TAU * i as f32 / n as f32).sin_cos();
            let off = ax * ca + ay * sa;
            r0p[i] = p0 + off * r0;
            r1p[i] = p1 + off * r1;
        }
        for i in 0..n {
            let j = (i + 1) % n;
            self.tri(r0p[i], r1p[i], r1p[j], color, sem, inst);
            self.tri(r0p[i], r1p[j], r0p[j], color, sem, inst);
            self.tri(r1p[i], r1p[j], p1, color, sem, inst);
            self.tri(r0p[j], r0p[i], p0, color, sem, inst);
        }
    }
}

// --- Medieval Architectural Kit ---

pub fn add_medieval_house(mb: &mut MeshBuilder, x: f32, y: f32, z: f32, w: f32, h: f32, d: f32,
                          yaw: f32, roof_col: [f32; 3], wall_col: [f32; 3], inst: u16) {
    let base_h = h * 0.42;
    let up_h = h - base_h;
    let stone = [0.56, 0.54, 0.50];
    let timber = [0.28, 0.20, 0.14];
    mb.add_box(v3(x, y + base_h * 0.5, z), v3(w * 0.94, base_h, d * 0.94), stone, SEM_WALL, inst, yaw);
    mb.add_box(v3(x, y + base_h + up_h * 0.5, z), v3(w, up_h, d), wall_col, SEM_WALL, inst, yaw);
    mb.add_box(v3(x, y + base_h, z), v3(w + 0.18, 0.22, d + 0.18), timber, SEM_WALL, inst, yaw);
    mb.add_pitched_roof(v3(x, y + h, z), w + 0.55, w * 0.52, d + 0.55, roof_col, SEM_ROOF, inst, yaw);
    mb.add_box(v3(x + 0.25 * w, y + h + w * 0.36, z), v3(0.65, 1.8, 0.65), stone, SEM_WALL, inst, yaw);
    let dz = v3(0.0, 0.0, d * 0.48).rot_y(yaw);
    mb.add_box(v3(x + dz.x, y + 1.1, z + dz.z), v3(1.1, 2.2, 0.18), timber, SEM_DOOR, inst, yaw);
}

pub fn add_castle_tower(mb: &mut MeshBuilder, x: f32, y: f32, z: f32, r: f32, h: f32, inst: u16, spire: [f32; 3]) {
    mb.add_cylinder(v3(x, y, z), r * 1.06, r, h, [0.62, 0.60, 0.56], SEM_TOWER, inst, 12);
    mb.add_cylinder(v3(x, y + h - 0.8, z), r * 1.15, r * 1.15, 1.1, [0.48, 0.46, 0.43], SEM_TOWER, inst, 12);
    mb.add_cylinder(v3(x, y + h + 0.12, z), r * 1.24, 0.0, r * 2.15, spire, SEM_ROOF, inst, 12);
}

pub fn add_curtain_wall(mb: &mut MeshBuilder, x0: f32, z0: f32, x1: f32, z1: f32, y: f32, h: f32, thick: f32, inst: u16) {
    let (dx, dz) = (x1 - x0, z1 - z0);
    let len = dx.hypot(dz);
    if len < 0.5 { return; }
    let yaw = dx.atan2(dz).to_degrees();
    mb.add_box(v3((x0 + x1) * 0.5, y + h * 0.5, (z0 + z1) * 0.5), v3(thick, h, len), [0.60, 0.58, 0.54], SEM_WALL, inst, yaw);
    let steps = ((len / 2.2) as usize).max(2);
    for i in 0..steps {
        let t = (i as f32 + 0.5) / steps as f32;
        mb.add_box(v3(x0 + dx * t, y + h + 0.55, z0 + dz * t), v3(thick + 0.18, 1.1, 1.15), [0.66, 0.64, 0.60], SEM_WALL, inst, yaw);
    }
}

pub fn add_fountain(mb: &mut MeshBuilder, x: f32, y: f32, z: f32, inst: u16) {
    mb.add_cylinder(v3(x, y, z), 3.0, 3.0, 0.75, [0.64, 0.62, 0.58], SEM_PROP, inst, 8);
    mb.add_cylinder(v3(x, y + 0.68, z), 2.55, 2.55, 0.1, [0.22, 0.52, 0.72], SEM_WATER, inst, 8);
    mb.add_cylinder(v3(x, y + 0.7, z), 0.55, 0.38, 2.2, [0.68, 0.66, 0.62], SEM_PROP, inst, 8);
    mb.add_cylinder(v3(x, y + 2.4, z), 1.15, 0.9, 0.35, [0.68, 0.66, 0.62], SEM_PROP, inst, 8);
}

pub fn add_market_stall(mb: &mut MeshBuilder, x: f32, y: f32, z: f32, yaw: f32, canopy: [f32; 3], inst: u16) {
    let wood = [0.42, 0.28, 0.17];
    mb.add_box(v3(x, y + 0.5, z), v3(2.8, 1.0, 1.3), wood, SEM_PROP, inst, yaw);
    for sx in [-1.25f32, 1.25] {
        for sz in [-0.55f32, 0.55] {
            let off = v3(sx, 0.0, sz).rot_y(yaw);
            mb.add_box(v3(x + off.x, y + 1.3, z + off.z), v3(0.14, 2.6, 0.14), wood, SEM_PROP, inst, yaw);
        }
    }
    mb.add_box(v3(x, y + 2.55, z), v3(3.1, 0.18, 1.75), canopy, SEM_PROP, inst, yaw);
}

pub fn add_tree(mb: &mut MeshBuilder, x: f32, y: f32, z: f32, s: f32, inst: u16) {
    mb.add_cylinder(v3(x, y, z), 0.28 * s, 0.16 * s, 2.2 * s, [0.36, 0.25, 0.16], SEM_FOLIAGE, inst, 6);
    mb.add_cylinder(v3(x, y + 1.8 * s, z), 1.65 * s, 0.0, 3.0 * s, [0.20, 0.42, 0.20], SEM_FOLIAGE, inst, 7);
    mb.add_cylinder(v3(x, y + 3.2 * s, z), 1.25 * s, 0.0, 2.4 * s, [0.24, 0.48, 0.23], SEM_FOLIAGE, inst, 7);
}

/// 18-joint humanoid_v1 skeleton indices
pub const J_PELVIS: usize = 0;  pub const J_SPINE: usize = 1;   pub const J_CHEST: usize = 2;
pub const J_NECK: usize = 3;    pub const J_HEAD: usize = 4;    pub const J_LSH: usize = 5;
pub const J_LELB: usize = 6;    pub const J_LHAND: usize = 7;   pub const J_RSH: usize = 8;
pub const J_RELB: usize = 9;    pub const J_RHAND: usize = 10;  pub const J_LHIP: usize = 11;
pub const J_LKNEE: usize = 12;  pub const J_LANK: usize = 13;   pub const J_LFOOT: usize = 14;
pub const J_RHIP: usize = 15;   pub const J_RKNEE: usize = 16;  pub const J_RANK: usize = 17;
pub const J_RFOOT: usize = 18;

pub fn add_knight(mb: &mut MeshBuilder, j: &[Vec3; 19], sword_tip: Vec3, shield_pos: Vec3, shield_dir: Vec3,
                  tunic: [f32; 3], armor: [f32; 3], inst: u16) {
    let dark = [armor[0] * 0.72, armor[1] * 0.74, armor[2] * 0.78];
    mb.add_limb(j[J_PELVIS], j[J_SPINE], 0.16, 0.17, tunic, SEM_CHAR, inst, 8);
    mb.add_limb(j[J_SPINE], j[J_CHEST], 0.17, 0.20, armor, SEM_CHAR, inst, 8);
    mb.add_limb(j[J_CHEST], j[J_NECK], 0.12, 0.08, dark, SEM_CHAR, inst, 6);
    mb.add_limb(j[J_NECK], j[J_HEAD] + v3(0.0, 0.14, 0.0), 0.12, 0.11, armor, SEM_CHAR, inst, 8);
    mb.add_limb(j[J_HEAD] + v3(0.0, 0.13, 0.0), j[J_HEAD] + v3(0.0, 0.26, -0.05), 0.04, 0.015, tunic, SEM_CHAR, inst, 6);
    for (sh, el, ha) in [(J_LSH, J_LELB, J_LHAND), (J_RSH, J_RELB, J_RHAND)] {
        mb.add_limb(j[J_CHEST], j[sh], 0.11, 0.10, tunic, SEM_CHAR, inst, 6);
        mb.add_limb(j[sh], j[el], 0.085, 0.068, armor, SEM_CHAR, inst, 6);
        mb.add_limb(j[el], j[ha], 0.065, 0.055, dark, SEM_CHAR, inst, 6);
    }
    for (hp, kn, an, ft) in [(J_LHIP, J_LKNEE, J_LANK, J_LFOOT), (J_RHIP, J_RKNEE, J_RANK, J_RFOOT)] {
        mb.add_limb(j[J_PELVIS], j[hp], 0.11, 0.095, tunic, SEM_CHAR, inst, 6);
        mb.add_limb(j[hp], j[kn], 0.095, 0.075, dark, SEM_CHAR, inst, 6);
        mb.add_limb(j[kn], j[an], 0.072, 0.055, armor, SEM_CHAR, inst, 6);
        mb.add_limb(j[an], j[ft], 0.055, 0.048, [0.22, 0.20, 0.20], SEM_CHAR, inst, 6);
    }
    let rh = j[J_RHAND];
    let sdir = (sword_tip - rh).norm();
    let pommel = rh - sdir * 0.20;
    let guard = rh + sdir * 0.06;
    let mut side = sdir.cross(v3(0.0, 1.0, 0.0)).norm();
    if side.len() < 0.1 { side = v3(1.0, 0.0, 0.0); }
    mb.add_limb(pommel, guard, 0.022, 0.024, [0.35, 0.22, 0.12], SEM_WEAPON, inst + 100, 6);
    mb.add_limb(guard - side * 0.16, guard + side * 0.16, 0.022, 0.022, [0.78, 0.65, 0.28], SEM_WEAPON, inst + 100, 6);
    mb.add_limb(guard, sword_tip, 0.036, 0.010, [0.86, 0.89, 0.94], SEM_WEAPON, inst + 100, 4);
    let yaw_s = shield_dir.x.atan2(shield_dir.z).to_degrees();
    mb.add_box(shield_pos, v3(0.48, 0.66, 0.07), tunic, SEM_SHIELD, inst + 200, yaw_s);
    mb.add_box(shield_pos + shield_dir * 0.04, v3(0.32, 0.44, 0.03), [0.82, 0.72, 0.32], SEM_SHIELD, inst + 200, yaw_s);
}
