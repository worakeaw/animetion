//! Humanoid_v1 2-Bone Analytical IK, 30s Medieval Sword Duel Choreography, Director Cuts & DWPose.
use std::f32::consts::PI;
use crate::geom::*;
use crate::math::{ease_in_out, lerpf, v3, Vec3};
use crate::raster::{draw_disc, draw_line, Renderer};

pub const DWPOSE_BONES: [(usize, usize); 18] = [
    (J_HEAD, J_NECK), (J_NECK, J_CHEST), (J_CHEST, J_SPINE), (J_SPINE, J_PELVIS),
    (J_CHEST, J_LSH), (J_LSH, J_LELB), (J_LELB, J_LHAND),
    (J_CHEST, J_RSH), (J_RSH, J_RELB), (J_RELB, J_RHAND),
    (J_PELVIS, J_LHIP), (J_LHIP, J_LKNEE), (J_LKNEE, J_LANK), (J_LANK, J_LFOOT),
    (J_PELVIS, J_RHIP), (J_RHIP, J_RKNEE), (J_RKNEE, J_RANK), (J_RANK, J_RFOOT),
];

pub struct KnightPose {
    pub joints: [Vec3; 19],
    pub sword_tip: Vec3,
    pub shield_pos: Vec3,
    pub shield_dir: Vec3,
}

pub struct DuelFrame {
    pub red: KnightPose,
    pub blue: KnightPose,
    pub eye: Vec3,
    pub target: Vec3,
    pub focal_mm: f32,
    pub clash_intensity: f32,
    pub clash_pt: Vec3,
}

#[inline]
fn solve_2bone(a: Vec3, b: Vec3, l1: f32, l2: f32, pole: Vec3) -> Vec3 {
    let d = b - a;
    let raw_d = d.len().max(1e-6);
    let dist = raw_d.clamp(1e-4, l1 + l2 - 1e-4);
    let u = d * (1.0 / raw_d);
    let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let ang = cos_a.acos();
    let perp0 = pole - u * pole.dot(u);
    let perp = if perp0.len() > 1e-5 { perp0.norm() } else { v3(0.0, 1.0, 0.0) };
    a + (u * ang.cos() + perp * ang.sin()) * l1
}

pub fn build_pose(
    rx: f32, rz: f32, yaw_rad: f32, crouch: f32, torso_twist: f32, lean_fwd: f32,
    stride: f32, l_hand_loc: Vec3, r_hand_loc: Vec3, sword_dir_loc: Vec3, kneel: f32,
) -> KnightPose {
    let (s, c) = yaw_rad.sin_cos();
    let fwd = v3(s, 0.0, c);
    let right = v3(c, 0.0, -s);
    let up = v3(0.0, 1.0, 0.0);

    let to_world = |loc: Vec3, origin: Vec3, twist: f32| -> Vec3 {
        let (st, ct) = twist.sin_cos();
        let f2 = fwd * ct + right * st;
        let r2 = right * ct - fwd * st;
        origin + r2 * loc.x + up * loc.y + f2 * loc.z
    };

    let pelvis = v3(rx, (0.96 - crouch * 0.28 - kneel * 0.36).max(0.50), rz);
    let spine = to_world(v3(0.0, 0.22, lean_fwd * 0.08), pelvis, torso_twist * 0.5);
    let chest = to_world(v3(0.0, 0.46, lean_fwd * 0.16), pelvis, torso_twist);
    let neck = chest + v3(0.0, 0.12, 0.0) + fwd * (lean_fwd * 0.05);
    let head = neck + v3(0.0, 0.14, 0.0);

    let l_sh = to_world(v3(-0.22, 0.44, lean_fwd * 0.14), pelvis, torso_twist);
    let r_sh = to_world(v3( 0.22, 0.44, lean_fwd * 0.14), pelvis, torso_twist);
    let l_hand = to_world(l_hand_loc, pelvis, torso_twist * 0.7);
    let r_hand = to_world(r_hand_loc, pelvis, torso_twist * 0.85);
    let l_elb = solve_2bone(l_sh, l_hand, 0.32, 0.30, right * -0.6 - fwd * 0.4 - up * 0.5);
    let r_elb = solve_2bone(r_sh, r_hand, 0.32, 0.30, right *  0.6 - fwd * 0.3 - up * 0.5);

    let l_hip = to_world(v3(-0.12, -0.04, 0.0), pelvis, 0.0);
    let r_hip = to_world(v3( 0.12, -0.04, 0.0), pelvis, 0.0);
    let l_lift = (stride * PI).sin().max(0.0) * 0.12 * (1.0 - kneel);
    let r_lift = (-stride * PI).sin().max(0.0) * 0.12 * (1.0 - kneel);
    let l_ank = v3(rx, 0.08 + l_lift, rz) - right * 0.17 + fwd * (0.14 + stride * 0.32);
    let r_ank = v3(rx, 0.08 + r_lift, rz) + right * 0.17 + fwd * (-0.16 - stride * 0.32 - kneel * 0.25);
    let l_knee = solve_2bone(l_hip, l_ank, 0.45, 0.44, fwd);
    let mut r_knee = solve_2bone(r_hip, r_ank, 0.45, 0.44, fwd);
    if kneel > 0.5 { r_knee.y = (r_knee.y * (1.0 - 0.7 * kneel)).max(0.07); }
    let l_foot = l_ank + fwd * 0.16 + v3(0.0, -0.04, 0.0);
    let r_foot = r_ank + fwd * 0.16 + v3(0.0, -0.04, 0.0);

    let joints = [
        pelvis, spine, chest, neck, head,
        l_sh, l_elb, l_hand, r_sh, r_elb, r_hand,
        l_hip, l_knee, l_ank, l_foot, r_hip, r_knee, r_ank, r_foot,
    ];
    let s_dir = to_world(sword_dir_loc, Vec3::default(), torso_twist * 0.85).norm();
    let sword_tip = r_hand + s_dir * 1.05;
    let shield_dir = (fwd * 0.85 - right * 0.45).norm();
    let shield_pos = l_hand + shield_dir * 0.08 + up * 0.04;
    KnightPose { joints, sword_tip, shield_pos, shield_dir }
}

pub fn evaluate_duel_frame(frame: usize, fps: usize) -> DuelFrame {
    let t = frame as f32 / fps as f32;
    let mut clash_intensity = 0.0f32;
    let mut r_hand_r = v3(0.28, 0.42, 0.40);
    let mut l_hand_r = v3(-0.26, 0.34, 0.36);
    let mut sdir_r   = v3(-0.15, 0.65, 0.75);
    let mut r_hand_b = v3(0.28, 0.42, 0.40);
    let mut l_hand_b = v3(-0.26, 0.34, 0.36);
    let mut sdir_b   = v3(-0.15, 0.65, 0.75);
    let (mut crouch_r, mut crouch_b, mut twist_r, mut twist_b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut lean_r, mut lean_b, mut stride_r, mut stride_b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut kneel_b, mut spin_extra_r) = (0.0f32, 0.0f32);
    let (sep, angle): (f32, f32);

    if t < 4.0 {
        let u = ease_in_out(t / 3.2);
        sep = lerpf(5.2, 1.85, u);
        angle = lerpf(-0.15, 0.10, u);
        stride_r = (t * 5.2).sin() * (1.0 - ((t - 2.8) / 1.2).max(0.0));
        stride_b = -stride_r;
        if t > 3.0 {
            let sal = ((t - 3.0) * PI).sin();
            r_hand_r = v3(0.22, 0.58 + 0.18 * sal, 0.42);
            r_hand_b = r_hand_r;
            sdir_r = v3(0.0, 0.95, 0.30);
            sdir_b = sdir_r;
        }
    } else if t < 8.5 {
        let u = (t - 4.0) / 4.5;
        angle = 0.10 + u * 1.15;
        sep = 1.85 - 0.35 * (u * PI).sin();
        stride_r = (t * 4.5).sin() * 0.55;
        stride_b = (t * 4.5 + 1.0).sin() * 0.55;
        crouch_r = 0.22; crouch_b = 0.22;
        if (5.5..6.8).contains(&t) {
            let sw = ((t - 5.5) / 1.3 * PI).sin();
            r_hand_r = v3(0.25 - 0.35 * sw, 0.72 - 0.35 * sw, 0.48 + 0.18 * sw);
            sdir_r = v3(-0.25 * sw, 0.4 - 0.7 * sw, 0.85);
            twist_r = -0.45 + 0.95 * sw; lean_r = 0.45 * sw;
            r_hand_b = v3(0.05, 0.62, 0.46);
            sdir_b = v3(-0.75, 0.45, 0.45);
            l_hand_b = v3(-0.15, 0.48, 0.45);
            if (t - 6.15).abs() < 0.18 { clash_intensity = 1.0 - (t - 6.15).abs() / 0.18; }
        } else if (7.0..8.3).contains(&t) {
            let sw = ((t - 7.0) / 1.3 * PI).sin();
            r_hand_b = v3(0.32 - 0.55 * sw, 0.45, 0.52);
            sdir_b = v3(-0.55 * sw, 0.15, 0.85);
            twist_b = -0.5 + 1.1 * sw; lean_b = 0.4 * sw;
            l_hand_r = v3(-0.10, 0.45, 0.50);
            if (t - 7.6).abs() < 0.18 { clash_intensity = 1.0 - (t - 7.6).abs() / 0.18; }
        }
    } else if t < 13.5 {
        let u = (t - 8.5) / 5.0;
        angle = 1.25 + u * 0.95;
        sep = 1.55 + 0.18 * (t * 3.0).sin();
        crouch_r = 0.28; crouch_b = 0.28;
        let cy = (t - 8.5) * 1.25 * PI;
        let (sw, cw) = cy.sin_cos();
        r_hand_r = v3(0.15 + 0.35 * sw, 0.48 + 0.22 * sw.abs(), 0.54);
        sdir_r = v3(-0.45 * sw, 0.25 + 0.45 * cw, 0.85);
        twist_r = 0.65 * sw; lean_r = 0.35;
        r_hand_b = v3(0.15 - 0.35 * sw, 0.48 + 0.22 * sw.abs(), 0.54);
        sdir_b = v3(0.45 * sw, 0.25 - 0.45 * cw, 0.85);
        twist_b = -0.65 * sw; lean_b = 0.35;
        stride_r = (t * 6.0).sin() * 0.45; stride_b = -stride_r;
        for ct in [9.5f32, 11.0, 12.5] {
            if (t - ct).abs() < 0.18 { clash_intensity = clash_intensity.max(1.0 - (t - ct).abs() / 0.18); }
        }
    } else if t < 18.0 {
        angle = 2.20 + (t - 13.5) * 0.08;
        if t < 16.0 {
            sep = 1.18;
            let vib = (t * 28.0).sin() * 0.03;
            crouch_r = 0.35; crouch_b = 0.35; lean_r = 0.55; lean_b = 0.55;
            r_hand_r = v3(0.04 + vib, 0.50, 0.46);
            r_hand_b = v3(0.04 - vib, 0.50, 0.46);
            sdir_r = v3(-0.45, 0.55, 0.70);
            sdir_b = sdir_r;
            if ((t * 6.0) as i32) % 2 == 0 { clash_intensity = 0.45; }
        } else {
            let u = ease_in_out((t - 16.0) / 2.0);
            sep = lerpf(1.18, 2.9, u);
            l_hand_b = v3(-0.05, 0.45, 0.58);
            lean_b = 0.55 * (1.0 - u);
            let s = (u * PI).sin();
            lean_r = -0.45 * s; crouch_r = 0.45 * s; stride_r = -0.6 * s;
            if (t - 16.1).abs() < 0.15 { clash_intensity = 0.9; }
        }
    } else if t < 23.0 {
        let u = (t - 18.0) / 5.0;
        angle = 2.56 + u * 0.85;
        sep = lerpf(2.9, 1.48, ease_in_out((u * 2.2).min(1.0)));
        if (19.2..21.0).contains(&t) {
            let sp = ease_in_out((t - 19.2) / 1.8);
            spin_extra_r = sp * 2.0 * PI;
            r_hand_r = v3(0.42, 0.44, 0.45);
            sdir_r = v3(0.75, 0.05, 0.65);
            lean_r = 0.4;
            let duck = (sp * PI).sin();
            crouch_b = 0.95 * duck; lean_b = 0.65 * duck;
            l_hand_b = v3(-0.15, 0.55, 0.42);
        } else if (21.0..22.8).contains(&t) {
            let sw = ((t - 21.0) / 1.8 * PI).sin();
            r_hand_b = v3(0.15, 0.25 + 0.45 * sw, 0.56);
            sdir_b = v3(-0.2, 0.65 * sw, 0.80);
            r_hand_r = v3(0.08, 0.48, 0.48);
            sdir_r = v3(-0.6, 0.35, 0.72);
            if (t - 21.85).abs() < 0.2 { clash_intensity = 1.0 - (t - 21.85).abs() / 0.2; }
        }
    } else if t < 27.0 {
        let u = (t - 23.0) / 4.0;
        angle = 3.41 + u * 0.45;
        sep = lerpf(1.55, 1.85, u);
        if t < 25.0 {
            let sw = ((t - 23.0) / 2.0 * PI).sin();
            r_hand_r = v3(0.28 - 0.32 * sw, 0.75 - 0.30 * sw, 0.58);
            sdir_r = v3(-0.2, 0.2 - 0.4 * sw, 0.92);
            twist_r = 0.7 * sw; lean_r = 0.55 * sw; crouch_r = 0.35 * sw;
            if (t - 24.1).abs() < 0.2 { clash_intensity = 1.0 - (t - 24.1).abs() / 0.2; }
        } else {
            kneel_b = ease_in_out((t - 25.0) / 1.8);
            r_hand_r = v3(0.12, 0.46, 0.64); sdir_r = v3(-0.08, -0.05, 0.99);
            lean_r = 0.45; crouch_r = 0.25;
            l_hand_b = v3(-0.10, 0.52, 0.42); r_hand_b = v3(0.42, 0.12, 0.25); sdir_b = v3(0.5, -0.5, 0.5);
        }
    } else {
        angle = 3.86; sep = 1.85; kneel_b = 1.0;
        r_hand_r = v3(0.12, 0.46, 0.64); sdir_r = v3(-0.08, -0.05, 0.99);
        lean_r = 0.38; crouch_r = 0.22;
        l_hand_b = v3(-0.10, 0.52, 0.42); r_hand_b = v3(0.42, 0.12, 0.25); sdir_b = v3(0.5, -0.5, 0.5);
    }

    let cz = -1.5f32;
    let (rx, rz) = (-angle.cos() * sep * 0.5, cz - angle.sin() * sep * 0.5);
    let (bx, bz) = ( angle.cos() * sep * 0.5, cz + angle.sin() * sep * 0.5);
    let yaw_r = (bx - rx).atan2(bz - rz) + spin_extra_r;
    let yaw_b = (rx - bx).atan2(rz - bz);

    let red = build_pose(rx, rz, yaw_r, crouch_r, twist_r, lean_r, stride_r, l_hand_r, r_hand_r, sdir_r, 0.0);
    let blue = build_pose(bx, bz, yaw_b, crouch_b, twist_b, lean_b, stride_b, l_hand_b, r_hand_b, sdir_b, kneel_b);
    let clash_pt = (red.sword_tip + blue.sword_tip) * 0.5;

    let mid = v3((rx + bx) * 0.5, 1.15, (rz + bz) * 0.5);
    let (eye, target, focal_mm) = if t < 4.5 {
        let u = ease_in_out(t / 4.5);
        (v3(lerpf(-6.5, -3.8, u), lerpf(3.2, 1.8, u), lerpf(-14.5, -8.2, u)), mid + v3(0.0, lerpf(2.2, 0.4, u), 2.5), 32.0)
    } else if t < 9.5 {
        let u = (t - 4.5) / 5.0;
        let ca = angle - 1.35 + u * 0.85;
        (mid + v3(ca.cos() * 5.2, 1.15 - 0.25 * u, ca.sin() * 5.2), mid + v3(0.0, 0.15, 0.0), 40.0)
    } else if t < 14.0 {
        let u = (t - 9.5) / 4.5;
        let ca = angle + 1.45 - u * 0.55;
        (mid + v3(ca.cos() * 4.4, 1.45, ca.sin() * 4.4), mid + v3(0.0, 0.10, 0.0), 45.0)
    } else if t < 18.5 {
        let u = ease_in_out((t - 14.0) / 4.5);
        let ca = angle - 1.55;
        let dist = lerpf(3.8, 3.0, u);
        (mid + v3(ca.cos() * dist, 1.30, ca.sin() * dist), mid + v3(0.0, 0.20, 0.0), 52.0)
    } else if t < 23.5 {
        let u = (t - 18.5) / 5.0;
        let ca = angle - 1.1 + u * 1.4;
        (mid + v3(ca.cos() * 6.8, 4.6 - 1.0 * u, ca.sin() * 6.8), mid, 34.0)
    } else {
        let u = ease_in_out((t - 23.5) / 6.5);
        let ca = lerpf(-1.9, -1.25, u);
        let dist = lerpf(5.2, 3.8, u);
        (mid + v3(ca.cos() * dist, lerpf(1.25, 1.05, u), ca.sin() * dist), mid + v3(0.0, 0.25, 1.0), 38.0)
    };
    DuelFrame { red, blue, eye, target, focal_mm, clash_intensity, clash_pt }
}

pub fn draw_dwpose(buf: &mut [u8], r: &Renderer, j: &[Vec3; 19], col: [u8; 3]) {
    let mut pts = [None; 19];
    for i in 0..19 { pts[i] = r.project_point(j[i]); }
    for (a, b) in DWPOSE_BONES {
        if let (Some((x0, y0)), Some((x1, y1))) = (pts[a], pts[b]) {
            draw_line(buf, r.w, r.h, x0, y0, x1, y1, col);
            draw_line(buf, r.w, r.h, x0 + 1, y0, x1 + 1, y1, col);
        }
    }
    for p in pts.into_iter().flatten() {
        draw_disc(buf, r.w, r.h, p.0, p.1, 3, [255, 255, 255]);
    }
}

pub fn draw_clash_sparks(buf: &mut [u8], w: usize, h: usize, screen_pt: Option<(i32, i32)>, intensity: f32, frame: usize) {
    if intensity <= 0.05 { return; }
    let Some((cx, cy)) = screen_pt else { return };
    if cx < 0 || cx >= w as i32 || cy < 0 || cy >= h as i32 { return; }
    draw_disc(buf, w, h, cx, cy, (12.0 * intensity) as i32 + 4, [255, 245, 190]);
    let mut s = (frame as u64).wrapping_mul(97).wrapping_add(13);
    for _ in 0..14 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let ang = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 * PI;
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let r0 = (4.0 + ((s >> 33) as f32 / (1u64 << 31) as f32) * 10.0) * intensity;
        let r1 = r0 + 22.0 * intensity;
        let (sa, ca) = ang.sin_cos();
        draw_line(buf, w, h, cx + (ca * r0) as i32, cy + (sa * r0) as i32,
                  cx + (ca * r1) as i32, cy + (sa * r1) as i32, [255, 220, 110]);
    }
}
