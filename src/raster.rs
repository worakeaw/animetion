//! Multi-threaded zero-allocation Headless Multi-Pass 3D Rasterizer (Shadow Map + 7 Ref Passes).
use std::thread;
use crate::math::{look_at, ortho, perspective, Mat4, Vec3};

pub const SEM_LUT: [[u8; 3]; 13] = [
    [20, 24, 36],   // 0 sky
    [110, 145, 95], // 1 ground
    [155, 145, 130],// 2 road
    [55, 130, 210], // 3 water
    [180, 170, 155],// 4 wall
    [195, 85, 65],  // 5 roof
    [140, 125, 155],// 6 tower
    [220, 165, 60], // 7 door
    [215, 130, 75], // 8 prop
    [65, 170, 75],  // 9 foliage
    [240, 60, 110], // 10 character
    [60, 235, 240], // 11 weapon
    [245, 220, 70], // 12 shield
];

#[derive(Copy, Clone)]
pub struct Tri {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub color: [f32; 3],
    pub sem: u8,
    #[allow(dead_code)]
    pub inst: u16,
}

#[derive(Copy, Clone)]
struct ProjTri {
    x: [f32; 3],
    y: [f32; 3],
    z: [f32; 3],
    vz: [f32; 3],
    lx: [f32; 3],
    ly: [f32; 3],
    lz: [f32; 3],
    cn: Vec3,
    inv_a: f32,
    ndotl: f32,
    amb: [f32; 3],
    rim: f32,
    color: [f32; 3],
    sem: u8,
    ix0: usize,
    ix1: usize,
    iy0: usize,
    iy1: usize,
}

#[derive(Copy, Clone)]
struct ShadowTri {
    x: [f32; 3],
    y: [f32; 3],
    z: [f32; 3],
    inv_a: f32,
    ix0: usize,
    ix1: usize,
    iy0: usize,
    iy1: usize,
}

pub struct Renderer {
    pub w: usize,
    pub h: usize,
    pub s: usize,
    pub rgb: Vec<u8>,
    pub depth: Vec<f32>,
    pub zbuf: Vec<f32>,
    pub normal_vis: Vec<u8>,
    pub shadow_vis: Vec<u8>,
    pub semantic_vis: Vec<u8>,
    pub smap: Vec<f32>,
    pub vp: Mat4,
    sky_top: [f32; 3],
    sky_hor: [f32; 3],
    fog_col: [f32; 3],
    fog_density: f32,
    threads: usize,
}

impl Renderer {
    pub fn new(w: usize, h: usize, s: usize) -> Self {
        let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
        let n = w * h;
        Self {
            w, h, s,
            rgb: vec![0; n * 3],
            depth: vec![450.0; n],
            zbuf: vec![2.0; n],
            normal_vis: vec![128; n * 3],
            shadow_vis: vec![255; n * 3],
            semantic_vis: vec![0; n * 3],
            smap: vec![1.0; s * s],
            vp: Mat4([[0.0; 4]; 4]),
            sky_top: [0.24, 0.42, 0.72],
            sky_hor: [0.92, 0.76, 0.60],
            fog_col: [0.85, 0.78, 0.70],
            fog_density: 0.0026,
            threads,
        }
    }

    pub fn render(
        &mut self,
        tris: &[Tri],
        eye: Vec3,
        target: Vec3,
        sun: Vec3,
        focal_mm: f32,
        shadow_center: Vec3,
        shadow_radius: f32,
        full_passes: bool,
        clay_mode: bool,
    ) {
        let view = look_at(eye, target);
        let proj = perspective(focal_mm, self.w, self.h, 0.2, 450.0);
        let vp = proj.mul_mat(&view);
        self.vp = vp;
        let lview = look_at(shadow_center + sun * (shadow_radius * 2.0), shadow_center);
        let lproj = ortho(-shadow_radius, shadow_radius, -shadow_radius, shadow_radius, 1.0, shadow_radius * 4.5);
        let light_vp = lproj.mul_mat(&lview);

        // 1. Project & rasterize shadow map in parallel horizontal bands
        let s = self.s;
        let sf = s as f32;
        let mut stris: Vec<ShadowTri> = Vec::with_capacity(tris.len());
        for t in tris {
            let pts = [t.v0, t.v1, t.v2];
            let (mut x, mut y, mut z) = ([0.0; 3], [0.0; 3], [0.0; 3]);
            for k in 0..3 {
                let (cx, cy, cz, _) = light_vp.mul_v3_proj(pts[k]);
                x[k] = (cx * 0.5 + 0.5) * sf;
                y[k] = (0.5 - cy * 0.5) * sf;
                z[k] = cz * 0.5 + 0.5;
            }
            let area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
            if area.abs() < 0.25 { continue; }
            let x0 = x[0].min(x[1].min(x[2]));
            let x1 = x[0].max(x[1].max(x[2]));
            let y0 = y[0].min(y[1].min(y[2]));
            let y1 = y[0].max(y[1].max(y[2]));
            if x1 < 0.0 || x0 >= sf || y1 < 0.0 || y0 >= sf { continue; }
            stris.push(ShadowTri {
                x, y, z, inv_a: 1.0 / area,
                ix0: x0.max(0.0) as usize, ix1: (x1.min(sf - 1.0)) as usize,
                iy0: y0.max(0.0) as usize, iy1: (y1.min(sf - 1.0)) as usize,
            });
        }
        let s_band_h = (s + self.threads - 1) / self.threads;
        thread::scope(|sc| {
            for (bi, band) in self.smap.chunks_mut(s_band_h * s).enumerate() {
                let by0 = bi * s_band_h;
                let bh = band.len() / s;
                let by1 = by0 + bh - 1;
                let st_ref = &stris;
                sc.spawn(move || {
                    band.fill(1.0);
                    for t in st_ref {
                        if t.iy1 < by0 || t.iy0 > by1 { continue; }
                        let y_start = t.iy0.max(by0);
                        let y_end = t.iy1.min(by1);
                        let (x0, y0, x1, y1, x2, y2) = (t.x[0], t.y[0], t.x[1], t.y[1], t.x[2], t.y[2]);
                        let dw0_dx = (y1 - y2) * t.inv_a;
                        let dw1_dx = (y2 - y0) * t.inv_a;
                        for py in y_start..=y_end {
                            let fy = py as f32 + 0.5;
                            let fx0 = t.ix0 as f32 + 0.5;
                            let mut w0 = ((x1 - fx0) * (y2 - fy) - (y1 - fy) * (x2 - fx0)) * t.inv_a;
                            let mut w1 = ((x2 - fx0) * (y0 - fy) - (y2 - fy) * (x0 - fx0)) * t.inv_a;
                            let row = (py - by0) * s;
                            for px in t.ix0..=t.ix1 {
                                let w2 = 1.0 - w0 - w1;
                                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                                    let d = w0 * t.z[0] + w1 * t.z[1] + w2 * t.z[2];
                                    let idx = row + px;
                                    if d < band[idx] { band[idx] = d; }
                                }
                                w0 += dw0_dx;
                                w1 += dw1_dx;
                            }
                        }
                    }
                });
            }
        });

        // 2. Project & backface-cull main camera triangles
        let (wf, hf) = (self.w as f32, self.h as f32);
        let mut ptris: Vec<ProjTri> = Vec::with_capacity(tris.len());
        for t in tris {
            let wn = (t.v1 - t.v0).cross(t.v2 - t.v0);
            let wl = wn.len();
            if wl < 1e-8 { continue; }
            let wn = wn * (1.0 / wl);
            let cn = view.mul_v3_dir(wn);
            let pts = [t.v0, t.v1, t.v2];
            let (mut x, mut y, mut z, mut vz) = ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
            let (mut lx, mut ly, mut lz) = ([0.0; 3], [0.0; 3], [0.0; 3]);
            let mut ok = true;
            for k in 0..3 {
                let (cx, cy, cz, cw) = vp.mul_v3_proj(pts[k]);
                if cw <= 0.15 { ok = false; break; }
                let iw = 1.0 / cw;
                x[k] = (cx * iw * 0.5 + 0.5) * wf;
                y[k] = (0.5 - cy * iw * 0.5) * hf;
                z[k] = cz * iw;
                let (_, _, vzk, _) = view.mul_v3_proj(pts[k]);
                vz[k] = -vzk;
                let (lcx, lcy, lcz, _) = light_vp.mul_v3_proj(pts[k]);
                lx[k] = (lcx * 0.5 + 0.5) * sf;
                ly[k] = (0.5 - lcy * 0.5) * sf;
                lz[k] = lcz * 0.5 + 0.5;
            }
            if !ok { continue; }
            let area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
            if area >= 0.0 || area.abs() < 0.25 { continue; }
            let x0 = x[0].min(x[1].min(x[2]));
            let x1 = x[0].max(x[1].max(x[2]));
            let y0 = y[0].min(y[1].min(y[2]));
            let y1 = y[0].max(y[1].max(y[2]));
            if x1 < 0.0 || x0 >= wf || y1 < 0.0 || y0 >= hf { continue; }
            let ndotl = wn.dot(sun).max(0.0);
            let hemi = 0.5 + 0.5 * wn.y;
            let amb = [
                0.22 * (0.55 + 0.45 * hemi) + 0.08 * self.sky_top[0] * hemi,
                0.23 * (0.55 + 0.45 * hemi) + 0.08 * self.sky_top[1] * hemi,
                0.27 * (0.55 + 0.45 * hemi) + 0.12 * self.sky_top[2] * hemi,
            ];
            let rim = (1.0 - cn.z.abs()).max(0.0).powf(2.2) * 0.22;
            let color = if clay_mode { [0.72, 0.72, 0.72] } else { t.color };
            ptris.push(ProjTri {
                x, y, z, vz, lx, ly, lz, cn, inv_a: 1.0 / area, ndotl, amb, rim, color,
                sem: t.sem,
                ix0: x0.max(0.0) as usize, ix1: (x1.min(wf - 1.0)) as usize,
                iy0: y0.max(0.0) as usize, iy1: (y1.min(hf - 1.0)) as usize,
            });
        }

        // 3. Rasterize G-Buffer in parallel horizontal bands (zero locks, incremental barycentrics)
        let (w, h) = (self.w, self.h);
        let band_h = (h + self.threads - 1) / self.threads;
        let smap_ref = &self.smap;
        let ptris_ref = &ptris;
        let (sky_top, sky_hor, fog_col, fog_d) = (self.sky_top, self.sky_hor, self.fog_col, self.fog_density);
        thread::scope(|sc| {
            let rgb_chunks = self.rgb.chunks_mut(band_h * w * 3);
            let z_chunks = self.zbuf.chunks_mut(band_h * w);
            let d_chunks = self.depth.chunks_mut(band_h * w);
            let n_chunks = self.normal_vis.chunks_mut(band_h * w * 3);
            let sh_chunks = self.shadow_vis.chunks_mut(band_h * w * 3);
            let sem_chunks = self.semantic_vis.chunks_mut(band_h * w * 3);
            for (bi, (((((rgb_b, z_b), d_b), n_b), sh_b), sem_b)) in
                rgb_chunks.zip(z_chunks).zip(d_chunks).zip(n_chunks).zip(sh_chunks).zip(sem_chunks).enumerate()
            {
                let by0 = bi * band_h;
                let bh = z_b.len() / w;
                let by1 = by0 + bh - 1;
                sc.spawn(move || {
                    z_b.fill(2.0);
                    d_b.fill(450.0);
                    for ly in 0..bh {
                        let k = (1.0 - (by0 + ly) as f32 / h as f32).powf(1.4);
                        let sr = ((sky_hor[0] * (1.0 - k) + sky_top[0] * k) * 255.0).clamp(0.0, 255.0) as u8;
                        let sg = ((sky_hor[1] * (1.0 - k) + sky_top[1] * k) * 255.0).clamp(0.0, 255.0) as u8;
                        let sb = ((sky_hor[2] * (1.0 - k) + sky_top[2] * k) * 255.0).clamp(0.0, 255.0) as u8;
                        let row3 = ly * w * 3;
                        for px in 0..w {
                            let i3 = row3 + px * 3;
                            rgb_b[i3] = sr; rgb_b[i3 + 1] = sg; rgb_b[i3 + 2] = sb;
                        }
                    }
                    if full_passes {
                        n_b.fill(128);
                        sh_b.fill(255);
                        for px in 0..(bh * w) {
                            let i3 = px * 3;
                            sem_b[i3] = SEM_LUT[0][0]; sem_b[i3 + 1] = SEM_LUT[0][1]; sem_b[i3 + 2] = SEM_LUT[0][2];
                        }
                    }
                    for t in ptris_ref {
                        if t.iy1 < by0 || t.iy0 > by1 { continue; }
                        let y_start = t.iy0.max(by0);
                        let y_end = t.iy1.min(by1);
                        let (x0, y0, x1, y1, x2, y2) = (t.x[0], t.y[0], t.x[1], t.y[1], t.x[2], t.y[2]);
                        let dw0_dx = (y1 - y2) * t.inv_a;
                        let dw1_dx = (y2 - y0) * t.inv_a;
                        let nr = ((t.cn.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                        let ng = ((t.cn.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                        let nb = ((t.cn.z * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                        let sc_col = SEM_LUT[(t.sem as usize).min(12)];
                        for py in y_start..=y_end {
                            let fy = py as f32 + 0.5;
                            let fx0 = t.ix0 as f32 + 0.5;
                            let mut w0 = ((x1 - fx0) * (y2 - fy) - (y1 - fy) * (x2 - fx0)) * t.inv_a;
                            let mut w1 = ((x2 - fx0) * (y0 - fy) - (y2 - fy) * (x0 - fx0)) * t.inv_a;
                            let row = (py - by0) * w;
                            for px in t.ix0..=t.ix1 {
                                let w2 = 1.0 - w0 - w1;
                                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                                    let zz = w0 * t.z[0] + w1 * t.z[1] + w2 * t.z[2];
                                    let idx = row + px;
                                    if zz < z_b[idx] {
                                        z_b[idx] = zz;
                                        let lin_d = w0 * t.vz[0] + w1 * t.vz[1] + w2 * t.vz[2];
                                        d_b[idx] = lin_d;
                                        let sh = if t.ndotl > 0.01 {
                                            let su = (w0 * t.lx[0] + w1 * t.lx[1] + w2 * t.lx[2]) as isize;
                                            let sv = (w0 * t.ly[0] + w1 * t.ly[1] + w2 * t.ly[2]) as isize;
                                            let sd = w0 * t.lz[0] + w1 * t.lz[1] + w2 * t.lz[2] - 0.0028;
                                            if su >= 1 && su < (s as isize - 1) && sv >= 1 && sv < (s as isize - 1) {
                                                let (iu, iv) = (su as usize, sv as usize);
                                                let mut lit = 0.0f32;
                                                if sd <= smap_ref[iv * s + iu] { lit += 0.25; }
                                                if sd <= smap_ref[iv * s + iu + 1] { lit += 0.25; }
                                                if sd <= smap_ref[(iv + 1) * s + iu] { lit += 0.25; }
                                                if sd <= smap_ref[(iv + 1) * s + iu + 1] { lit += 0.25; }
                                                lit
                                            } else { 1.0 }
                                        } else { 0.0 };
                                        let sk = t.ndotl * sh;
                                        let mut fr = t.color[0] * (t.amb[0] + sk * 1.15) + t.rim * 0.90;
                                        let mut fg = t.color[1] * (t.amb[1] + sk * 1.02) + t.rim * 0.85;
                                        let mut fb = t.color[2] * (t.amb[2] + sk * 0.82) + t.rim * 0.80;
                                        let fog = 1.0 - (-(lin_d - 12.0).max(0.0) * fog_d).exp();
                                        fr = fr * (1.0 - fog) + fog_col[0] * fog;
                                        fg = fg * (1.0 - fog) + fog_col[1] * fog;
                                        fb = fb * (1.0 - fog) + fog_col[2] * fog;
                                        let i3 = idx * 3;
                                        rgb_b[i3]     = ((fr / (1.0 + 0.35 * fr)) * 255.0).clamp(0.0, 255.0) as u8;
                                        rgb_b[i3 + 1] = ((fg / (1.0 + 0.35 * fg)) * 255.0).clamp(0.0, 255.0) as u8;
                                        rgb_b[i3 + 2] = ((fb / (1.0 + 0.35 * fb)) * 255.0).clamp(0.0, 255.0) as u8;
                                        if full_passes {
                                            let sv8 = (sh * 255.0).clamp(0.0, 255.0) as u8;
                                            sh_b[i3] = sv8; sh_b[i3 + 1] = sv8; sh_b[i3 + 2] = sv8;
                                            n_b[i3] = nr; n_b[i3 + 1] = ng; n_b[i3 + 2] = nb;
                                            sem_b[i3] = sc_col[0]; sem_b[i3 + 1] = sc_col[1]; sem_b[i3 + 2] = sc_col[2];
                                        }
                                    }
                                }
                                w0 += dw0_dx;
                                w1 += dw1_dx;
                            }
                        }
                    }
                });
            }
        });
    }

    pub fn depth_vis_rgb(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.w * self.h * 3];
        let denom = (161.0f32).ln();
        for (i, &d) in self.depth.iter().enumerate() {
            let v = ((1.0 - (1.0 + d.max(0.0)).ln() / denom).clamp(0.0, 1.0) * 255.0) as u8;
            out[i * 3] = v; out[i * 3 + 1] = v; out[i * 3 + 2] = v;
        }
        out
    }

    pub fn project_point(&self, p: Vec3) -> Option<(i32, i32)> {
        let (cx, cy, _, cw) = self.vp.mul_v3_proj(p);
        if cw <= 0.15 { return None; }
        let sx = ((cx / cw * 0.5 + 0.5) * self.w as f32) as i32;
        let sy = ((0.5 - cy / cw * 0.5) * self.h as f32) as i32;
        Some((sx, sy))
    }
}

pub fn draw_line(buf: &mut [u8], w: usize, h: usize, mut x0: i32, mut y0: i32, x1: i32, y1: i32, col: [u8; 3]) {
    let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
    let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && x0 < w as i32 && y0 >= 0 && y0 < h as i32 {
            let i = (y0 as usize * w + x0 as usize) * 3;
            buf[i] = col[0]; buf[i + 1] = col[1]; buf[i + 2] = col[2];
        }
        if x0 == x1 && y0 == y1 { break; }
        let e2 = 2 * err;
        if e2 >= dy { err += dy; x0 += sx; }
        if e2 <= dx { err += dx; y0 += sy; }
    }
}

pub fn draw_disc(buf: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, r: i32, col: [u8; 3]) {
    let r2 = r * r;
    for dy in -r..=r {
        let py = cy + dy;
        if py < 0 || py >= h as i32 { continue; }
        for dx in -r..=r {
            let px = cx + dx;
            if dx * dx + dy * dy <= r2 && px >= 0 && px < w as i32 {
                let i = (py as usize * w + px as usize) * 3;
                buf[i] = col[0]; buf[i + 1] = col[1]; buf[i + 2] = col[2];
            }
        }
    }
}
