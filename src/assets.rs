//! Zero-dependency OBJ Mesh Loader/Writer, Class-Based Asset Registry & Hunyuan3D-Omni Control Exporters.
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use crate::geom::{MeshBuilder, SEM_CHAR, SEM_DOOR, SEM_PROP, SEM_ROOF, SEM_WALL, SEM_WEAPON};
use crate::math::{v3, Vec3};
use crate::raster::Tri;

pub fn sem_from_class(class: &str) -> u8 {
    match class {
        "house" | "shop" | "wall" | "building" => SEM_WALL,
        "roof" => SEM_ROOF,
        "door" | "gate" => SEM_DOOR,
        "character" | "knight" => SEM_CHAR,
        "weapon" | "sword" => SEM_WEAPON,
        _ => SEM_PROP, // vehicle, fountain, stall, crate, prop
    }
}

#[derive(Clone)]
pub struct AssetEntry {
    pub id: String,
    pub class: String,
    pub obj_path: String,
    pub tris: Vec<Tri>, // normalized: centered on XZ, grounded at Y=0, scaled to target metric bounds
    pub bounds_m: Vec3,
}

pub struct AssetRegistry {
    pub assets: HashMap<String, AssetEntry>,
}

impl AssetRegistry {
    pub fn new() -> Self { Self { assets: HashMap::new() } }

    /// Load an external .obj (from user ref or Hunyuan3D-Omni), normalize to target metric bounds (meters), and register.
    pub fn register_obj(&mut self, id: &str, obj_path: &Path, class: &str, target_bounds: Vec3, color: [f32; 3]) -> Result<&AssetEntry, String> {
        let text = fs::read_to_string(obj_path).map_err(|e| format!("read {}: {}", obj_path.display(), e))?;
        let mut verts: Vec<Vec3> = Vec::new();
        let mut faces: Vec<(usize, usize, usize)> = Vec::new();
        for line in text.lines() {
            let l = line.trim();
            if let Some(rest) = l.strip_prefix("v ") {
                let p: Vec<f32> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                if p.len() >= 3 { verts.push(v3(p[0], p[1], p[2])); }
            } else if let Some(rest) = l.strip_prefix("f ") {
                let idx: Vec<usize> = rest.split_whitespace().filter_map(|tok| {
                    tok.split('/').next()?.parse::<isize>().ok().map(|i| {
                        if i < 0 { (verts.len() as isize + i) as usize } else { (i - 1) as usize }
                    })
                }).collect();
                for k in 1..idx.len().saturating_sub(1) {
                    if idx[0] < verts.len() && idx[k] < verts.len() && idx[k + 1] < verts.len() {
                        faces.push((idx[0], idx[k], idx[k + 1]));
                    }
                }
            }
        }
        if faces.is_empty() { return Err(format!("OBJ {} has no faces", obj_path.display())); }

        // Compute raw AABB and normalize to ground Y=0, centered XZ, matching target_bounds
        let (mut mn, mut mx) = (v3(1e9, 1e9, 1e9), v3(-1e9, -1e9, -1e9));
        for &v in &verts {
            mn = v3(mn.x.min(v.x), mn.y.min(v.y), mn.z.min(v.z));
            mx = v3(mx.x.max(v.x), mx.y.max(v.y), mx.z.max(v.z));
        }
        let raw_sz = v3((mx.x - mn.x).max(1e-4), (mx.y - mn.y).max(1e-4), (mx.z - mn.z).max(1e-4));
        let cx = (mn.x + mx.x) * 0.5;
        let cz = (mn.z + mx.z) * 0.5;
        let sx = target_bounds.x / raw_sz.x;
        let sy = target_bounds.y / raw_sz.y;
        let sz = target_bounds.z / raw_sz.z;
        let sem = sem_from_class(class);

        let norm_v: Vec<Vec3> = verts.iter().map(|v| v3((v.x - cx) * sx, (v.y - mn.y) * sy, (v.z - cz) * sz)).collect();
        let mut tris = Vec::with_capacity(faces.len());
        for (a, b, c) in faces {
            tris.push(Tri { v0: norm_v[a], v1: norm_v[b], v2: norm_v[c], color, sem, inst: 500 });
        }
        self.assets.insert(id.to_string(), AssetEntry {
            id: id.to_string(), class: class.to_string(),
            obj_path: obj_path.to_string_lossy().into_owned(),
            tris, bounds_m: target_bounds,
        });
        Ok(self.assets.get(id).unwrap())
    }

    /// Spawn a registered asset into a triangle buffer at (x, y, z) with yaw & uniform scale.
    pub fn spawn_into(&self, id: &str, pos: Vec3, yaw_deg: f32, scale: f32, inst: u16, out: &mut Vec<Tri>) -> Result<usize, String> {
        let a = self.assets.get(id).ok_or_else(|| format!("Asset '{}' not registered", id))?;
        for t in &a.tris {
            out.push(Tri {
                v0: (t.v0 * scale).rot_y(yaw_deg) + pos,
                v1: (t.v1 * scale).rot_y(yaw_deg) + pos,
                v2: (t.v2 * scale).rot_y(yaw_deg) + pos,
                color: t.color, sem: t.sem, inst,
            });
        }
        Ok(a.tris.len())
    }

    pub fn save_catalog(&self, path: &Path) {
        if let Some(p) = path.parent() { let _ = fs::create_dir_all(p); }
        let mut s = String::from("{\n  \"assets\": [\n");
        let len = self.assets.len();
        for (i, a) in self.assets.values().enumerate() {
            let comma = if i + 1 < len { "," } else { "" };
            s.push_str(&format!(
                "    {{\"id\":\"{}\",\"class\":\"{}\",\"obj_path\":\"{}\",\"triangles\":{},\"bounds_m\":[{:.2},{:.2},{:.2}]}}{}\n",
                a.id, a.class, a.obj_path, a.tris.len(), a.bounds_m.x, a.bounds_m.y, a.bounds_m.z, comma
            ));
        }
        s.push_str("  ]\n}\n");
        let _ = fs::write(path, s);
    }
}

/// Write triangles out as a standard .obj file (for fallback/export/inspection).
pub fn write_obj(path: &Path, tris: &[Tri]) -> Result<(), String> {
    if let Some(p) = path.parent() { let _ = fs::create_dir_all(p); }
    let mut s = String::with_capacity(tris.len() * 72);
    for (i, t) in tris.iter().enumerate() {
        let b = i * 3 + 1;
        s.push_str(&format!(
            "v {:.4} {:.4} {:.4}\nv {:.4} {:.4} {:.4}\nv {:.4} {:.4} {:.4}\nf {} {} {}\n",
            t.v0.x, t.v0.y, t.v0.z, t.v1.x, t.v1.y, t.v1.z, t.v2.x, t.v2.y, t.v2.z, b, b + 1, b + 2
        ));
    }
    fs::write(path, s).map_err(|e| e.to_string())
}

// --- Hunyuan3D-Omni Control Signal Exporters (bbox.json, pointcloud.ply, pose.json) ---

pub fn export_omni_bbox(path: &Path, bounds: Vec3) -> Result<(), String> {
    if let Some(p) = path.parent() { let _ = fs::create_dir_all(p); }
    let (hx, hz) = (bounds.x * 0.5, bounds.z * 0.5);
    let json = format!(
        "{{\"control_type\":\"bbox\",\"bbox\":[{:.3},0.000,{:.3},{:.3},{:.3},{:.3}]}}\n",
        -hx, -hz, hx, bounds.y, hz
    );
    fs::write(path, json).map_err(|e| e.to_string())
}

pub fn export_omni_pointcloud_ply(path: &Path, tris: &[Tri], max_pts: usize) -> Result<usize, String> {
    if let Some(p) = path.parent() { let _ = fs::create_dir_all(p); }
    let step = (tris.len() / max_pts.max(1)).max(1);
    let mut pts = Vec::with_capacity(max_pts.min(tris.len()));
    for t in tris.iter().step_by(step).take(max_pts) {
        pts.push((t.v0 + t.v1 + t.v2) * (1.0 / 3.0));
    }
    let mut out = format!("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nend_header\n", pts.len());
    for p in &pts { out.push_str(&format!("{:.4} {:.4} {:.4}\n", p.x, p.y, p.z)); }
    fs::write(path, out).map_err(|e| e.to_string())?;
    Ok(pts.len())
}

pub fn export_omni_pose(path: &Path, joints: &[Vec3; 19]) -> Result<(), String> {
    if let Some(p) = path.parent() { let _ = fs::create_dir_all(p); }
    let mut s = String::from("{\"control_type\":\"pose\",\"rig\":\"humanoid_v1\",\"joints\":[");
    for (i, j) in joints.iter().enumerate() {
        let c = if i + 1 < joints.len() { "," } else { "" };
        s.push_str(&format!("[{:.4},{:.4},{:.4}]{}", j.x, j.y, j.z, c));
    }
    s.push_str("]}\n");
    fs::write(path, s).map_err(|e| e.to_string())
}

/// Call Hunyuan3D-Omni backend (local CUDA CLI, remote HTTP worker, or local procedural OBJ fallback for non-CUDA Mac).
pub fn invoke_hunyuan3d_omni(
    asset_id: &str,
    class: &str,
    control_type: &str,
    control_path: &Path,
    image_ref: &str,
    bounds: Vec3,
    out_obj: &Path,
) -> Result<String, String> {
    // 1. If HUNYUAN3D_OMNI_URL is set, dispatch to remote CUDA GPU server
    if let Ok(url) = std::env::var("HUNYUAN3D_OMNI_URL") {
        let st = Command::new("curl")
            .args([
                "-fsSL", "-X", "POST", &url,
                "-F", &format!("control_type={}", control_type),
                "-F", &format!("control_file=@{}", control_path.display()),
                "-F", &format!("image_ref={}", image_ref),
                "-o", out_obj.to_str().unwrap_or("out.obj"),
            ])
            .status().map_err(|e| e.to_string())?;
        if st.success() { return Ok("remote_http".into()); }
    }
    // 2. If HUNYUAN3D_OMNI_DIR is set (local CUDA machine), invoke inference.py directly
    if let Ok(repo) = std::env::var("HUNYUAN3D_OMNI_DIR") {
        let st = Command::new("python3")
            .args([
                &format!("{}/inference.py", repo),
                "--control_type", control_type,
                "--use_ema", "--flashvdm",
            ])
            .status().map_err(|e| e.to_string())?;
        if st.success() && out_obj.exists() { return Ok("local_cuda".into()); }
    }
    // 3. Fallback on non-CUDA Mac: synthesize a structured medieval OBJ matching exact Omni bbox/class constraints
    let mut mb = MeshBuilder::with_capacity(256);
    let (w, h, d) = (bounds.x, bounds.y, bounds.z);
    match class {
        "vehicle" | "cart" => {
            mb.add_box(v3(0.0, h * 0.45, 0.0), v3(w * 0.85, h * 0.42, d * 0.92), [0.46, 0.30, 0.18], SEM_PROP, 1, 0.0);
            mb.add_pitched_roof(v3(0.0, h * 0.66, 0.0), w * 0.90, h * 0.34, d * 0.94, [0.84, 0.80, 0.72], SEM_PROP, 1, 0.0);
            for sx in [-w * 0.44, w * 0.44] {
                for sz in [-d * 0.32, d * 0.32] {
                    mb.add_cylinder(v3(sx, 0.0, sz), h * 0.24, h * 0.24, 0.16, [0.28, 0.20, 0.14], SEM_PROP, 1, 8);
                }
            }
        }
        "shop" | "tavern" => {
            mb.add_box(v3(0.0, h * 0.28, 0.0), v3(w * 0.92, h * 0.56, d * 0.92), [0.58, 0.55, 0.50], SEM_WALL, 1, 0.0);
            mb.add_box(v3(0.0, h * 0.68, 0.0), v3(w, h * 0.32, d), [0.84, 0.78, 0.66], SEM_WALL, 1, 0.0);
            mb.add_pitched_roof(v3(0.0, h * 0.84, 0.0), w * 1.08, h * 0.34, d * 1.08, [0.64, 0.22, 0.18], SEM_ROOF, 1, 0.0);
            mb.add_box(v3(0.0, h * 0.30, d * 0.52), v3(w * 0.72, 0.18, d * 0.26), [0.76, 0.20, 0.18], SEM_PROP, 1, 0.0);
        }
        _ => {
            // Monument / statue / ornate medieval prop
            mb.add_cylinder(v3(0.0, 0.0, 0.0), w * 0.48, w * 0.42, h * 0.22, [0.62, 0.60, 0.56], SEM_PROP, 1, 8);
            mb.add_cylinder(v3(0.0, h * 0.22, 0.0), w * 0.26, w * 0.18, h * 0.58, [0.68, 0.66, 0.62], SEM_PROP, 1, 8);
            mb.add_cylinder(v3(0.0, h * 0.80, 0.0), w * 0.32, 0.0, h * 0.20, [0.82, 0.70, 0.30], SEM_PROP, 1, 8);
        }
    }
    write_obj(out_obj, &mb.tris)?;
    let _ = asset_id;
    Ok("procedural_obj_fallback (set HUNYUAN3D_OMNI_URL or HUNYUAN3D_OMNI_DIR for CUDA neural mesh)".into())
}
