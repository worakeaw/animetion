//! Zero-dependency JSON-RPC 2.0 / MCP stdio Server driving the Rust 3D Engine at 100+ FPS.
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use crate::assets::{
    export_omni_bbox, export_omni_pointcloud_ply, export_omni_pose, invoke_hunyuan3d_omni, AssetRegistry,
};
use crate::geom::{add_knight, MeshBuilder, J_HEAD, J_LFOOT, J_RFOOT};
use crate::math::{look_at, sun_dir, v3, Vec3};
use crate::motion::{build_pose, draw_dwpose, KnightPose};
use crate::png::{make_grid_2x3, resize_rgb_bilinear, write_png_rgb};
use crate::raster::{Renderer, Tri};
use crate::world::{build_medieval_city, CityDiagnostics};

// --- Minimal Recursive-Descent JSON Parser (~55 lines) ---

#[derive(Clone, Debug)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    pub fn get(&self, key: &str) -> Option<&JVal> {
        match self { JVal::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v), _ => None }
    }
    pub fn as_str(&self) -> Option<&str> { match self { JVal::Str(s) => Some(s), _ => None } }
    pub fn as_f32(&self) -> Option<f32> { match self { JVal::Num(n) => Some(*n as f32), _ => None } }
    pub fn as_u64(&self) -> Option<u64> { match self { JVal::Num(n) => Some(*n as u64), _ => None } }
    pub fn as_bool(&self) -> Option<bool> { match self { JVal::Bool(b) => Some(*b), _ => None } }
    pub fn as_v3(&self) -> Option<Vec3> {
        match self {
            JVal::Arr(a) if a.len() >= 3 => Some(v3(a[0].as_f32()?, a[1].as_f32()?, a[2].as_f32()?)),
            _ => None,
        }
    }
    pub fn to_json_id(&self) -> String {
        match self {
            JVal::Num(n) => format!("{}", *n as i64),
            JVal::Str(s) => format!("\"{}\"", esc(s)),
            _ => "null".into(),
        }
    }
}

pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"), '\r' => o.push_str("\\r"), '\t' => o.push_str("\\t"),
            _ => o.push(c),
        }
    }
    o
}

struct Parser<'a> { b: &'a [u8], i: usize }
impl<'a> Parser<'a> {
    fn ws(&mut self) { while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() { self.i += 1; } }
    fn peek(&mut self) -> Option<u8> { self.ws(); self.b.get(self.i).copied() }
    fn parse_str(&mut self) -> Option<String> {
        self.ws();
        if self.b.get(self.i)? != &b'"' { return None; }
        self.i += 1;
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i]; self.i += 1;
            if c == b'"' { return Some(s); }
            if c == b'\\' && self.i < self.b.len() {
                let e = self.b[self.i]; self.i += 1;
                s.push(match e { b'n' => '\n', b'r' => '\r', b't' => '\t', _ => e as char });
            } else { s.push(c as char); }
        }
        None
    }
    fn parse_val(&mut self) -> Option<JVal> {
        match self.peek()? {
            b'"' => Some(JVal::Str(self.parse_str()?)),
            b'{' => {
                self.i += 1; let mut m = Vec::new();
                if self.peek() == Some(b'}') { self.i += 1; return Some(JVal::Obj(m)); }
                loop {
                    let k = self.parse_str()?;
                    if self.peek()? != b':' { return None; }
                    self.i += 1;
                    let v = self.parse_val()?;
                    m.push((k, v));
                    match self.peek()? { b',' => self.i += 1, b'}' => { self.i += 1; return Some(JVal::Obj(m)); }, _ => return None }
                }
            }
            b'[' => {
                self.i += 1; let mut a = Vec::new();
                if self.peek() == Some(b']') { self.i += 1; return Some(JVal::Arr(a)); }
                loop {
                    a.push(self.parse_val()?);
                    match self.peek()? { b',' => self.i += 1, b']' => { self.i += 1; return Some(JVal::Arr(a)); }, _ => return None }
                }
            }
            b't' => { self.i += 4; Some(JVal::Bool(true)) }
            b'f' => { self.i += 5; Some(JVal::Bool(false)) }
            b'n' => { self.i += 4; Some(JVal::Null) }
            _ => {
                let st = self.i;
                while self.i < self.b.len() && (self.b[self.i].is_ascii_digit() || b"-+.eE".contains(&self.b[self.i])) { self.i += 1; }
                std::str::from_utf8(&self.b[st..self.i]).ok()?.parse::<f64>().ok().map(JVal::Num)
            }
        }
    }
}

pub fn parse_json(s: &str) -> Option<JVal> { Parser { b: s.as_bytes(), i: 0 }.parse_val() }

// --- Stateful Live 3D Engine behind MCP ---

struct LiveChar {
    id: String,
    pose: KnightPose,
    tunic: [f32; 3],
    armor: [f32; 3],
    inst: u16,
}

pub struct McpServer {
    city_tris: Vec<Tri>,
    spawned_tris: Vec<Tri>,
    scene_tris: Vec<Tri>,
    registry: AssetRegistry,
    diag: CityDiagnostics,
    renderer: Renderer,
    sun_az: f32,
    sun_el: f32,
    chars: Vec<LiveChar>,
    step: usize,
    traj_path: String,
}

impl McpServer {
    pub fn new() -> Self {
        let (city_tris, diag) = build_medieval_city(42, Path::new("worlds/kingdom_capital"));
        let mut scene_tris = Vec::with_capacity(city_tris.len() + 4096);
        scene_tris.extend_from_slice(&city_tris);
        Self {
            city_tris, spawned_tris: Vec::new(), scene_tris, registry: AssetRegistry::new(), diag,
            renderer: Renderer::new(960, 540, 768),
            sun_az: -132.0, sun_el: 32.0,
            chars: Vec::new(),
            step: 0,
            traj_path: "exports/mcp_trajectory.jsonl".into(),
        }
    }

    fn log_traj(&mut self, tool: &str, result_json: &str) {
        self.step += 1;
        if let Some(p) = Path::new(&self.traj_path).parent() { let _ = fs::create_dir_all(p); }
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&self.traj_path) {
            let _ = writeln!(f, "{{\"step\":{},\"tool\":\"{}\",\"result\":{}}}", self.step, esc(tool), result_json);
        }
    }

    fn rebuild_scene(&mut self) {
        self.scene_tris.truncate(self.city_tris.len());
        self.scene_tris.extend_from_slice(&self.spawned_tris);
        let mut kb = MeshBuilder::with_capacity(self.chars.len() * 700);
        for c in &self.chars {
            add_knight(&mut kb, &c.pose.joints, c.pose.sword_tip, c.pose.shield_pos, c.pose.shield_dir, c.tunic, c.armor, c.inst);
        }
        self.scene_tris.extend_from_slice(&kb.tris);
    }

    fn call_tool(&mut self, name: &str, args: &JVal) -> Result<String, String> {
        let t0 = Instant::now();
        let res = match name {
            "build_medieval_city" => {
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
                let dir = args.get("world_dir").and_then(|v| v.as_str()).unwrap_or("worlds/kingdom_capital");
                let (tris, diag) = build_medieval_city(seed, Path::new(dir));
                self.city_tris = tris;
                self.scene_tris.clear();
                self.scene_tris.extend_from_slice(&self.city_tris);
                self.diag = diag;
                self.rebuild_scene();
                format!(
                    "{{\"ok\":true,\"seed\":{},\"triangles\":{},\"navmesh_walkable_m2\":{},\"navmesh_connected\":{},\"ms\":{:.2}}}",
                    seed, self.diag.triangle_count, self.diag.navmesh_walkable_m2, self.diag.navmesh_connected,
                    t0.elapsed().as_secs_f64() * 1000.0
                )
            }
            "set_global_lighting" => {
                self.sun_az = args.get("azimuth_deg").and_then(|v| v.as_f32()).unwrap_or(self.sun_az);
                self.sun_el = args.get("elevation_deg").and_then(|v| v.as_f32()).unwrap_or(self.sun_el);
                let s = sun_dir(self.sun_az, self.sun_el);
                format!(
                    "{{\"ok\":true,\"azimuth_deg\":{:.1},\"elevation_deg\":{:.1},\"sun_world\":[{:.3},{:.3},{:.3}]}}",
                    self.sun_az, self.sun_el, s.x, s.y, s.z
                )
            }
            "set_character_pose" => {
                let cid = args.get("char_id").and_then(|v| v.as_str()).unwrap_or("knight_01").to_string();
                let x = args.get("x").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let z = args.get("z").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let yaw = args.get("yaw_deg").and_then(|v| v.as_f32()).unwrap_or(0.0).to_radians();
                let crouch = args.get("crouch").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let twist = args.get("twist").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let lean = args.get("lean").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let stride = args.get("stride").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let kneel = args.get("kneel").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let lh = args.get("l_hand").and_then(|v| v.as_v3()).unwrap_or(v3(-0.26, 0.34, 0.36));
                let rh = args.get("r_hand").and_then(|v| v.as_v3()).unwrap_or(v3(0.28, 0.42, 0.40));
                let sd = args.get("sword_dir").and_then(|v| v.as_v3()).unwrap_or(v3(-0.15, 0.65, 0.75));
                let tunic = args.get("tunic_rgb").and_then(|v| v.as_v3()).map(|c| [c.x, c.y, c.z]).unwrap_or([0.74, 0.14, 0.14]);
                let pose = build_pose(x, z, yaw, crouch, twist, lean, stride, lh, rh, sd, kneel);
                let min_fy = pose.joints[J_LFOOT].y.min(pose.joints[J_RFOOT].y);
                let head_y = pose.joints[J_HEAD].y;
                if let Some(existing) = self.chars.iter_mut().find(|c| c.id == cid) {
                    existing.pose = pose; existing.tunic = tunic;
                } else {
                    let inst = 801 + self.chars.len() as u16;
                    self.chars.push(LiveChar { id: cid.clone(), pose, tunic, armor: [0.78, 0.80, 0.84], inst });
                }
                self.rebuild_scene();
                format!(
                    "{{\"ok\":true,\"char_id\":\"{}\",\"min_foot_y\":{:.3},\"head_y\":{:.3},\"grounding_ok\":{},\"ms\":{:.2}}}",
                    esc(&cid), min_fy, head_y, min_fy >= -0.02, t0.elapsed().as_secs_f64() * 1000.0
                )
            }
            "render_observation" => {
                let eye = args.get("eye").and_then(|v| v.as_v3()).unwrap_or(v3(-6.0, 2.6, -11.0));
                let tgt = args.get("target").and_then(|v| v.as_v3()).unwrap_or(v3(0.0, 1.4, 2.0));
                let focal = args.get("focal_mm").and_then(|v| v.as_f32()).unwrap_or(35.0);
                let out_path = args.get("out_path").and_then(|v| v.as_str()).unwrap_or("exports/mcp_obs.png");
                let full = args.get("full_passes").and_then(|v| v.as_bool()).unwrap_or(false);
                let clay = args.get("clay_mode").and_then(|v| v.as_bool()).unwrap_or(false);
                let sun = sun_dir(self.sun_az, self.sun_el);
                self.renderer.render(&self.scene_tris, eye, tgt, sun, focal, v3(0.0, 0.0, 6.0), 48.0, full, clay);
                if full {
                    let (w, h) = (self.renderer.w, self.renderer.h);
                    let mut dw = vec![0u8; w * h * 3];
                    for c in &self.chars {
                        let col = [(c.tunic[0] * 255.0) as u8, (c.tunic[1] * 255.0) as u8, (c.tunic[2] * 255.0) as u8];
                        draw_dwpose(&mut dw, &self.renderer, &c.pose.joints, col);
                    }
                    let t0 = resize_rgb_bilinear(&self.renderer.rgb, w, h, 480, 270);
                    let t1 = resize_rgb_bilinear(&dw, w, h, 480, 270);
                    let t2 = resize_rgb_bilinear(&self.renderer.depth_vis_rgb(), w, h, 480, 270);
                    let t3 = resize_rgb_bilinear(&self.renderer.normal_vis, w, h, 480, 270);
                    let t4 = resize_rgb_bilinear(&self.renderer.shadow_vis, w, h, 480, 270);
                    let t5 = resize_rgb_bilinear(&self.renderer.semantic_vis, w, h, 480, 270);
                    let sheet = make_grid_2x3(&[&t0, &t1, &t2, &t3, &t4, &t5], 480, 270);
                    write_png_rgb(Path::new(out_path), 480 * 3, 270 * 2, &sheet);
                } else {
                    write_png_rgb(Path::new(out_path), self.renderer.w, self.renderer.h, &self.renderer.rgb);
                }
                let sc = look_at(eye, tgt).mul_v3_dir(sun).norm();
                let in_frame = self.chars.iter().filter(|c| {
                    self.renderer.project_point(c.pose.joints[J_HEAD])
                        .map(|(x, y)| x >= 0 && x < self.renderer.w as i32 && y >= 0 && y < self.renderer.h as i32)
                        .unwrap_or(false)
                }).count();
                format!(
                    "{{\"ok\":true,\"out_path\":\"{}\",\"sun_cam\":[{:.3},{:.3},{:.3}],\"chars_in_frame\":{},\"chars_total\":{},\"ms\":{:.2}}}",
                    esc(out_path), sc.x, sc.y, sc.z, in_frame, self.chars.len(), t0.elapsed().as_secs_f64() * 1000.0
                )
            }
            "export_omni_control" => {
                let ctype = args.get("control_type").and_then(|v| v.as_str()).unwrap_or("bbox");
                let out_p = args.get("out_path").and_then(|v| v.as_str()).unwrap_or("exports/omni_controls/control.json");
                match ctype {
                    "pose" => {
                        let cid = args.get("char_id").and_then(|v| v.as_str()).unwrap_or("");
                        let ch = self.chars.iter().find(|c| c.id == cid).or_else(|| self.chars.first())
                            .ok_or_else(|| "No character in scene for pose export".to_string())?;
                        export_omni_pose(Path::new(out_p), &ch.pose.joints)?;
                    }
                    "point" => {
                        let max_pts = args.get("max_pts").and_then(|v| v.as_u64()).unwrap_or(2048) as usize;
                        export_omni_pointcloud_ply(Path::new(out_p), &self.city_tris, max_pts)?;
                    }
                    _ => {
                        let b = args.get("bounds_m").and_then(|v| v.as_v3()).unwrap_or(v3(4.0, 3.0, 4.0));
                        export_omni_bbox(Path::new(out_p), b)?;
                    }
                }
                format!("{{\"ok\":true,\"control_type\":\"{}\",\"out_path\":\"{}\"}}", esc(ctype), esc(out_p))
            }
            "generate_3d_asset" => {
                let aid = args.get("asset_id").and_then(|v| v.as_str()).unwrap_or("asset_01");
                let class = args.get("class").and_then(|v| v.as_str()).unwrap_or("prop");
                let ctype = args.get("control_type").and_then(|v| v.as_str()).unwrap_or("bbox");
                let img = args.get("image_ref").and_then(|v| v.as_str()).unwrap_or("");
                let bounds = args.get("bounds_m").and_then(|v| v.as_v3()).unwrap_or(v3(3.0, 2.5, 4.0));
                let ctrl_p = format!("exports/omni_controls/{}_{}.json", aid, ctype);
                export_omni_bbox(Path::new(&ctrl_p), bounds)?;
                let obj_p = format!("assets/meshes/{}.obj", aid);
                let backend = invoke_hunyuan3d_omni(aid, class, ctype, Path::new(&ctrl_p), img, bounds, Path::new(&obj_p))?;
                let col = args.get("color").and_then(|v| v.as_v3()).map(|c| [c.x, c.y, c.z]).unwrap_or([0.68, 0.62, 0.54]);
                let entry = self.registry.register_obj(aid, Path::new(&obj_p), class, bounds, col)?;
                let ntris = entry.tris.len();
                self.registry.save_catalog(Path::new("assets/catalog.json"));
                format!(
                    "{{\"ok\":true,\"asset_id\":\"{}\",\"class\":\"{}\",\"obj_path\":\"{}\",\"triangles\":{},\"backend\":\"{}\",\"ms\":{:.2}}}",
                    esc(aid), esc(class), esc(&obj_p), ntris, esc(&backend), t0.elapsed().as_secs_f64() * 1000.0
                )
            }
            "register_ref_asset" => {
                let aid = args.get("asset_id").and_then(|v| v.as_str()).ok_or("missing asset_id")?;
                let obj_p = args.get("obj_path").and_then(|v| v.as_str()).ok_or("missing obj_path")?;
                let class = args.get("class").and_then(|v| v.as_str()).unwrap_or("prop");
                let bounds = args.get("bounds_m").and_then(|v| v.as_v3()).unwrap_or(v3(4.0, 3.0, 4.0));
                let col = args.get("color").and_then(|v| v.as_v3()).map(|c| [c.x, c.y, c.z]).unwrap_or([0.68, 0.64, 0.58]);
                let entry = self.registry.register_obj(aid, Path::new(obj_p), class, bounds, col)?;
                let ntris = entry.tris.len();
                self.registry.save_catalog(Path::new("assets/catalog.json"));
                format!("{{\"ok\":true,\"asset_id\":\"{}\",\"class\":\"{}\",\"triangles\":{}}}", esc(aid), esc(class), ntris)
            }
            "spawn_asset" => {
                let aid = args.get("asset_id").and_then(|v| v.as_str()).ok_or("missing asset_id")?;
                let pos = v3(
                    args.get("x").and_then(|v| v.as_f32()).unwrap_or(0.0),
                    args.get("y").and_then(|v| v.as_f32()).unwrap_or(0.0),
                    args.get("z").and_then(|v| v.as_f32()).unwrap_or(0.0),
                );
                let yaw = args.get("yaw_deg").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let scale = args.get("scale").and_then(|v| v.as_f32()).unwrap_or(1.0);
                let inst = 500 + (self.spawned_tris.len() / 20) as u16;
                let added = self.registry.spawn_into(aid, pos, yaw, scale, inst, &mut self.spawned_tris)?;
                self.rebuild_scene();
                format!("{{\"ok\":true,\"asset_id\":\"{}\",\"added_triangles\":{},\"total_triangles\":{}}}", esc(aid), added, self.scene_tris.len())
            }
            "get_scene_diagnostics" => {
                format!(
                    "{{\"ok\":true,\"triangles\":{},\"navmesh_walkable_m2\":{},\"navmesh_connected\":{},\"characters\":{},\"registered_assets\":{},\"step\":{}}}",
                    self.scene_tris.len(), self.diag.navmesh_walkable_m2, self.diag.navmesh_connected,
                    self.chars.len(), self.registry.assets.len(), self.step
                )
            }
            _ => return Err(format!("Unknown tool: {}", name)),
        };
        self.log_traj(name, &res);
        Ok(res)
    }

    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let req = parse_json(line)?;
        let method = req.get("method")?.as_str()?;
        let id = req.get("id")?; // Notifications (no id) get no response
        let id_s = id.to_json_id();
        let resp = match method {
            "initialize" => format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"animetion-rust-3d\",\"version\":\"0.1.0\"}}}}}}",
                id_s
            ),
            "ping" => format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{}}}}", id_s),
            "tools/list" => format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":[{{\"name\":\"build_medieval_city\",\"description\":\"Build procedural medieval city + NavMesh BFS diagnostics (<1ms)\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"seed\":{{\"type\":\"integer\"}},\"world_dir\":{{\"type\":\"string\"}}}}}}}},{{\"name\":\"set_global_lighting\",\"description\":\"Set global sun azimuth/elevation angles\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"azimuth_deg\":{{\"type\":\"number\"}},\"elevation_deg\":{{\"type\":\"number\"}}}}}}}},{{\"name\":\"set_character_pose\",\"description\":\"Spawn or pose humanoid_v1 armored knight with 2-Bone IK\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"char_id\":{{\"type\":\"string\"}},\"x\":{{\"type\":\"number\"}},\"z\":{{\"type\":\"number\"}},\"yaw_deg\":{{\"type\":\"number\"}}}}}}}},{{\"name\":\"export_omni_control\",\"description\":\"Export Hunyuan3D-Omni control signal (bbox.json, pointcloud.ply, or humanoid_v1 pose.json)\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"control_type\":{{\"type\":\"string\"}},\"out_path\":{{\"type\":\"string\"}},\"bounds_m\":{{\"type\":\"array\"}},\"char_id\":{{\"type\":\"string\"}}}}}}}},{{\"name\":\"generate_3d_asset\",\"description\":\"Generate 3D .obj asset via Hunyuan3D-Omni (remote CUDA HTTP / local CUDA / procedural fallback) and register by class\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"asset_id\":{{\"type\":\"string\"}},\"class\":{{\"type\":\"string\"}},\"control_type\":{{\"type\":\"string\"}},\"bounds_m\":{{\"type\":\"array\"}},\"image_ref\":{{\"type\":\"string\"}}}}}}}},{{\"name\":\"register_ref_asset\",\"description\":\"Register user-supplied .obj 3D ref model into Asset Registry with metric normalization & semantic class\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"asset_id\":{{\"type\":\"string\"}},\"obj_path\":{{\"type\":\"string\"}},\"class\":{{\"type\":\"string\"}},\"bounds_m\":{{\"type\":\"array\"}}}},\"required\":[\"asset_id\",\"obj_path\"]}}}},{{\"name\":\"spawn_asset\",\"description\":\"Spawn registered .obj asset into the live city at (x,y,z,yaw,scale)\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"asset_id\":{{\"type\":\"string\"}},\"x\":{{\"type\":\"number\"}},\"y\":{{\"type\":\"number\"}},\"z\":{{\"type\":\"number\"}},\"yaw_deg\":{{\"type\":\"number\"}},\"scale\":{{\"type\":\"number\"}}}},\"required\":[\"asset_id\"]}}}},{{\"name\":\"render_observation\",\"description\":\"Render live RGB or 6-Pass Ref + DWPose PNG (<15ms)\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"eye\":{{\"type\":\"array\"}},\"target\":{{\"type\":\"array\"}},\"focal_mm\":{{\"type\":\"number\"}},\"out_path\":{{\"type\":\"string\"}},\"full_passes\":{{\"type\":\"boolean\"}},\"clay_mode\":{{\"type\":\"boolean\"}}}}}}}},{{\"name\":\"get_scene_diagnostics\",\"description\":\"Return triangle count, NavMesh status, live characters, registered assets, and step count\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{}}}}}}]}}}}",
                id_s
            ),
            "tools/call" => {
                let params = req.get("params").unwrap_or(&JVal::Null);
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").unwrap_or(&JVal::Null);
                match self.call_tool(name, args) {
                    Ok(txt) => format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}]}}}}",
                        id_s, esc(&txt)
                    ),
                    Err(e) => format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32602,\"message\":\"{}\"}}}}",
                        id_s, esc(&e)
                    ),
                }
            }
            _ => format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"Method not found\"}}}}", id_s),
        };
        Some(resp)
    }

    pub fn run_stdio(&mut self) {
        eprintln!("[animetion-rust-3d] MCP stdio server ready ({} tris)", self.city_tris.len());
        let stdin = io::stdin();
        let mut stdout = io::stdout().lock();
        for line in stdin.lock().lines().flatten() {
            let trimmed = line.trim();
            if trimmed.is_empty() { continue; }
            if let Some(resp) = self.handle_line(trimmed) {
                let _ = writeln!(stdout, "{}", resp);
                let _ = stdout.flush();
            }
        }
    }
}
