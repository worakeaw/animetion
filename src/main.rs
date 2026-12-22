//! Pure-Rust Headless 3D Engine CLI: Medieval City Builder + 30s Sword Duel Multi-Pass Renderer.
mod assets;
mod geom;
mod math;
mod mcp;
mod motion;
mod png;
mod raster;
mod world;

use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use assets::{
    export_omni_bbox, export_omni_pointcloud_ply, export_omni_pose, invoke_hunyuan3d_omni, AssetRegistry,
};
use geom::{add_knight, MeshBuilder, J_LFOOT, J_RFOOT};
use math::{look_at, sun_dir, v3};
use motion::{draw_clash_sparks, draw_dwpose, evaluate_duel_frame};
use png::{make_grid_2x3, resize_rgb_bilinear, write_png_rgb};
use raster::Renderer;
use world::{build_medieval_city, CITY_ANCHORS};

fn main() {
    if env::args().any(|a| a == "--mcp") {
        mcp::McpServer::new().run_stdio();
        return;
    }
    let t0 = Instant::now();
    let out_dir = Path::new("exports");
    let city_dir = out_dir.join("city");
    let _ = fs::create_dir_all(&city_dir);

    let (mut city_tris, diag) = build_medieval_city(42, Path::new("worlds/kingdom_capital"));
    assert!(diag.navmesh_connected, "NavMesh portal connectivity failed!");

    // 0. Hunyuan3D-Omni Control Export + OBJ Asset Registry Pipeline
    let mut reg = AssetRegistry::new();
    let ctrl_dir = out_dir.join("omni_controls");
    let _ = export_omni_pointcloud_ply(&ctrl_dir.join("city_blockout.ply"), &city_tris, 2048);
    let f0_pose = evaluate_duel_frame(148, 24);
    let _ = export_omni_pose(&ctrl_dir.join("knight_clash_pose.json"), &f0_pose.red.joints);
    let omni_specs = [
        ("merchant_wagon", "vehicle", v3(2.4, 2.3, 4.2), [0.58, 0.44, 0.30]),
        ("guild_tavern",   "shop",    v3(8.5, 9.5, 7.5), [0.76, 0.68, 0.56]),
        ("royal_monument", "prop",    v3(2.2, 5.2, 2.2), [0.70, 0.67, 0.60]),
    ];
    for (aid, class, bounds, col) in omni_specs {
        let cp = ctrl_dir.join(format!("{}_bbox.json", aid));
        let op = Path::new("assets/meshes").join(format!("{}.obj", aid));
        export_omni_bbox(&cp, bounds).expect("export bbox");
        let mode = invoke_hunyuan3d_omni(aid, class, "bbox", &cp, "", bounds, &op).expect("omni gen");
        reg.register_obj(aid, &op, class, bounds, col).expect("register obj");
        println!("[Omni Asset] {} ({}) -> {} [{}]", aid, class, op.display(), mode);
    }
    reg.save_catalog(Path::new("assets/catalog.json"));
    // Spawn registered .obj assets around the medieval duel courtyard
    let _ = reg.spawn_into("merchant_wagon", v3(-12.5, 0.04, -10.0), 22.0, 1.0, 501, &mut city_tris);
    let _ = reg.spawn_into("merchant_wagon", v3( 13.0, 0.04,   5.5), -110.0, 1.0, 502, &mut city_tris);
    let _ = reg.spawn_into("royal_monument", v3(-11.5, 0.04,  11.5), 0.0, 1.0, 503, &mut city_tris);
    let _ = reg.spawn_into("royal_monument", v3( 11.5, 0.04,  11.5), 0.0, 1.0, 504, &mut city_tris);
    let _ = reg.spawn_into("guild_tavern",   v3(-22.5, 0.0,  -11.0), 90.0, 1.0, 505, &mut city_tris);

    println!(
        "[Rust City] Built in {:.2}ms | tris={} (+{} OBJ tris) walkable={}m2 connected={}",
        t0.elapsed().as_secs_f64() * 1000.0,
        city_tris.len(), city_tris.len() - diag.triangle_count, diag.navmesh_walkable_m2, diag.navmesh_connected
    );

    let sun = sun_dir(-132.0, 32.0);

    // 1. Render High-Res City Showcase (1280x720) + 6-Pass Ref Sheet
    let t_city = Instant::now();
    let mut hi = Renderer::new(1280, 720, 1024);
    for (idx, a) in CITY_ANCHORS.iter().enumerate() {
        hi.render(&city_tris, a.eye, a.target, sun, a.focal_mm, v3(0.0, 0.0, 20.0), 95.0, idx == 0, false);
        write_png_rgb(&city_dir.join(a.name), hi.w, hi.h, &hi.rgb);
        if idx == 0 {
            let shaded = resize_rgb_bilinear(&hi.rgb, hi.w, hi.h, 480, 270);
            let depth = resize_rgb_bilinear(&hi.depth_vis_rgb(), hi.w, hi.h, 480, 270);
            let normal = resize_rgb_bilinear(&hi.normal_vis, hi.w, hi.h, 480, 270);
            let shadow = resize_rgb_bilinear(&hi.shadow_vis, hi.w, hi.h, 480, 270);
            let sem = resize_rgb_bilinear(&hi.semantic_vis, hi.w, hi.h, 480, 270);
            hi.render(&city_tris, a.eye, a.target, sun, a.focal_mm, v3(0.0, 0.0, 20.0), 95.0, false, true);
            let clay = resize_rgb_bilinear(&hi.rgb, hi.w, hi.h, 480, 270);
            let sheet = make_grid_2x3(&[&shaded, &clay, &depth, &normal, &shadow, &sem], 480, 270);
            write_png_rgb(&city_dir.join("city_multipass_sheet.png"), 480 * 3, 270 * 2, &sheet);
        }
    }
    println!("[Rust City] Rendered 3 views + 6-pass sheet in {:.2}ms", t_city.elapsed().as_secs_f64() * 1000.0);

    // 2. Render 30-Second Sword Duel (720 frames @ 24fps, 960x540) piped straight to FFmpeg
    let (fps, n_frames, w, h) = (24usize, 720usize, 960usize, 540usize);
    let mut vid = Renderer::new(w, h, 768);
    let video_path = out_dir.join("sword_duel_30s.mp4");
    let mut child = Command::new("ffmpeg")
        .args([
            "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", &format!("{w}x{h}"), "-pix_fmt", "rgb24", "-r", &fps.to_string(), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
            video_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped()).stderr(Stdio::null())
        .spawn().expect("spawn ffmpeg");
    let mut stdin = child.stdin.take().unwrap();

    // Reusable triangle buffer: static city + dynamic knights appended in-place (zero realloc)
    let mut scene_tris = Vec::with_capacity(city_tris.len() + 1400);
    scene_tris.extend_from_slice(&city_tris);
    let city_len = city_tris.len();
    let mut kb = MeshBuilder::with_capacity(1400);

    let mut min_foot_y = 999.0f32;
    let mut light_json = String::with_capacity(n_frames * 180);
    light_json.push_str("{\n  \"export_version\": \"1.0\", \"engine\": \"rust\", \"fps\": 24, \"resolution\": [960, 540], \"per_frame_lighting\": [\n");

    let t_vid = Instant::now();
    for f in 0..n_frames {
        let st = evaluate_duel_frame(f, fps);
        min_foot_y = min_foot_y
            .min(st.red.joints[J_LFOOT].y).min(st.red.joints[J_RFOOT].y)
            .min(st.blue.joints[J_LFOOT].y).min(st.blue.joints[J_RFOOT].y);

        kb.tris.clear();
        add_knight(&mut kb, &st.red.joints, st.red.sword_tip, st.red.shield_pos, st.red.shield_dir, [0.74,0.14,0.14], [0.78,0.80,0.84], 801);
        add_knight(&mut kb, &st.blue.joints, st.blue.sword_tip, st.blue.shield_pos, st.blue.shield_dir, [0.14,0.28,0.68], [0.80,0.78,0.72], 802);
        scene_tris.truncate(city_len);
        scene_tris.extend_from_slice(&kb.tris);

        let capture = f == 148;
        vid.render(&scene_tris, st.eye, st.target, sun, st.focal_mm, v3(0.0, 0.0, 4.0), 34.0, capture, false);
        let clash_2d = vid.project_point(st.clash_pt);
        draw_clash_sparks(&mut vid.rgb, w, h, clash_2d, st.clash_intensity, f);
        stdin.write_all(&vid.rgb).expect("pipe frame");

        let vmat = look_at(st.eye, st.target);
        let sc = vmat.mul_v3_dir(sun).norm();
        let comma = if f + 1 < n_frames { "," } else { "" };
        light_json.push_str(&format!(
            "    {{\"frame\": {}, \"cam_pos\": [{:.2},{:.2},{:.2}], \"sun_cam\": [{:.3},{:.3},{:.3}]}}{}\n",
            f, st.eye.x, st.eye.y, st.eye.z, sc.x, sc.y, sc.z, comma
        ));

        if capture {
            let mut dw = vec![0u8; w * h * 3];
            draw_dwpose(&mut dw, &vid, &st.red.joints, [255, 80, 80]);
            draw_dwpose(&mut dw, &vid, &st.blue.joints, [80, 170, 255]);
            let t0 = resize_rgb_bilinear(&vid.rgb, w, h, 480, 270);
            let t1 = resize_rgb_bilinear(&dw, w, h, 480, 270);
            let t2 = resize_rgb_bilinear(&vid.depth_vis_rgb(), w, h, 480, 270);
            let t3 = resize_rgb_bilinear(&vid.normal_vis, w, h, 480, 270);
            let t4 = resize_rgb_bilinear(&vid.shadow_vis, w, h, 480, 270);
            let t5 = resize_rgb_bilinear(&vid.semantic_vis, w, h, 480, 270);
            let sheet = make_grid_2x3(&[&t0, &t1, &t2, &t3, &t4, &t5], 480, 270);
            write_png_rgb(&out_dir.join("duel_multipass_frame.png"), 480 * 3, 270 * 2, &sheet);
        }
    }
    drop(stdin);
    let status = child.wait().expect("wait ffmpeg");
    let dt_vid = t_vid.elapsed().as_secs_f64();
    assert!(status.success(), "ffmpeg failed");
    assert!(min_foot_y >= -0.02, "grounding failed: {}", min_foot_y);

    light_json.push_str("  ]\n}\n");
    let _ = fs::write(out_dir.join("lighting_export.json"), light_json);
    println!(
        "[Rust Duel] Rendered {} frames (30.0s) in {:.2}s ({:.1} fps) | min_foot_y={:.3}m | Total={:.2}s",
        n_frames, dt_vid, n_frames as f64 / dt_vid, min_foot_y, t0.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_city_navmesh_and_render() {
        let (tris, diag) = build_medieval_city(42, Path::new("/tmp/test_world_rust"));
        assert!(diag.triangle_count > 8000);
        assert!(diag.navmesh_connected);
        let mut r = Renderer::new(320, 180, 256);
        r.render(&tris, v3(-40.0, 22.0, -45.0), v3(0.0, 8.0, 25.0), sun_dir(-132.0, 32.0), 32.0, v3(0.0, 0.0, 20.0), 95.0, true, false);
        assert!(r.depth.iter().any(|&d| d < 100.0));
    }
    #[test]
    fn test_duel_grounding_all_720_frames() {
        for f in 0..720 {
            let st = evaluate_duel_frame(f, 24);
            assert!(st.red.joints[J_LFOOT].y >= 0.0 && st.red.joints[J_RFOOT].y >= 0.0);
            assert!(st.blue.joints[J_LFOOT].y >= 0.0 && st.blue.joints[J_RFOOT].y >= 0.0);
        }
    }
    #[test]
    fn test_mcp_jsonrpc_roundtrip() {
        let mut srv = mcp::McpServer::new();
        let r0 = srv.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#).unwrap();
        assert!(r0.contains("animetion-rust-3d"));
        let r1 = srv.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
        assert!(r1.contains("set_character_pose"));
        let r2 = srv.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"build_medieval_city","arguments":{"seed":77,"world_dir":"/tmp/mcp_test_world"}}}"#).unwrap();
        assert!(r2.contains("navmesh_connected\\\":true"));
        let r3 = srv.handle_line(r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"set_character_pose","arguments":{"char_id":"hero_01","x":0.0,"z":0.0,"yaw_deg":45.0,"crouch":0.2}}}"#).unwrap();
        assert!(r3.contains("grounding_ok\\\":true"));
        let r4 = srv.handle_line(r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"render_observation","arguments":{"eye":[-4.0,2.2,-6.0],"target":[0.0,1.2,0.0],"out_path":"/tmp/mcp_test_obs.png","full_passes":true}}}"#).unwrap();
        assert!(r4.contains("chars_in_frame\\\":1"));
        let r5 = srv.handle_line(r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"generate_3d_asset","arguments":{"asset_id":"test_cart","class":"vehicle","bounds_m":[2.4,2.2,4.0]}}}"#).unwrap();
        assert!(r5.contains("test_cart"));
        let r6 = srv.handle_line(r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"spawn_asset","arguments":{"asset_id":"test_cart","x":-10.0,"y":0.0,"z":-8.0,"yaw_deg":15.0}}}"#).unwrap();
        assert!(r6.contains("added_triangles"));
    }
}
