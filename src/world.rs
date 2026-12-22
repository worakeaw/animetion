//! Procedural Medieval Capital City Builder + C-Space NavMesh BFS Diagnostics.
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use crate::geom::*;
use crate::math::{v3, Vec3};
use crate::raster::Tri;

const ROOF_PAL: [[f32; 3]; 4] = [[0.62,0.24,0.18], [0.52,0.22,0.17], [0.34,0.36,0.42], [0.58,0.34,0.20]];
const WALL_PAL: [[f32; 3]; 4] = [[0.82,0.77,0.67], [0.76,0.71,0.62], [0.79,0.72,0.58], [0.72,0.68,0.63]];
const CANOPY_PAL: [[f32; 3]; 4] = [[0.74,0.18,0.18], [0.18,0.34,0.62], [0.78,0.58,0.16], [0.20,0.48,0.26]];

pub struct CityDiagnostics {
    pub triangle_count: usize,
    pub navmesh_walkable_m2: usize,
    pub navmesh_connected: bool,
}

pub struct CameraAnchor {
    pub name: &'static str,
    pub eye: Vec3,
    pub target: Vec3,
    pub focal_mm: f32,
}

pub const CITY_ANCHORS: [CameraAnchor; 3] = [
    CameraAnchor { name: "city_vista.png",  eye: v3(-46.0, 26.0, -52.0), target: v3(0.0, 8.0, 28.0),  focal_mm: 32.0 },
    CameraAnchor { name: "city_street.png", eye: v3(-11.5, 3.2, -19.0),  target: v3(1.5, 9.5, 58.0),  focal_mm: 28.0 },
    CameraAnchor { name: "city_aerial.png", eye: v3(0.0, 128.0, -18.0),  target: v3(0.0, 0.0, 16.0),  focal_mm: 30.0 },
];

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 33) as f32) / ((1u64 << 31) as f32)
}

pub fn build_medieval_city(seed: u64, world_dir: &Path) -> (Vec<Tri>, CityDiagnostics) {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut mb = MeshBuilder::with_capacity(9500);
    let mut obstacles: Vec<(f32, f32, f32, f32)> = Vec::new();
    let mut inst = 10u16;
    let mut nid = || { inst = inst.wrapping_add(1); inst };

    // 1. Subdivided terrain, cobblestone plaza, avenues & southern river
    mb.add_tiled_plane(0.0, -0.02, 10.0, 190.0, 190.0, 14, 14, [0.34, 0.45, 0.25], SEM_GROUND, nid(), 0.03);
    mb.add_tiled_plane(0.0,  0.03,  4.0,  54.0,  56.0, 18, 18, [0.58, 0.55, 0.50], SEM_ROAD,   nid(), 0.04);
    mb.add_tiled_plane(0.0,  0.04,-24.0,  12.0,  48.0,  4, 14, [0.55, 0.52, 0.47], SEM_ROAD,   nid(), 0.03);
    mb.add_tiled_plane(0.0,  0.04, 36.0,  14.0,  24.0,  4,  8, [0.55, 0.52, 0.47], SEM_ROAD,   nid(), 0.03);
    mb.add_tiled_plane(0.0, 0.025,  2.0, 128.0,   9.0, 24,  3, [0.54, 0.51, 0.46], SEM_ROAD,   nid(), 0.03);
    mb.add_tiled_plane(0.0,  0.08,-40.0, 185.0,  12.0, 20,  2, [0.18, 0.42, 0.62], SEM_WATER,  nid(), 0.03);
    mb.add_box(v3(0.0, 0.6, -40.0), v3(11.0, 1.1, 15.0), [0.58, 0.56, 0.52], SEM_ROAD, nid(), 0.0);
    for sx in [-5.2f32, 5.2] {
        mb.add_box(v3(sx, 1.55, -40.0), v3(0.65, 0.9, 15.0), [0.64, 0.62, 0.58], SEM_WALL, nid(), 0.0);
    }

    // 2. Elevated Castle Terrace + Grand Keep (North Vista)
    let hy = 4.0f32;
    mb.add_box(v3(0.0, hy * 0.5, 68.0), v3(68.0, hy, 44.0), [0.48, 0.47, 0.44], SEM_WALL, nid(), 0.0);
    for s in 0..8 {
        let sy = (s as f32 + 0.5) * (hy / 8.0);
        mb.add_box(v3(0.0, sy * 0.5, 38.0 + s as f32 * 1.1), v3(13.0, sy, 1.25), [0.60, 0.58, 0.54], SEM_ROAD, nid(), 0.0);
    }
    let slate = [0.24, 0.28, 0.36];
    add_curtain_wall(&mut mb, -32.0, 48.0, -6.0, 48.0, hy, 9.5, 2.2, nid());
    add_curtain_wall(&mut mb,   6.0, 48.0, 32.0, 48.0, hy, 9.5, 2.2, nid());
    add_curtain_wall(&mut mb, -32.0, 48.0,-32.0, 86.0, hy, 9.5, 2.2, nid());
    add_curtain_wall(&mut mb,  32.0, 48.0, 32.0, 86.0, hy, 9.5, 2.2, nid());
    add_curtain_wall(&mut mb, -32.0, 86.0, 32.0, 86.0, hy,10.5, 2.4, nid());
    add_castle_tower(&mut mb, -6.5, hy, 48.0, 3.6, 15.0, nid(), slate);
    add_castle_tower(&mut mb,  6.5, hy, 48.0, 3.6, 15.0, nid(), slate);
    mb.add_box(v3(0.0, hy + 7.5, 48.0), v3(9.0, 4.5, 3.2), [0.58, 0.56, 0.52], SEM_WALL, nid(), 0.0);
    mb.add_box(v3(0.0, hy + 2.7, 48.0), v3(5.5, 5.4, 0.5), [0.24, 0.16, 0.10], SEM_DOOR, nid(), 0.0);
    for (tx, tz) in [(-32.0,48.0),(32.0,48.0),(-32.0,86.0),(32.0,86.0)] {
        add_castle_tower(&mut mb, tx, hy, tz, 4.4, 17.5, nid(), slate);
    }
    mb.add_box(v3(0.0, hy + 10.0, 68.0), v3(22.0, 20.0, 18.0), [0.64, 0.62, 0.58], SEM_TOWER, nid(), 0.0);
    mb.add_pitched_roof(v3(0.0, hy + 20.0, 68.0), 23.2, 8.5, 19.2, slate, SEM_ROOF, nid(), 0.0);
    for (kx, kz) in [(-11.0,59.0),(11.0,59.0),(-11.0,77.0),(11.0,77.0)] {
        add_castle_tower(&mut mb, kx, hy, kz, 3.2, 24.5, nid(), [0.20, 0.24, 0.34]);
    }
    add_castle_tower(&mut mb, 0.0, hy + 20.0, 68.0, 3.0, 11.0, nid(), [0.62, 0.22, 0.18]);

    // 3. Outer Curtain Walls & Gatehouse
    add_curtain_wall(&mut mb, -66.0, -30.0, -8.0, -30.0, 0.0, 8.5, 2.2, nid());
    add_curtain_wall(&mut mb,   8.0, -30.0, 66.0, -30.0, 0.0, 8.5, 2.2, nid());
    add_curtain_wall(&mut mb, -66.0, -30.0,-66.0,  56.0, 0.0, 8.5, 2.2, nid());
    add_curtain_wall(&mut mb,  66.0, -30.0, 66.0,  56.0, 0.0, 8.5, 2.2, nid());
    for (tx, tz) in [(-66.0,-30.0),(66.0,-30.0),(-66.0,56.0),(66.0,56.0),(-8.5,-30.0),(8.5,-30.0)] {
        add_castle_tower(&mut mb, tx, 0.0, tz, 3.8, 13.5, nid(), slate);
    }
    mb.add_box(v3(0.0, 7.2, -30.0), v3(11.0, 3.4, 3.0), [0.58, 0.56, 0.52], SEM_WALL, nid(), 0.0);

    // 4. Market Square Set Dressing (keep center r=10m clear for sword duel)
    add_fountain(&mut mb, 0.0, 0.05, 19.0, nid());
    obstacles.push((-3.5, 15.5, 3.5, 22.5));
    for (i, mz) in [-12.0f32, -4.0, 10.0, 18.0].iter().enumerate() {
        add_market_stall(&mut mb, -18.5, 0.05, *mz,  90.0, CANOPY_PAL[i % 4], nid());
        add_market_stall(&mut mb,  18.5, 0.05, *mz, -90.0, CANOPY_PAL[(i + 2) % 4], nid());
        obstacles.push((-20.5, mz - 1.8, -16.5, mz + 1.8));
        obstacles.push(( 16.5, mz - 1.8,  20.5, mz + 1.8));
    }
    for bx in [-8.5f32, 8.5] {
        for bz in [14.0f32, 26.0] {
            mb.add_box(v3(bx, 3.0, bz), v3(0.18, 6.0, 0.18), [0.35, 0.24, 0.15], SEM_PROP, nid(), 0.0);
            let col = if bx < 0.0 { [0.72, 0.16, 0.16] } else { [0.16, 0.30, 0.62] };
            mb.add_box(v3(bx, 4.4, bz + 0.18), v3(0.95, 2.4, 0.06), col, SEM_PROP, nid(), 0.0);
        }
    }

    // 5. Half-Timbered Medieval Districts
    let houses: [(f32,f32,f32,f32,f32,f32); 26] = [
        (-30.0,-18.0,9.0,8.5,8.0,90.0), (-30.0,-6.0,8.0,10.5,9.0,90.0), (-30.0,14.0,10.0,9.0,8.0,90.0), (-30.0,26.0,9.0,11.5,9.0,90.0),
        (-45.0,-20.0,10.0,7.5,9.0,0.0), (-45.0,-7.0,9.0,9.5,8.0,90.0),  (-45.0,13.0,10.0,8.0,9.0,0.0),  (-45.0,27.0,9.0,10.0,9.0,90.0),
        (-56.0,-16.0,8.0,7.0,9.0,90.0), (-56.0,16.0,9.0,8.5,8.0,90.0),  (-20.0,-21.0,8.0,8.0,7.0,0.0),
        ( 30.0,-18.0,9.0,9.5,8.0,-90.0),( 30.0,-6.0,8.0,8.0,9.0,-90.0), ( 30.0,14.0,10.0,11.0,8.0,-90.0),(30.0,26.0,9.0,9.0,9.0,-90.0),
        ( 45.0,-20.0,10.0,8.5,9.0,0.0), ( 45.0,-7.0,9.0,7.5,8.0,-90.0), ( 45.0,13.0,10.0,9.5,9.0,0.0),  ( 45.0,27.0,9.0,8.5,9.0,-90.0),
        ( 56.0,-16.0,8.0,8.0,9.0,-90.0),( 56.0,16.0,9.0,7.5,8.0,-90.0), ( 20.0,-21.0,8.0,9.0,7.0,0.0),
        (-22.0, 36.0,9.0,10.5,8.0,90.0),( 22.0,36.0,9.0,10.5,8.0,-90.0),(-38.0,40.0,10.0,9.0,9.0,0.0),  ( 38.0,40.0,10.0,9.0,9.0,0.0),
    ];
    for (hx, hz, hw, hh, hd, yaw) in houses {
        let rc = ROOF_PAL[(lcg(&mut rng) * 4.0) as usize % 4];
        let wc = WALL_PAL[(lcg(&mut rng) * 4.0) as usize % 4];
        let dh = -0.8 + lcg(&mut rng) * 2.0;
        add_medieval_house(&mut mb, hx, 0.0, hz, hw, hh + dh, hd, yaw, rc, wc, nid());
        obstacles.push((hx - hw * 0.55, hz - hd * 0.55, hx + hw * 0.55, hz + hd * 0.55));
    }

    // 6. Trees
    let trees = [
        (-52.0,46.0),(-46.0,52.0),(-58.0,36.0),(52.0,46.0),(46.0,52.0),(58.0,36.0),
        (-28.0,-48.0),(-16.0,-49.0),(16.0,-49.0),(28.0,-48.0),(-48.0,-48.0),(48.0,-48.0),
        (-14.0,24.0),(14.0,24.0),(-58.0,-4.0),(58.0,-4.0),
    ];
    for (tx, tz) in trees {
        add_tree(&mut mb, tx, 0.0, tz, 0.95 + lcg(&mut rng) * 0.4, nid());
    }

    // 7. C-Space NavMesh Grid & BFS Portal Connectivity Check
    let (gx0, gz0, gw, gd) = (-30isize, -35isize, 61usize, 74usize);
    let mut nav = vec![1u8; gw * gd];
    for &(ox0, oz0, ox1, oz1) in &obstacles {
        let (ix0, ix1) = ((ox0 - 0.6).floor() as isize - gx0, (ox1 + 0.6).ceil() as isize - gx0);
        let (iz0, iz1) = ((oz0 - 0.6).floor() as isize - gz0, (oz1 + 0.6).ceil() as isize - gz0);
        if ix1 < 0 || ix0 >= gw as isize || iz1 < 0 || iz0 >= gd as isize { continue; }
        for ix in ix0.max(0)..=ix1.min(gw as isize - 1) {
            for iz in iz0.max(0)..=iz1.min(gd as isize - 1) {
                nav[ix as usize * gd + iz as usize] = 0;
            }
        }
    }
    let sx = (0 - gx0) as usize;
    let sz = (0 - gz0) as usize;
    let mut vis = vec![false; gw * gd];
    let mut q = VecDeque::new();
    if nav[sx * gd + sz] == 1 { vis[sx * gd + sz] = true; q.push_back((sx, sz)); }
    while let Some((cx, cz)) = q.pop_front() {
        for (dx, dz) in [(1isize,0),(-1,0),(0,1),(0,-1)] {
            let (nx, nz) = (cx as isize + dx, cz as isize + dz);
            if nx >= 0 && nx < gw as isize && nz >= 0 && nz < gd as isize {
                let idx = nx as usize * gd + nz as usize;
                if nav[idx] == 1 && !vis[idx] { vis[idx] = true; q.push_back((nx as usize, nz as usize)); }
            }
        }
    }
    let goals = [(0isize,-32), (0,35), (-12,0), (12,0)];
    let nav_ok = goals.iter().all(|&(x, z)| vis[(x - gx0) as usize * gd + (z - gz0) as usize]);
    let walkable: usize = nav.iter().map(|&v| v as usize).sum();

    let diag = CityDiagnostics { triangle_count: mb.tris.len(), navmesh_walkable_m2: walkable, navmesh_connected: nav_ok };
    let _ = fs::create_dir_all(world_dir);
    let _ = fs::write(
        world_dir.join("world_graph.json"),
        format!(
            "{{\n  \"schema_version\": \"1.0\",\n  \"world_id\": \"kingdom_capital_medieval\",\n  \"engine\": \"rust\",\n  \"seed\": {},\n  \"diagnostics\": {{ \"triangle_count\": {}, \"navmesh_walkable_area_m2\": {}, \"navmesh_all_portals_connected\": {} }}\n}}\n",
            seed, diag.triangle_count, diag.navmesh_walkable_m2, diag.navmesh_connected
        ),
    );
    (mb.tris, diag)
}
