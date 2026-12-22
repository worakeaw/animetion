# Animetion — AI-Native Rust 3D Engine & Multi-Pass Reference Pipeline

Headless **Pure-Rust (Zero-Dependency)** 3D Engine + Multi-Pass Renderer + Class-Based `.obj` Asset Registry + **Hunyuan3D-Omni** Bridge + **MCP stdio Server** สำหรับสร้างฉากเมืองยุคกลาง, แอนิเมชันตัวละคร `humanoid_v1`, และเรนเดอร์ Conditioning Passes ส่งต่อให้โมเดล Gen ภาพ/วิดีโอ หรือใช้สร้างชุดข้อมูล SFT/DPO

---

## จุดเด่นของสถาปัตยกรรม
- **Pure Rust, Zero External Crates**: คอมไพล์แบบ `--release` ใน ~2 วินาที ไม่ต้องลง Blender หรือไลบรารี C++/OpenGL ที่พังง่ายข้าม OS
- **Multi-Threaded Multi-Pass Rasterizer (`src/raster.rs`)**: เรนเดอร์แบบ Horizontal-Band Parallel (`std::thread::scope`, zero-lock) รองรับ Shadow Map 4-tap PCF + **Shaded/Clay RGB, Linear Depth, Camera-Space Normal, Shadow Mask, Semantic Mask, DWPose 2D Skeleton** (>100 FPS @ 960×540 บน Apple M3)
- **Procedural Medieval City + NavMesh (`src/world.rs`, `src/geom.rs`)**: สร้างเมืองยุคกลาง (ปราสาทบนเนิน, กำแพงใบเสมา, ลานประลอง, ย่านบ้าน, แม่น้ำ+สะพาน) พร้อม C-Space NavMesh BFS Diagnostics ใน <1 ms
- **Humanoid_v1 2-Bone IK & Sword Duel (`src/motion.rs`)**: โครงกระดูก 19 ข้อต่อพร้อม Analytical 2-Bone IK, ตรวจ Grounding อัตโนมัติ, ท่าฟันดาบ 30 วินาที (720 เฟรม @ 24fps) และ Director Camera 6 มุมตัด
- **Class-Based `.obj` Asset Registry & Hunyuan3D-Omni Bridge (`src/assets.rs`)**:
  - โหลด `.obj` (ทั้งโมเดล Ref ที่ผู้ใช้เตรียมมาเอง และโมเดลจาก Hunyuan3D-Omni) พร้อม Normalize สเกลเป็นเมตรและแท็ก `semantic_class` (`house`, `shop`, `vehicle`, `prop`, `character`, `weapon`)
  - ส่งออก Control Signals สำหรับ Hunyuan3D-Omni (`bbox.json`, `pointcloud.ply`, `pose.json`) จากฉาก Rust โดยตรง
- **Built-in MCP stdio Server (`src/mcp.rs`)**: พูด JSON-RPC 2.0 ผ่าน `--mcp` ให้ Antigravity Agent หรือ Python Orchestrator คุมฉากและอัด `mcp_trajectory.jsonl` ได้ทันที

---

## โครงสร้างโปรเจกต์
```text
animetion/
├── Cargo.toml                 # Zero-dependency Rust crate (opt-level=3, LTO)
├── .agents/mcp_config.json    # Config สำหรับเชื่อม MCP เข้า Antigravity
├── assets/
│   ├── catalog.json           # ดัชนี Asset ที่ลงทะเบียนไว้พร้อมขนาด (เมตร) และ Class
│   └── meshes/                # ไฟล์ .obj (โมเดล Ref หรือผลลัพธ์จาก Hunyuan3D-Omni)
└── src/
    ├── main.rs                # CLI: Demo (City + 30s Duel MP4), `--mcp` server, Unit Tests
    ├── math.rs                # Vec3, Mat4, look_at, perspective, ortho, sun_dir
    ├── raster.rs              # Multi-threaded Shadow Map + Multi-Pass G-Buffer Rasterizer
    ├── png.rs                 # Zero-dependency PNG encoder + Bilinear resize + 2x3 grid
    ├── geom.rs                # Medieval Modular Kit + Articulated Knight Mesh Builder
    ├── world.rs               # Medieval Capital City Builder + C-Space NavMesh BFS
    ├── motion.rs              # humanoid_v1 2-Bone IK, 30s Sword Duel, Director Cuts, DWPose
    ├── assets.rs              # .obj Loader/Writer, AssetRegistry, Hunyuan3D-Omni Bridge
    └── mcp.rs                 # JSON-RPC 2.0 Parser + MCP stdio Server (9 Tools)
```

---

## วิธีติดตั้งและรันต่อบน Windows (NVIDIA CUDA)

### 1. ติดตั้งเครื่องมือพื้นฐาน
- **Rust**: ติดตั้งผ่าน [rustup.rs](https://rustup.rs/) (ต้องมี Visual Studio C++ Build Tools)
- **FFmpeg** (สำหรับเข้ารหัสวิดีโอ MP4):
  ```powershell
  winget install Gyan.FFmpeg
  ```
  *(ปิดแล้วเปิด Terminal ใหม่เพื่อให้ `ffmpeg` อยู่ใน PATH)*

### 2. คอมไพล์, รัน Test และรัน Demo (เมือง + คลิปฟันดาบ 30 วิ)
```powershell
git clone <YOUR_GITHUB_REPO_URL>
cd animetion

# รัน Unit Tests ทั้งหมด (NavMesh, Grounding 720 เฟรม, MCP JSON-RPC + OBJ Pipeline)
cargo test --release

# รัน Demo สร้างเมืองยุคกลาง + ส่งออก Omni Controls + เรนเดอร์ภาพเมืองและคลิปฟันดาบ 30 วินาที
cargo run --release
```
ผลลัพธ์จะถูกสร้างในโฟลเดอร์ `exports/`:
- `exports/city/city_vista.png`, `city_street.png`, `city_aerial.png`, `city_multipass_sheet.png`
- `exports/sword_duel_30s.mp4` (960×540, 24fps, 30 วินาที)
- `exports/duel_multipass_frame.png` (6-Pass Ref + DWPose)
- `exports/lighting_export.json` & `exports/omni_controls/` (`*.ply`, `*_bbox.json`, `*_pose.json`)

### 3. เชื่อมต่อ Hunyuan3D-Omni บน Windows (NVIDIA GPU)
1. Clone และติดตั้ง [Tencent-Hunyuan/Hunyuan3D-Omni](https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni.git) (แนะนำ CUDA 12.4, VRAM >= 10–24 GB):
   ```powershell
   git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni.git
   cd Hunyuan3D-Omni
   pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```
2. ตั้ง Environment Variable ให้ Rust Engine เรียกใช้โดยตรง (เลือกอย่างใดอย่างหนึ่ง):
   - **รัน Local CUDA**: `$env:HUNYUAN3D_OMNI_DIR="C:\path\to\Hunyuan3D-Omni"`
   - **รัน Remote HTTP Worker**: `$env:HUNYUAN3D_OMNI_URL="http://127.0.0.1:9000/generate"`
   *(หากไม่ได้ตั้งค่า ระบบจะใช้โหมด `procedural_obj_fallback` อัตโนมัติเพื่อทดสอบท่อ `.obj` ได้ทุกเครื่อง)*

### 4. ตั้งค่า MCP Server ใน Antigravity บน Windows
แก้พาธใน `.agents/mcp_config.json` ให้ชี้ไปที่ `.exe` ของ Windows:
```json
{
  "mcpServers": {
    "animetion-rust-3d": {
      "command": "C:\\path\\to\\animetion\\target\\release\\animetion-engine.exe",
      "args": ["--mcp"],
      "cwd": "C:\\path\\to\\animetion"
    }
  }
}
```

---

## รายการ MCP Tools ที่พร้อมใช้งาน (`--mcp`)
| Tool | หน้าที่ |
|---|---|
| `build_medieval_city` | สร้าง/สุ่มเมืองยุคกลาง + ตรวจ C-Space NavMesh BFS |
| `set_global_lighting` | ปรับมุมแสงอาทิตย์ (`azimuth_deg`, `elevation_deg`) |
| `set_character_pose` | เสก/จัดท่าอัศวิน `humanoid_v1` ด้วย 2-Bone IK + ตรวจ Grounding |
| `export_omni_control` | ส่งออก `bbox.json`, `pointcloud.ply`, หรือ `pose.json` สำหรับ Hunyuan3D-Omni |
| `generate_3d_asset` | สั่ง Hunyuan3D-Omni สร้าง `.obj` ตาม Control Signal แล้วลงทะเบียนเข้าคลังตาม Class |
| `register_ref_asset` | นำไฟล์ `.obj` โมเดล Ref (บ้าน/รถ/ร้านค้า/พร็อพ) เข้าคลังพร้อมจัดสเกลเป็นเมตร |
| `spawn_asset` | วางโมเดล `.obj` จากคลังลงฉากเมืองตามพิกัด `(x, y, z, yaw_deg, scale)` |
| `render_observation` | เรนเดอร์ภาพ RGB หรือตาราง 6-Pass Ref + DWPose PNG พร้อมคืนค่า `sun_cam` และ `chars_in_frame` |
| `get_scene_diagnostics` | คืนจำนวนสามเหลี่ยม, สถานะ NavMesh, จำนวนตัวละคร, Asset ในคลัง และจำนวน Step |

---

## แผนงานต่อสำหรับคนที่จะมาทำต่อ (Roadmap)
1. **เชื่อม Hunyuan3D-Omni CUDA จริงบน Windows**: ทดสอบ `generate_3d_asset` กับ `inference.py` จริง เพื่ออัปเกรด Blockout บ้าน/ร้านค้า/รถม้า/ตัวละครให้เป็น High-Detail Mesh และปรับ CLI argument ใน `src/assets.rs` (`invoke_hunyuan3d_omni`) ให้ตรงกับ Flag อินพุต/เอาต์พุตของ repo เวอร์ชันล่าสุด
2. **นำเข้าคลังโมเดล 3D Ref**: ใช้ `register_ref_asset` ลงทะเบียนโมเดล `.obj` แยกตาม Class (`house`, `shop`, `vehicle`, `prop`) และเพิ่มการอ่านสี/Texture (`.mtl` / UV) ใน `src/assets.rs`
3. **Motion Dataset Pipeline (Video → `humanoid_v1`)**: ต่อ GVHMR / WHAM (สำหรับคลิปคนจริง/โมเดล 3D) และ DWPose + MotionBERT (สำหรับคลิปอนิเมะ) เพื่อ Retarget เข้า `humanoid_v1` แล้วเรนเดอร์ตรวจ Reprojection ใน Rust Engine
4. **SFT / DPO Data Factory**: ใช้ Antigravity Orchestrator เรียก Builder / Action / Director ผ่าน `--mcp` และคัดกรอง `mcp_trajectory.jsonl` ด้วย Physics Diagnostics + VLM Critic
