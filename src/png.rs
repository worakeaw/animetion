//! Zero-dependency PNG encoder (stored DEFLATE) + 2D resize/grid helpers.
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

pub fn write_png_rgb(path: &Path, w: usize, h: usize, rgb: &[u8]) {
    if let Some(p) = path.parent() { let _ = fs::create_dir_all(p); }
    let mut raw = Vec::with_capacity(h * (w * 3 + 1));
    for y in 0..h {
        raw.push(0); // filter type None
        raw.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }
    // Zlib stream using uncompressed DEFLATE blocks (fast & zero deps)
    let mut z = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    z.extend_from_slice(&[0x78, 0x01]);
    let mut pos = 0;
    while pos < raw.len() {
        let chunk = (raw.len() - pos).min(65535);
        let last = if pos + chunk == raw.len() { 1u8 } else { 0u8 };
        z.push(last);
        let len = chunk as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw[pos..pos + chunk]);
        pos += chunk;
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(z.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(w as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(h as u32).to_be_bytes());
    ihdr[8] = 8; // 8-bit
    ihdr[9] = 2; // RGB
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &z);
    push_chunk(&mut png, b"IEND", &[]);
    File::create(path).expect("create png").write_all(&png).expect("write png");
}

pub fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let di = (y * dw + x) * 3;
            for c in 0..3 {
                let c00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let c10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let c01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let c11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let v = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy;
                dst[di + c] = v.clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

pub fn make_grid_2x3(tiles: &[&[u8]], tw: usize, th: usize) -> Vec<u8> {
    let (gw, gh) = (tw * 3, th * 2);
    let mut out = vec![0u8; gw * gh * 3];
    for (idx, tile) in tiles.iter().enumerate().take(6) {
        let (gx, gy) = ((idx % 3) * tw, (idx / 3) * th);
        for y in 0..th {
            let src = &tile[y * tw * 3..(y + 1) * tw * 3];
            let dst_off = ((gy + y) * gw + gx) * 3;
            out[dst_off..dst_off + tw * 3].copy_from_slice(src);
        }
    }
    out
}
