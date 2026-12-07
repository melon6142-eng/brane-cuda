// Pure Rust std-only Qwen4 -> .q4h (gfx1151 Wave32 native) weight quantizer & repacker.
// Converts BF16 dense/LM-head tensors into:
//   - FP8 E4M3FN (per-row f32 scale, 2x smaller than BF16)
//   - NVFP4 E2M1 (group-16 FP8 E4M3 scale + f32 tensor scale, 3.55x smaller than BF16!)
// Output format: 64-byte aligned single-file `.q4h` container for instant zero-copy loading.

#![allow(dead_code)]

use super::weights::{scan_safetensors_dir, TensorMeta};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const Q4H_MAGIC: &[u8; 8] = b"Q4H1GFX\0";

#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Exact f32 -> FP8 E4M3FN (max finite = 448.0, min subnormal = 2^-9)
#[inline]
pub fn f32_to_fp8_e4m3(x: f32) -> u8 {
    if x.is_nan() { return 0x7F; }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = x.abs().min(448.0);
    if a == 0.0 { return sign; }
    if a < 0.015625 {
        // subnormal: mant / 512.0, mant in 0..7
        let m = (a * 512.0).round().clamp(0.0, 7.0) as u8;
        return sign | m;
    }
    let bits = a.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32;
    let mant_f32 = bits & 0x7FFFFF;
    let mut e = exp_f32 - 127 + 7; // biased E4M3 exponent
    let mut m = ((mant_f32 + 0x080000) >> 20) as i32; // round to nearest 3-bit mantissa
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e >= 15 {
        // max finite E4M3FN is exp=15, mant=6 (448.0); 15/7 is NaN
        return sign | (15 << 3) | 6;
    }
    if e <= 0 {
        let sub = (a * 512.0).round().clamp(0.0, 7.0) as u8;
        return sign | sub;
    }
    sign | ((e as u8) << 3) | (m as u8)
}

#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 512.0)
    } else {
        sign * (1.0 + mant / 8.0) * 2f32.powi(exp as i32 - 7)
    }
}

/// Nearest E2M1 nibble (0..15) for value in [-6.0, 6.0]
#[inline]
pub fn f32_to_e2m1(x: f32) -> u8 {
    let sign = if x < 0.0 { 8u8 } else { 0u8 };
    let a = x.abs();
    // E2M1 magnitudes: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    // Midpoints:      0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    let m = if a < 0.25 { 0 }
        else if a < 0.75 { 1 }
        else if a < 1.25 { 2 }
        else if a < 1.75 { 3 }
        else if a < 2.5  { 4 }
        else if a < 3.5  { 5 }
        else if a < 5.0  { 6 }
        else { 7 };
    sign | m
}

#[inline]
pub fn e2m1_to_f32(nib: u8) -> f32 {
    const TAB: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = TAB[(nib & 7) as usize];
    if nib & 8 != 0 { -v } else { v }
}

/// Quantize a BF16 [N, K] matrix into per-row FP8 E4M3FN + [N] f32 row_scales.
/// Returns (fp8_bytes, row_scales, cosine_similarity).
pub fn quantize_bf16_to_fp8(bf16: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<f32>, f64) {
    assert_eq!(bf16.len(), n * k);
    let mut out = vec![0u8; n * k];
    let mut scales = vec![0.0f32; n];
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);

    for r in 0..n {
        let row = &bf16[r * k..(r + 1) * k];
        let mut amax = 0.0f32;
        for &h in row {
            let v = bf16_to_f32(h).abs();
            if v > amax { amax = v; }
        }
        let sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
        let inv = 1.0 / sc;
        scales[r] = sc;
        let dst = &mut out[r * k..(r + 1) * k];
        for c in 0..k {
            let orig = bf16_to_f32(row[c]);
            let q = f32_to_fp8_e4m3(orig * inv);
            dst[c] = q;
            let rec = fp8_e4m3_to_f32(q) * sc;
            dot += (orig as f64) * (rec as f64);
            na += (orig as f64) * (orig as f64);
            nb += (rec as f64) * (rec as f64);
        }
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 1.0 };
    (out, scales, cos)
}

/// Quantize a BF16 [N, K] matrix (K % 16 == 0) into NVFP4:
/// packed [N, K/2] u8 + scales [N, K/16] FP8 E4M3 + tensor_scale f32.
/// Returns (packed, scales, tensor_scale, cosine_similarity).
pub fn quantize_bf16_to_nvfp4(bf16: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<u8>, f32, f64) {
    assert_eq!(bf16.len(), n * k);
    assert_eq!(k % 16, 0);
    let mut global_amax = 0.0f32;
    for &h in bf16 {
        let v = bf16_to_f32(h).abs();
        if v > global_amax { global_amax = v; }
    }
    // tensor_scale maps max block scale (global_amax / 6.0) into FP8 E4M3 range (<= 448.0)
    let ts = if global_amax > 0.0 { global_amax / (6.0 * 448.0) } else { 1.0 };
    let inv_ts = 1.0 / ts;

    let mut packed = vec![0u8; n * (k / 2)];
    let mut scales = vec![0u8; n * (k / 16)];
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);

    for r in 0..n {
        let row = &bf16[r * k..(r + 1) * k];
        for blk in 0..(k / 16) {
            let base = blk * 16;
            let mut bmax = 0.0f32;
            for j in 0..16 {
                let v = bf16_to_f32(row[base + j]).abs();
                if v > bmax { bmax = v; }
            }
            let bs_raw = (bmax / 6.0) * inv_ts;
            let bs_fp8 = f32_to_fp8_e4m3(bs_raw);
            let bs_rec = fp8_e4m3_to_f32(bs_fp8) * ts;
            let inv_bs = if bs_rec > 0.0 { 1.0 / bs_rec } else { 0.0 };
            scales[r * (k / 16) + blk] = bs_fp8;

            let p_base = r * (k / 2) + blk * 8;
            for pair in 0..8 {
                let v0 = bf16_to_f32(row[base + pair * 2]);
                let v1 = bf16_to_f32(row[base + pair * 2 + 1]);
                let q0 = f32_to_e2m1(v0 * inv_bs);
                let q1 = f32_to_e2m1(v1 * inv_bs);
                packed[p_base + pair] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                let r0 = e2m1_to_f32(q0) * bs_rec;
                let r1 = e2m1_to_f32(q1) * bs_rec;
                dot += (v0 as f64) * (r0 as f64) + (v1 as f64) * (r1 as f64);
                na += (v0 as f64) * (v0 as f64) + (v1 as f64) * (v1 as f64);
                nb += (r0 as f64) * (r0 as f64) + (r1 as f64) * (r1 as f64);
            }
        }
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 1.0 };
    (packed, scales, ts, cos)
}

/// Read a BF16 tensor from safetensors into Vec<u16>
pub fn read_bf16_vec(meta: &TensorMeta) -> Result<Vec<u16>, String> {
    assert_eq!(meta.dtype, "BF16");
    let mut raw = vec![0u8; meta.byte_len];
    let mut f = File::open(&meta.file).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(meta.data_offset)).map_err(|e| e.to_string())?;
    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        out.push(u16::from_le_bytes([c[0], c[1]]));
    }
    Ok(out)
}

/// Write a `.q4h` aligned binary pack (header + tensor index JSON + 64-byte aligned blobs)
pub fn write_q4h_pack(out_path: &Path, blobs: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Result<u64, String> {
    let mut entries_json = String::from("{");
    let mut cur_off = 0u64;
    for (i, (name, dtype, shape, data)) in blobs.iter().enumerate() {
        let aligned_len = ((data.len() as u64) + 63) & !63;
        if i > 0 { entries_json.push(','); }
        let shape_str = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        entries_json.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"off\":{cur_off},\"len\":{}}}",
            data.len()
        ));
        cur_off += aligned_len;
    }
    entries_json.push('}');
    let hdr_bytes = entries_json.as_bytes();
    let hdr_padded = (hdr_bytes.len() + 63) & !63;

    let f = File::create(out_path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    w.write_all(Q4H_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(hdr_padded as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&[0u8; 40]).map_err(|e| e.to_string())?; // pad header prefix to 64 bytes
    w.write_all(hdr_bytes).map_err(|e| e.to_string())?;
    if hdr_padded > hdr_bytes.len() {
        w.write_all(&vec![b' '; hdr_padded - hdr_bytes.len()]).map_err(|e| e.to_string())?;
    }
    let zeros = [0u8; 64];
    for (_, _, _, data) in blobs {
        w.write_all(data).map_err(|e| e.to_string())?;
        let pad = ((data.len() + 63) & !63) - data.len();
        if pad > 0 { w.write_all(&zeros[..pad]).map_err(|e| e.to_string())?; }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(64 + hdr_padded as u64 + cur_off)
}

pub fn test_quantize_dir(dir: &Path) -> Result<(), String> {
    let map = scan_safetensors_dir(dir)?;
    for (name, meta) in map.iter().filter(|(_, m)| m.dtype == "BF16" && m.shape.len() == 2 && m.shape[1] % 16 == 0).take(3) {
        let bf16 = read_bf16_vec(meta)?;
        let (n, k) = (meta.shape[0], meta.shape[1]);
        let (_, _, cos_fp8) = quantize_bf16_to_fp8(&bf16, n, k);
        let (_, _, _, cos_nv4) = quantize_bf16_to_nvfp4(&bf16, n, k);
        println!(
            "[qwen4-pack] {} [{}, {}]: BF16->FP8 cos={:.6} (2.0x smaller) | BF16->NVFP4 cos={:.6} (3.56x smaller)",
            name, n, k, cos_fp8, cos_nv4
        );
    }
    Ok(())
}
