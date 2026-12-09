// Pure Rust std-only Layer 1 PLE (Per-Layer Embedding) for Qwen4-35B-A3B on AMD ROCm.
// Streams 16x128B FP8_E4M3 n-gram rows on-demand from the safetensors directory (zero 19 GB RAM copy!).

use super::engine::{launch_bf16_gemv, Kernels, HC_DIM, HIDDEN};
use super::fast_ops::{launch_mat_gemv_m4, launch_mat_gemv_m8, FastKernels};
use super::engine::MatWeight;
use super::weights::{scan_safetensors_dir, TensorMeta};
use super::{GpuBuf, HipFunction, HipModule, HipStream, UnifiedBuf};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const EOS_PLE: i64 = 248044;

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = ((b >> 3) & 0x0F) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        let v = (mant as f32) * (1.0 / 512.0);
        if sign != 0 { -v } else { v }
    } else {
        f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
    }
}

fn compute_ple_ids(
    token_id: i64,
    prev_tokens: [i64; 2],
    multipliers: [i64; 3],
    sizes: [i64; 16],
    offsets: [i64; 16],
) -> [i64; 16] {
    let mut ids = [0i64; 16];
    for h in 0..16 {
        let ngram_order = h / 8 + 2;
        let mut term = token_id.wrapping_mul(multipliers[0]);
        let cand1 = prev_tokens[1];
        if ngram_order > 1 {
            term ^= cand1.wrapping_mul(multipliers[1]);
        }
        let cand2 = if cand1 == EOS_PLE { EOS_PLE } else { prev_tokens[0] };
        if ngram_order > 2 {
            term ^= cand2.wrapping_mul(multipliers[2]);
        }
        let size = sizes[h];
        let rem = ((term % size) + size) % size;
        ids[h] = rem + offsets[h];
    }
    ids
}

fn read_bytes(meta: &TensorMeta, open: &mut HashMap<PathBuf, File>) -> Result<Vec<u8>, String> {
    let f = if let Some(f) = open.get_mut(&meta.file) {
        f
    } else {
        let f = File::open(&meta.file).map_err(|e| format!("open {}: {e}", meta.file.display()))?;
        open.insert(meta.file.clone(), f);
        open.get_mut(&meta.file).unwrap()
    };
    f.seek(SeekFrom::Start(meta.data_offset)).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; meta.byte_len];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn load_f32_buf(map: &HashMap<String, TensorMeta>, open: &mut HashMap<PathBuf, File>, key: &str) -> Result<UnifiedBuf<f32>, String> {
    let m = map.get(key).ok_or_else(|| format!("missing PLE tensor {key}"))?;
    let raw = read_bytes(m, open)?;
    let n = if m.dtype == "F32" { raw.len() / 4 } else { raw.len() / 2 };
    let mut buf = UnifiedBuf::<f32>::alloc(n);
    let dst = buf.as_mut_slice();
    if m.dtype == "F32" {
        for i in 0..n {
            dst[i] = f32::from_le_bytes([raw[i*4], raw[i*4+1], raw[i*4+2], raw[i*4+3]]);
        }
    } else {
        for i in 0..n {
            let h = u16::from_le_bytes([raw[i*2], raw[i*2+1]]);
            dst[i] = f32::from_bits((h as u32) << 16);
        }
    }
    Ok(buf)
}

fn load_bf16_buf(map: &HashMap<String, TensorMeta>, open: &mut HashMap<PathBuf, File>, key: &str) -> Result<UnifiedBuf<u16>, String> {
    let m = map.get(key).ok_or_else(|| format!("missing PLE tensor {key}"))?;
    let raw = read_bytes(m, open)?;
    let n = raw.len() / 2;
    let mut buf = UnifiedBuf::<u16>::alloc(n);
    let dst = buf.as_mut_slice();
    for i in 0..n {
        dst[i] = u16::from_le_bytes([raw[i*2], raw[i*2+1]]);
    }
    Ok(buf)
}

pub struct PleKernels {
    pub hc_combine_only: HipFunction,
    pub ple_gate: HipFunction,
    pub ple_conv_seq: HipFunction,
    pub ple_add: HipFunction,
}

impl PleKernels {
    pub fn load(m: &HipModule) -> Self {
        Self {
            hc_combine_only: m.get_fn("hc_combine_only_f32"),
            ple_gate: m.get_fn("ple_gate_f32"),
            ple_conv_seq: m.get_fn("ple_conv_seq_f32"),
            ple_add: m.get_fn("ple_add_f32"),
        }
    }
}

pub struct PleLayer1 {
    pub pk: PleKernels,
    pub multipliers: [i64; 3],
    pub sizes: [i64; 16],
    pub offsets: [i64; 16],
    pub weight_scale: f32,
    pub shard_size: i64,
    pub shards: Vec<(PathBuf, u64)>, // 128 shards: (file_path, data_offset)
    pub open_files: HashMap<PathBuf, File>,
    // Layer 1 PLE weights (BF16/F32)
    pub key_proj: UnifiedBuf<u16>,   // [8192, 2048] BF16
    pub value_proj: UnifiedBuf<u16>, // [2048, 2048] BF16
    pub norm_key: UnifiedBuf<f32>,   // [8192]
    pub norm_query: UnifiedBuf<f32>, // [8192]
    pub norm_conv: UnifiedBuf<f32>,  // [8192]
    pub conv_w: UnifiedBuf<f32>,     // [8192, 4]
    // State + scratch (sized up to M=2048)
    pub conv_state: UnifiedBuf<f32>,      // [8192, 9]
    pub snap_conv_state: UnifiedBuf<f32>, // [8192, 9] for M=4 rollback!
    pub ple_vec: UnifiedBuf<f32>,         // [2048, 2048]
    pub ple_k: GpuBuf<f32>,           // [2048, 8192]
    pub ple_v: GpuBuf<f32>,           // [2048, 2048]
    pub ple_gated: GpuBuf<f32>,       // [2048, 8192]
    pub ple_normed: GpuBuf<f32>,      // [2048, 8192]
    pub ple_cb: GpuBuf<f32>,          // [2048, 8192]
    // Recent token history for prev_tokens [t-2, t-1]
    pub prev2: [i64; 2],
}

impl PleLayer1 {
    pub fn load(module: &HipModule, model_dir: &Path) -> Result<Self, String> {
        let map = scan_safetensors_dir(model_dir)?;
        let mut open = HashMap::new();
        let base = "model.language_model.layers.1.ple.";
        let emb = "model.language_model.layers.1.ple.ple_embedding.";

        let load_i64_vec = |k: &str, open: &mut HashMap<PathBuf, File>| -> Result<Vec<i64>, String> {
            let m = map.get(k).ok_or_else(|| format!("missing {k}"))?;
            let raw = read_bytes(m, open)?;
            let n = raw.len() / 8;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(i64::from_le_bytes(raw[i*8..i*8+8].try_into().unwrap()));
            }
            Ok(out)
        };

        let mv = load_i64_vec(&format!("{emb}layer_multipliers"), &mut open)?;
        let sv = load_i64_vec(&format!("{emb}ngram_heads_vocab_sizes"), &mut open)?;
        let ov = load_i64_vec(&format!("{emb}ngram_heads_offsets"), &mut open)?;
        let multipliers = [mv[0], mv[1], mv[2]];
        let mut sizes = [0i64; 16];
        let mut offsets = [0i64; 16];
        for h in 0..16 { sizes[h] = sv[h]; offsets[h] = ov[h]; }

        let ws_meta = map.get(&format!("{emb}ngram_embedding.weight_scale"))
            .ok_or("missing ngram_embedding.weight_scale")?;
        let ws_raw = read_bytes(ws_meta, &mut open)?;
        let weight_scale = if ws_meta.dtype == "F32" {
            f32::from_le_bytes(ws_raw[0..4].try_into().unwrap())
        } else {
            f32::from_bits((u16::from_le_bytes([ws_raw[0], ws_raw[1]]) as u32) << 16)
        };

        let s0_meta = map.get(&format!("{emb}ngram_embedding.shard_0.weight"))
            .ok_or("missing shard_0")?;
        let shard_size = s0_meta.shape[0] as i64;
        let mut shards = Vec::with_capacity(128);
        for s in 0..128 {
            let k = format!("{emb}ngram_embedding.shard_{s}.weight");
            if let Some(m) = map.get(&k) {
                shards.push((m.file.clone(), m.data_offset));
            } else {
                break;
            }
        }

        let key_proj = load_bf16_buf(&map, &mut open, &format!("{base}key_proj.weight"))?;
        let value_proj = load_bf16_buf(&map, &mut open, &format!("{base}value_proj.weight"))?;
        let norm_key = load_f32_buf(&map, &mut open, &format!("{base}norm_key.weight"))?;
        let norm_query = load_f32_buf(&map, &mut open, &format!("{base}norm_query.weight"))?;
        let norm_conv = load_f32_buf(&map, &mut open, &format!("{base}norm_conv.weight"))?;
        let conv_w = load_f32_buf(&map, &mut open, &format!("{base}conv1d.weight"))?;

        let max_m = 2048usize;
        Ok(Self {
            pk: PleKernels::load(module),
            multipliers,
            sizes,
            offsets,
            weight_scale,
            shard_size,
            shards,
            open_files: open,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            conv_state: UnifiedBuf::<f32>::alloc(HC_DIM * 9),
            snap_conv_state: UnifiedBuf::<f32>::alloc(HC_DIM * 9),
            ple_vec: UnifiedBuf::<f32>::alloc(max_m * HIDDEN),
            ple_k: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            ple_v: GpuBuf::<f32>::alloc(max_m * HIDDEN),
            ple_gated: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            ple_normed: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            ple_cb: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            prev2: [EOS_PLE, EOS_PLE],
        })
    }

    pub fn reset(&mut self) {
        self.conv_state.as_mut_slice().fill(0.0);
        self.prev2 = [EOS_PLE, EOS_PLE];
    }

    /// Look up PLE embedding vectors for `tokens` into `self.ple_vec[0..tokens.len(), 2048]`.
    /// Updates `self.prev2` only when `advance_prev` is true (false during M=4 speculative verify!).
    pub fn fill_ple_vecs(&mut self, tokens: &[u32], advance_prev: bool) {
        let mut p2 = self.prev2;
        let dst = self.ple_vec.as_mut_slice();
        let mut row_buf = [0u8; 128];
        for (m, &tok) in tokens.iter().enumerate() {
            let ids = compute_ple_ids(tok as i64, p2, self.multipliers, self.sizes, self.offsets);
            let base = m * HIDDEN;
            for h in 0..16 {
                let gid = ids[h];
                let s_idx = (gid / self.shard_size) as usize;
                let row = (gid % self.shard_size) as u64;
                let (ref path, off) = self.shards[s_idx];
                let f = self.open_files.entry(path.clone()).or_insert_with(|| File::open(path).unwrap());
                f.seek(SeekFrom::Start(off + row * 128)).unwrap();
                f.read_exact(&mut row_buf).unwrap();
                let hbase = base + h * 128;
                for j in 0..128 {
                    dst[hbase + j] = fp8_e4m3_to_f32(row_buf[j]) * self.weight_scale;
                }
            }
            p2 = [p2[1], tok as i64];
        }
        if advance_prev {
            self.prev2 = p2;
        }
    }

    pub unsafe fn snapshot(&self, s: &HipStream) {
        s.memcpy_d2d_async(self.snap_conv_state.as_ptr(), self.conv_state.as_ptr(), HC_DIM * 9 * 4);
    }

    pub unsafe fn rollback_and_replay(&mut self, s: &HipStream, n_acc: usize, accepted_tokens: &[u32]) {
        if n_acc < accepted_tokens.len() {
            s.memcpy_d2d_async(self.conv_state.as_ptr(), self.snap_conv_state.as_ptr(), HC_DIM * 9 * 4);
            let mut pnm = self.ple_normed.as_ptr();
            let mut pcw = self.conv_w.as_ptr();
            let mut pst = self.conv_state.as_ptr();
            let mut pcb = self.ple_cb.as_ptr();
            let mut m_i = n_acc as c_int;
            let mut a_c: [*mut c_void; 5] = [
                (&mut pnm as *mut *mut c_void) as *mut c_void, (&mut pcw as *mut *mut c_void) as *mut c_void,
                (&mut pst as *mut *mut c_void) as *mut c_void, (&mut pcb as *mut *mut c_void) as *mut c_void,
                (&mut m_i as *mut c_int) as *mut c_void,
            ];
            self.pk.ple_conv_seq.launch((32, 1, 1), (256, 1, 1), 0, s, &mut a_c);
        }
        for &t in &accepted_tokens[..n_acc] {
            self.prev2 = [self.prev2[1], t as i64];
        }
    }

    /// Execute Layer 1 PLE combine + gate + dilated conv + add on `h_stream[M, 8192]`!
    pub unsafe fn apply_layer1(
        &self,
        k: &Kernels,
        fk: Option<&FastKernels>,
        s: &HipStream,
        mut h_stream: *mut c_void,
        mut blk_out: *mut c_void,
        mut prev_inj: *mut c_void,
        m: usize,
    ) {
        // 1. Combine Layer 0 block_out into h_stream
        let mut a_cb: [*mut c_void; 3] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut blk_out as *mut *mut c_void) as *mut c_void,
            (&mut prev_inj as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.hc_combine_only.launch(((4 * m) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_cb);

        // 2. Project ple_vec[M, 2048] -> ple_k[M, 8192], ple_v[M, 2048]
        if m == 1 {
            launch_bf16_gemv(k, s, self.key_proj.as_ptr(), self.ple_vec.as_ptr(), self.ple_k.as_ptr(), HC_DIM, HIDDEN);
            launch_bf16_gemv(k, s, self.value_proj.as_ptr(), self.ple_vec.as_ptr(), self.ple_v.as_ptr(), HIDDEN, HIDDEN);
        } else if m == 8 && fk.is_some() {
            let f = fk.unwrap();
            launch_mat_gemv_m8(f, s, MatWeight::Bf16(self.key_proj.as_ptr()), self.ple_vec.as_ptr(), self.ple_k.as_ptr(), HC_DIM, HIDDEN);
            launch_mat_gemv_m8(f, s, MatWeight::Bf16(self.value_proj.as_ptr()), self.ple_vec.as_ptr(), self.ple_v.as_ptr(), HIDDEN, HIDDEN);
        } else if m == 4 && fk.is_some() {
            let f = fk.unwrap();
            launch_mat_gemv_m4(f, s, MatWeight::Bf16(self.key_proj.as_ptr()), self.ple_vec.as_ptr(), self.ple_k.as_ptr(), HC_DIM, HIDDEN);
            launch_mat_gemv_m4(f, s, MatWeight::Bf16(self.value_proj.as_ptr()), self.ple_vec.as_ptr(), self.ple_v.as_ptr(), HIDDEN, HIDDEN);
        } else {
            for i in 0..m {
                let x = (self.ple_vec.as_ptr() as *mut f32).add(i * HIDDEN) as *mut c_void;
                let yk = (self.ple_k.as_ptr() as *mut f32).add(i * HC_DIM) as *mut c_void;
                let yv = (self.ple_v.as_ptr() as *mut f32).add(i * HIDDEN) as *mut c_void;
                launch_bf16_gemv(k, s, self.key_proj.as_ptr(), x, yk, HC_DIM, HIDDEN);
                launch_bf16_gemv(k, s, self.value_proj.as_ptr(), x, yv, HIDDEN, HIDDEN);
            }
        }

        // 3. ple_gate_f32
        let mut pk_p = self.ple_k.as_ptr();
        let mut pv_p = self.ple_v.as_ptr();
        let mut pnk = self.norm_key.as_ptr();
        let mut pnq = self.norm_query.as_ptr();
        let mut pnc = self.norm_conv.as_ptr();
        let mut pgd = self.ple_gated.as_ptr();
        let mut pnm = self.ple_normed.as_ptr();
        let mut a_g: [*mut c_void; 8] = [
            (&mut pk_p as *mut *mut c_void) as *mut c_void, (&mut pv_p as *mut *mut c_void) as *mut c_void,
            (&mut h_stream as *mut *mut c_void) as *mut c_void, (&mut pnk as *mut *mut c_void) as *mut c_void,
            (&mut pnq as *mut *mut c_void) as *mut c_void, (&mut pnc as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void, (&mut pnm as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.ple_gate.launch((4, m as u32, 1), (256, 1, 1), 0, s, &mut a_g);

        // 4. ple_conv_seq_f32
        let mut pcw = self.conv_w.as_ptr();
        let mut pst = self.conv_state.as_ptr();
        let mut pcb = self.ple_cb.as_ptr();
        let mut m_i = m as c_int;
        let mut a_c: [*mut c_void; 5] = [
            (&mut pnm as *mut *mut c_void) as *mut c_void, (&mut pcw as *mut *mut c_void) as *mut c_void,
            (&mut pst as *mut *mut c_void) as *mut c_void, (&mut pcb as *mut *mut c_void) as *mut c_void,
            (&mut m_i as *mut c_int) as *mut c_void,
        ];
        self.pk.ple_conv_seq.launch((32, 1, 1), (256, 1, 1), 0, s, &mut a_c);

        // 5. ple_add_f32: h_stream += gated + conv
        let mut n_tot = (m * HC_DIM) as c_int;
        let mut a_a: [*mut c_void; 4] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void,
            (&mut pcb as *mut *mut c_void) as *mut c_void,
            (&mut n_tot as *mut c_int) as *mut c_void,
        ];
        self.pk.ple_add.launch((((m * HC_DIM + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_a);
    }
}
