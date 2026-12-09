// Pure Rust std-only DFlash2 5-layer speculative draft engine for AMD ROCm (gfx1151 / gfx1201).
// Uses /models/qwen4-dflash2-gfx1151.q4h (401 MB packed NVFP4+BF16) + target model's embed & lm_head.
// Target tap layers: [19, 23, 27, 31, 35] -> fc [2048, 10240] -> hidden_norm -> 5-layer DFlash2 -> 3 draft tokens!

use super::engine::{launch_mat_gemv, MatWeight, Qwen4HipEngine, HIDDEN, VOCAB_SIZE};
use super::fast_ops::{launch_mat_gemv_m4, launch_mat_gemv_m8, FastKernels};
use super::weights::Q4hPack;
use super::{GpuBuf, HipFunction, HipGraphExec, HipModule, UnifiedBuf};
use std::ffi::{c_int, c_void};

pub const DF_LAYERS: usize = 5;
pub const DF_BLOCK: usize = 4; // [anchor, mask, mask, mask] -> proposes 3 draft tokens for M=4 verify!
pub const DF_MASK_TOKEN: u32 = 248077;
pub const DF_TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
const DF_INTER: usize = 6144;
const DF_KV_DIM: usize = 256; // 2 KV heads * 128

pub struct DfKernels {
    pub rmsnorm: HipFunction,
    pub add_rmsnorm: HipFunction,
    pub conv_k: HipFunction,
    pub rms_rope: HipFunction,
    pub attn_gqa: HipFunction,
    pub topk16: HipFunction,
    pub walk_selector: HipFunction,
    pub embed_block_dyn: HipFunction,
    pub rms_rope_dyn: HipFunction,
    pub scatter_kv_dyn: HipFunction,
    pub attn_gqa_dyn: HipFunction,
    pub walk_selector_dyn: HipFunction,
}

impl DfKernels {
    pub fn load(m: &HipModule) -> Self {
        Self {
            rmsnorm: m.get_fn("df_rmsnorm_f32"),
            add_rmsnorm: m.get_fn("df_add_rmsnorm_f32"),
            conv_k: m.get_fn("df_conv_k"),
            rms_rope: m.get_fn("df_rms_rope_hd128"),
            attn_gqa: m.get_fn("df_attn_gqa_f32"),
            topk16: m.get_fn("df_topk16_f32"),
            walk_selector: m.get_fn("df_walk_selector_k"),
            embed_block_dyn: m.get_fn("df_embed_block_dyn"),
            rms_rope_dyn: m.get_fn("df_rms_rope_hd128_dyn"),
            scatter_kv_dyn: m.get_fn("df_scatter_kv_dyn"),
            attn_gqa_dyn: m.get_fn("df_attn_gqa_f32_dyn"),
            walk_selector_dyn: m.get_fn("df_walk_selector_k_dyn"),
        }
    }
}

pub struct DfLayerWeights {
    pub input_norm: UnifiedBuf<f32>,   // [2048]
    pub post_norm: UnifiedBuf<f32>,    // [2048]
    pub q_norm: UnifiedBuf<f32>,       // [128]
    pub k_norm: UnifiedBuf<f32>,       // [128]
    pub attn_conv_base: *mut c_void,   // [2, 2, 2048] BF16
    pub attn_conv_proj: MatWeight,     // [512, 2048]
    pub mlp_conv_base: *mut c_void,    // [2, 2, 2048] BF16
    pub mlp_conv_proj: MatWeight,      // [512, 2048]
    pub q_proj: MatWeight,             // [2048, 2048]
    pub k_proj: MatWeight,             // [256, 2048]
    pub v_proj: MatWeight,             // [256, 2048]
    pub o_proj: MatWeight,             // [2048, 2048]
    pub gate_proj: MatWeight,          // [6144, 2048]
    pub up_proj: MatWeight,            // [6144, 2048]
    pub down_proj: MatWeight,          // [2048, 6144]
}

fn load_f32_vec(pack: &Q4hPack, key: &str) -> Result<UnifiedBuf<f32>, String> {
    let e = pack.index.get(key).ok_or_else(|| format!("missing dflash tensor {key}"))?;
    let raw = &pack.data.as_slice()[e.2..(e.2 + e.3)];
    let n = raw.len() / 2; // BF16 in q4h
    let mut buf = UnifiedBuf::<f32>::alloc(n);
    let dst = buf.as_mut_slice();
    for i in 0..n {
        let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        dst[i] = f32::from_bits((h as u32) << 16);
    }
    Ok(buf)
}

pub struct DFlash2Hip {
    pub _pack: Q4hPack,
    pub dk: DfKernels,
    pub fc: MatWeight,                // [2048, 10240]
    pub hidden_norm: UnifiedBuf<f32>, // [2048]
    pub final_norm: UnifiedBuf<f32>,  // [2048]
    pub layers: Vec<DfLayerWeights>,
    pub rope_cos: UnifiedBuf<f32>,    // [max_seq, 64]
    pub rope_sin: UnifiedBuf<f32>,    // [max_seq, 64]
    pub max_seq: usize,
    // KV cache for 5 layers: [max_seq, 2, 128] f32
    pub cache_k: Vec<UnifiedBuf<f32>>,
    pub cache_v: Vec<UnifiedBuf<f32>>,
    // Scratch buffers (BLOCK = 4)
    pub d_h: UnifiedBuf<f32>,         // [4, 2048]
    pub d_r: UnifiedBuf<f32>,         // [4, 2048]
    pub d_t: UnifiedBuf<f32>,         // [4, 2048]
    pub d_u: UnifiedBuf<f32>,         // [4, 512]
    pub d_q: UnifiedBuf<f32>,         // [4, 2048]
    pub d_k: UnifiedBuf<f32>,         // [4, 256]
    pub d_v: UnifiedBuf<f32>,         // [4, 256]
    pub d_attn: UnifiedBuf<f32>,      // [4, 2048]
    pub d_gate: UnifiedBuf<f32>,      // [4, 6144]
    pub d_up: UnifiedBuf<f32>,        // [4, 6144]
    pub d_logits: UnifiedBuf<f32>,    // [4, VOCAB_SIZE]
    pub d_toks: UnifiedBuf<i32>,      // [4]
    pub ctx_in: UnifiedBuf<f32>,      // [4, 10240]
    pub sel_hp_w: Option<MatWeight>,
    pub sel_pred: Option<*mut c_void>,
    pub sel_succ: Option<*mut c_void>,
    pub d_hp: GpuBuf<f32>,
    pub d_top_ids: GpuBuf<i32>,
    pub d_top_vals: GpuBuf<f32>,
    pub d_nctx: UnifiedBuf<i32>,
    pub d_anchor: UnifiedBuf<i32>,
    pub df_graph: Option<HipGraphExec>,
}

impl DFlash2Hip {
    pub fn load(module: &HipModule, pack: Q4hPack, max_seq: usize) -> Result<Self, String> {
        let dk = DfKernels::load(module);
        let fc = MatWeight::from_pack(&pack, "fc.weight")?;
        let hidden_norm = load_f32_vec(&pack, "hidden_norm.weight")?;
        let final_norm = load_f32_vec(&pack, "norm.weight")?;
        let sel_hp_w = MatWeight::from_pack(&pack, "candidate_selector.hidden_projection.weight").ok();
        let sel_pred = pack.ptr("candidate_selector.predecessor_codebook");
        let sel_succ = pack.ptr("candidate_selector.successor_codebook");

        let mut layers = Vec::with_capacity(DF_LAYERS);
        for l in 0..DF_LAYERS {
            let p = format!("layers.{l}");
            layers.push(DfLayerWeights {
                input_norm: load_f32_vec(&pack, &format!("{p}.input_layernorm.weight"))?,
                post_norm: load_f32_vec(&pack, &format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: load_f32_vec(&pack, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_f32_vec(&pack, &format!("{p}.self_attn.k_norm.weight"))?,
                attn_conv_base: pack.ptr(&format!("{p}.attention_conv.base_kernel"))
                    .ok_or_else(|| format!("missing {p}.attention_conv.base_kernel"))?,
                attn_conv_proj: MatWeight::from_pack(&pack, &format!("{p}.attention_conv.kernel_projection.weight"))?,
                mlp_conv_base: pack.ptr(&format!("{p}.mlp_conv.base_kernel"))
                    .ok_or_else(|| format!("missing {p}.mlp_conv.base_kernel"))?,
                mlp_conv_proj: MatWeight::from_pack(&pack, &format!("{p}.mlp_conv.kernel_projection.weight"))?,
                q_proj: MatWeight::from_pack(&pack, &format!("{p}.self_attn.q_proj.weight"))?,
                k_proj: MatWeight::from_pack(&pack, &format!("{p}.self_attn.k_proj.weight"))?,
                v_proj: MatWeight::from_pack(&pack, &format!("{p}.self_attn.v_proj.weight"))?,
                o_proj: MatWeight::from_pack(&pack, &format!("{p}.self_attn.o_proj.weight"))?,
                gate_proj: MatWeight::from_pack(&pack, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: MatWeight::from_pack(&pack, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj: MatWeight::from_pack(&pack, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        // Full NeoX RoPE (HD=128 -> half=64, theta=10_000_000)
        let mut rope_cos = UnifiedBuf::<f32>::alloc(max_seq * 64);
        let mut rope_sin = UnifiedBuf::<f32>::alloc(max_seq * 64);
        let theta = 10_000_000.0f64;
        let inv_freq: Vec<f64> = (0..64).map(|i| theta.powf(-((2 * i) as f64) / 128.0)).collect();
        let cs = rope_cos.as_mut_slice();
        let ss = rope_sin.as_mut_slice();
        for pos in 0..max_seq {
            let p = pos as f64;
            let base = pos * 64;
            for i in 0..64 {
                let ang = p * inv_freq[i];
                cs[base + i] = ang.cos() as f32;
                ss[base + i] = ang.sin() as f32;
            }
        }

        let mut cache_k = Vec::with_capacity(DF_LAYERS);
        let mut cache_v = Vec::with_capacity(DF_LAYERS);
        for _ in 0..DF_LAYERS {
            cache_k.push(UnifiedBuf::<f32>::alloc(max_seq * DF_KV_DIM));
            cache_v.push(UnifiedBuf::<f32>::alloc(max_seq * DF_KV_DIM));
        }

        Ok(Self {
            _pack: pack,
            dk,
            fc,
            hidden_norm,
            final_norm,
            layers,
            rope_cos,
            rope_sin,
            max_seq,
            cache_k,
            cache_v,
            d_h: UnifiedBuf::<f32>::alloc(DF_BLOCK * HIDDEN),
            d_r: UnifiedBuf::<f32>::alloc(DF_BLOCK * HIDDEN),
            d_t: UnifiedBuf::<f32>::alloc(DF_BLOCK * HIDDEN),
            d_u: UnifiedBuf::<f32>::alloc(DF_BLOCK * 512),
            d_q: UnifiedBuf::<f32>::alloc(DF_BLOCK * HIDDEN),
            d_k: UnifiedBuf::<f32>::alloc(DF_BLOCK * DF_KV_DIM),
            d_v: UnifiedBuf::<f32>::alloc(DF_BLOCK * DF_KV_DIM),
            d_attn: UnifiedBuf::<f32>::alloc(DF_BLOCK * HIDDEN),
            d_gate: UnifiedBuf::<f32>::alloc(DF_BLOCK * DF_INTER),
            d_up: UnifiedBuf::<f32>::alloc(DF_BLOCK * DF_INTER),
            d_logits: UnifiedBuf::<f32>::alloc(DF_BLOCK * VOCAB_SIZE),
            d_toks: UnifiedBuf::<i32>::alloc(DF_BLOCK),
            ctx_in: UnifiedBuf::<f32>::alloc(DF_BLOCK * 10240),
            sel_hp_w,
            sel_pred,
            sel_succ,
            d_hp: GpuBuf::<f32>::alloc(DF_BLOCK * 256),
            d_top_ids: GpuBuf::<i32>::alloc(7 * 16),
            d_top_vals: GpuBuf::<f32>::alloc(7 * 16),
            d_nctx: UnifiedBuf::<i32>::alloc(1),
            d_anchor: UnifiedBuf::<i32>::alloc(1),
            df_graph: None,
        })
    }

    pub fn reset(&mut self) {
        for l in 0..DF_LAYERS {
            self.cache_k[l].as_mut_slice().fill(0.0);
            self.cache_v[l].as_mut_slice().fill(0.0);
        }
    }

    /// Inject `n` target hidden-state vectors from GPU buffer `src_ctx[n, 10240]` at position `pos0`.
    pub unsafe fn inject_ctx_buf(
        &mut self,
        engine: &Qwen4HipEngine,
        fk: &FastKernels,
        src_ctx: *const f32,
        n: usize,
        pos0: usize,
    ) {
        let mut off = 0usize;
        while off < n {
            let m = (n - off).min(DF_BLOCK);
            if pos0 + off + m > self.max_seq { break; }
            let src = src_ctx.add(off * 10240) as *const c_void;
            engine.stream.memcpy_d2d_async(self.ctx_in.as_ptr(), src, m * 10240 * 4);
            self.inject_ctx(engine, fk, m, pos0 + off);
            off += m;
        }
    }

    /// Inject `n` (1..=4) accepted target hidden-state vectors `[n, 10240]` at position `pos0`.
    pub unsafe fn inject_ctx(
        &mut self,
        engine: &Qwen4HipEngine,
        fk: &FastKernels,
        n: usize,
        pos0: usize,
    ) {
        if n == 0 || pos0 + n > self.max_seq { return; }
        let s = &engine.stream;
        // Project ctx_in[n, 10240] -> d_t[n, 2048]
        if n == 8 {
            launch_mat_gemv_m8(fk, s, self.fc, self.ctx_in.as_ptr(), self.d_t.as_ptr(), HIDDEN, 10240);
        } else if n == 4 {
            launch_mat_gemv_m4(fk, s, self.fc, self.ctx_in.as_ptr(), self.d_t.as_ptr(), HIDDEN, 10240);
        } else {
            for m in 0..n {
                let x = (self.ctx_in.as_ptr() as *mut f32).add(m * 10240) as *mut c_void;
                let y = (self.d_t.as_ptr() as *mut f32).add(m * HIDDEN) as *mut c_void;
                launch_mat_gemv(&engine.k, s, self.fc, x, y, HIDDEN, 10240);
            }
        }
        // RMSNorm(d_t, hidden_norm) -> d_h
        let mut px = self.d_t.as_ptr();
        let mut pw = self.hidden_norm.as_ptr();
        let mut py = self.d_h.as_ptr();
        let mut d_h_i = HIDDEN as c_int;
        let mut a_rn: [*mut c_void; 4] = [
            (&mut px as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void, (&mut d_h_i as *mut c_int) as *mut c_void,
        ];
        self.dk.rmsnorm.launch((n as u32, 1, 1), (256, 1, 1), 0, s, &mut a_rn);

        let mut kvh_i: c_int = 2;
        let mut sp_i: c_int = pos0 as c_int;
        for l in 0..DF_LAYERS {
            let lw = &self.layers[l];
            let dst_k = (self.cache_k[l].as_ptr() as *mut f32).add(pos0 * DF_KV_DIM) as *mut c_void;
            let dst_v = (self.cache_v[l].as_ptr() as *mut f32).add(pos0 * DF_KV_DIM) as *mut c_void;
            if n == 8 {
                launch_mat_gemv_m8(fk, s, lw.k_proj, self.d_h.as_ptr(), dst_k, DF_KV_DIM, HIDDEN);
                launch_mat_gemv_m8(fk, s, lw.v_proj, self.d_h.as_ptr(), dst_v, DF_KV_DIM, HIDDEN);
            } else if n == 4 {
                launch_mat_gemv_m4(fk, s, lw.k_proj, self.d_h.as_ptr(), dst_k, DF_KV_DIM, HIDDEN);
                launch_mat_gemv_m4(fk, s, lw.v_proj, self.d_h.as_ptr(), dst_v, DF_KV_DIM, HIDDEN);
            } else {
                for m in 0..n {
                    let xm = (self.d_h.as_ptr() as *mut f32).add(m * HIDDEN) as *mut c_void;
                    let km = (dst_k as *mut f32).add(m * DF_KV_DIM) as *mut c_void;
                    let vm = (dst_v as *mut f32).add(m * DF_KV_DIM) as *mut c_void;
                    launch_mat_gemv(&engine.k, s, lw.k_proj, xm, km, DF_KV_DIM, HIDDEN);
                    launch_mat_gemv(&engine.k, s, lw.v_proj, xm, vm, DF_KV_DIM, HIDDEN);
                }
            }
            let mut pk = dst_k;
            let mut pkn = lw.k_norm.as_ptr();
            let mut pcos = self.rope_cos.as_ptr();
            let mut psin = self.rope_sin.as_ptr();
            let mut a_rr: [*mut c_void; 6] = [
                (&mut pk as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                (&mut pcos as *mut *mut c_void) as *mut c_void, (&mut psin as *mut *mut c_void) as *mut c_void,
                (&mut kvh_i as *mut c_int) as *mut c_void, (&mut sp_i as *mut c_int) as *mut c_void,
            ];
            self.dk.rms_rope.launch(((n * 2) as u32, 1, 1), (128, 1, 1), 0, s, &mut a_rr);
        }
        s.sync(); // Prevent CPU draft_3 from overwriting d_h before inject_ctx finishes!
    }

    /// Run 5-layer DFlash2 draft forward for [anchor, MASK, MASK, MASK] at `nctx` and return 3 draft tokens!
    pub unsafe fn draft_3(
        &mut self,
        engine: &Qwen4HipEngine,
        fk: &FastKernels,
        anchor_tok: u32,
        nctx: usize,
    ) -> [u32; 3] {
        let s = &engine.stream;
        let h_slice = self.d_h.as_mut_slice();
        let emb_a = std::slice::from_raw_parts(engine.embed_bf16.add((anchor_tok as usize) * HIDDEN), HIDDEN);
        let emb_m = std::slice::from_raw_parts(engine.embed_bf16.add((DF_MASK_TOKEN as usize) * HIDDEN), HIDDEN);
        for i in 0..HIDDEN { h_slice[i] = f32::from_bits((emb_a[i] as u32) << 16); }
        for m in 1..DF_BLOCK {
            let base = m * HIDDEN;
            for i in 0..HIDDEN { h_slice[base + i] = f32::from_bits((emb_m[i] as u32) << 16); }
        }
        self.d_nctx.as_mut_slice()[0] = nctx as c_int;
        self.d_anchor.as_mut_slice()[0] = anchor_tok as c_int;
        if let Some(ref g) = self.df_graph {
            g.launch(s);
            s.sync();
            let toks = self.d_toks.as_slice();
            return if self.sel_hp_w.is_some() {
                [toks[0] as u32, toks[1] as u32, toks[2] as u32]
            } else {
                [toks[1] as u32, toks[2] as u32, toks[3] as u32]
            };
        }

        s.sync();
        s.begin_capture();

        let mut panch = self.d_anchor.as_ptr();
        let mut pnctx = self.d_nctx.as_ptr();
        let mut blk_i: c_int = DF_BLOCK as c_int;
        let mut d_h_i: c_int = HIDDEN as c_int;
        s.memcpy_d2d_async(self.d_r.as_ptr(), self.d_h.as_ptr(), DF_BLOCK * HIDDEN * 4);

        let mut qh_i: c_int = 16;
        let mut kvh_i: c_int = 2;
        let mut kv_dim_i: c_int = DF_KV_DIM as c_int;
        let mut side0: c_int = 0;
        let mut side1: c_int = 1;
        let mut n_sm: c_int = (DF_BLOCK * DF_INTER) as c_int;

        for l in 0..DF_LAYERS {
            let lw = &self.layers[l];
            if l == 0 {
                let mut px = self.d_h.as_ptr(); let mut pw = lw.input_norm.as_ptr(); let mut py = self.d_t.as_ptr();
                let mut a_rn: [*mut c_void; 4] = [
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void, (&mut d_h_i as *mut c_int) as *mut c_void,
                ];
                self.dk.rmsnorm.launch((DF_BLOCK as u32, 1, 1), (256, 1, 1), 0, s, &mut a_rn);
            } else {
                let mut px = self.d_h.as_ptr(); let mut pr = self.d_r.as_ptr();
                let mut pw = lw.input_norm.as_ptr(); let mut py = self.d_t.as_ptr();
                let mut a_ar: [*mut c_void; 5] = [
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut pr as *mut *mut c_void) as *mut c_void,
                    (&mut pw as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut d_h_i as *mut c_int) as *mut c_void,
                ];
                self.dk.add_rmsnorm.launch((DF_BLOCK as u32, 1, 1), (256, 1, 1), 0, s, &mut a_ar);
            }

            launch_mat_gemv_m4(fk, s, lw.attn_conv_proj, self.d_t.as_ptr(), self.d_u.as_ptr(), 512, HIDDEN);
            let mut px = self.d_t.as_ptr(); let mut pu = self.d_u.as_ptr();
            let mut pb = lw.attn_conv_base; let mut py = self.d_h.as_ptr();
            let mut a_c0: [*mut c_void; 6] = [
                (&mut px as *mut *mut c_void) as *mut c_void, (&mut pu as *mut *mut c_void) as *mut c_void,
                (&mut pb as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut side0 as *mut c_int) as *mut c_void, (&mut blk_i as *mut c_int) as *mut c_void,
            ];
            self.dk.conv_k.launch((DF_BLOCK as u32, 8, 1), (256, 1, 1), 0, s, &mut a_c0);

            launch_mat_gemv_m4(fk, s, lw.q_proj, self.d_h.as_ptr(), self.d_q.as_ptr(), HIDDEN, HIDDEN);
            launch_mat_gemv_m4(fk, s, lw.k_proj, self.d_h.as_ptr(), self.d_k.as_ptr(), DF_KV_DIM, HIDDEN);
            launch_mat_gemv_m4(fk, s, lw.v_proj, self.d_h.as_ptr(), self.d_v.as_ptr(), DF_KV_DIM, HIDDEN);

            let mut pq = self.d_q.as_ptr(); let mut pqn = lw.q_norm.as_ptr();
            let mut pcos = self.rope_cos.as_ptr(); let mut psin = self.rope_sin.as_ptr();
            let mut a_rq: [*mut c_void; 6] = [
                (&mut pq as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                (&mut pcos as *mut *mut c_void) as *mut c_void, (&mut psin as *mut *mut c_void) as *mut c_void,
                (&mut qh_i as *mut c_int) as *mut c_void, (&mut pnctx as *mut *mut c_void) as *mut c_void,
            ];
            self.dk.rms_rope_dyn.launch(((DF_BLOCK * 16) as u32, 1, 1), (128, 1, 1), 0, s, &mut a_rq);

            let mut pk = self.d_k.as_ptr(); let mut pkn = lw.k_norm.as_ptr();
            let mut a_rk: [*mut c_void; 6] = [
                (&mut pk as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                (&mut pcos as *mut *mut c_void) as *mut c_void, (&mut psin as *mut *mut c_void) as *mut c_void,
                (&mut kvh_i as *mut c_int) as *mut c_void, (&mut pnctx as *mut *mut c_void) as *mut c_void,
            ];
            self.dk.rms_rope_dyn.launch(((DF_BLOCK * 2) as u32, 1, 1), (128, 1, 1), 0, s, &mut a_rk);

            let mut pv = self.d_v.as_ptr(); let mut pck = self.cache_k[l].as_ptr(); let mut pcv = self.cache_v[l].as_ptr();
            let mut a_sk: [*mut c_void; 7] = [
                (&mut pk as *mut *mut c_void) as *mut c_void, (&mut pv as *mut *mut c_void) as *mut c_void,
                (&mut pck as *mut *mut c_void) as *mut c_void, (&mut pcv as *mut *mut c_void) as *mut c_void,
                (&mut pnctx as *mut *mut c_void) as *mut c_void, (&mut blk_i as *mut c_int) as *mut c_void,
                (&mut kv_dim_i as *mut c_int) as *mut c_void,
            ];
            self.dk.scatter_kv_dyn.launch((((DF_BLOCK * DF_KV_DIM + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_sk);

            let mut pao = self.d_attn.as_ptr();
            let mut a_at: [*mut c_void; 6] = [
                (&mut pq as *mut *mut c_void) as *mut c_void, (&mut pck as *mut *mut c_void) as *mut c_void,
                (&mut pcv as *mut *mut c_void) as *mut c_void, (&mut pao as *mut *mut c_void) as *mut c_void,
                (&mut pnctx as *mut *mut c_void) as *mut c_void, (&mut blk_i as *mut c_int) as *mut c_void,
            ];
            self.dk.attn_gqa_dyn.launch((DF_BLOCK as u32, 16, 1), (128, 1, 1), 0, s, &mut a_at);

            launch_mat_gemv_m4(fk, s, lw.o_proj, self.d_attn.as_ptr(), self.d_h.as_ptr(), HIDDEN, HIDDEN);
            let mut px = self.d_h.as_ptr(); let mut py = self.d_t.as_ptr();
            let mut a_c1: [*mut c_void; 6] = [
                (&mut px as *mut *mut c_void) as *mut c_void, (&mut pu as *mut *mut c_void) as *mut c_void,
                (&mut pb as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut side1 as *mut c_int) as *mut c_void, (&mut blk_i as *mut c_int) as *mut c_void,
            ];
            self.dk.conv_k.launch((DF_BLOCK as u32, 8, 1), (256, 1, 1), 0, s, &mut a_c1);

            let mut pr = self.d_r.as_ptr(); let mut pw = lw.post_norm.as_ptr(); let mut ph = self.d_h.as_ptr();
            let mut a_ar2: [*mut c_void; 5] = [
                (&mut py as *mut *mut c_void) as *mut c_void, (&mut pr as *mut *mut c_void) as *mut c_void,
                (&mut pw as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut d_h_i as *mut c_int) as *mut c_void,
            ];
            self.dk.add_rmsnorm.launch((DF_BLOCK as u32, 1, 1), (256, 1, 1), 0, s, &mut a_ar2);

            launch_mat_gemv_m4(fk, s, lw.mlp_conv_proj, self.d_h.as_ptr(), self.d_u.as_ptr(), 512, HIDDEN);
            let mut pmb = lw.mlp_conv_base; let mut pt = self.d_t.as_ptr();
            let mut a_mc0: [*mut c_void; 6] = [
                (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pu as *mut *mut c_void) as *mut c_void,
                (&mut pmb as *mut *mut c_void) as *mut c_void, (&mut pt as *mut *mut c_void) as *mut c_void,
                (&mut side0 as *mut c_int) as *mut c_void, (&mut blk_i as *mut c_int) as *mut c_void,
            ];
            self.dk.conv_k.launch((DF_BLOCK as u32, 8, 1), (256, 1, 1), 0, s, &mut a_mc0);

            launch_mat_gemv_m4(fk, s, lw.gate_proj, self.d_t.as_ptr(), self.d_gate.as_ptr(), DF_INTER, HIDDEN);
            launch_mat_gemv_m4(fk, s, lw.up_proj,   self.d_t.as_ptr(), self.d_up.as_ptr(),   DF_INTER, HIDDEN);
            let mut pg = self.d_gate.as_ptr(); let mut pup = self.d_up.as_ptr();
            let mut a_sm: [*mut c_void; 4] = [
                (&mut pg as *mut *mut c_void) as *mut c_void, (&mut pup as *mut *mut c_void) as *mut c_void,
                (&mut pg as *mut *mut c_void) as *mut c_void, (&mut n_sm as *mut c_int) as *mut c_void,
            ];
            engine.k.silu_mul.launch((((DF_BLOCK * DF_INTER + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_sm);
            launch_mat_gemv_m4(fk, s, lw.down_proj, self.d_gate.as_ptr(), self.d_t.as_ptr(), HIDDEN, DF_INTER);

            let mut a_mc1: [*mut c_void; 6] = [
                (&mut pt as *mut *mut c_void) as *mut c_void, (&mut pu as *mut *mut c_void) as *mut c_void,
                (&mut pmb as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut side1 as *mut c_int) as *mut c_void, (&mut blk_i as *mut c_int) as *mut c_void,
            ];
            self.dk.conv_k.launch((DF_BLOCK as u32, 8, 1), (256, 1, 1), 0, s, &mut a_mc1);
        }

        let mut ph = self.d_h.as_ptr(); let mut pr = self.d_r.as_ptr();
        let mut pfn = self.final_norm.as_ptr(); let mut pt = self.d_t.as_ptr();
        let mut a_fn: [*mut c_void; 5] = [
            (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pr as *mut *mut c_void) as *mut c_void,
            (&mut pfn as *mut *mut c_void) as *mut c_void, (&mut pt as *mut *mut c_void) as *mut c_void,
            (&mut d_h_i as *mut c_int) as *mut c_void,
        ];
        self.dk.add_rmsnorm.launch((DF_BLOCK as u32, 1, 1), (256, 1, 1), 0, s, &mut a_fn);

        launch_mat_gemv_m4(fk, s, engine.lm_head, self.d_t.as_ptr(), self.d_logits.as_ptr(), VOCAB_SIZE, HIDDEN);
        let mut plog = self.d_logits.as_ptr();
        let mut nv = VOCAB_SIZE as c_int;
        let mut pout = self.d_toks.as_ptr();
        let mut a_am: [*mut c_void; 3] = [
            (&mut plog as *mut *mut c_void) as *mut c_void,
            (&mut nv as *mut c_int) as *mut c_void,
            (&mut pout as *mut *mut c_void) as *mut c_void,
        ];
        if let (Some(hp_w), Some(mut ppred), Some(mut psucc)) = (self.sel_hp_w, self.sel_pred, self.sel_succ) {
            launch_mat_gemv_m4(fk, s, hp_w, self.d_t.as_ptr(), self.d_hp.as_ptr(), 256, HIDDEN);
            let mut ptid = self.d_top_ids.as_ptr();
            let mut ptval = self.d_top_vals.as_ptr();
            let mut a_tk: [*mut c_void; 4] = [
                (&mut plog as *mut *mut c_void) as *mut c_void, (&mut nv as *mut c_int) as *mut c_void,
                (&mut ptid as *mut *mut c_void) as *mut c_void, (&mut ptval as *mut *mut c_void) as *mut c_void,
            ];
            self.dk.topk16.launch((3, 1, 1), (256, 1, 1), 0, s, &mut a_tk);
            let mut php = self.d_hp.as_ptr();
            let mut n_st: c_int = 3;
            let mut a_wk: [*mut c_void; 8] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut ptid as *mut *mut c_void) as *mut c_void,
                (&mut ptval as *mut *mut c_void) as *mut c_void, (&mut ppred as *mut *mut c_void) as *mut c_void,
                (&mut psucc as *mut *mut c_void) as *mut c_void, (&mut panch as *mut *mut c_void) as *mut c_void,
                (&mut pout as *mut *mut c_void) as *mut c_void, (&mut n_st as *mut c_int) as *mut c_void,
            ];
            self.dk.walk_selector_dyn.launch((1, 1, 1), (32, 1, 1), 0, s, &mut a_wk);
        } else {
            fk.argmax_m.launch((DF_BLOCK as u32, 1, 1), (256, 1, 1), 0, s, &mut a_am);
        }

        let g = s.end_capture();
        g.launch(s);
        s.sync();
        self.df_graph = Some(g);
        let toks = self.d_toks.as_slice();
        if self.sel_hp_w.is_some() {
            [toks[0] as u32, toks[1] as u32, toks[2] as u32]
        } else {
            [toks[1] as u32, toks[2] as u32, toks[3] as u32]
        }
    }
}
