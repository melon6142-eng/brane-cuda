// Pure Rust std-only 40-layer Qwen4-35B-A3B inference engine for AMD Strix Halo (gfx1151).
// Zero external crates, zero C++ host runtime.
// Architecture:
//   - 40 layers = 10 blocks x [3x Gated DeltaNet (GDN) + 1x Qwen Sparse Attention (QSA)]
//   - 4-stream Hyper-Connections (HC, bottleneck rank 256)
//   - 256 routed NVFP4 experts (top-8) + 1 shared BF16 expert per layer
//   - Zero-copy UnifiedBuf<T> (233.4 GB/s GPU read + direct Rust CPU slice access!)

#![allow(dead_code)]

use super::{GpuBuf, HipFunction, HipGraphExec, HipModule, HipStream, UnifiedBuf};
use std::ffi::{c_int, c_void};

pub const NUM_LAYERS: usize = 40;
pub const HIDDEN: usize = 2048;
pub const HC_STREAMS: usize = 4;
pub const HC_DIM: usize = HIDDEN * HC_STREAMS; // 8192
pub const HC_RANK: usize = 256;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const MOE_INTER: usize = 512;
pub const VOCAB_SIZE: usize = 248320;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_QK_HEADS: usize = 16;
pub const GDN_HEAD_DIM: usize = 128;
pub const QSA_Q_HEADS: usize = 16;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_HEAD_DIM: usize = 256;
pub const ROPE_DIM: usize = 64;
pub const ROPE_HALF: usize = ROPE_DIM / 2; // 32

pub struct Kernels {
    pub rmsnorm: HipFunction,
    pub hc_combine_norm: HipFunction,
    pub hc_lowrank_silu: HipFunction,
    pub hc_up_mix: HipFunction,
    pub gdn_conv_qk: HipFunction,
    pub gdn_temporal_bf16: HipFunction,
    pub gdn_rmsnorm_gated: HipFunction,
    pub router_topk8: HipFunction,
    pub topk8_softmax: HipFunction,
    pub moe_gate_up_silu: HipFunction,
    pub moe_down_wsum: HipFunction,
    pub silu_mul: HipFunction,
    pub shared_gate_add: HipFunction,
    pub qsa_qk_norm_rope_kv: HipFunction,
    pub qsa_sparse_attn: HipFunction,
    pub qsa_qk_norm_rope_kv_dyn: HipFunction,
    pub qsa_sparse_attn_dyn: HipFunction,
    pub bf16_gemv: HipFunction,
    pub fp8_gemv: HipFunction,
    pub nvfp4_dense: HipFunction,
    pub nvfp4_dense_2row: HipFunction,
    pub shared_gu_silu: HipFunction,
    pub shared_dn_add: HipFunction,
    pub argmax: HipFunction,
    pub fwht256_f32_to_f16: HipFunction,
    pub g4_wave32_fdot2_m1: HipFunction,
    pub h256_m1_f16: super::GpuBuf<u16>,
}

impl Kernels {
    pub fn load(module: &HipModule) -> Self {
        Self {
            rmsnorm: module.get_fn("rmsnorm_f32"),
            hc_combine_norm: module.get_fn("hc_combine_norm_f32"),
            hc_lowrank_silu: module.get_fn("hc_lowrank_silu_f32"),
            hc_up_mix: module.get_fn("hc_up_mix_f32"),
            gdn_conv_qk: module.get_fn("gdn_conv_qk_f32"),
            gdn_temporal_bf16: module.get_fn("gdn_temporal_bf16_f32"),
            gdn_rmsnorm_gated: module.get_fn("gdn_rmsnorm_gated_f32"),
            router_topk8: module.get_fn("router_topk8_bf16_f32"),
            topk8_softmax: module.get_fn("topk8_softmax_f32"),
            moe_gate_up_silu: module.get_fn("nvfp4_moe_gate_up_silu_idx"),
            moe_down_wsum: module.get_fn("nvfp4_moe_down_wsum_idx"),
            silu_mul: module.get_fn("silu_mul_f32"),
            shared_gate_add: module.get_fn("shared_gate_add_f32"),
            qsa_qk_norm_rope_kv: module.get_fn("qsa_qk_norm_rope_kv_f32"),
            qsa_sparse_attn: module.get_fn("qsa_sparse_attn_bf16_f32"),
            qsa_qk_norm_rope_kv_dyn: module.get_fn("qsa_qk_norm_rope_kv_dyn_f32"),
            qsa_sparse_attn_dyn: module.get_fn("qsa_sparse_attn_bf16_dyn_f32"),
            bf16_gemv: module.get_fn("bf16_gemv_f32"),
            fp8_gemv: module.get_fn("fp8_gemv_f32"),
            nvfp4_dense: module.get_fn("nvfp4_dense_gemv_v3"),
            nvfp4_dense_2row: module.get_fn("nvfp4_dense_gemv_2row_v4"),
            shared_gu_silu: module.get_fn("nvfp4_shared_gate_up_silu_f32"),
            shared_dn_add: module.get_fn("nvfp4_shared_down_gate_add_f32"),
            argmax: module.get_fn("argmax_f32"),
            fwht256_f32_to_f16: module.get_fn("fwht256_f32_to_f16"),
            g4_wave32_fdot2_m1: module.get_fn("g4_wave32_fdot2_m1"),
            h256_m1_f16: super::GpuBuf::<u16>::alloc(HC_DIM),
        }
    }
}

/// Precomputed FP64-accurate NeoX RoPE cos/sin tables in UnifiedBuf (zero GPU trig!)
pub struct RopeTable {
    pub max_seq: usize,
    pub cos: UnifiedBuf<f32>, // [max_seq, 32]
    pub sin: UnifiedBuf<f32>, // [max_seq, 32]
}

impl RopeTable {
    pub fn build(max_seq: usize, theta: f64) -> Self {
        let mut cos = UnifiedBuf::<f32>::alloc(max_seq * ROPE_HALF);
        let mut sin = UnifiedBuf::<f32>::alloc(max_seq * ROPE_HALF);
        let inv_freq: Vec<f64> = (0..ROPE_HALF)
            .map(|i| theta.powf(-((2 * i) as f64) / (ROPE_DIM as f64)))
            .collect();
        let cs = cos.as_mut_slice();
        let ss = sin.as_mut_slice();
        for pos in 0..max_seq {
            let p = pos as f64;
            let base = pos * ROPE_HALF;
            for i in 0..ROPE_HALF {
                let ang = p * inv_freq[i];
                cs[base + i] = ang.cos() as f32;
                ss[base + i] = ang.sin() as f32;
            }
        }
        Self { max_seq, cos, sin }
    }

    #[inline]
    pub fn cos_ptr(&self, pos: usize) -> *mut c_void {
        unsafe { (self.cos.as_ptr() as *mut f32).add(pos * ROPE_HALF) as *mut c_void }
    }

    #[inline]
    pub fn sin_ptr(&self, pos: usize) -> *mut c_void {
        unsafe { (self.sin.as_ptr() as *mut f32).add(pos * ROPE_HALF) as *mut c_void }
    }
}

/// Per-slot KV & SSM state buffers (all in Strix Halo zero-copy UnifiedBuf!)
pub struct SlotState {
    pub max_seq: usize,
    pub pos: usize,
    // 30 GDN layers: conv_state [8192, 3] f32 + temporal [32, 128, 128] bf16
    pub gdn_conv: Vec<GpuBuf<f32>>,
    pub gdn_temporal: Vec<GpuBuf<u16>>,
    // 10 QSA layers: k_cache & v_cache [max_seq, 2, 256] bf16
    pub qsa_k: Vec<GpuBuf<u16>>,
    pub qsa_v: Vec<GpuBuf<u16>>,
}

impl SlotState {
    pub fn alloc(max_seq: usize) -> Self {
        let mut gdn_conv = Vec::with_capacity(30);
        let mut gdn_temporal = Vec::with_capacity(30);
        for _ in 0..30 {
            let c = GpuBuf::<f32>::alloc(8192 * 3);
            c.zero();
            let t = GpuBuf::<u16>::alloc(GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM);
            t.zero();
            gdn_conv.push(c);
            gdn_temporal.push(t);
        }
        let mut qsa_k = Vec::with_capacity(10);
        let mut qsa_v = Vec::with_capacity(10);
        for _ in 0..10 {
            qsa_k.push(GpuBuf::<u16>::alloc(max_seq * QSA_KV_HEADS * QSA_HEAD_DIM));
            qsa_v.push(GpuBuf::<u16>::alloc(max_seq * QSA_KV_HEADS * QSA_HEAD_DIM));
        }
        Self { max_seq, pos: 0, gdn_conv, gdn_temporal, qsa_k, qsa_v }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for c in &self.gdn_conv { c.zero(); }
        for t in &self.gdn_temporal { t.zero(); }
    }
}

/// Reusable scratch buffers for single-token decode (zero allocations during generation!)
pub struct DecodeScratch {
    pub h_stream: UnifiedBuf<f32>,    // [8192]
    pub xn: UnifiedBuf<f32>,          // [8192]
    pub block_in: UnifiedBuf<f32>,    // [2048]
    pub block_out: UnifiedBuf<f32>,   // [2048]
    pub inj: UnifiedBuf<f32>,         // [4]
    pub qkv: UnifiedBuf<f32>,         // [8192]
    pub z: UnifiedBuf<f32>,           // [4096]
    pub a: UnifiedBuf<f32>,           // [32]
    pub b: UnifiedBuf<f32>,           // [32]
    pub qn: UnifiedBuf<f32>,          // [16 * 128]
    pub kn: UnifiedBuf<f32>,          // [16 * 128]
    pub vv: UnifiedBuf<f32>,          // [32 * 128]
    pub gdn_core: UnifiedBuf<f32>,    // [4096]
    pub gdn_gated: UnifiedBuf<f32>,   // [4096]
    pub qsa_q: UnifiedBuf<f32>,       // [16 * 256]
    pub qsa_gate: UnifiedBuf<f32>,    // [16 * 256]
    pub qsa_k_raw: UnifiedBuf<f32>,   // [2 * 256]
    pub qsa_v_raw: UnifiedBuf<f32>,   // [2 * 256]
    pub qsa_q_post: UnifiedBuf<f32>,  // [16 * 256]
    pub qsa_attn: UnifiedBuf<f32>,    // [16 * 256]
    pub expert_ids: UnifiedBuf<i32>,  // [8]
    pub top8_w: UnifiedBuf<f32>,      // [8]
    pub moe_inter: UnifiedBuf<f32>,   // [8 * 512]
    pub shared_g: UnifiedBuf<f32>,    // [512]
    pub shared_u: UnifiedBuf<f32>,    // [512]
    pub shared_out: UnifiedBuf<f32>,  // [2048]
    pub logits: GpuBuf<f32>,      // [248320]
    pub out_tok: UnifiedBuf<i32>,     // [1]
}

impl DecodeScratch {
    pub fn alloc() -> Self {
        Self {
            h_stream: UnifiedBuf::alloc(HC_DIM),
            xn: UnifiedBuf::alloc(HC_DIM),
            block_in: UnifiedBuf::alloc(HIDDEN),
            block_out: UnifiedBuf::alloc(HIDDEN),
            inj: UnifiedBuf::alloc(HC_STREAMS),
            qkv: UnifiedBuf::alloc(8192),
            z: UnifiedBuf::alloc(4096),
            a: UnifiedBuf::alloc(32),
            b: UnifiedBuf::alloc(32),
            qn: UnifiedBuf::alloc(16 * 128),
            kn: UnifiedBuf::alloc(16 * 128),
            vv: UnifiedBuf::alloc(32 * 128),
            gdn_core: UnifiedBuf::alloc(4096),
            gdn_gated: UnifiedBuf::alloc(4096),
            qsa_q: UnifiedBuf::alloc(16 * 256),
            qsa_gate: UnifiedBuf::alloc(16 * 256),
            qsa_k_raw: UnifiedBuf::alloc(2 * 256),
            qsa_v_raw: UnifiedBuf::alloc(2 * 256),
            qsa_q_post: UnifiedBuf::alloc(16 * 256),
            qsa_attn: UnifiedBuf::alloc(16 * 256),
            expert_ids: UnifiedBuf::alloc(TOP_K),
            top8_w: UnifiedBuf::alloc(TOP_K),
            moe_inter: UnifiedBuf::alloc(TOP_K * MOE_INTER),
            shared_g: UnifiedBuf::alloc(MOE_INTER),
            shared_u: UnifiedBuf::alloc(MOE_INTER),
            shared_out: UnifiedBuf::alloc(HIDDEN),
            logits: GpuBuf::alloc(VOCAB_SIZE),
            out_tok: UnifiedBuf::alloc(1),
        }
    }
}

/// Dispatch helper: launch BF16 GEMV y[N] = W[N, K] @ x[K]
#[inline]
pub unsafe fn launch_bf16_gemv(
    k: &Kernels,
    stream: &HipStream,
    w: *mut c_void,
    x: *mut c_void,
    y: *mut c_void,
    n: usize,
    k_dim: usize,
) {
    let mut pw = w;
    let mut px = x;
    let mut py = y;
    let mut pn = n as c_int;
    let mut pk = k_dim as c_int;
    let mut args: [*mut c_void; 5] = [
        (&mut pw as *mut *mut c_void) as *mut c_void,
        (&mut px as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
        (&mut pn as *mut c_int) as *mut c_void,
        (&mut pk as *mut c_int) as *mut c_void,
    ];
    let gx = ((n + 7) / 8) as u32;
    k.bf16_gemv.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args);
}

/// Dispatch helper: launch 248K Vocab Argmax
#[inline]
pub unsafe fn launch_argmax(
    k: &Kernels,
    stream: &HipStream,
    logits: *mut c_void,
    n: usize,
    out_tok: *mut c_void,
) {
    let mut pl = logits;
    let mut pn = n as c_int;
    let mut po = out_tok;
    let mut args: [*mut c_void; 3] = [
        (&mut pl as *mut *mut c_void) as *mut c_void,
        (&mut pn as *mut c_int) as *mut c_void,
        (&mut po as *mut *mut c_void) as *mut c_void,
    ];
    k.argmax.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args);
}

/// Unified linear projection descriptor supporting BF16, FP8, or NVFP4 (.q4h) seamlessly.
#[derive(Clone, Copy)]
pub enum MatWeight {
    Bf16(*mut c_void),
    Fp8 { w: *mut c_void, scales: *mut c_void },
    G4 { w: *mut c_void, scales: *mut c_void },
    Nvfp4 { packed: *mut c_void, scales: *mut c_void, ts: f32 },
}

#[inline]
pub unsafe fn launch_mat_gemv(
    k: &Kernels,
    stream: &HipStream,
    mat: MatWeight,
    x: *mut c_void,
    y: *mut c_void,
    n: usize,
    k_dim: usize,
) {
    let gx = ((n + 7) / 8) as u32;
    let mut pn = n as c_int;
    let mut pk = k_dim as c_int;
    let mut px = x;
    let mut py = y;
    match mat {
        MatWeight::Bf16(mut pw) => {
            let mut args: [*mut c_void; 5] = [
                (&mut pw as *mut *mut c_void) as *mut c_void,
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut pn as *mut c_int) as *mut c_void,
                (&mut pk as *mut c_int) as *mut c_void,
            ];
            k.bf16_gemv.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args);
        }
        MatWeight::G4 { mut w, mut scales } => {
            let mut nblk = (k_dim / 256) as c_int;
            let mut ph = k.h256_m1_f16.as_ptr();
            let mut ah: [*mut c_void; 3] = [
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            k.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, stream, &mut ah);
            let mut ag: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut pn as *mut c_int) as *mut c_void,
                (&mut pk as *mut c_int) as *mut c_void,
            ];
            k.g4_wave32_fdot2_m1.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut ag);
        }
        MatWeight::Fp8 { mut w, mut scales } => {
            let mut args: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut pn as *mut c_int) as *mut c_void,
                (&mut pk as *mut c_int) as *mut c_void,
            ];
            k.fp8_gemv.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args);
        }
        MatWeight::Nvfp4 { mut packed, mut scales, mut ts } => {
            let mut args: [*mut c_void; 7] = [
                (&mut packed as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ts as *mut f32) as *mut c_void,
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut pn as *mut c_int) as *mut c_void,
                (&mut pk as *mut c_int) as *mut c_void,
            ];
            if n >= 1024 {
                let gx2 = ((n + 15) / 16) as u32;
                k.nvfp4_dense_2row.launch((gx2, 1, 1), (256, 1, 1), 0, stream, &mut args);
            } else {
                k.nvfp4_dense.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args);
            }
        }
    }
}

pub struct HcWeights {
    pub norm: *mut c_void,       // [8192] f32
    pub down: MatWeight,         // [256, 8192]
    pub up: MatWeight,           // [2048, 256]
    pub inject: MatWeight,       // [4, 8192]
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MoeFmt { Nvfp4, G3, G4 }

pub struct MoeWeights {
    pub router: *mut c_void,     // [256, 2048] BF16
    pub g_p: *mut c_void,        // [256, 512, 1024] u8
    pub g_s: *mut c_void,        // [256, 512, 128] u8
    pub g_ts: *mut c_void,       // [256] f32
    pub u_p: *mut c_void,
    pub u_s: *mut c_void,
    pub u_ts: *mut c_void,
    pub d_p: *mut c_void,        // [256, 2048, 256] u8
    pub d_s: *mut c_void,        // [256, 2048, 32] u8
    pub d_ts: *mut c_void,
    pub shared_gate: MatWeight,  // [512, 2048]
    pub shared_up: MatWeight,    // [512, 2048]
    pub shared_down: MatWeight,  // [2048, 512]
    pub shared_gate_w: *mut c_void, // [2048] f32
    pub gu_fmt: MoeFmt,
    pub dn_fmt: MoeFmt,
}

pub enum AttnWeights {
    Gdn {
        gdn_idx: usize,
        in_qkv: MatWeight,       // [8192, 2048]
        in_z: MatWeight,         // [4096, 2048]
        in_a: MatWeight,         // [32, 2048]
        in_b: MatWeight,         // [32, 2048]
        w_conv: *mut c_void,     // [8192, 4] f32
        a_log: *mut c_void,      // [32] f32
        dt_bias: *mut c_void,    // [32] f32
        norm_w: *mut c_void,     // [128] f32
        out_proj: MatWeight,     // [2048, 4096]
    },
    Qsa {
        qsa_idx: usize,
        q_proj: MatWeight,       // [4096, 2048]
        q_gate: MatWeight,       // [4096, 2048]
        k_proj: MatWeight,       // [512, 2048]
        v_proj: MatWeight,       // [512, 2048]
        q_norm: *mut c_void,     // [256] f32
        k_norm: *mut c_void,     // [256] f32
        o_proj: MatWeight,       // [2048, 4096]
    },
}

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub attn: AttnWeights,
    pub mlp_hc: HcWeights,
    pub moe: MoeWeights,
}

pub struct Qwen4HipEngine {
    pub module: HipModule,
    pub k: Kernels,
    pub stream: HipStream,
    pub rope: RopeTable,
    pub slot: SlotState,
    pub scratch: DecodeScratch,
    pub hc_lowrank: UnifiedBuf<f32>,    // [256]
    pub hc_gate: UnifiedBuf<f32>,       // [8192]
    pub router_logits: UnifiedBuf<f32>, // [256]
    pub qkvzab_buf: UnifiedBuf<f32>,    // [12352] fused GDN output
    pub qsa_qg_buf: UnifiedBuf<f32>,    // [8192] fused QSA Q+Gate output
    pub d_pos: UnifiedBuf<i32>,         // [1] dynamic pos for HIP Graph
    pub decode_graph: Option<HipGraphExec>,
    pub layers: Vec<LayerWeights>,
    pub final_hc_norm: *mut c_void,
    pub final_hc_down: MatWeight,
    pub final_hc_up: MatWeight,
    pub lm_head: MatWeight,
    pub embed_bf16: *const u16,         // [VOCAB_SIZE, HIDDEN] in UnifiedBuf
    pub ple: Option<super::ple::PleLayer1>,
    pub repacked_g3_bufs: Vec<GpuBuf<u8>>,
}

impl Qwen4HipEngine {
    /// Execute one full 40-layer autoregressive decode step (M=1) on gfx1151.
    /// Captures ALL 40 layers + Final HC + LM Head + Argmax into 1 HipGraphExec on first call!
    pub unsafe fn step_token(&mut self, token_id: u32) -> u32 {
        let pos = self.slot.pos;
        self.d_pos.as_mut_slice()[0] = pos as i32;

        // Zero-copy token embedding -> replicate across 4 Hyper-Connection streams
        if let Some(ple) = self.ple.as_mut() { ple.fill_ple_vecs(&[token_id], true); }
        let emb_row = std::slice::from_raw_parts(
            self.embed_bf16.add((token_id as usize) * HIDDEN),
            HIDDEN,
        );
        let h_slice = self.scratch.h_stream.as_mut_slice();
        for s in 0..HC_STREAMS {
            let base = s * HIDDEN;
            for i in 0..HIDDEN {
                h_slice[base + i] = f32::from_bits((emb_row[i] as u32) << 16);
            }
        }

        if self.decode_graph.is_none() {
            self.stream.begin_capture();
            self.enqueue_40_layers();
            self.decode_graph = Some(self.stream.end_capture());
        }
        self.decode_graph.as_ref().unwrap().launch(&self.stream);
        self.stream.sync();
        self.slot.pos += 1;
        self.scratch.out_tok.as_slice()[0] as u32
    }

    unsafe fn enqueue_40_layers(&self) {
        let mut has_prev: c_int = 0;
        let mut m_one: c_int = 1;
        let mut n_inter: c_int = MOE_INTER as c_int;
        let mut n_hidden: c_int = HIDDEN as c_int;
        let qkv_ptr = self.qkvzab_buf.as_ptr();
        let z_ptr   = (qkv_ptr as *mut f32).add(8192) as *mut c_void;
        let a_ptr   = (qkv_ptr as *mut f32).add(12288) as *mut c_void;
        let b_ptr   = (qkv_ptr as *mut f32).add(12320) as *mut c_void;
        let qsa_q_ptr = self.qsa_qg_buf.as_ptr();
        let qsa_g_ptr = (qsa_q_ptr as *mut f32).add(4096) as *mut c_void;

        for (lidx, layer) in self.layers.iter().enumerate() {
            if lidx == 1 {
                if let Some(ple) = self.ple.as_ref() {
                    ple.apply_layer1(&self.k, None, &self.stream, self.scratch.h_stream.as_ptr(), self.scratch.block_out.as_ptr(), self.scratch.inj.as_ptr(), 1);
                    has_prev = 0;
                }
            }
            self.run_hc(&layer.attn_hc, has_prev);
            has_prev = 1;

            match &layer.attn {
                AttnWeights::Gdn {
                    gdn_idx, in_qkv, w_conv, a_log, dt_bias, norm_w, out_proj, ..
                } => {
                    // 1 SINGLE FUSED LAUNCH for QKV + Z + a + b (12352 x 2048)!
                    launch_mat_gemv(&self.k, &self.stream, *in_qkv, self.scratch.block_in.as_ptr(), qkv_ptr, 12352, HIDDEN);

                    let mut pqkv = qkv_ptr;
                    let mut pwc = *w_conv;
                    let mut pcs = self.slot.gdn_conv[*gdn_idx].as_ptr();
                    let mut pqn = self.scratch.qn.as_ptr();
                    let mut pkn = self.scratch.kn.as_ptr();
                    let mut pvv = self.scratch.vv.as_ptr();
                    let mut a_conv: [*mut c_void; 7] = [
                        (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pwc as *mut *mut c_void) as *mut c_void,
                        (&mut pcs as *mut *mut c_void) as *mut c_void,
                        (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void,
                        (&mut pvv as *mut *mut c_void) as *mut c_void,
                        (&mut m_one as *mut c_int) as *mut c_void,
                    ];
                    self.k.gdn_conv_qk.launch((64, 1, 1), (32, 1, 1), 0, &self.stream, &mut a_conv);

                    let mut pa = a_ptr;
                    let mut pb = b_ptr;
                    let mut pal = *a_log;
                    let mut pdt = *dt_bias;
                    let mut ptem = self.slot.gdn_temporal[*gdn_idx].as_ptr();
                    let mut pco = self.scratch.gdn_core.as_ptr();
                    let mut a_tem: [*mut c_void; 10] = [
                        (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void,
                        (&mut pvv as *mut *mut c_void) as *mut c_void,
                        (&mut pa as *mut *mut c_void) as *mut c_void,
                        (&mut pb as *mut *mut c_void) as *mut c_void,
                        (&mut pal as *mut *mut c_void) as *mut c_void,
                        (&mut pdt as *mut *mut c_void) as *mut c_void,
                        (&mut ptem as *mut *mut c_void) as *mut c_void,
                        (&mut pco as *mut *mut c_void) as *mut c_void,
                        (&mut m_one as *mut c_int) as *mut c_void,
                    ];
                    self.k.gdn_temporal_bf16.launch((32, 32, 1), (128, 1, 1), 0, &self.stream, &mut a_tem);

                    let mut pz = z_ptr;
                    let mut pnw = *norm_w;
                    let mut pgo = self.scratch.gdn_gated.as_ptr();
                    let mut a_gat: [*mut c_void; 4] = [
                        (&mut pco as *mut *mut c_void) as *mut c_void,
                        (&mut pz as *mut *mut c_void) as *mut c_void,
                        (&mut pnw as *mut *mut c_void) as *mut c_void,
                        (&mut pgo as *mut *mut c_void) as *mut c_void,
                    ];
                    self.k.gdn_rmsnorm_gated.launch((32, 1, 1), (32, 1, 1), 0, &self.stream, &mut a_gat);

                    launch_mat_gemv(&self.k, &self.stream, *out_proj, self.scratch.gdn_gated.as_ptr(), self.scratch.block_out.as_ptr(), HIDDEN, 4096);
                }
                AttnWeights::Qsa {
                    qsa_idx, q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, ..
                } => {
                    // 1 SINGLE FUSED LAUNCH for Q + Gate (8192 x 2048)!
                    launch_mat_gemv(&self.k, &self.stream, *q_proj, self.scratch.block_in.as_ptr(), qsa_q_ptr, 8192, HIDDEN);
                    launch_mat_gemv(&self.k, &self.stream, *k_proj, self.scratch.block_in.as_ptr(), self.scratch.qsa_k_raw.as_ptr(), 512, HIDDEN);
                    launch_mat_gemv(&self.k, &self.stream, *v_proj, self.scratch.block_in.as_ptr(), self.scratch.qsa_v_raw.as_ptr(), 512, HIDDEN);

                    let mut pqr = qsa_q_ptr;
                    let mut pkr = self.scratch.qsa_k_raw.as_ptr();
                    let mut pvr = self.scratch.qsa_v_raw.as_ptr();
                    let mut pqn = *q_norm;
                    let mut pkn = *k_norm;
                    let mut pcos = self.rope.cos.as_ptr();
                    let mut psin = self.rope.sin.as_ptr();
                    let mut pqp = self.scratch.qsa_q_post.as_ptr();
                    let mut pkc = self.slot.qsa_k[*qsa_idx].as_ptr();
                    let mut pvc = self.slot.qsa_v[*qsa_idx].as_ptr();
                    let mut pdpos = self.d_pos.as_ptr();
                    let mut a_rk: [*mut c_void; 11] = [
                        (&mut pqr as *mut *mut c_void) as *mut c_void,
                        (&mut pkr as *mut *mut c_void) as *mut c_void,
                        (&mut pvr as *mut *mut c_void) as *mut c_void,
                        (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void,
                        (&mut pcos as *mut *mut c_void) as *mut c_void,
                        (&mut psin as *mut *mut c_void) as *mut c_void,
                        (&mut pqp as *mut *mut c_void) as *mut c_void,
                        (&mut pkc as *mut *mut c_void) as *mut c_void,
                        (&mut pvc as *mut *mut c_void) as *mut c_void,
                        (&mut pdpos as *mut *mut c_void) as *mut c_void,
                    ];
                    self.k.qsa_qk_norm_rope_kv_dyn.launch((18, 1, 1), (32, 1, 1), 0, &self.stream, &mut a_rk);

                    let mut pg = qsa_q_ptr;
                    let mut pexp: *mut c_void = std::ptr::null_mut();
                    let mut pao = self.scratch.qsa_attn.as_ptr();
                    let mut a_qa: [*mut c_void; 7] = [
                        (&mut pqp as *mut *mut c_void) as *mut c_void,
                        (&mut pg as *mut *mut c_void) as *mut c_void,
                        (&mut pkc as *mut *mut c_void) as *mut c_void,
                        (&mut pvc as *mut *mut c_void) as *mut c_void,
                        (&mut pexp as *mut *mut c_void) as *mut c_void,
                        (&mut pao as *mut *mut c_void) as *mut c_void,
                        (&mut pdpos as *mut *mut c_void) as *mut c_void,
                    ];
                    self.k.qsa_sparse_attn_dyn.launch((16, 1, 1), (512, 1, 1), 0, &self.stream, &mut a_qa);
                    launch_mat_gemv(&self.k, &self.stream, *o_proj, self.scratch.qsa_attn.as_ptr(), self.scratch.block_out.as_ptr(), HIDDEN, 4096);
                }
            }

            // --- MLP Hyper-Connection + MoE ---
            self.run_hc(&layer.mlp_hc, 1);

            launch_bf16_gemv(&self.k, &self.stream, layer.moe.router, self.scratch.block_in.as_ptr(), self.router_logits.as_ptr(), NUM_EXPERTS, HIDDEN);
            let mut prl = self.router_logits.as_ptr();
            let mut pei = self.scratch.expert_ids.as_ptr();
            let mut pew = self.scratch.top8_w.as_ptr();
            let mut a_t8: [*mut c_void; 3] = [
                (&mut prl as *mut *mut c_void) as *mut c_void,
                (&mut pei as *mut *mut c_void) as *mut c_void,
                (&mut pew as *mut *mut c_void) as *mut c_void,
            ];
            self.k.topk8_softmax.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_t8);

            let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s; let mut pgts = layer.moe.g_ts;
            let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s; let mut puts = layer.moe.u_ts;
            let mut px = self.scratch.block_in.as_ptr();
            let mut pinter = self.scratch.moe_inter.as_ptr();
            let mut a_gu: [*mut c_void; 11] = [
                (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                (&mut pgts as *mut *mut c_void) as *mut c_void, (&mut pup as *mut *mut c_void) as *mut c_void,
                (&mut pus as *mut *mut c_void) as *mut c_void, (&mut puts as *mut *mut c_void) as *mut c_void,
                (&mut pei as *mut *mut c_void) as *mut c_void, (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut pinter as *mut *mut c_void) as *mut c_void,
                (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            self.k.moe_gate_up_silu.launch(((MOE_INTER / 8) as u32, TOP_K as u32, 1), (256, 1, 1), 0, &self.stream, &mut a_gu);

            let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s; let mut pdts = layer.moe.d_ts;
            let mut py = self.scratch.block_out.as_ptr();
            let mut a_dn: [*mut c_void; 9] = [
                (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                (&mut pdts as *mut *mut c_void) as *mut c_void, (&mut pei as *mut *mut c_void) as *mut c_void,
                (&mut pew as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
            ];
            self.k.moe_down_wsum.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_dn);

            // Fused Shared Expert: 2 launches instead of 5!
            if let (
                MatWeight::Nvfp4 { packed: mut sgp, scales: mut sgs, ts: mut sgts },
                MatWeight::Nvfp4 { packed: mut sup, scales: mut sus, ts: mut suts },
                MatWeight::Nvfp4 { packed: mut sdp, scales: mut sds, ts: mut sdts },
            ) = (layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down) {
                let mut psg = self.scratch.shared_g.as_ptr();
                let mut a_sgu: [*mut c_void; 10] = [
                    (&mut sgp as *mut *mut c_void) as *mut c_void, (&mut sgs as *mut *mut c_void) as *mut c_void,
                    (&mut sgts as *mut f32) as *mut c_void, (&mut sup as *mut *mut c_void) as *mut c_void,
                    (&mut sus as *mut *mut c_void) as *mut c_void, (&mut suts as *mut f32) as *mut c_void,
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut psg as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                self.k.shared_gu_silu.launch(((MOE_INTER / 8) as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_sgu);
                let mut psgw = layer.moe.shared_gate_w;
                let mut a_sdn: [*mut c_void; 9] = [
                    (&mut sdp as *mut *mut c_void) as *mut c_void, (&mut sds as *mut *mut c_void) as *mut c_void,
                    (&mut sdts as *mut f32) as *mut c_void, (&mut psg as *mut *mut c_void) as *mut c_void,
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut psgw as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                self.k.shared_dn_add.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_sdn);
            } else {
                launch_mat_gemv(&self.k, &self.stream, layer.moe.shared_gate, px, self.scratch.shared_g.as_ptr(), MOE_INTER, HIDDEN);
                launch_mat_gemv(&self.k, &self.stream, layer.moe.shared_up,   px, self.scratch.shared_u.as_ptr(), MOE_INTER, HIDDEN);
                let mut psg = self.scratch.shared_g.as_ptr(); let mut psu = self.scratch.shared_u.as_ptr();
                let mut a_sm: [*mut c_void; 4] = [
                    (&mut psg as *mut *mut c_void) as *mut c_void, (&mut psu as *mut *mut c_void) as *mut c_void,
                    (&mut psg as *mut *mut c_void) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                self.k.silu_mul.launch(((MOE_INTER / 256) as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_sm);
                launch_mat_gemv(&self.k, &self.stream, layer.moe.shared_down, psg, self.scratch.shared_out.as_ptr(), HIDDEN, MOE_INTER);
                let mut psgw = layer.moe.shared_gate_w;
                let mut pso = self.scratch.shared_out.as_ptr();
                let mut a_sa: [*mut c_void; 5] = [
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut psgw as *mut *mut c_void) as *mut c_void,
                    (&mut pso as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                self.k.shared_gate_add.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_sa);
            }
        }

        let mut php = self.scratch.h_stream.as_ptr();
        let mut pbo = self.scratch.block_out.as_ptr();
        let mut ppi = self.scratch.inj.as_ptr();
        let mut pnw = self.final_hc_norm;
        let mut pxn = self.scratch.xn.as_ptr();
        let mut a_fhc: [*mut c_void; 7] = [
            (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
            (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
            (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
            (&mut m_one as *mut c_int) as *mut c_void,
        ];
        self.k.hc_combine_norm.launch((4, 1, 1), (128, 1, 1), 0, &self.stream, &mut a_fhc);
        launch_mat_gemv(&self.k, &self.stream, self.final_hc_down, pxn, self.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
        let mut plr = self.hc_lowrank.as_ptr();
        let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
        self.k.hc_lowrank_silu.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_ls);
        launch_mat_gemv(&self.k, &self.stream, self.final_hc_up, self.hc_lowrank.as_ptr(), self.hc_gate.as_ptr(), HC_DIM, HC_RANK);
        let mut pg = self.hc_gate.as_ptr();
        let mut py = self.scratch.block_in.as_ptr();
        let mut a_um: [*mut c_void; 3] = [
            (&mut pg as *mut *mut c_void) as *mut c_void,
            (&mut pxn as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
        ];
        self.k.hc_up_mix.launch((8, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_um);

        launch_mat_gemv(&self.k, &self.stream, self.lm_head, self.scratch.block_in.as_ptr(), self.scratch.logits.as_ptr(), VOCAB_SIZE, HIDDEN);
        launch_argmax(&self.k, &self.stream, self.scratch.logits.as_ptr(), VOCAB_SIZE, self.scratch.out_tok.as_ptr());
    }

    #[inline]
    unsafe fn run_hc(&self, hc: &HcWeights, mut has_prev: c_int) {
        let mut php = self.scratch.h_stream.as_ptr();
        let mut pbo = self.scratch.block_out.as_ptr();
        let mut ppi = self.scratch.inj.as_ptr();
        let mut pnw = hc.norm;
        let mut pxn = self.scratch.xn.as_ptr();
        let mut a_hc: [*mut c_void; 7] = [
            (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
            (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
            (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
            (&mut has_prev as *mut c_int) as *mut c_void,
        ];
        self.k.hc_combine_norm.launch((4, 1, 1), (128, 1, 1), 0, &self.stream, &mut a_hc);
        launch_mat_gemv(&self.k, &self.stream, hc.down,   pxn, self.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
        let mut plr = self.hc_lowrank.as_ptr();
        let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
        self.k.hc_lowrank_silu.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_ls);
        launch_mat_gemv(&self.k, &self.stream, hc.up,     self.hc_lowrank.as_ptr(), self.hc_gate.as_ptr(), HC_DIM, HC_RANK);
        let mut pg = self.hc_gate.as_ptr();
        let mut py = self.scratch.block_in.as_ptr();
        let mut a_um: [*mut c_void; 3] = [
            (&mut pg as *mut *mut c_void) as *mut c_void,
            (&mut pxn as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
        ];
        self.k.hc_up_mix.launch((8, 1, 1), (256, 1, 1), 0, &self.stream, &mut a_um);
        launch_mat_gemv(&self.k, &self.stream, hc.inject, pxn, self.scratch.inj.as_ptr(), HC_STREAMS, HC_DIM);
    }
}

use super::weights::Q4hPack;

impl MatWeight {
    pub fn from_pack(pack: &Q4hPack, key: &str) -> Result<Self, String> {
        if let (Some(p), Some(s), Some(ts)) = (
            pack.ptr(&format!("{key}.nvfp4_p")),
            pack.ptr(&format!("{key}.nvfp4_s")),
            pack.read_f32(&format!("{key}.nvfp4_ts")),
        ) {
            return Ok(MatWeight::Nvfp4 { packed: p, scales: s, ts });
        }
        if let (Some(w), Some(s)) = (
            pack.ptr(&format!("{key}.g4_w")),
            pack.ptr(&format!("{key}.g4_s")),
        ) {
            return Ok(MatWeight::G4 { w, scales: s });
        }
        if let (Some(w), Some(s)) = (
            pack.ptr(&format!("{key}.fp8_w")),
            pack.ptr(&format!("{key}.fp8_s")),
        ) {
            return Ok(MatWeight::Fp8 { w, scales: s });
        }
        if let Some(p) = pack.ptr(key) {
            return Ok(MatWeight::Bf16(p));
        }
        Err(format!("missing tensor '{key}' in .q4h pack"))
    }
}

impl Qwen4HipEngine {
    pub fn from_q4h(hsaco: &[u8], pack: &Q4hPack, max_seq: usize) -> Result<Self, String> {
        let module = HipModule::from_hsaco(hsaco);
        let k = Kernels::load(&module);
        let stream = HipStream::new();
        let rope = RopeTable::build(max_seq, 10_000_000.0);
        let slot = SlotState::alloc(max_seq);
        let scratch = DecodeScratch::alloc();
        let hc_lowrank = UnifiedBuf::alloc(HC_RANK);
        let hc_gate = UnifiedBuf::alloc(HC_DIM);
        let router_logits = UnifiedBuf::alloc(NUM_EXPERTS);
        let qkvzab_buf = UnifiedBuf::alloc(12352);
        let qsa_qg_buf = UnifiedBuf::alloc(8192);
        let d_pos = UnifiedBuf::alloc(1);

        let req = |name: &str| pack.ptr(name).ok_or_else(|| format!("missing '{name}'"));
        // Keep owned f32-converted 1D buffers alive for process lifetime
        let f32_ptr = |name: &str| -> Result<*mut c_void, String> {
            let b = Box::new(load_vec_f32(pack, name)?);
            let p = b.as_ptr();
            Box::leak(b);
            Ok(p)
        };

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for l in 0..NUM_LAYERS {
            let pfx = format!("model.language_model.layers.{l}");
            let attn_hc = HcWeights {
                norm: f32_ptr(&format!("{pfx}.attn_hyper_connection.hc_norm.weight"))?,
                down: MatWeight::from_pack(pack, &format!("{pfx}.attn_hyper_connection.input_mix_weight_down.weight"))?,
                up: MatWeight::from_pack(pack, &format!("{pfx}.attn_hyper_connection.input_mix_weight_up.weight"))?,
                inject: MatWeight::from_pack(pack, &format!("{pfx}.attn_hyper_connection.block_inject_weight.weight"))?,
            };
            let mlp_hc = HcWeights {
                norm: f32_ptr(&format!("{pfx}.mlp_hyper_connection.hc_norm.weight"))?,
                down: MatWeight::from_pack(pack, &format!("{pfx}.mlp_hyper_connection.input_mix_weight_down.weight"))?,
                up: MatWeight::from_pack(pack, &format!("{pfx}.mlp_hyper_connection.input_mix_weight_up.weight"))?,
                inject: MatWeight::from_pack(pack, &format!("{pfx}.mlp_hyper_connection.block_inject_weight.weight"))?,
            };

            let is_qsa = (l % 4) == 3;
            let attn = if is_qsa {
                let idx = qsa_idx;
                qsa_idx += 1;
                AttnWeights::Qsa {
                    qsa_idx: idx,
                    q_proj: MatWeight::from_pack(pack, &format!("{pfx}.self_attn.q_proj.weight"))?,
                    q_gate: MatWeight::from_pack(pack, &format!("{pfx}.self_attn.q_proj.weight"))?,
                    k_proj: MatWeight::from_pack(pack, &format!("{pfx}.self_attn.k_proj.weight"))?,
                    v_proj: MatWeight::from_pack(pack, &format!("{pfx}.self_attn.v_proj.weight"))?,
                    q_norm: f32_ptr(&format!("{pfx}.self_attn.q_norm.weight"))?,
                    k_norm: f32_ptr(&format!("{pfx}.self_attn.k_norm.weight"))?,
                    o_proj: MatWeight::from_pack(pack, &format!("{pfx}.self_attn.o_proj.weight"))?,
                }
            } else {
                let idx = gdn_idx;
                gdn_idx += 1;
                AttnWeights::Gdn {
                    gdn_idx: idx,
                    in_qkv: MatWeight::from_pack(pack, &format!("L{l}.gdn.qkvzab"))
                        .or_else(|_| MatWeight::from_pack(pack, &format!("{pfx}.linear_attn.in_proj_qkv.weight")))?,
                    in_z: MatWeight::from_pack(pack, &format!("L{l}.gdn.qkvzab"))
                        .or_else(|_| MatWeight::from_pack(pack, &format!("{pfx}.linear_attn.in_proj_z.weight")))?,
                    in_a: MatWeight::from_pack(pack, &format!("L{l}.gdn.qkvzab"))
                        .or_else(|_| MatWeight::from_pack(pack, &format!("{pfx}.linear_attn.in_proj_a.weight")))?,
                    in_b: MatWeight::from_pack(pack, &format!("L{l}.gdn.qkvzab"))
                        .or_else(|_| MatWeight::from_pack(pack, &format!("{pfx}.linear_attn.in_proj_b.weight")))?,
                    w_conv: f32_ptr(&format!("{pfx}.linear_attn.conv1d.weight"))?,
                    a_log: f32_ptr(&format!("{pfx}.linear_attn.A_log"))?,
                    dt_bias: f32_ptr(&format!("{pfx}.linear_attn.dt_bias"))?,
                    norm_w: f32_ptr(&format!("{pfx}.linear_attn.norm.weight"))?,
                    out_proj: MatWeight::from_pack(pack, &format!("{pfx}.linear_attn.out_proj.weight"))?,
                }
            };

            let (gu_fmt, g_p, g_s, g_ts, u_p, u_s, u_ts) = if pack.ptr(&format!("L{l}.moe.g_g4w")).is_some() {
                (MoeFmt::G4, req(&format!("L{l}.moe.g_g4w"))?, req(&format!("L{l}.moe.g_g4s"))?, std::ptr::null_mut(),
                 req(&format!("L{l}.moe.u_g4w"))?, req(&format!("L{l}.moe.u_g4s"))?, std::ptr::null_mut())
            } else if pack.ptr(&format!("L{l}.moe.g_g3w")).is_some() {
                (MoeFmt::G3, req(&format!("L{l}.moe.g_g3w"))?, req(&format!("L{l}.moe.g_g3s"))?, std::ptr::null_mut(),
                 req(&format!("L{l}.moe.u_g3w"))?, req(&format!("L{l}.moe.u_g3s"))?, std::ptr::null_mut())
            } else {
                (MoeFmt::Nvfp4, req(&format!("L{l}.moe.g_p"))?, req(&format!("L{l}.moe.g_s"))?, req(&format!("L{l}.moe.g_ts"))?,
                 req(&format!("L{l}.moe.u_p"))?, req(&format!("L{l}.moe.u_s"))?, req(&format!("L{l}.moe.u_ts"))?)
            };
            let (dn_fmt, d_p, d_s, d_ts) = if pack.ptr(&format!("L{l}.moe.d_g4w")).is_some() {
                (MoeFmt::G4, req(&format!("L{l}.moe.d_g4w"))?, req(&format!("L{l}.moe.d_g4s"))?, std::ptr::null_mut())
            } else if pack.ptr(&format!("L{l}.moe.d_g3w")).is_some() {
                (MoeFmt::G3, req(&format!("L{l}.moe.d_g3w"))?, req(&format!("L{l}.moe.d_g3s"))?, std::ptr::null_mut())
            } else {
                (MoeFmt::Nvfp4, req(&format!("L{l}.moe.d_p"))?, req(&format!("L{l}.moe.d_s"))?, req(&format!("L{l}.moe.d_ts"))?)
            };
            let moe = MoeWeights {
                router: req(&format!("{pfx}.mlp.gate.weight"))?,
                g_p, g_s, g_ts, u_p, u_s, u_ts, d_p, d_s, d_ts,
                shared_gate: MatWeight::from_pack(pack, &format!("{pfx}.mlp.shared_expert.gate_proj.weight"))?,
                shared_up: MatWeight::from_pack(pack, &format!("{pfx}.mlp.shared_expert.up_proj.weight"))?,
                shared_down: MatWeight::from_pack(pack, &format!("{pfx}.mlp.shared_expert.down_proj.weight"))?,
                shared_gate_w: f32_ptr(&format!("{pfx}.mlp.shared_expert_gate.weight"))?,
                gu_fmt, dn_fmt,
            };
            layers.push(LayerWeights { attn_hc, attn, mlp_hc, moe });
        }

        let mut repacked_g3_bufs: Vec<GpuBuf<u8>> = Vec::new();
        if std::env::var("REPACK_MOE_DN_G3").is_ok() {
            let repack_fn = module.get_fn("repack_g4_to_g3_moe_dn");
            let n_rows = NUM_EXPERTS * HIDDEN;
            let mut n_repacked = 0usize;
            for l in 2..(NUM_LAYERS - 2) {
                let moe = &mut layers[l].moe;
                if matches!(moe.dn_fmt, MoeFmt::G4) && matches!(moe.gu_fmt, MoeFmt::G3) {
                    let w3 = GpuBuf::<u8>::alloc(n_rows * 12 * 16);
                    let s3 = GpuBuf::<u8>::alloc(n_rows * 4 * 2);
                    let mut pw4 = moe.d_p;
                    let mut ps4 = moe.d_s;
                    let mut pw3 = w3.as_ptr();
                    let mut ps3 = s3.as_ptr();
                    let mut pn: c_int = n_rows as c_int;
                    let mut args: [*mut c_void; 5] = [
                        (&mut pw4 as *mut *mut c_void) as *mut c_void,
                        (&mut ps4 as *mut *mut c_void) as *mut c_void,
                        (&mut pw3 as *mut *mut c_void) as *mut c_void,
                        (&mut ps3 as *mut *mut c_void) as *mut c_void,
                        (&mut pn as *mut c_int) as *mut c_void,
                    ];
                    unsafe {
                        repack_fn.launch((((n_rows + 63) / 64) as u32, 1, 1), (256, 1, 1), 0, &stream, &mut args);
                    }
                    moe.dn_fmt = MoeFmt::G3;
                    moe.d_p = pw3;
                    moe.d_s = ps3;
                    repacked_g3_bufs.push(w3);
                    repacked_g3_bufs.push(s3);
                    n_repacked += 1;
                }
            }
            if n_repacked > 0 {
                stream.sync();
                eprintln!("[qwen4-hip] REPACK_MOE_DN_G3: repacked {n_repacked} layers (L2..L37) moe.d G4->G3 on GPU");
            }
        }

        let final_hc_norm = f32_ptr("model.language_model.hyper_connection_mixer.hc_norm.weight")?;
        let final_hc_down = MatWeight::from_pack(pack, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")?;
        let final_hc_up = MatWeight::from_pack(pack, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")?;
        let lm_head = MatWeight::from_pack(pack, "lm_head.weight")?;
        let embed_bf16 = req("model.language_model.embed_tokens.weight")? as *const u16;

        Ok(Self {
            module, k, stream, rope, slot, scratch, hc_lowrank, hc_gate, router_logits,
            qkvzab_buf, qsa_qg_buf, d_pos, decode_graph: None,
            layers, final_hc_norm, final_hc_down, final_hc_up, lm_head, embed_bf16,
            ple: None,
            repacked_g3_bufs,
        })
    }
}
// Helper to decode small 1D BF16/F32/NVFP4 vectors from Q4hPack into UnifiedBuf<f32> at load time.
fn load_vec_f32(pack: &Q4hPack, key: &str) -> Result<UnifiedBuf<f32>, String> {
    if let Some((dtype, _shape, off, len)) = pack.index.get(key) {
        let raw = &pack.data.as_slice()[*off..*off + *len];
        if dtype == "F32" {
            let mut out = UnifiedBuf::<f32>::alloc(*len / 4);
            for (dst, c) in out.as_mut_slice().iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            return Ok(out);
        } else if dtype == "BF16" {
            let mut out = UnifiedBuf::<f32>::alloc(*len / 2);
            for (dst, c) in out.as_mut_slice().iter_mut().zip(raw.chunks_exact(2)) {
                let h = u16::from_le_bytes([c[0], c[1]]);
                *dst = f32::from_bits((h as u32) << 16);
            }
            return Ok(out);
        }
    }
    // Fallback: NVFP4 1-row vector (e.g., shared_expert_gate.weight [1, 2048])
    if let (Some((_, shp, op, lp)), Some((_, _, os, ls)), Some(ts)) = (
        pack.index.get(&format!("{key}.nvfp4_p")),
        pack.index.get(&format!("{key}.nvfp4_s")),
        pack.read_f32(&format!("{key}.nvfp4_ts")),
    ) {
        let k = shp.last().copied().unwrap_or(0) * 2;
        let p = &pack.data.as_slice()[*op..*op + *lp];
        let s = &pack.data.as_slice()[*os..*os + *ls];
        let mut out = UnifiedBuf::<f32>::alloc(k);
        let dst = out.as_mut_slice();
        for j in 0..k {
            let byte = p[j >> 1];
            let nib = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
            let sv = super::pack::fp8_e4m3_to_f32(s[j >> 4]) * ts;
            dst[j] = super::pack::e2m1_to_f32(nib) * sv;
        }
        return Ok(out);
    }
    Err(format!("missing f32/bf16 vector '{key}'"))
}

impl Qwen4HipEngine {
    /// Stage-by-stage GPU event profiler across all 40 real layers (finds exact ms bottlenecks!)
    pub unsafe fn profile_step(&mut self, token_id: u32) {
        use super::HipEvent;
        self.d_pos.as_mut_slice()[0] = self.slot.pos as i32;
        if let Some(ple) = self.ple.as_mut() { ple.fill_ple_vecs(&[token_id], true); }
        let emb_row = std::slice::from_raw_parts(
            self.embed_bf16.add((token_id as usize) * HIDDEN),
            HIDDEN,
        );
        let h_slice = self.scratch.h_stream.as_mut_slice();
        for s in 0..HC_STREAMS {
            let base = s * HIDDEN;
            for i in 0..HIDDEN { h_slice[base + i] = f32::from_bits((emb_row[i] as u32) << 16); }
        }

        let e0 = HipEvent::new();
        let e1 = HipEvent::new();
        let mut measure = |f: &mut dyn FnMut()| -> f64 {
            e0.record(&self.stream);
            f();
            e1.record(&self.stream);
            e1.sync();
            e0.elapsed_ms(&e1) as f64
        };

        let (mut t_hc, mut t_gdn_p, mut t_gdn_c, mut t_qsa_p, mut t_qsa_a) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut t_router, mut t_moe_gu, mut t_moe_dn, mut t_shared) = (0.0, 0.0, 0.0, 0.0);
        let mut has_prev: c_int = 0;
        let mut m_one: c_int = 1;
        let mut n_inter: c_int = MOE_INTER as c_int;
        let mut n_hidden: c_int = HIDDEN as c_int;
        let qkv_ptr = self.qkvzab_buf.as_ptr();
        let z_ptr   = (qkv_ptr as *mut f32).add(8192) as *mut c_void;
        let a_ptr   = (qkv_ptr as *mut f32).add(12288) as *mut c_void;
        let b_ptr   = (qkv_ptr as *mut f32).add(12320) as *mut c_void;
        let qsa_q_ptr = self.qsa_qg_buf.as_ptr();
        let qsa_g_ptr = (qsa_q_ptr as *mut f32).add(4096) as *mut c_void;

        for layer in &self.layers {
            t_hc += measure(&mut || self.run_hc(&layer.attn_hc, has_prev));
            has_prev = 1;
            match &layer.attn {
                AttnWeights::Gdn { gdn_idx, in_qkv, w_conv, a_log, dt_bias, norm_w, out_proj, .. } => {
                    t_gdn_p += measure(&mut || {
                        launch_mat_gemv(&self.k, &self.stream, *in_qkv, self.scratch.block_in.as_ptr(), qkv_ptr, 12352, HIDDEN);
                    });
                    t_gdn_c += measure(&mut || {
                        let mut pqkv = qkv_ptr; let mut pwc = *w_conv; let mut pcs = self.slot.gdn_conv[*gdn_idx].as_ptr();
                        let mut pqn = self.scratch.qn.as_ptr(); let mut pkn = self.scratch.kn.as_ptr(); let mut pvv = self.scratch.vv.as_ptr();
                        let mut ac: [*mut c_void; 7] = [
                            (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                            (&mut pcs as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                            (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                            (&mut m_one as *mut c_int) as *mut c_void,
                        ];
                        self.k.gdn_conv_qk.launch((64, 1, 1), (32, 1, 1), 0, &self.stream, &mut ac);
                        let mut pa = a_ptr; let mut pb = b_ptr; let mut pal = *a_log; let mut pdt = *dt_bias;
                        let mut ptem = self.slot.gdn_temporal[*gdn_idx].as_ptr(); let mut pco = self.scratch.gdn_core.as_ptr();
                        let mut at: [*mut c_void; 10] = [
                            (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                            (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pa as *mut *mut c_void) as *mut c_void,
                            (&mut pb as *mut *mut c_void) as *mut c_void, (&mut pal as *mut *mut c_void) as *mut c_void,
                            (&mut pdt as *mut *mut c_void) as *mut c_void, (&mut ptem as *mut *mut c_void) as *mut c_void,
                            (&mut pco as *mut *mut c_void) as *mut c_void, (&mut m_one as *mut c_int) as *mut c_void,
                        ];
                        self.k.gdn_temporal_bf16.launch((32, 32, 1), (128, 1, 1), 0, &self.stream, &mut at);
                        let mut pz = z_ptr; let mut pnw = *norm_w; let mut pgo = self.scratch.gdn_gated.as_ptr();
                        let mut ag: [*mut c_void; 4] = [
                            (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pz as *mut *mut c_void) as *mut c_void,
                            (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut pgo as *mut *mut c_void) as *mut c_void,
                        ];
                        self.k.gdn_rmsnorm_gated.launch((32, 1, 1), (32, 1, 1), 0, &self.stream, &mut ag);
                    });
                    t_gdn_p += measure(&mut || {
                        launch_mat_gemv(&self.k, &self.stream, *out_proj, self.scratch.gdn_gated.as_ptr(), self.scratch.block_out.as_ptr(), HIDDEN, 4096);
                    });
                }
                AttnWeights::Qsa { qsa_idx, q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, .. } => {
                    t_qsa_p += measure(&mut || {
                        launch_mat_gemv(&self.k, &self.stream, *q_proj, self.scratch.block_in.as_ptr(), qsa_q_ptr, 8192, HIDDEN);
                        launch_mat_gemv(&self.k, &self.stream, *k_proj, self.scratch.block_in.as_ptr(), self.scratch.qsa_k_raw.as_ptr(), 512, HIDDEN);
                        launch_mat_gemv(&self.k, &self.stream, *v_proj, self.scratch.block_in.as_ptr(), self.scratch.qsa_v_raw.as_ptr(), 512, HIDDEN);
                    });
                    t_qsa_a += measure(&mut || {
                        let mut pqr = qsa_q_ptr; let mut pkr = self.scratch.qsa_k_raw.as_ptr(); let mut pvr = self.scratch.qsa_v_raw.as_ptr();
                        let mut pqn = *q_norm; let mut pkn = *k_norm; let mut pcos = self.rope.cos.as_ptr(); let mut psin = self.rope.sin.as_ptr();
                        let mut pqp = self.scratch.qsa_q_post.as_ptr(); let mut pkc = self.slot.qsa_k[*qsa_idx].as_ptr();
                        let mut pvc = self.slot.qsa_v[*qsa_idx].as_ptr(); let mut pdpos = self.d_pos.as_ptr();
                        let mut ark: [*mut c_void; 11] = [
                            (&mut pqr as *mut *mut c_void) as *mut c_void, (&mut pkr as *mut *mut c_void) as *mut c_void,
                            (&mut pvr as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                            (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pcos as *mut *mut c_void) as *mut c_void,
                            (&mut psin as *mut *mut c_void) as *mut c_void, (&mut pqp as *mut *mut c_void) as *mut c_void,
                            (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                            (&mut pdpos as *mut *mut c_void) as *mut c_void,
                        ];
                        self.k.qsa_qk_norm_rope_kv_dyn.launch((18, 1, 1), (32, 1, 1), 0, &self.stream, &mut ark);
                        let mut pg = qsa_g_ptr; let mut pexp: *mut c_void = std::ptr::null_mut(); let mut pao = self.scratch.qsa_attn.as_ptr();
                        let mut aqa: [*mut c_void; 7] = [
                            (&mut pqp as *mut *mut c_void) as *mut c_void, (&mut pg as *mut *mut c_void) as *mut c_void,
                            (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                            (&mut pexp as *mut *mut c_void) as *mut c_void, (&mut pao as *mut *mut c_void) as *mut c_void,
                            (&mut pdpos as *mut *mut c_void) as *mut c_void,
                        ];
                        self.k.qsa_sparse_attn_dyn.launch((16, 1, 1), (512, 1, 1), 0, &self.stream, &mut aqa);
                    });
                    t_qsa_p += measure(&mut || {
                        launch_mat_gemv(&self.k, &self.stream, *o_proj, self.scratch.qsa_attn.as_ptr(), self.scratch.block_out.as_ptr(), HIDDEN, 4096);
                    });
                }
            }
            t_hc += measure(&mut || self.run_hc(&layer.mlp_hc, 1));
            t_router += measure(&mut || {
                launch_bf16_gemv(&self.k, &self.stream, layer.moe.router, self.scratch.block_in.as_ptr(), self.router_logits.as_ptr(), NUM_EXPERTS, HIDDEN);
                let mut prl = self.router_logits.as_ptr(); let mut pei = self.scratch.expert_ids.as_ptr(); let mut pew = self.scratch.top8_w.as_ptr();
                let mut at8: [*mut c_void; 3] = [
                    (&mut prl as *mut *mut c_void) as *mut c_void, (&mut pei as *mut *mut c_void) as *mut c_void,
                    (&mut pew as *mut *mut c_void) as *mut c_void,
                ];
                self.k.topk8_softmax.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut at8);
            });
            t_moe_gu += measure(&mut || {
                let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s; let mut pgts = layer.moe.g_ts;
                let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s; let mut puts = layer.moe.u_ts;
                let mut pei = self.scratch.expert_ids.as_ptr(); let mut px = self.scratch.block_in.as_ptr(); let mut pinter = self.scratch.moe_inter.as_ptr();
                let mut agu: [*mut c_void; 11] = [
                    (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                    (&mut pgts as *mut *mut c_void) as *mut c_void, (&mut pup as *mut *mut c_void) as *mut c_void,
                    (&mut pus as *mut *mut c_void) as *mut c_void, (&mut puts as *mut *mut c_void) as *mut c_void,
                    (&mut pei as *mut *mut c_void) as *mut c_void, (&mut px as *mut *mut c_void) as *mut c_void,
                    (&mut pinter as *mut *mut c_void) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                self.k.moe_gate_up_silu.launch(((MOE_INTER / 8) as u32, TOP_K as u32, 1), (256, 1, 1), 0, &self.stream, &mut agu);
            });
            t_moe_dn += measure(&mut || {
                let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s; let mut pdts = layer.moe.d_ts;
                let mut pei = self.scratch.expert_ids.as_ptr(); let mut pew = self.scratch.top8_w.as_ptr();
                let mut pinter = self.scratch.moe_inter.as_ptr(); let mut py = self.scratch.block_out.as_ptr();
                let mut adn: [*mut c_void; 9] = [
                    (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                    (&mut pdts as *mut *mut c_void) as *mut c_void, (&mut pei as *mut *mut c_void) as *mut c_void,
                    (&mut pew as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                self.k.moe_down_wsum.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut adn);
            });
            t_shared += measure(&mut || {
                let mut px = self.scratch.block_in.as_ptr(); let mut py = self.scratch.block_out.as_ptr();
                launch_mat_gemv(&self.k, &self.stream, layer.moe.shared_gate, px, self.scratch.shared_g.as_ptr(), MOE_INTER, HIDDEN);
                launch_mat_gemv(&self.k, &self.stream, layer.moe.shared_up,   px, self.scratch.shared_u.as_ptr(), MOE_INTER, HIDDEN);
                let mut psg = self.scratch.shared_g.as_ptr(); let mut psu = self.scratch.shared_u.as_ptr();
                let mut asm: [*mut c_void; 4] = [
                    (&mut psg as *mut *mut c_void) as *mut c_void, (&mut psu as *mut *mut c_void) as *mut c_void,
                    (&mut psg as *mut *mut c_void) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                self.k.silu_mul.launch(((MOE_INTER / 256) as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut asm);
                launch_mat_gemv(&self.k, &self.stream, layer.moe.shared_down, psg, self.scratch.shared_out.as_ptr(), HIDDEN, MOE_INTER);
                let mut psgw = layer.moe.shared_gate_w; let mut pso = self.scratch.shared_out.as_ptr();
                let mut asa: [*mut c_void; 5] = [
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut psgw as *mut *mut c_void) as *mut c_void,
                    (&mut pso as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                self.k.shared_gate_add.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut asa);
            });
        }
        let t_lm = measure(&mut || {
            launch_mat_gemv(&self.k, &self.stream, self.lm_head, self.scratch.block_in.as_ptr(), self.scratch.logits.as_ptr(), VOCAB_SIZE, HIDDEN);
            launch_argmax(&self.k, &self.stream, self.scratch.logits.as_ptr(), VOCAB_SIZE, self.scratch.out_tok.as_ptr());
        });
        let tot = t_hc + t_gdn_p + t_gdn_c + t_qsa_p + t_qsa_a + t_router + t_moe_gu + t_moe_dn + t_shared + t_lm;
        println!("=== 40-Layer Real GPU Stage Profile (total={:.2} ms -> {:.1} tok/s) ===", tot, 1000.0 / tot);
        println!("  80x Hyper-Connections : {:5.2} ms ({:4.1}%)", t_hc, t_hc / tot * 100.0);
        println!("  30x GDN Projections   : {:5.2} ms ({:4.1}%)", t_gdn_p, t_gdn_p / tot * 100.0);
        println!("  30x GDN Core (SSM)    : {:5.2} ms ({:4.1}%)", t_gdn_c, t_gdn_c / tot * 100.0);
        println!("  10x QSA Projections   : {:5.2} ms ({:4.1}%)", t_qsa_p, t_qsa_p / tot * 100.0);
        println!("  10x QSA Attn + RoPE   : {:5.2} ms ({:4.1}%)", t_qsa_a, t_qsa_a / tot * 100.0);
        println!("  40x Router Top-8      : {:5.2} ms ({:4.1}%)", t_router, t_router / tot * 100.0);
        println!("  40x MoE Gate+Up+SiLU  : {:5.2} ms ({:4.1}%)", t_moe_gu, t_moe_gu / tot * 100.0);
        println!("  40x MoE Down+WSum     : {:5.2} ms ({:4.1}%)", t_moe_dn, t_moe_dn / tot * 100.0);
        println!("  40x Shared Expert     : {:5.2} ms ({:4.1}%)", t_shared, t_shared / tot * 100.0);
        println!("  LM Head 248K + Argmax : {:5.2} ms ({:4.1}%)", t_lm, t_lm / tot * 100.0);
    }
}
