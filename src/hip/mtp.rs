// Pure Rust std-only Official Qwen4 1207 Multi-Token Prediction (MTP) 1-layer speculative draft engine
// for AMD ROCm (gfx1151 / gfx1201). Loads /models/qwen4-mtp-1207.q4h (~515 MB) and shares
// target model's embed_bf16, RopeTable, and lm_head. Captures 1 full MTP step into a single HipGraphExec.

#![allow(dead_code)]

use super::engine::{
    launch_argmax, launch_bf16_gemv, launch_mat_gemv, HcWeights, MatWeight, MoeWeights,
    Qwen4HipEngine, HC_DIM, HC_RANK, HC_STREAMS, HIDDEN, MOE_INTER, NUM_EXPERTS, TOP_K,
    VOCAB_SIZE,
};
use super::fast_ops::FastKernels;
use super::weights::Q4hPack;
use super::{GpuBuf, HipFunction, HipGraphExec, HipModule, UnifiedBuf, HIP_MEMCPY_DEVICE_TO_DEVICE};
use std::ffi::{c_int, c_void};
use std::path::Path;

extern "C" {
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

fn load_f32_vec(pack: &Q4hPack, key: &str) -> Result<UnifiedBuf<f32>, String> {
    let (dtype, _shape, off, len) = pack
        .index
        .get(key)
        .ok_or_else(|| format!("missing mtp tensor {key}"))?;
    let bytes = &pack.data.as_slice()[*off..*off + *len];
    if dtype == "F32" {
        let n = len / 4;
        let mut buf = UnifiedBuf::<f32>::alloc(n);
        let dst = buf.as_mut_slice();
        for i in 0..n {
            dst[i] = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }
        Ok(buf)
    } else if dtype == "BF16" {
        let n = len / 2;
        let mut buf = UnifiedBuf::<f32>::alloc(n);
        let dst = buf.as_mut_slice();
        for i in 0..n {
            let h = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            dst[i] = f32::from_bits((h as u32) << 16);
        }
        Ok(buf)
    } else {
        Err(format!("unsupported 1D dtype {dtype} for {key}"))
    }
}

fn load_mat(pack: &Q4hPack, key: &str) -> Result<MatWeight, String> {
    if let (Some(w), Some(s)) = (pack.ptr(&format!("{key}.g4_w")), pack.ptr(&format!("{key}.g4_s"))) {
        return Ok(MatWeight::G4 { w, scales: s });
    }
    let (dtype, _, _, _) = pack
        .index
        .get(key)
        .ok_or_else(|| format!("missing mtp mat {key}"))?;
    let ptr = pack.ptr(key).ok_or_else(|| format!("missing ptr {key}"))?;
    if dtype == "FP8" {
        let sc = pack
            .ptr(&format!("{key}_scale"))
            .ok_or_else(|| format!("missing {key}_scale"))?;
        Ok(MatWeight::Fp8 { w: ptr, scales: sc })
    } else if dtype == "U8" {
        let sc = pack
            .ptr(&format!("{key}_scale"))
            .ok_or_else(|| format!("missing {key}_scale"))?;
        let (_, _, ts_off, _) = pack
            .index
            .get(&format!("{key}_scale_2"))
            .ok_or_else(|| format!("missing {key}_scale_2"))?;
        let b = &pack.data.as_slice()[*ts_off..*ts_off + 4];
        let ts = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        Ok(MatWeight::Nvfp4 { packed: ptr, scales: sc, ts })
    } else if dtype == "BF16" {
        Ok(MatWeight::Bf16(ptr))
    } else {
        Err(format!("unsupported mat dtype {dtype} for {key}"))
    }
}

fn load_f32_scalar(pack: &Q4hPack, key: &str) -> Result<f32, String> {
    let (_, _, off, _) = pack
        .index
        .get(key)
        .ok_or_else(|| format!("missing scalar {key}"))?;
    let b = &pack.data.as_slice()[*off..*off + 4];
    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

pub struct MtpHip {
    pub _pack: Q4hPack,
    pub max_seq: usize,

    // Kernels not in engine.k
    pub rmsnorm_f32: HipFunction,
    pub fp8_gemv_m4: HipFunction,
    pub g4_wave32_fdot2_m4: HipFunction,
    pub g4_qkv_m1: HipFunction,
    pub g3_lm_head_argmax_m1: HipFunction,
    pub g4_lm_head_argmax_m1: HipFunction,
    pub argmax_part160_m1: HipFunction,
    pub hc_combine_only: HipFunction,

    // Weights
    pub pre_fc_norm_emb: UnifiedBuf<f32>,
    pub pre_fc_norm_hid: UnifiedBuf<f32>,
    pub fc_emb: MatWeight,
    pub fc_hid: MatWeight,

    pub attn_hc_norm: UnifiedBuf<f32>,
    pub attn_hc: HcWeights,
    pub mlp_hc_norm: UnifiedBuf<f32>,
    pub mlp_hc: HcWeights,
    pub mix_hc_norm: UnifiedBuf<f32>,
    pub mix_hc_down: MatWeight,
    pub mix_hc_up: MatWeight,

    pub q_proj: MatWeight,
    pub k_proj: MatWeight,
    pub v_proj: MatWeight,
    pub o_proj: MatWeight,
    pub q_norm: UnifiedBuf<f32>,
    pub k_norm: UnifiedBuf<f32>,

    pub moe: MoeWeights,
    pub _g_ts_buf: UnifiedBuf<f32>,
    pub _u_ts_buf: UnifiedBuf<f32>,
    pub _d_ts_buf: UnifiedBuf<f32>,
    pub shared_gate_w: UnifiedBuf<f32>,

    // 1-layer KV cache: [max_seq, 2, 256] BF16
    pub k_cache: GpuBuf<u16>,
    pub v_cache: GpuBuf<u16>,

    // State & Scratch
    pub d_multi: GpuBuf<f32>,       // [8192]
    pub d_embed: UnifiedBuf<f32>,       // [2048]
    pub d_emb_norm: GpuBuf<f32>,    // [2048]
    pub d_emb_fc: GpuBuf<f32>,      // [2048]
    pub d_hid_norm: GpuBuf<f32>,    // [8192]
    pub d_hid_fc: GpuBuf<f32>,      // [8192]
    pub d_h_stream: GpuBuf<f32>,    // [8192]
    pub d_xn: GpuBuf<f32>,          // [8192]
    pub d_lowrank: GpuBuf<f32>,     // [256]
    pub d_hc_gate: GpuBuf<f32>,     // [8192]
    pub d_block_in: GpuBuf<f32>,    // [2048]
    pub d_block_out: GpuBuf<f32>,   // [2048]
    pub d_inj: GpuBuf<f32>,         // [4]
    pub d_qg: GpuBuf<f32>,          // [8192]
    pub d_q_post: GpuBuf<f32>,      // [4096]
    pub d_k: GpuBuf<f32>,           // [512]
    pub d_v: GpuBuf<f32>,           // [512]
    pub d_attn: GpuBuf<f32>,        // [4096]
    pub d_router_logits: GpuBuf<f32>, // [256]
    pub d_expert_ids: GpuBuf<i32>,  // [8]
    pub d_top8_w: GpuBuf<f32>,      // [8]
    pub d_moe_inter: GpuBuf<f32>,   // [8 * 512]
    pub d_shared_g: GpuBuf<f32>,    // [512]
    pub d_shared_u: GpuBuf<f32>,    // [512]
    pub d_shared_out: GpuBuf<f32>,  // [2048]
    pub d_sample: GpuBuf<f32>,      // [2048]
    pub d_pos: UnifiedBuf<i32>,         // [1]
    pub d_tok_out: UnifiedBuf<i32>,     // [1]

    pub step_graph: Option<HipGraphExec>,
    pub draft3_graph: Option<HipGraphExec>,
    pub draft3_graph_full: Option<HipGraphExec>,
    pub draft4_graph: Option<HipGraphExec>,
    pub draft7_graph: Option<HipGraphExec>,
    pub use_shortlist: bool,
    pub d_out_hist: UnifiedBuf<i32>,
    pub mtp_embed_step: HipFunction,
    pub repack_g4_to_g3: HipFunction,
    pub g3_wave32_fdot2_m1: HipFunction,
    pub hc_combine_norm_h256_inj_m4: HipFunction,
    pub hc_down_silu_g4_m1: HipFunction,
    pub hc_up_mix_g4_m1: HipFunction,
    pub g4_shared_gu_silu_m1: HipFunction,
    pub g4_shared_dn_add_m1: HipFunction,
    pub d_inj_part: GpuBuf<f32>,
    pub d_shared_sig: GpuBuf<f32>,
    pub lm_g3_w: Option<GpuBuf<u8>>,
    pub lm_g3_s: Option<GpuBuf<u16>>,
}

impl MtpHip {
    pub fn load(module: &HipModule, q4h_path: &Path, max_seq: usize) -> Result<Self, String> {
        let pack = Q4hPack::load(q4h_path)?;

        let pre_fc_norm_emb = load_f32_vec(&pack, "mtp.pre_fc_norm_embedding.weight")?;
        let pre_fc_norm_hid = load_f32_vec(&pack, "mtp.pre_fc_norm_hidden.weight")?;
        let fc_emb = load_mat(&pack, "mtp.fc_embedding.weight")?;
        let fc_hid = load_mat(&pack, "mtp.fc_hidden.weight")?;

        let attn_hc_norm = load_f32_vec(&pack, "mtp.layers.0.attn_hyper_connection.hc_norm.weight")?;
        let attn_hc = HcWeights {
            norm: attn_hc_norm.as_ptr(),
            down: load_mat(&pack, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight")?,
            up: load_mat(&pack, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight")?,
            inject: load_mat(&pack, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight")?,
        };

        let mlp_hc_norm = load_f32_vec(&pack, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight")?;
        let mlp_hc = HcWeights {
            norm: mlp_hc_norm.as_ptr(),
            down: load_mat(&pack, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight")?,
            up: load_mat(&pack, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight")?,
            inject: load_mat(&pack, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight")?,
        };

        let mix_hc_norm = load_f32_vec(&pack, "mtp.hyper_connection_mixer.hc_norm.weight")?;
        let mix_hc_down = load_mat(&pack, "mtp.hyper_connection_mixer.input_mix_weight_down.weight")?;
        let mix_hc_up = load_mat(&pack, "mtp.hyper_connection_mixer.input_mix_weight_up.weight")?;

        let q_proj = load_mat(&pack, "mtp.layers.0.self_attn.q_proj.weight")?;
        let k_proj = load_mat(&pack, "mtp.layers.0.self_attn.k_proj.weight")?;
        let v_proj = load_mat(&pack, "mtp.layers.0.self_attn.v_proj.weight")?;
        let o_proj = load_mat(&pack, "mtp.layers.0.self_attn.o_proj.weight")?;
        let q_norm = load_f32_vec(&pack, "mtp.layers.0.self_attn.q_norm.weight")?;
        let k_norm = load_f32_vec(&pack, "mtp.layers.0.self_attn.k_norm.weight")?;

        let shared_gate_w = load_f32_vec(&pack, "mtp.layers.0.mlp.shared_expert_gate.weight")?;
        let g_ts_val = load_f32_scalar(&pack, "mtp.moe.gate.weight_scale_2")?;
        let u_ts_val = load_f32_scalar(&pack, "mtp.moe.up.weight_scale_2")?;
        let d_ts_val = load_f32_scalar(&pack, "mtp.moe.down.weight_scale_2")?;
        let mut g_ts_buf = UnifiedBuf::<f32>::alloc(NUM_EXPERTS);
        let mut u_ts_buf = UnifiedBuf::<f32>::alloc(NUM_EXPERTS);
        let mut d_ts_buf = UnifiedBuf::<f32>::alloc(NUM_EXPERTS);
        g_ts_buf.as_mut_slice().fill(g_ts_val);
        u_ts_buf.as_mut_slice().fill(u_ts_val);
        d_ts_buf.as_mut_slice().fill(d_ts_val);
        let moe = MoeWeights {
            router: pack.ptr("mtp.layers.0.mlp.gate.weight").ok_or("missing mtp router")?,
            g_p: pack.ptr("mtp.moe.gate.weight").ok_or("missing mtp.moe.gate")?,
            g_s: pack.ptr("mtp.moe.gate.weight_scale").ok_or("missing mtp.moe.gate_scale")?,
            g_ts: g_ts_buf.as_ptr(),
            u_p: pack.ptr("mtp.moe.up.weight").ok_or("missing mtp.moe.up")?,
            u_s: pack.ptr("mtp.moe.up.weight_scale").ok_or("missing mtp.moe.up_scale")?,
            u_ts: u_ts_buf.as_ptr(),
            d_p: pack.ptr("mtp.moe.down.weight").ok_or("missing mtp.moe.down")?,
            d_s: pack.ptr("mtp.moe.down.weight_scale").ok_or("missing mtp.moe.down_scale")?,
            d_ts: d_ts_buf.as_ptr(),
            shared_gate: load_mat(&pack, "mtp.layers.0.mlp.shared_expert.gate_proj.weight")?,
            shared_up: load_mat(&pack, "mtp.layers.0.mlp.shared_expert.up_proj.weight")?,
            shared_down: load_mat(&pack, "mtp.layers.0.mlp.shared_expert.down_proj.weight")?,
            shared_gate_w: shared_gate_w.as_ptr(),
            gu_fmt: super::engine::MoeFmt::Nvfp4,
            dn_fmt: super::engine::MoeFmt::Nvfp4,
        };

        let kv_elems = max_seq * 2 * 256;
        Ok(Self {
            _pack: pack,
            max_seq,
            rmsnorm_f32: module.get_fn("rmsnorm_f32"),
            fp8_gemv_m4: module.get_fn("fp8_gemv_m4"),
            g4_wave32_fdot2_m4: module.get_fn("g4_wave32_fdot2_m4"),
            g4_qkv_m1: module.get_fn("g4_qkv_m1"),
            g3_lm_head_argmax_m1: module.get_fn("g3_lm_head_argmax_m1"),
            g4_lm_head_argmax_m1: module.get_fn("g4_lm_head_argmax_m1"),
            argmax_part160_m1: module.get_fn("argmax_part160_m1"),
            hc_combine_only: module.get_fn("hc_combine_only_f32"),
            pre_fc_norm_emb,
            pre_fc_norm_hid,
            fc_emb,
            fc_hid,
            attn_hc_norm,
            attn_hc,
            mlp_hc_norm,
            mlp_hc,
            mix_hc_norm,
            mix_hc_down,
            mix_hc_up,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            moe,
            _g_ts_buf: g_ts_buf,
            _u_ts_buf: u_ts_buf,
            _d_ts_buf: d_ts_buf,
            shared_gate_w,
            k_cache: GpuBuf::alloc(kv_elems),
            v_cache: GpuBuf::alloc(kv_elems),
            d_multi: GpuBuf::alloc(HC_DIM),
            d_embed: UnifiedBuf::alloc(HIDDEN),
            d_emb_norm: GpuBuf::alloc(HIDDEN),
            d_emb_fc: GpuBuf::alloc(HIDDEN),
            d_hid_norm: GpuBuf::alloc(HC_DIM),
            d_hid_fc: GpuBuf::alloc(HC_DIM),
            d_h_stream: GpuBuf::alloc(HC_DIM),
            d_xn: GpuBuf::alloc(HC_DIM),
            d_lowrank: GpuBuf::alloc(HC_RANK),
            d_hc_gate: GpuBuf::alloc(HC_DIM),
            d_block_in: GpuBuf::alloc(HIDDEN),
            d_block_out: GpuBuf::alloc(HIDDEN),
            d_inj: GpuBuf::alloc(HC_STREAMS),
            d_qg: GpuBuf::alloc(8192),
            d_q_post: GpuBuf::alloc(4096),
            d_k: GpuBuf::alloc(512),
            d_v: GpuBuf::alloc(512),
            d_attn: GpuBuf::alloc(4096),
            d_router_logits: GpuBuf::alloc(NUM_EXPERTS),
            d_expert_ids: GpuBuf::alloc(TOP_K),
            d_top8_w: GpuBuf::alloc(TOP_K),
            d_moe_inter: GpuBuf::alloc(TOP_K * MOE_INTER),
            d_shared_g: GpuBuf::alloc(MOE_INTER),
            d_shared_u: GpuBuf::alloc(MOE_INTER),
            d_shared_out: GpuBuf::alloc(HIDDEN),
            d_sample: GpuBuf::alloc(HIDDEN),
            d_pos: UnifiedBuf::alloc(1),
            d_tok_out: UnifiedBuf::alloc(1),
            step_graph: None,
            draft3_graph: None,
            draft3_graph_full: None,
            draft4_graph: None,
            draft7_graph: None,
            use_shortlist: true,
            d_out_hist: UnifiedBuf::alloc(8),
            mtp_embed_step: module.get_fn("mtp_embed_step"),
            repack_g4_to_g3: module.get_fn("repack_g4_to_g3"),
            g3_wave32_fdot2_m1: module.get_fn("g3_wave32_fdot2_m1"),
            hc_combine_norm_h256_inj_m4: module.get_fn("hc_combine_norm_h256_inj_m4"),
            hc_down_silu_g4_m1: module.get_fn("hc_down_silu_g4_m1"),
            hc_up_mix_g4_m1: module.get_fn("hc_up_mix_g4_m1"),
            g4_shared_gu_silu_m1: module.get_fn("g4_shared_gu_silu_m1"),
            g4_shared_dn_add_m1: module.get_fn("g4_shared_dn_add_m1"),
            d_inj_part: GpuBuf::alloc(16),
            d_shared_sig: GpuBuf::alloc(4),
            lm_g3_w: None,
            lm_g3_s: None,
        })
    }

    pub fn reset(&mut self) {}

    #[inline]
    unsafe fn fill_embed(&mut self, engine: &Qwen4HipEngine, tok: u32) {
        let src = engine.embed_bf16.add((tok as usize) * HIDDEN);
        let dst = self.d_embed.as_mut_slice();
        for i in 0..HIDDEN {
            dst[i] = f32::from_bits((*src.add(i) as u32) << 16);
        }
    }

    pub unsafe fn set_multi_from_dev(&mut self, engine: &Qwen4HipEngine, src_multi_ptr: *const c_void) {
        hipMemcpyAsync(
            self.d_multi.as_ptr(),
            src_multi_ptr,
            HC_DIM * 4,
            HIP_MEMCPY_DEVICE_TO_DEVICE,
            engine.stream.raw,
        );
    }

    unsafe fn launch_pre_fc_and_attn_hc(&self, engine: &Qwen4HipEngine) {
        let mut eps: f32 = 1e-6;
        let mut g1: c_int = 1;

        // 1. gemma_rmsnorm(d_embed, pre_fc_norm_emb, d_emb_norm, 2048) + fc_emb
        let mut n2048: c_int = HIDDEN as c_int;
        let mut pe = self.d_embed.as_ptr();
        let mut pwe = self.pre_fc_norm_emb.as_ptr();
        let mut pen = self.d_emb_norm.as_ptr();
        let mut a_ne: [*mut c_void; 6] = [
            (&mut pe as *mut *mut c_void) as *mut c_void,
            (&mut pwe as *mut *mut c_void) as *mut c_void,
            (&mut pen as *mut *mut c_void) as *mut c_void,
            (&mut n2048 as *mut c_int) as *mut c_void,
            (&mut eps as *mut f32) as *mut c_void,
            (&mut g1 as *mut c_int) as *mut c_void,
        ];
        self.rmsnorm_f32.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ne);
        launch_mat_gemv(&engine.k, &engine.stream, self.fc_emb, pen, self.d_emb_fc.as_ptr(), HIDDEN, HIDDEN);

        // 2. gemma_rmsnorm(d_multi, pre_fc_norm_hid, d_hid_norm, 8192) + fc_hid (4 rows of 2048)
        let mut n8192: c_int = HC_DIM as c_int;
        let mut pm = self.d_multi.as_ptr();
        let mut pwh = self.pre_fc_norm_hid.as_ptr();
        let mut phn = self.d_hid_norm.as_ptr();
        let mut a_nh: [*mut c_void; 6] = [
            (&mut pm as *mut *mut c_void) as *mut c_void,
            (&mut pwh as *mut *mut c_void) as *mut c_void,
            (&mut phn as *mut *mut c_void) as *mut c_void,
            (&mut n8192 as *mut c_int) as *mut c_void,
            (&mut eps as *mut f32) as *mut c_void,
            (&mut g1 as *mut c_int) as *mut c_void,
        ];
        self.rmsnorm_f32.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_nh);
        if let MatWeight::Fp8 { mut w, mut scales } = self.fc_hid {
            let mut py = self.d_hid_fc.as_ptr();
            let mut n_out: c_int = HIDDEN as c_int;
            let mut k_in: c_int = HIDDEN as c_int;
            let mut a_fh: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut phn as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut n_out as *mut c_int) as *mut c_void,
                (&mut k_in as *mut c_int) as *mut c_void,
            ];
            self.fp8_gemv_m4.launch(((HIDDEN / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_fh);
        } else if let MatWeight::G4 { mut w, mut scales } = self.fc_hid {
            let mut ph_m4 = engine.k.h256_m1_f16.as_ptr();
            let mut nblk: c_int = (HC_DIM / 256) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut phn as *mut *mut c_void) as *mut c_void,
                (&mut ph_m4 as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            engine.k.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
            let mut py = self.d_hid_fc.as_ptr();
            let mut n_out: c_int = HIDDEN as c_int;
            let mut k_in: c_int = HIDDEN as c_int;
            let mut a_fh: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph_m4 as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut n_out as *mut c_int) as *mut c_void,
                (&mut k_in as *mut c_int) as *mut c_void,
            ];
            self.g4_wave32_fdot2_m4.launch(((HIDDEN / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_fh);
        } else {
            for s in 0..4 {
                let x_s = (phn as *mut f32).add(s * HIDDEN) as *mut c_void;
                let y_s = (self.d_hid_fc.as_ptr() as *mut f32).add(s * HIDDEN) as *mut c_void;
                launch_mat_gemv(&engine.k, &engine.stream, self.fc_hid, x_s, y_s, HIDDEN, HIDDEN);
            }
        }

        // 3. ATTN HC: combine(d_hid_fc + d_emb_fc, inj=null => scale=1.0) -> d_h_stream, d_xn
        self.run_hc_m1(
            engine,
            self.d_hid_fc.as_ptr(),
            self.d_emb_fc.as_ptr(),
            std::ptr::null_mut(),
            self.attn_hc.norm,
            self.attn_hc.down,
            self.attn_hc.up,
            self.attn_hc.inject,
            self.d_h_stream.as_ptr(),
            self.d_block_in.as_ptr(),
            self.d_inj.as_ptr(),
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_hc_m1(
        &self,
        engine: &Qwen4HipEngine,
        mut ph_prev: *mut c_void,
        mut pbo: *mut c_void,
        mut ppi: *mut c_void,
        mut pnw: *mut c_void,
        down: MatWeight,
        up: MatWeight,
        inject: MatWeight,
        mut ph_out: *mut c_void,
        mut pbi: *mut c_void,
        mut pinj_out: *mut c_void,
        mut has_prev: c_int,
    ) {
        if let (
            MatWeight::G4 { w: mut wd, scales: mut sd },
            MatWeight::G4 { w: mut wu, scales: mut su },
            MatWeight::Bf16(mut winj),
        ) = (down, up, inject) {
            let mut pxn = self.d_xn.as_ptr();
            let mut ph = engine.k.h256_m1_f16.as_ptr();
            let mut pinjp = self.d_inj_part.as_ptr();
            let mut a1: [*mut c_void; 10] = [
                (&mut ph_prev as *mut *mut c_void) as *mut c_void,
                (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void,
                (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut winj as *mut *mut c_void) as *mut c_void,
                (&mut ph_out as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void,
                (&mut has_prev as *mut c_int) as *mut c_void,
            ];
            self.hc_combine_norm_h256_inj_m4.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a1);

            let mut plr = self.d_lowrank.as_ptr();
            let mut a2: [*mut c_void; 6] = [
                (&mut wd as *mut *mut c_void) as *mut c_void,
                (&mut sd as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void,
                (&mut pinj_out as *mut *mut c_void) as *mut c_void,
            ];
            self.hc_down_silu_g4_m1.launch((256, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a2);

            let mut a3: [*mut c_void; 5] = [
                (&mut wu as *mut *mut c_void) as *mut c_void,
                (&mut su as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void,
                (&mut pbi as *mut *mut c_void) as *mut c_void,
            ];
            self.hc_up_mix_g4_m1.launch((128, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a3);
            return;
        }
        let mut pxn = self.d_xn.as_ptr();
        let mut a_hc: [*mut c_void; 7] = [
            (&mut ph_prev as *mut *mut c_void) as *mut c_void,
            (&mut pbo as *mut *mut c_void) as *mut c_void,
            (&mut ppi as *mut *mut c_void) as *mut c_void,
            (&mut pnw as *mut *mut c_void) as *mut c_void,
            (&mut ph_out as *mut *mut c_void) as *mut c_void,
            (&mut pxn as *mut *mut c_void) as *mut c_void,
            (&mut has_prev as *mut c_int) as *mut c_void,
        ];
        engine.k.hc_combine_norm.launch((4, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_hc);
        launch_mat_gemv(&engine.k, &engine.stream, down, pxn, self.d_lowrank.as_ptr(), HC_RANK, HC_DIM);
        if !pinj_out.is_null() {
            launch_mat_gemv(&engine.k, &engine.stream, inject, pxn, pinj_out, HC_STREAMS, HC_DIM);
        }
        let mut plr = self.d_lowrank.as_ptr();
        let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
        engine.k.hc_lowrank_silu.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
        launch_mat_gemv(&engine.k, &engine.stream, up, plr, self.d_hc_gate.as_ptr(), HC_DIM, HC_RANK);
        let mut pg = self.d_hc_gate.as_ptr();
        let mut a_um: [*mut c_void; 3] = [
            (&mut pg as *mut *mut c_void) as *mut c_void,
            (&mut pxn as *mut *mut c_void) as *mut c_void,
            (&mut pbi as *mut *mut c_void) as *mut c_void,
        ];
        engine.k.hc_up_mix.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);
    }

    /// Populate MTP KV cache at `pos` for (multi_ptr, next_tok) without computing Q/MoE/LMHead.
    pub unsafe fn kv_step(
        &mut self,
        engine: &Qwen4HipEngine,
        multi_ptr: *const c_void,
        next_tok: u32,
        pos: usize,
    ) {
        if pos >= self.max_seq {
            return;
        }
        engine.stream.sync();
        if multi_ptr != self.d_multi.as_ptr() {
            hipMemcpyAsync(
                self.d_multi.as_ptr(),
                multi_ptr,
                HC_DIM * 4,
                HIP_MEMCPY_DEVICE_TO_DEVICE,
                engine.stream.raw,
            );
        }
        self.fill_embed(engine, next_tok);
        self.d_pos.as_mut_slice()[0] = pos as i32;

        self.launch_pre_fc_and_attn_hc(engine);
        let pbi = self.d_block_in.as_ptr();
        launch_mat_gemv(&engine.k, &engine.stream, self.k_proj, pbi, self.d_k.as_ptr(), 512, HIDDEN);
        launch_mat_gemv(&engine.k, &engine.stream, self.v_proj, pbi, self.d_v.as_ptr(), 512, HIDDEN);

        let mut pqr = self.d_qg.as_ptr();
        let mut pkr = self.d_k.as_ptr();
        let mut pvr = self.d_v.as_ptr();
        let mut pqn = self.q_norm.as_ptr();
        let mut pkn = self.k_norm.as_ptr();
        let mut pcos = engine.rope.cos.as_ptr();
        let mut psin = engine.rope.sin.as_ptr();
        let mut pqp = self.d_q_post.as_ptr();
        let mut pkc = self.k_cache.as_ptr();
        let mut pvc = self.v_cache.as_ptr();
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
        engine.k.qsa_qk_norm_rope_kv_dyn.launch((18, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_rk);
    }

    unsafe fn record_step_body(&self, engine: &Qwen4HipEngine) {
        // 1. Pre-FC + ATTN HC
        self.launch_pre_fc_and_attn_hc(engine);

        // 2. QSA Attention (16 Q / 2 KV, hd=256, output gate, RoPE 10M)
        let mut pbi = self.d_block_in.as_ptr();
        if let (
            MatWeight::G4 { w: mut wq, scales: mut sq },
            MatWeight::G4 { w: mut wk, scales: mut sk },
            MatWeight::G4 { w: mut wv, scales: mut sv },
        ) = (self.q_proj, self.k_proj, self.v_proj) {
            let mut ph_qkv = engine.k.h256_m1_f16.as_ptr();
            let mut nblk: c_int = (HIDDEN / 256) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut pbi as *mut *mut c_void) as *mut c_void,
                (&mut ph_qkv as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            engine.k.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
            let mut pqg = self.d_qg.as_ptr();
            let mut pk_out = self.d_k.as_ptr();
            let mut pv_out = self.d_v.as_ptr();
            let mut aqkv: [*mut c_void; 10] = [
                (&mut wq as *mut *mut c_void) as *mut c_void, (&mut sq as *mut *mut c_void) as *mut c_void,
                (&mut wk as *mut *mut c_void) as *mut c_void, (&mut sk as *mut *mut c_void) as *mut c_void,
                (&mut wv as *mut *mut c_void) as *mut c_void, (&mut sv as *mut *mut c_void) as *mut c_void,
                (&mut ph_qkv as *mut *mut c_void) as *mut c_void,
                (&mut pqg as *mut *mut c_void) as *mut c_void,
                (&mut pk_out as *mut *mut c_void) as *mut c_void,
                (&mut pv_out as *mut *mut c_void) as *mut c_void,
            ];
            self.g4_qkv_m1.launch(((8192 + 512 + 512) / 8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut aqkv);
        } else {
            launch_mat_gemv(&engine.k, &engine.stream, self.q_proj, pbi, self.d_qg.as_ptr(), 8192, HIDDEN);
            launch_mat_gemv(&engine.k, &engine.stream, self.k_proj, pbi, self.d_k.as_ptr(), 512, HIDDEN);
            launch_mat_gemv(&engine.k, &engine.stream, self.v_proj, pbi, self.d_v.as_ptr(), 512, HIDDEN);
        }

        let mut pqr = self.d_qg.as_ptr();
        let mut pkr = self.d_k.as_ptr();
        let mut pvr = self.d_v.as_ptr();
        let mut pqn = self.q_norm.as_ptr();
        let mut pkn = self.k_norm.as_ptr();
        let mut pcos = engine.rope.cos.as_ptr();
        let mut psin = engine.rope.sin.as_ptr();
        let mut pqp = self.d_q_post.as_ptr();
        let mut pkc = self.k_cache.as_ptr();
        let mut pvc = self.v_cache.as_ptr();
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
        engine.k.qsa_qk_norm_rope_kv_dyn.launch((18, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_rk);

        let mut pg_q = self.d_qg.as_ptr();
        let mut pexp: *mut c_void = std::ptr::null_mut();
        let mut pao = self.d_attn.as_ptr();
        let mut a_qa: [*mut c_void; 7] = [
            (&mut pqp as *mut *mut c_void) as *mut c_void,
            (&mut pg_q as *mut *mut c_void) as *mut c_void,
            (&mut pkc as *mut *mut c_void) as *mut c_void,
            (&mut pvc as *mut *mut c_void) as *mut c_void,
            (&mut pexp as *mut *mut c_void) as *mut c_void,
            (&mut pao as *mut *mut c_void) as *mut c_void,
            (&mut pdpos as *mut *mut c_void) as *mut c_void,
        ];
        engine.k.qsa_sparse_attn_dyn.launch((16, 1, 1), (512, 1, 1), 0, &engine.stream, &mut a_qa);
        launch_mat_gemv(&engine.k, &engine.stream, self.o_proj, pao, self.d_block_out.as_ptr(), HIDDEN, 4096);

        // 3. MLP HC
        self.run_hc_m1(
            engine,
            self.d_h_stream.as_ptr(),
            self.d_block_out.as_ptr(),
            self.d_inj.as_ptr(),
            self.mlp_hc.norm,
            self.mlp_hc.down,
            self.mlp_hc.up,
            self.mlp_hc.inject,
            self.d_h_stream.as_ptr(),
            self.d_block_in.as_ptr(),
            self.d_inj.as_ptr(),
            1,
        );
        let mut pbi2 = self.d_block_in.as_ptr();

        // 4. MoE (256 NVFP4 experts top-8) + Shared Expert (FP8)
        let mut n_hidden: c_int = HIDDEN as c_int;
        let mut n_inter: c_int = MOE_INTER as c_int;
        launch_bf16_gemv(&engine.k, &engine.stream, self.moe.router, pbi2, self.d_router_logits.as_ptr(), NUM_EXPERTS, HIDDEN);
        let mut prl = self.d_router_logits.as_ptr();
        let mut pei = self.d_expert_ids.as_ptr();
        let mut pew = self.d_top8_w.as_ptr();
        let mut a_t8: [*mut c_void; 3] = [
            (&mut prl as *mut *mut c_void) as *mut c_void,
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pew as *mut *mut c_void) as *mut c_void,
        ];
        engine.k.topk8_softmax.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_t8);

        let mut pgp = self.moe.g_p; let mut pgs = self.moe.g_s; let mut pgts = self.moe.g_ts;
        let mut pup = self.moe.u_p; let mut pus = self.moe.u_s; let mut puts = self.moe.u_ts;
        let mut pinter = self.d_moe_inter.as_ptr();
        let mut a_gu: [*mut c_void; 11] = [
            (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
            (&mut pgts as *mut *mut c_void) as *mut c_void, (&mut pup as *mut *mut c_void) as *mut c_void,
            (&mut pus as *mut *mut c_void) as *mut c_void, (&mut puts as *mut *mut c_void) as *mut c_void,
            (&mut pei as *mut *mut c_void) as *mut c_void, (&mut pbi2 as *mut *mut c_void) as *mut c_void,
            (&mut pinter as *mut *mut c_void) as *mut c_void,
            (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
        ];
        engine.k.moe_gate_up_silu.launch(((MOE_INTER / 8) as u32, TOP_K as u32, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);

        let mut pdp = self.moe.d_p; let mut pds = self.moe.d_s; let mut pdts = self.moe.d_ts;
        let mut py = self.d_block_out.as_ptr();
        let mut a_dn: [*mut c_void; 9] = [
            (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
            (&mut pdts as *mut *mut c_void) as *mut c_void, (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pew as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
        ];
        engine.k.moe_down_wsum.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);

        if let (
            MatWeight::G4 { w: mut wg, scales: mut sg },
            MatWeight::G4 { w: mut wu, scales: mut su },
            MatWeight::G4 { w: mut wd, scales: mut sd },
        ) = (self.moe.shared_gate, self.moe.shared_up, self.moe.shared_down) {
            let mut ph_sh = engine.k.h256_m1_f16.as_ptr();
            let mut nblk: c_int = (HIDDEN / 256) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut pbi2 as *mut *mut c_void) as *mut c_void,
                (&mut ph_sh as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            engine.k.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
            let mut psgw = self.moe.shared_gate_w;
            let mut psg = self.d_shared_g.as_ptr();
            let mut psig = self.d_shared_sig.as_ptr();
            let mut a_sgu: [*mut c_void; 9] = [
                (&mut wg as *mut *mut c_void) as *mut c_void, (&mut sg as *mut *mut c_void) as *mut c_void,
                (&mut wu as *mut *mut c_void) as *mut c_void, (&mut su as *mut *mut c_void) as *mut c_void,
                (&mut ph_sh as *mut *mut c_void) as *mut c_void, (&mut pbi2 as *mut *mut c_void) as *mut c_void,
                (&mut psgw as *mut *mut c_void) as *mut c_void, (&mut psg as *mut *mut c_void) as *mut c_void,
                (&mut psig as *mut *mut c_void) as *mut c_void,
            ];
            self.g4_shared_gu_silu_m1.launch(((MOE_INTER / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sgu);
            let mut a_sdn: [*mut c_void; 5] = [
                (&mut wd as *mut *mut c_void) as *mut c_void, (&mut sd as *mut *mut c_void) as *mut c_void,
                (&mut psg as *mut *mut c_void) as *mut c_void, (&mut psig as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
            ];
            self.g4_shared_dn_add_m1.launch(((HIDDEN / 32) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sdn);
        } else {
            launch_mat_gemv(&engine.k, &engine.stream, self.moe.shared_gate, pbi2, self.d_shared_g.as_ptr(), MOE_INTER, HIDDEN);
            launch_mat_gemv(&engine.k, &engine.stream, self.moe.shared_up, pbi2, self.d_shared_u.as_ptr(), MOE_INTER, HIDDEN);
            let mut psg = self.d_shared_g.as_ptr();
            let mut psu = self.d_shared_u.as_ptr();
            let mut a_sm: [*mut c_void; 4] = [
                (&mut psg as *mut *mut c_void) as *mut c_void, (&mut psu as *mut *mut c_void) as *mut c_void,
                (&mut psg as *mut *mut c_void) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
            ];
            engine.k.silu_mul.launch(((MOE_INTER / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sm);
            launch_mat_gemv(&engine.k, &engine.stream, self.moe.shared_down, psg, self.d_shared_out.as_ptr(), HIDDEN, MOE_INTER);
            let mut psgw = self.moe.shared_gate_w;
            let mut pso = self.d_shared_out.as_ptr();
            let mut a_sa: [*mut c_void; 5] = [
                (&mut pbi2 as *mut *mut c_void) as *mut c_void, (&mut psgw as *mut *mut c_void) as *mut c_void,
                (&mut pso as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            engine.k.shared_gate_add.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sa);
        }

        // 5. MIX HC: combines d_h_stream + d_block_out(moe) -> writes NEW d_multi (for next step!) + d_sample!
        self.run_hc_m1(
            engine,
            self.d_h_stream.as_ptr(),
            self.d_block_out.as_ptr(),
            self.d_inj.as_ptr(),
            self.mix_hc_norm.as_ptr(),
            self.mix_hc_down,
            self.mix_hc_up,
            self.attn_hc.inject,
            self.d_multi.as_ptr(),
            self.d_sample.as_ptr(),
            std::ptr::null_mut(),
            1,
        );
        let mut psamp = self.d_sample.as_ptr();

        // 6. Main model LM Head (adaptive 80K shortlist for EN/code, full 248K for CJK/multilingual) + Argmax -> d_tok_out
        let draft_vocab: usize = if let Ok(v) = std::env::var("DRAFT_VOCAB") {
            v.parse().unwrap_or(81920).min(VOCAB_SIZE)
        } else if self.use_shortlist {
            81920
        } else {
            VOCAB_SIZE
        };
        if let (Some(w3), Some(s3)) = (self.lm_g3_w.as_ref(), self.lm_g3_s.as_ref()) {
            let mut px = psamp;
            let mut ph = engine.k.h256_m1_f16.as_ptr();
            let mut nblk: c_int = (HIDDEN / 256) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            engine.k.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
            let mut pw3 = w3.as_ptr();
            let mut ps3 = s3.as_ptr();
            let mut pv = engine.scratch.logits.as_ptr();
            let mut pi = (engine.scratch.logits.as_ptr() as *mut f32).add(160) as *mut c_void;
            let mut pn: c_int = draft_vocab as c_int;
            let mut ag: [*mut c_void; 6] = [
                (&mut pw3 as *mut *mut c_void) as *mut c_void,
                (&mut ps3 as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pv as *mut *mut c_void) as *mut c_void,
                (&mut pi as *mut *mut c_void) as *mut c_void,
                (&mut pn as *mut c_int) as *mut c_void,
            ];
            self.g3_lm_head_argmax_m1.launch((160, 1, 1), (256, 1, 1), 0, &engine.stream, &mut ag);
            let mut pout = self.d_tok_out.as_ptr();
            let mut ar: [*mut c_void; 3] = [
                (&mut pv as *mut *mut c_void) as *mut c_void,
                (&mut pi as *mut *mut c_void) as *mut c_void,
                (&mut pout as *mut *mut c_void) as *mut c_void,
            ];
            self.argmax_part160_m1.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut ar);
        } else if let MatWeight::G4 { mut w, mut scales } = engine.lm_head {
            let mut px = psamp;
            let mut ph = engine.k.h256_m1_f16.as_ptr();
            let mut nblk: c_int = (HIDDEN / 256) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            engine.k.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
            let mut pv = engine.scratch.logits.as_ptr();
            let mut pi = (engine.scratch.logits.as_ptr() as *mut f32).add(160) as *mut c_void;
            let mut pn: c_int = draft_vocab as c_int;
            let mut ag: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pv as *mut *mut c_void) as *mut c_void,
                (&mut pi as *mut *mut c_void) as *mut c_void,
                (&mut pn as *mut c_int) as *mut c_void,
            ];
            self.g4_lm_head_argmax_m1.launch((160, 1, 1), (256, 1, 1), 0, &engine.stream, &mut ag);
            let mut pout = self.d_tok_out.as_ptr();
            let mut ar: [*mut c_void; 3] = [
                (&mut pv as *mut *mut c_void) as *mut c_void,
                (&mut pi as *mut *mut c_void) as *mut c_void,
                (&mut pout as *mut *mut c_void) as *mut c_void,
            ];
            self.argmax_part160_m1.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut ar);
        } else {
            launch_mat_gemv(&engine.k, &engine.stream, engine.lm_head, psamp, engine.scratch.logits.as_ptr(), draft_vocab, HIDDEN);
            launch_argmax(&engine.k, &engine.stream, engine.scratch.logits.as_ptr(), draft_vocab, self.d_tok_out.as_ptr());
        }
    }

    unsafe fn ensure_g3_lm_head(&mut self, engine: &Qwen4HipEngine) {
        if self.lm_g3_w.is_some() || std::env::var("NO_G3_DRAFT_LM").is_ok() { return; }
        if let MatWeight::G4 { w: mut w4, scales: mut s4 } = engine.lm_head {
            let ng3 = HIDDEN / 128;
            let w3 = GpuBuf::<u8>::alloc(VOCAB_SIZE * ng3 * 48);
            let s3 = GpuBuf::<u16>::alloc(VOCAB_SIZE * ng3);
            let mut pw3 = w3.as_ptr();
            let mut ps3 = s3.as_ptr();
            let mut pn: c_int = VOCAB_SIZE as c_int;
            let mut pk: c_int = HIDDEN as c_int;
            let mut args: [*mut c_void; 6] = [
                (&mut w4 as *mut *mut c_void) as *mut c_void,
                (&mut s4 as *mut *mut c_void) as *mut c_void,
                (&mut pw3 as *mut *mut c_void) as *mut c_void,
                (&mut ps3 as *mut *mut c_void) as *mut c_void,
                (&mut pn as *mut c_int) as *mut c_void,
                (&mut pk as *mut c_int) as *mut c_void,
            ];
            self.repack_g4_to_g3.launch((((VOCAB_SIZE + 15) / 16) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut args);
            engine.stream.sync();
            self.lm_g3_w = Some(w3);
            self.lm_g3_s = Some(s3);
        }
    }

    /// Run 3 chained official MTP steps (pos = start_pos - 1 .. start_pos + 1) using HipGraphExec.
    pub unsafe fn draft_3(&mut self, engine: &Qwen4HipEngine, _fk: &FastKernels, cur_tok: u32, start_pos: usize) -> [u32; 3] {
        self.ensure_g3_lm_head(engine);
        let pos_mtp = start_pos.saturating_sub(1);
        self.d_tok_out.as_mut_slice()[0] = cur_tok as i32;
        self.d_pos.as_mut_slice()[0] = pos_mtp as i32;
        let use_short = self.use_shortlist || std::env::var("DRAFT_VOCAB").is_ok();
        let need_cap = if use_short { self.draft3_graph.is_none() } else { self.draft3_graph_full.is_none() };
        if need_cap {
            engine.stream.begin_capture();
            let mut pemb_tbl = engine.embed_bf16 as *mut c_void;
            let mut ptok = self.d_tok_out.as_ptr();
            let mut pemb = self.d_embed.as_ptr();
            let mut ppos = self.d_pos.as_ptr();
            let mut phist = self.d_out_hist.as_ptr();
            for s in 0..3i32 {
                let mut si: c_int = s;
                let mut a_em: [*mut c_void; 6] = [
                    (&mut pemb_tbl as *mut *mut c_void) as *mut c_void,
                    (&mut ptok as *mut *mut c_void) as *mut c_void,
                    (&mut pemb as *mut *mut c_void) as *mut c_void,
                    (&mut ppos as *mut *mut c_void) as *mut c_void,
                    (&mut phist as *mut *mut c_void) as *mut c_void,
                    (&mut si as *mut c_int) as *mut c_void,
                ];
                self.mtp_embed_step.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_em);
                self.record_step_body(engine);
            }
            let g = engine.stream.end_capture();
            if use_short { self.draft3_graph = Some(g); } else { self.draft3_graph_full = Some(g); }
        }
        if use_short {
            self.draft3_graph.as_ref().unwrap().launch(&engine.stream);
        } else {
            self.draft3_graph_full.as_ref().unwrap().launch(&engine.stream);
        }
        engine.stream.sync();
        let h = self.d_out_hist.as_slice();
        let t2 = self.d_tok_out.as_slice()[0] as u32;
        [h[0] as u32, h[1] as u32, t2]
    }

    /// Run 4 chained official MTP steps (pos = start_pos - 1 .. start_pos + 2) using HipGraphExec.
    pub unsafe fn draft_4(&mut self, engine: &Qwen4HipEngine, _fk: &FastKernels, cur_tok: u32, start_pos: usize) -> [u32; 4] {
        self.ensure_g3_lm_head(engine);
        let pos_mtp = start_pos.saturating_sub(1);
        self.d_tok_out.as_mut_slice()[0] = cur_tok as i32;
        self.d_pos.as_mut_slice()[0] = pos_mtp as i32;
        if self.draft4_graph.is_none() {
            engine.stream.begin_capture();
            let mut pemb_tbl = engine.embed_bf16 as *mut c_void;
            let mut ptok = self.d_tok_out.as_ptr();
            let mut pemb = self.d_embed.as_ptr();
            let mut ppos = self.d_pos.as_ptr();
            let mut phist = self.d_out_hist.as_ptr();
            for s in 0..4i32 {
                let mut si: c_int = s;
                let mut a_em: [*mut c_void; 6] = [
                    (&mut pemb_tbl as *mut *mut c_void) as *mut c_void,
                    (&mut ptok as *mut *mut c_void) as *mut c_void,
                    (&mut pemb as *mut *mut c_void) as *mut c_void,
                    (&mut ppos as *mut *mut c_void) as *mut c_void,
                    (&mut phist as *mut *mut c_void) as *mut c_void,
                    (&mut si as *mut c_int) as *mut c_void,
                ];
                self.mtp_embed_step.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_em);
                self.record_step_body(engine);
            }
            self.draft4_graph = Some(engine.stream.end_capture());
        }
        self.draft4_graph.as_ref().unwrap().launch(&engine.stream);
        engine.stream.sync();
        let h = self.d_out_hist.as_slice();
        let t3 = self.d_tok_out.as_slice()[0] as u32;
        [h[0] as u32, h[1] as u32, h[2] as u32, t3]
    }

    /// Run 7 chained official MTP steps (pos = start_pos - 1 .. start_pos + 5) using HipGraphExec.
    pub unsafe fn draft_7(&mut self, engine: &Qwen4HipEngine, _fk: &FastKernels, cur_tok: u32, start_pos: usize) -> [u32; 7] {
        let pos_mtp = start_pos.saturating_sub(1);
        self.d_tok_out.as_mut_slice()[0] = cur_tok as i32;
        self.d_pos.as_mut_slice()[0] = pos_mtp as i32;
        if self.draft7_graph.is_none() {
            engine.stream.begin_capture();
            let mut pemb_tbl = engine.embed_bf16 as *mut c_void;
            let mut ptok = self.d_tok_out.as_ptr();
            let mut pemb = self.d_embed.as_ptr();
            let mut ppos = self.d_pos.as_ptr();
            let mut phist = self.d_out_hist.as_ptr();
            for s in 0..7i32 {
                let mut si: c_int = s;
                let mut a_em: [*mut c_void; 6] = [
                    (&mut pemb_tbl as *mut *mut c_void) as *mut c_void,
                    (&mut ptok as *mut *mut c_void) as *mut c_void,
                    (&mut pemb as *mut *mut c_void) as *mut c_void,
                    (&mut ppos as *mut *mut c_void) as *mut c_void,
                    (&mut phist as *mut *mut c_void) as *mut c_void,
                    (&mut si as *mut c_int) as *mut c_void,
                ];
                self.mtp_embed_step.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_em);
                self.record_step_body(engine);
            }
            self.draft7_graph = Some(engine.stream.end_capture());
        }
        self.draft7_graph.as_ref().unwrap().launch(&engine.stream);
        engine.stream.sync();
        let h = self.d_out_hist.as_slice();
        let t6 = self.d_tok_out.as_slice()[0] as u32;
        [h[0] as u32, h[1] as u32, h[2] as u32, h[3] as u32, h[4] as u32, h[5] as u32, t6]
    }
}
