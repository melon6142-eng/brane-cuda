// High-speed hipBLASLt BF16 WMMA Prefill (26-38.6 TFLOPS) + DFlash2 M=4 Batched Verify & Rollback
// Pure Rust std-only, zero C++ host runtime.

use super::blaslt::HipBlasLt;
use super::engine::{
    AttnWeights, HcWeights, MatWeight, Qwen4HipEngine,
    HC_DIM, HC_RANK, HC_STREAMS, HIDDEN, MOE_INTER, NUM_EXPERTS, TOP_K, VOCAB_SIZE,
};
use super::{GpuBuf, HipEvent, HipFunction, HipGraphExec, HipModule, HipStream, UnifiedBuf};
use std::ffi::{c_int, c_void};

pub const PREFILL_MAX_CHUNK: usize = 2048;

pub struct FastKernels {
    pub nvfp4_dequant_bf16: HipFunction,
    pub f32_to_bf16: HipFunction,
    pub bf16_to_f32: HipFunction,
    pub hc_lowrank_silu_m: HipFunction,
    pub hc_up_mix_m: HipFunction,
    pub nvfp4_dense_m4: HipFunction,
    pub bf16_gemv_m4: HipFunction,
    pub dequant_fp8_to_bf16: HipFunction,
    pub fp8_gemv_m4: HipFunction,
    pub moe_dn_dedup_noatomic_m4: HipFunction,
    pub moe_dn_dedup_h16_m4: HipFunction,
    pub f32_to_f16_vec: HipFunction,
    pub nvfp4_dense_fdot2_m4: HipFunction,
    pub moe_gu_silu_dedup_fdot2_m4: HipFunction,
    pub moe_down_wsum_fdot2_m4: HipFunction,
    pub hc_up_mix_m_f16: HipFunction,
    pub gdn_rmsnorm_strided_f16: HipFunction,
    pub gdn_rmsnorm_h256_f16: HipFunction,
    pub hc_combine_norm_f16: HipFunction,
    pub hc_lowrank_silu_m_f16: HipFunction,
    pub fp8_fdot2_m4: HipFunction,
    pub x_f16_m4: GpuBuf<u16>,
    pub block_in_f16: GpuBuf<u16>,
    pub gdn_gated_f16: GpuBuf<u16>,
    pub xn_f16: GpuBuf<u16>,
    pub hc_lowrank_f16: GpuBuf<u16>,
    pub fwht256_f32_to_f16: HipFunction,
    pub fwht256_f16_to_f16: HipFunction,
    pub fwht256_f32_to_bf16: HipFunction,
    pub fwht256_bf16_inplace: HipFunction,
    pub g4_wave32_fdot2_m4: HipFunction,
    pub g4_wave32_fdot2_m8: HipFunction,
    pub dequant_g4_to_bf16: HipFunction,
    pub g3_dequant_experts_bf16: HipFunction,
    pub zero_f32_buf: HipFunction,
    pub moe_gu_silu_g3_dedup_m4: HipFunction,
    pub moe_dn_g3_dedup_m4: HipFunction,
    pub moe_gu_silu_g4_dedup_m4: HipFunction,
    pub moe_dn_g4_dedup_m4: HipFunction,
    pub moe_gu_silu_g3_dedup_m8: HipFunction,
    pub moe_gu_silu_g4_dedup_m8: HipFunction,
    pub moe_dn_g4_dedup_m8: HipFunction,
    pub h256_f16: GpuBuf<u16>,
    pub moe_slot_out: GpuBuf<f32>,
    pub hc_combine_norm_h256_inj_m4: HipFunction,
    pub hc_combine_norm_h256_inj_fp8_m4: HipFunction,
    pub hc_down_silu_g4_m4: HipFunction,
    pub hc_up_mix_g4_m4: HipFunction,
    pub hc_down_silu_g4_m8: HipFunction,
    pub hc_up_mix_g4_m8: HipFunction,
    pub hc_inj_part: GpuBuf<f32>,
    pub snap_gdn_all: HipFunction,
    pub moe_reduce8_m4: HipFunction,
    pub bf16_gemv_m4_1row: HipFunction,
    pub bf16_gemv_m4_4w: HipFunction,
    pub nvfp4_dense_m8: HipFunction,
    pub bf16_gemv_m8: HipFunction,
    pub moe_build_chunks4_m8: HipFunction,
    pub moe_gu_silu_chunks4_m8: HipFunction,
    pub moe_dn_chunks4_m8: HipFunction,
    pub moe_reduce8_m8: HipFunction,
    pub bf16_gemv_m4_splitk: HipFunction,
    pub moe_build_unique_m4: HipFunction,
    pub moe_gu_silu_dedup_m4: HipFunction,
    pub moe_down_wsum_m_nolut: HipFunction,
    pub moe_build_unique_m8: HipFunction,
    pub moe_gu_silu_dedup_m8: HipFunction,
    pub moe_dn_wsum_dedup_m4: HipFunction,
    pub zero_f32: HipFunction,
    pub topk8_softmax_m: HipFunction,
    pub moe_gate_up_silu_b: HipFunction,
    pub moe_down_wsum_m: HipFunction,
    pub shared_gu_silu_m4: HipFunction,
    pub shared_dn_add_m4: HipFunction,
    pub shared_gu_silu_f16_m4: HipFunction,
    pub shared_dn_add_f16_m4: HipFunction,
    pub gdn_conv_qk_strided: HipFunction,
    pub gdn_temporal_strided: HipFunction,
    pub gdn_rmsnorm_strided: HipFunction,
    pub qsa_qk_norm_rope_kv_m: HipFunction,
    pub qsa_causal_attn_m: HipFunction,
    pub qsa_qk_norm_rope_kv_m_dyn: HipFunction,
    pub qsa_causal_attn_m_dyn: HipFunction,
    pub argmax_m: HipFunction,
    pub scatter_tap_slot: HipFunction,
    pub build_bmm_routing: HipFunction,
    pub shared_gate_add_m: HipFunction,
    pub gather_rows_f32_to_bf16: HipFunction,
    pub silu_mul_bf16: HipFunction,
    pub scatter_wadd_bf16_to_f32: HipFunction,
    pub moe_grouped_gu_silu: HipFunction,
    pub moe_grouped_down_wadd: HipFunction,
    pub moe_wmma_gu_silu: HipFunction,
    pub moe_wmma_down: HipFunction,
    pub moe_reduce_top8: HipFunction,
    pub gather_bmm: HipFunction,
    pub reduce_top8_bmm: HipFunction,
    pub nvfp4_dequant_experts: HipFunction,
    pub qsa_pack_q: HipFunction,
    pub qsa_pack_kv: HipFunction,
    pub qsa_causal_softmax: HipFunction,
    pub qsa_unpack_gate: HipFunction,
    pub gdn_temporal_fast_lds: HipFunction,
    pub gdn_temporal_fast_lds_m4: HipFunction,
    pub shared_dn_out_f16_m4: HipFunction,
    pub moe_reduce8_add_m4: HipFunction,
    pub g4_wave32_fdot2_m5: HipFunction,
    pub bf16_gemv_m5: HipFunction,
    pub hc_down_silu_g4_m5: HipFunction,
    pub hc_up_mix_g4_m5: HipFunction,
    pub moe_build_unique_m5: HipFunction,
    pub moe_gu_silu_g3_dedup_m5: HipFunction,
    pub moe_dn_g3_dedup_m5: HipFunction,
    pub moe_gu_silu_g4_dedup_m5: HipFunction,
    pub moe_dn_g4_dedup_m5: HipFunction,
    pub shared_gu_silu_f16_m5: HipFunction,
    pub shared_dn_add_f16_m5: HipFunction,
    pub shared_dn_out_f16_m5: HipFunction,
    pub gdn_temporal_fast_lds_m5: HipFunction,
    pub g4_persistent_k2048_m4: HipFunction,
    pub g4_persistent_k4096_m4: HipFunction,
    pub g4_qkv_k2048_m4: HipFunction,
    pub g4_lm_head_argmax_m4: HipFunction,
    pub argmax_part160_m4: HipFunction,
}

impl FastKernels {
    pub fn load(m: &HipModule) -> Self {
        Self {
            nvfp4_dequant_bf16: m.get_fn("nvfp4_dequant_bf16"),
            f32_to_bf16: m.get_fn("f32_to_bf16_vec"),
            bf16_to_f32: m.get_fn("bf16_to_f32_vec"),
            hc_lowrank_silu_m: m.get_fn("hc_lowrank_silu_m"),
            hc_up_mix_m: m.get_fn("hc_up_mix_m"),
            nvfp4_dense_m4: m.get_fn("nvfp4_dense_gemv_m4"),
            bf16_gemv_m4: m.get_fn("bf16_gemv_m4"),
            dequant_fp8_to_bf16: m.get_fn("dequant_fp8_to_bf16"),
            fp8_gemv_m4: m.get_fn("fp8_gemv_m4"),
            moe_dn_dedup_noatomic_m4: m.get_fn("moe_dn_dedup_noatomic_m4"),
            moe_dn_dedup_h16_m4: m.get_fn("moe_dn_dedup_h16_m4"),
            f32_to_f16_vec: m.get_fn("f32_to_f16_vec"),
            nvfp4_dense_fdot2_m4: m.get_fn("nvfp4_dense_fdot2_m4"),
            moe_gu_silu_dedup_fdot2_m4: m.get_fn("moe_gu_silu_dedup_fdot2_m4"),
            moe_down_wsum_fdot2_m4: m.get_fn("moe_down_wsum_fdot2_m4"),
            hc_up_mix_m_f16: m.get_fn("hc_up_mix_m_f16"),
            gdn_rmsnorm_strided_f16: m.get_fn("gdn_rmsnorm_gated_strided_f16"),
            gdn_rmsnorm_h256_f16: m.get_fn("gdn_rmsnorm_gated_h256_f16"),
            hc_combine_norm_f16: m.get_fn("hc_combine_norm_f16"),
            hc_lowrank_silu_m_f16: m.get_fn("hc_lowrank_silu_m_f16"),
            fp8_fdot2_m4: m.get_fn("fp8_fdot2_m4"),
            x_f16_m4: GpuBuf::<u16>::alloc(8 * 12352),
            block_in_f16: GpuBuf::<u16>::alloc(8 * HIDDEN),
            gdn_gated_f16: GpuBuf::<u16>::alloc(8 * 4096),
            xn_f16: GpuBuf::<u16>::alloc(8 * HC_DIM),
            hc_lowrank_f16: GpuBuf::<u16>::alloc(8 * HC_RANK),
            fwht256_f32_to_f16: m.get_fn("fwht256_f32_to_f16"),
            fwht256_f16_to_f16: m.get_fn("fwht256_f16_to_f16"),
            fwht256_f32_to_bf16: m.get_fn("fwht256_f32_to_bf16"),
            fwht256_bf16_inplace: m.get_fn("fwht256_bf16_inplace"),
            g4_wave32_fdot2_m4: m.get_fn("g4_wave32_fdot2_m4"),
            g4_wave32_fdot2_m8: m.get_fn("g4_wave32_fdot2_m8"),
            dequant_g4_to_bf16: m.get_fn("dequant_g4_to_bf16"),
            g3_dequant_experts_bf16: m.get_fn("g3_dequant_experts_bf16"),
            zero_f32_buf: m.get_fn("zero_f32_buf"),
            moe_gu_silu_g3_dedup_m4: m.get_fn("moe_gu_silu_g3_dedup_m4"),
            moe_dn_g3_dedup_m4: m.get_fn("moe_dn_g3_dedup_m4"),
            moe_gu_silu_g4_dedup_m4: m.get_fn("moe_gu_silu_g4_dedup_m4"),
            moe_dn_g4_dedup_m4: m.get_fn("moe_dn_g4_dedup_m4"),
            moe_gu_silu_g3_dedup_m8: m.get_fn("moe_gu_silu_g3_dedup_m8"),
            moe_gu_silu_g4_dedup_m8: m.get_fn("moe_gu_silu_g4_dedup_m8"),
            moe_dn_g4_dedup_m8: m.get_fn("moe_dn_g4_dedup_m8"),
            h256_f16: GpuBuf::<u16>::alloc(8 * HC_DIM),
            moe_slot_out: GpuBuf::<f32>::alloc(64 * HIDDEN),
            hc_combine_norm_h256_inj_m4: m.get_fn("hc_combine_norm_h256_inj_m4"),
            hc_combine_norm_h256_inj_fp8_m4: m.get_fn("hc_combine_norm_h256_inj_fp8_m4"),
            hc_down_silu_g4_m4: m.get_fn("hc_down_silu_g4_m4"),
            hc_up_mix_g4_m4: m.get_fn("hc_up_mix_g4_m4"),
            hc_down_silu_g4_m8: m.get_fn("hc_down_silu_g4_m8"),
            hc_up_mix_g4_m8: m.get_fn("hc_up_mix_g4_m8"),
            hc_inj_part: GpuBuf::<f32>::alloc(128),
            snap_gdn_all: m.get_fn("snap_gdn_all"),
            moe_reduce8_m4: m.get_fn("moe_reduce8_m4"),
            bf16_gemv_m4_1row: m.get_fn("bf16_gemv_m4_1row"),
            bf16_gemv_m4_4w: m.get_fn("bf16_gemv_m4_4w"),
            nvfp4_dense_m8: m.get_fn("nvfp4_dense_gemv_m8"),
            bf16_gemv_m8: m.get_fn("bf16_gemv_m8"),
            moe_build_chunks4_m8: m.get_fn("moe_build_chunks4_m8"),
            moe_gu_silu_chunks4_m8: m.get_fn("moe_gu_silu_chunks4_m8"),
            moe_dn_chunks4_m8: m.get_fn("moe_dn_chunks4_m8"),
            moe_reduce8_m8: m.get_fn("moe_reduce8_m8"),
            bf16_gemv_m4_splitk: m.get_fn("bf16_gemv_m4_splitk"),
            moe_build_unique_m4: m.get_fn("moe_build_unique_m4"),
            moe_gu_silu_dedup_m4: m.get_fn("moe_gu_silu_dedup_m4"),
            moe_down_wsum_m_nolut: m.get_fn("moe_down_wsum_m_nolut"),
            moe_build_unique_m8: m.get_fn("moe_build_unique_m8"),
            moe_gu_silu_dedup_m8: m.get_fn("moe_gu_silu_dedup_m8"),
            moe_dn_wsum_dedup_m4: m.get_fn("moe_dn_wsum_dedup_m4"),
            zero_f32: m.get_fn("zero_f32"),
            topk8_softmax_m: m.get_fn("topk8_softmax_m"),
            moe_gate_up_silu_b: m.get_fn("nvfp4_moe_gate_up_silu_batched"),
            moe_down_wsum_m: m.get_fn("nvfp4_moe_down_wsum_m"),
            shared_gu_silu_m4: m.get_fn("nvfp4_shared_gate_up_silu_m4"),
            shared_dn_add_m4: m.get_fn("nvfp4_shared_down_gate_add_m4"),
            shared_gu_silu_f16_m4: m.get_fn("nvfp4_shared_gu_silu_f16_m4"),
            shared_dn_add_f16_m4: m.get_fn("nvfp4_shared_dn_add_f16_m4"),
            gdn_conv_qk_strided: m.get_fn("gdn_conv_qk_strided_f32"),
            gdn_temporal_strided: m.get_fn("gdn_temporal_bf16_strided_f32"),
            gdn_rmsnorm_strided: m.get_fn("gdn_rmsnorm_gated_strided_f32"),
            qsa_qk_norm_rope_kv_m: m.get_fn("qsa_qk_norm_rope_kv_m"),
            qsa_causal_attn_m: m.get_fn("qsa_causal_attn_bf16_m"),
            qsa_qk_norm_rope_kv_m_dyn: m.get_fn("qsa_qk_norm_rope_kv_m_dyn"),
            qsa_causal_attn_m_dyn: m.get_fn("qsa_causal_attn_bf16_m_dyn"),
            argmax_m: m.get_fn("argmax_m"),
            scatter_tap_slot: m.get_fn("scatter_tap_slot_f32"),
            build_bmm_routing: m.get_fn("build_bmm_routing_gpu"),
            shared_gate_add_m: m.get_fn("shared_gate_add_m"),
            gather_rows_f32_to_bf16: m.get_fn("gather_rows_f32_to_bf16"),
            silu_mul_bf16: m.get_fn("silu_mul_bf16"),
            scatter_wadd_bf16_to_f32: m.get_fn("scatter_wadd_bf16_to_f32"),
            moe_grouped_gu_silu: m.get_fn("nvfp4_moe_grouped_gu_silu"),
            moe_grouped_down_wadd: m.get_fn("nvfp4_moe_grouped_down_wadd"),
            moe_wmma_gu_silu: m.get_fn("nvfp4_moe_grouped_wmma_gu_silu"),
            moe_wmma_down: m.get_fn("nvfp4_moe_grouped_wmma_down"),
            moe_reduce_top8: m.get_fn("moe_reduce_top8_f32"),
            gather_bmm: m.get_fn("gather_bmm_f32_to_bf16"),
            reduce_top8_bmm: m.get_fn("reduce_top8_bmm_bf16"),
            nvfp4_dequant_experts: m.get_fn("nvfp4_dequant_experts_bf16"),
            qsa_pack_q: m.get_fn("qsa_pack_q_bf16"),
            qsa_pack_kv: m.get_fn("qsa_pack_kv_bf16"),
            qsa_causal_softmax: m.get_fn("qsa_causal_softmax_bf16"),
            qsa_unpack_gate: m.get_fn("qsa_unpack_gate_f32"),
            gdn_temporal_fast_lds: m.get_fn("gdn_temporal_fast_lds"),
            gdn_temporal_fast_lds_m4: m.get_fn("gdn_temporal_fast_lds_m4"),
            shared_dn_out_f16_m4: m.get_fn("nvfp4_shared_dn_out_f16_m4"),
            moe_reduce8_add_m4: m.get_fn("moe_reduce8_add_m4"),
            g4_wave32_fdot2_m5: m.get_fn("g4_wave32_fdot2_m5"),
            bf16_gemv_m5: m.get_fn("bf16_gemv_m5"),
            hc_down_silu_g4_m5: m.get_fn("hc_down_silu_g4_m5"),
            hc_up_mix_g4_m5: m.get_fn("hc_up_mix_g4_m5"),
            moe_build_unique_m5: m.get_fn("moe_build_unique_m5"),
            moe_gu_silu_g3_dedup_m5: m.get_fn("moe_gu_silu_g3_dedup_m5"),
            moe_dn_g3_dedup_m5: m.get_fn("moe_dn_g3_dedup_m5"),
            moe_gu_silu_g4_dedup_m5: m.get_fn("moe_gu_silu_g4_dedup_m5"),
            moe_dn_g4_dedup_m5: m.get_fn("moe_dn_g4_dedup_m5"),
            shared_gu_silu_f16_m5: m.get_fn("nvfp4_shared_gu_silu_f16_m5"),
            shared_dn_add_f16_m5: m.get_fn("nvfp4_shared_dn_add_f16_m5"),
            shared_dn_out_f16_m5: m.get_fn("nvfp4_shared_dn_out_f16_m5"),
            gdn_temporal_fast_lds_m5: m.get_fn("gdn_temporal_fast_lds_m5"),
            g4_persistent_k2048_m4: m.get_fn("g4_persistent_k2048_m4"),
            g4_persistent_k4096_m4: m.get_fn("g4_persistent_k4096_m4"),
            g4_qkv_k2048_m4: m.get_fn("g4_qkv_k2048_m4"),
            g4_lm_head_argmax_m4: m.get_fn("g4_lm_head_argmax_m4"),
            argmax_part160_m4: m.get_fn("argmax_part160_m4"),
        }
    }
}

/// Workspace for BOTH M=4 speculative verify AND M<=256 hipBLASLt WMMA prefill!
pub struct FastWorkspace {
    pub fk: FastKernels,
    pub blaslt: Option<HipBlasLt>,
    pub blaslt_ws: GpuBuf<u8>,       // 64 MB workspace for hipBLASLt
    pub w_bf16: GpuBuf<u16>,         // [12352 * 2048] = 50.6 MB dequant buffer
    pub a_bf16: GpuBuf<u16>,         // [M * 8192]
    pub c_bf16: GpuBuf<u16>,         // [M * 12352]
    // Batched activation buffers (sized for PREFILL_MAX_CHUNK = 256)
    pub h_stream: GpuBuf<f32>,           // [M, 8192] L2/MALL-cached!
    pub h_stream_host: UnifiedBuf<f32>,  // [M, 8192] CPU embed staging
    pub snap_conv_src_ptrs: UnifiedBuf<u64>,
    pub snap_conv_dst_ptrs: UnifiedBuf<u64>,
    pub snap_temp_src_ptrs: UnifiedBuf<u64>,
    pub snap_temp_dst_ptrs: UnifiedBuf<u64>,
    pub snap_ptrs_init: bool,
    pub xn: GpuBuf<f32>,             // [M, 8192]
    pub hc_lowrank: GpuBuf<f32>,     // [M, 256]
    pub hc_gate: GpuBuf<f32>,        // [M, 8192]
    pub inj: GpuBuf<f32>,            // [M, 4]
    pub block_in: GpuBuf<f32>,       // [M, 2048]
    pub block_out: GpuBuf<f32>,      // [M, 2048]
    pub qkvzab: GpuBuf<f32>,         // [M, 12352]
    pub qn: GpuBuf<f32>,             // [M, 2048]
    pub kn: GpuBuf<f32>,             // [M, 2048]
    pub vv: GpuBuf<f32>,             // [M, 4096]
    pub gdn_core: GpuBuf<f32>,       // [M, 4096]
    pub gdn_gated: GpuBuf<f32>,      // [M, 4096]
    pub qsa_qg: GpuBuf<f32>,         // [M, 8192]
    pub qsa_k: GpuBuf<f32>,          // [M, 512]
    pub qsa_v: GpuBuf<f32>,          // [M, 512]
    pub qsa_q_post: GpuBuf<f32>,     // [M, 4096]
    pub qsa_attn: GpuBuf<f32>,       // [M, 4096]
    pub router_logits: GpuBuf<f32>,  // [M, 256]
    pub expert_ids: GpuBuf<i32>,     // [M, 8]
    pub top8_w: GpuBuf<f32>,         // [M, 8]
    pub moe_inter: GpuBuf<f32>,      // [M, 8, 512]
    pub shared_g: GpuBuf<f32>,       // [M, 512]
    pub shared_u: GpuBuf<f32>,       // [M, 512]
    pub shared_out: GpuBuf<f32>,     // [M, 2048]
    pub logits_m4: GpuBuf<f32>,      // [4, VOCAB_SIZE]
    pub out_toks_m4: UnifiedBuf<i32>,
    pub chunk_eids8: UnifiedBuf<i32>,
    pub chunk_ts8: UnifiedBuf<u32>,
    pub uniq_eids: GpuBuf<i32>,
    pub uniq_slots: GpuBuf<u32>,
    pub uniq_eids8: UnifiedBuf<i32>,
    pub uniq_slots8: UnifiedBuf<u64>,
    pub pf_tap_ctx: GpuBuf<f32>,    // [4]
    // Grouped-expert MoE prefill buffers
    pub grp_offsets: UnifiedBuf<i32>,    // [NUM_EXPERTS + 1]
    pub grp_tok_idx: UnifiedBuf<i32>,    // [M * TOP_K]
    pub grp_tok_w: UnifiedBuf<f32>,      // [M * TOP_K]
    pub tok_to_grp: UnifiedBuf<i32>,     // [M * TOP_K]
    pub moe_out_grp: UnifiedBuf<f32>,    // [M * TOP_K * HIDDEN]
    pub bmm_tok_idx: UnifiedBuf<i32>,    // [256 * 160]
    pub bmm_a_bf16: GpuBuf<u16>,     // [256 * 160 * HIDDEN]
    pub bmm_g_bf16: GpuBuf<u16>,     // [256 * 160 * MOE_INTER]
    pub bmm_u_bf16: GpuBuf<u16>,     // [256 * 160 * MOE_INTER]
    pub bmm_o_bf16: GpuBuf<u16>,     // [256 * 160 * HIDDEN]
    pub qsa_q_bf16: GpuBuf<u16>,     // [2, 8, M, 256]
    pub qsa_k_bf16: GpuBuf<u16>,     // [2, M, 256]
    pub qsa_v_bf16: GpuBuf<u16>,     // [2, M, 256]
    pub qsa_s_bf16: GpuBuf<u16>,     // [8 * M, M]
    pub qsa_o_bf16: GpuBuf<u16>,     // [2, 8, M, 256]
    pub moe_g_bf16: UnifiedBuf<u16>,     // [M * MOE_INTER]
    pub moe_u_bf16: UnifiedBuf<u16>,     // [M * MOE_INTER]
    // Snapshot buffers for exact M=4 GDN state rollback (30 layers, GPU-side UnifiedBuf for 233 GB/s D2D DMA!)
    pub snap_gdn_conv: Vec<GpuBuf<f32>>,
    pub snap_gdn_temporal: Vec<GpuBuf<u16>>,
    pub saved_qkvzab_m4: Vec<GpuBuf<f32>>, // 30 x [4 * 12352]
    pub last_start_pos: usize,
    pub m4_graph: Option<HipGraphExec>,
    pub m4_graph_ctx: usize,
    pub m5_graph: Option<HipGraphExec>,
    pub m8_graph: Option<HipGraphExec>,
    pub commit_graphs: [Option<HipGraphExec>; 7],
    pub aux_stream: HipStream,
    pub ev_mlp_ready: HipEvent,
    pub ev_shared_done: HipEvent,
    // Captured target hidden states for DFlash2 (layers 19, 23, 27, 31, 35)
    pub tap_hidden: [Vec<f32>; 5],
}

impl FastWorkspace {
    pub fn alloc(module: &HipModule) -> Self {
        let m = PREFILL_MAX_CHUNK;
        let blaslt_ws = GpuBuf::<u8>::alloc(64 * 1024 * 1024);
        let blaslt = match HipBlasLt::try_new(blaslt_ws.as_ptr(), 64 * 1024 * 1024) {
            Ok(b) => {
                eprintln!("[qwen4-hip] hipBLASLt BF16 WMMA engine initialized (26-38.6 TFLOPS prefill ready!)");
                Some(b)
            }
            Err(e) => {
                eprintln!("[qwen4-hip] hipBLASLt unavailable ({e}); falling back to M=4 GEMV prefill");
                None
            }
        };
        let mut snap_gdn_conv = Vec::with_capacity(30);
        let mut snap_gdn_temporal = Vec::with_capacity(30);
        let mut saved_qkvzab_m4 = Vec::with_capacity(30);
        for _ in 0..30 {
            snap_gdn_conv.push(GpuBuf::<f32>::alloc(8192 * 3));
            snap_gdn_temporal.push(GpuBuf::<u16>::alloc(32 * 128 * 128));
            saved_qkvzab_m4.push(GpuBuf::<f32>::alloc(8 * 12352));
        }
        Self {
            fk: FastKernels::load(module),
            blaslt,
            blaslt_ws,
            w_bf16: GpuBuf::<u16>::alloc(12352 * 2048),
            a_bf16: GpuBuf::<u16>::alloc(m * 8192),
            c_bf16: GpuBuf::<u16>::alloc(m * 12352),
            h_stream: GpuBuf::<f32>::alloc(m * HC_DIM),
            h_stream_host: UnifiedBuf::<f32>::alloc(m * HC_DIM),
            snap_conv_src_ptrs: UnifiedBuf::<u64>::alloc(30),
            snap_conv_dst_ptrs: UnifiedBuf::<u64>::alloc(30),
            snap_temp_src_ptrs: UnifiedBuf::<u64>::alloc(30),
            snap_temp_dst_ptrs: UnifiedBuf::<u64>::alloc(30),
            snap_ptrs_init: false,
            xn: GpuBuf::<f32>::alloc(m * HC_DIM),
            hc_lowrank: GpuBuf::<f32>::alloc(m * HC_RANK),
            hc_gate: GpuBuf::<f32>::alloc(m * HC_DIM),
            inj: GpuBuf::<f32>::alloc(m * HC_STREAMS),
            block_in: GpuBuf::<f32>::alloc(m * HIDDEN),
            block_out: GpuBuf::<f32>::alloc(m * HIDDEN),
            qkvzab: GpuBuf::<f32>::alloc(m * 12352),
            qn: GpuBuf::<f32>::alloc(m * 2048),
            kn: GpuBuf::<f32>::alloc(m * 2048),
            vv: GpuBuf::<f32>::alloc(m * 4096),
            gdn_core: GpuBuf::<f32>::alloc(m * 4096),
            gdn_gated: GpuBuf::<f32>::alloc(m * 4096),
            qsa_qg: GpuBuf::<f32>::alloc(m * 8192),
            qsa_k: GpuBuf::<f32>::alloc(m * 512),
            qsa_v: GpuBuf::<f32>::alloc(m * 512),
            qsa_q_post: GpuBuf::<f32>::alloc(m * 4096),
            qsa_attn: GpuBuf::<f32>::alloc(m * 4096),
            router_logits: GpuBuf::<f32>::alloc(m * NUM_EXPERTS),
            expert_ids: GpuBuf::<i32>::alloc(m * TOP_K),
            top8_w: GpuBuf::<f32>::alloc(m * TOP_K),
            moe_inter: GpuBuf::<f32>::alloc(m * TOP_K * MOE_INTER),
            shared_g: GpuBuf::<f32>::alloc(m * MOE_INTER),
            shared_u: GpuBuf::<f32>::alloc(m * MOE_INTER),
            shared_out: GpuBuf::<f32>::alloc(m * HIDDEN),
            logits_m4: GpuBuf::<f32>::alloc(8 * VOCAB_SIZE),
            out_toks_m4: UnifiedBuf::<i32>::alloc(8),
            chunk_eids8: UnifiedBuf::<i32>::alloc(64),
            chunk_ts8: UnifiedBuf::<u32>::alloc(64),
            uniq_eids: GpuBuf::<i32>::alloc(32),
            uniq_slots: GpuBuf::<u32>::alloc(32),
            uniq_eids8: UnifiedBuf::<i32>::alloc(64),
            uniq_slots8: UnifiedBuf::<u64>::alloc(64),
            pf_tap_ctx: GpuBuf::<f32>::alloc(PREFILL_MAX_CHUNK * 10240),
            grp_offsets: UnifiedBuf::<i32>::alloc(NUM_EXPERTS + 1),
            grp_tok_idx: UnifiedBuf::<i32>::alloc(m * TOP_K),
            grp_tok_w: UnifiedBuf::<f32>::alloc(m * TOP_K),
            tok_to_grp: UnifiedBuf::<i32>::alloc(m * TOP_K),
            moe_out_grp: UnifiedBuf::<f32>::alloc(m * TOP_K * HIDDEN),
            bmm_tok_idx: UnifiedBuf::<i32>::alloc(NUM_EXPERTS * 160),
            bmm_a_bf16: GpuBuf::<u16>::alloc(NUM_EXPERTS * 160 * HIDDEN),
            bmm_g_bf16: GpuBuf::<u16>::alloc(NUM_EXPERTS * 160 * MOE_INTER),
            bmm_u_bf16: GpuBuf::<u16>::alloc(NUM_EXPERTS * 160 * MOE_INTER),
            bmm_o_bf16: GpuBuf::<u16>::alloc(NUM_EXPERTS * 160 * HIDDEN),
            qsa_q_bf16: GpuBuf::<u16>::alloc(16 * m * 256),
            qsa_k_bf16: GpuBuf::<u16>::alloc(2 * m * 256),
            qsa_v_bf16: GpuBuf::<u16>::alloc(2 * m * 256),
            qsa_s_bf16: GpuBuf::<u16>::alloc(8 * m * m),
            qsa_o_bf16: GpuBuf::<u16>::alloc(16 * m * 256),
            moe_g_bf16: UnifiedBuf::<u16>::alloc(m * MOE_INTER),
            moe_u_bf16: UnifiedBuf::<u16>::alloc(m * MOE_INTER),
            snap_gdn_conv,
            snap_gdn_temporal,
            saved_qkvzab_m4,
            last_start_pos: 0,
            m4_graph: None,
            m4_graph_ctx: 0,
            m5_graph: None,
            m8_graph: None,
            commit_graphs: [None, None, None, None, None, None, None],
            aux_stream: HipStream::new(),
            ev_mlp_ready: HipEvent::new(),
            ev_shared_done: HipEvent::new(),
            tap_hidden: [
                vec![0.0; HIDDEN], vec![0.0; HIDDEN], vec![0.0; HIDDEN],
                vec![0.0; HIDDEN], vec![0.0; HIDDEN],
            ],
        }
    }
}

#[inline]
unsafe fn launch_f32_to_bf16(fk: &FastKernels, s: &HipStream, mut src: *mut c_void, mut dst: *mut c_void, n: usize) {
    let mut ni = n as c_int;
    let mut args: [*mut c_void; 3] = [
        (&mut src as *mut *mut c_void) as *mut c_void,
        (&mut dst as *mut *mut c_void) as *mut c_void,
        (&mut ni as *mut c_int) as *mut c_void,
    ];
    fk.f32_to_bf16.launch((((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
}

#[inline]
unsafe fn launch_bf16_to_f32(fk: &FastKernels, s: &HipStream, mut src: *mut c_void, mut dst: *mut c_void, n: usize) {
    let mut ni = n as c_int;
    let mut args: [*mut c_void; 3] = [
        (&mut src as *mut *mut c_void) as *mut c_void,
        (&mut dst as *mut *mut c_void) as *mut c_void,
        (&mut ni as *mut c_int) as *mut c_void,
    ];
    fk.bf16_to_f32.launch((((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
}

/// Matrix multiply Y[M, N] = X[M, K] @ W[N, K]^T using hipBLASLt BF16 WMMA!
unsafe fn launch_mat_gemm_blaslt(
    ws: &mut FastWorkspace,
    s: &HipStream,
    w: MatWeight,
    x_f32: *mut c_void,
    y_f32: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
) {
    let w_ptr_bf16 = match w {
        MatWeight::Bf16(p) => p,
        MatWeight::Nvfp4 { mut packed, mut scales, mut ts } => {
            let mut dst = ws.w_bf16.as_ptr();
            let mut ni = n as c_int;
            let mut ki = k as c_int;
            let mut args: [*mut c_void; 6] = [
                (&mut packed as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ts as *mut f32) as *mut c_void,
                (&mut dst as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            let blocks = ((n * k + 2047) / 2048) as u32;
            ws.fk.nvfp4_dequant_bf16.launch((blocks, 1, 1), (128, 1, 1), 0, s, &mut args);
            ws.w_bf16.as_ptr()
        }
        MatWeight::G4 { mut w, mut scales } => {
            let mut pout = ws.w_bf16.as_ptr();
            let mut ni = n as c_int;
            let mut ki = k as c_int;
            let mut args: [*mut c_void; 5] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut pout as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            let blocks = (((n * k) / 2 + 255) / 256) as u32;
            ws.fk.dequant_g4_to_bf16.launch((blocks, 1, 1), (256, 1, 1), 0, s, &mut args);
            ws.w_bf16.as_ptr()
        }
        MatWeight::Fp8 { mut w, mut scales } => {
            let mut pout = ws.w_bf16.as_ptr();
            let mut ni = n as c_int;
            let mut ki = k as c_int;
            let mut args: [*mut c_void; 5] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut pout as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            let gx = ((n * k + 255) / 256) as u32;
            ws.fk.dequant_fp8_to_bf16.launch((gx, 1, 1), (256, 1, 1), 0, s, &mut args);
            pout
        }
    };

    if matches!(w, MatWeight::G4 { .. }) {
        let mut nblk = (m * (k / 256)) as c_int;
        let mut px = x_f32; let mut pxb = ws.a_bf16.as_ptr();
        let mut ah: [*mut c_void; 3] = [
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut pxb as *mut *mut c_void) as *mut c_void,
            (&mut nblk as *mut c_int) as *mut c_void,
        ];
        ws.fk.fwht256_f32_to_bf16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, s, &mut ah);
    } else {
        launch_f32_to_bf16(&ws.fk, s, x_f32, ws.a_bf16.as_ptr(), m * k);
    }
    ws.blaslt
        .as_mut()
        .unwrap()
        .gemm_bf16_nt(ws.a_bf16.as_ptr(), w_ptr_bf16, ws.c_bf16.as_ptr(), m, n, k, s.raw())
        .expect("hipblasLtMatmul failed");
    launch_bf16_to_f32(&ws.fk, s, ws.c_bf16.as_ptr(), y_f32, m * n);
}

/// Matrix multiply Y[4, N] = X[4, K] @ W[N, K]^T for M=4 speculative verify (4x weight reuse!).
#[inline]
pub unsafe fn launch_mat_gemv_m8(
    fk: &FastKernels,
    s: &HipStream,
    mat: MatWeight,
    x: *mut c_void,
    y: *mut c_void,
    n: usize,
    k: usize,
) {
    let mut ni = n as c_int;
    let mut ki = k as c_int;
    let mut px = x;
    let mut py = y;
    match mat {
        MatWeight::Nvfp4 { mut packed, mut scales, mut ts } => {
            let mut args: [*mut c_void; 7] = [
                (&mut packed as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ts as *mut f32) as *mut c_void,
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            fk.nvfp4_dense_m8.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
        }
        MatWeight::Bf16(mut w) => {
            let mut args: [*mut c_void; 5] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            fk.bf16_gemv_m8.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
        }
        MatWeight::G4 { mut w, mut scales } => {
            let mut px_g = x; let mut ph = fk.h256_f16.as_ptr();
            let mut nblk = (8 * (k / 256)) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut px_g as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            fk.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, s, &mut ah);
            let mut py_g = y; let mut ni_g = n as c_int; let mut ki_g = k as c_int;
            let mut ag: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut py_g as *mut *mut c_void) as *mut c_void,
                (&mut ni_g as *mut c_int) as *mut c_void,
                (&mut ki_g as *mut c_int) as *mut c_void,
            ];
            fk.g4_wave32_fdot2_m8.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut ag);
        }
        MatWeight::Fp8 { .. } => {
            launch_mat_gemv_m4(fk, s, mat, x, y, n, k);
            let x4 = (x as *mut f32).add(4 * k) as *mut c_void;
            let y4 = (y as *mut f32).add(4 * n) as *mut c_void;
            launch_mat_gemv_m4(fk, s, mat, x4, y4, n, k);
        }
    }
}

pub unsafe fn launch_mat_fdot2_m8_pre(
    fk: &FastKernels, s: &HipStream, mat: MatWeight,
    x_f16: *mut c_void, x_f32: *mut c_void, y: *mut c_void, n: usize, k: usize
) {
    if let MatWeight::G4 { mut w, mut scales } = mat {
        let mut px = x_f16; let mut ph = fk.h256_f16.as_ptr();
        let mut nblk = (8 * (k / 256)) as c_int;
        let mut ah: [*mut c_void; 3] = [
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut nblk as *mut c_int) as *mut c_void,
        ];
        fk.fwht256_f16_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, s, &mut ah);
        let mut py = y; let mut ni = n as c_int; let mut ki = k as c_int;
        let mut ag: [*mut c_void; 6] = [
            (&mut w as *mut *mut c_void) as *mut c_void,
            (&mut scales as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut ni as *mut c_int) as *mut c_void,
            (&mut ki as *mut c_int) as *mut c_void,
        ];
        fk.g4_wave32_fdot2_m8.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut ag);
        return;
    }
    launch_mat_gemv_m8(fk, s, mat, x_f32, y, n, k);
}

pub unsafe fn launch_mat_gemv_m4(
    fk: &FastKernels,
    s: &HipStream,
    w: MatWeight,
    mut x: *mut c_void,
    mut y: *mut c_void,
    n: usize,
    k: usize,
) {
    let mut ni = n as c_int;
    let mut ki = k as c_int;
    match w {
        MatWeight::Nvfp4 { mut packed, mut scales, mut ts } => {
            let mut args: [*mut c_void; 7] = [
                (&mut packed as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ts as *mut f32) as *mut c_void,
                (&mut x as *mut *mut c_void) as *mut c_void,
                (&mut y as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            if n >= 100000 {
                let mut n4k = (4 * k) as c_int;
                let mut pxf = fk.x_f16_m4.as_ptr();
                let mut af: [*mut c_void; 3] = [
                    (&mut x as *mut *mut c_void) as *mut c_void,
                    (&mut pxf as *mut *mut c_void) as *mut c_void,
                    (&mut n4k as *mut c_int) as *mut c_void,
                ];
                fk.f32_to_f16_vec.launch((((4 * k + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut af);
                args[3] = (&mut pxf as *mut *mut c_void) as *mut c_void;
                fk.nvfp4_dense_fdot2_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
            } else {
                fk.nvfp4_dense_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
            }
        }
        MatWeight::Bf16(mut ptr) => {
            let mut args: [*mut c_void; 5] = [
                (&mut ptr as *mut *mut c_void) as *mut c_void,
                (&mut x as *mut *mut c_void) as *mut c_void,
                (&mut y as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            fk.bf16_gemv_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
        }
        MatWeight::G4 { mut w, mut scales } => {
            let mut px_g = x; let mut ph = fk.h256_f16.as_ptr();
            let mut nblk = (4 * (k / 256)) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut px_g as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            fk.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, s, &mut ah);
            let mut py_g = y; let mut ni_g = n as c_int; let mut ki_g = k as c_int;
            let mut ag: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut py_g as *mut *mut c_void) as *mut c_void,
                (&mut ni_g as *mut c_int) as *mut c_void,
                (&mut ki_g as *mut c_int) as *mut c_void,
            ];
            fk.g4_wave32_fdot2_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut ag);
        }
        MatWeight::Fp8 { mut w, mut scales } => {
            let mut args: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut x as *mut *mut c_void) as *mut c_void,
                (&mut y as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            fk.fp8_gemv_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
        }
    }
}


pub unsafe fn launch_mat_fdot2_m4_pre(
    fk: &FastKernels, s: &HipStream, mat: MatWeight,
    x_f16: *mut c_void, x_f32: *mut c_void, y: *mut c_void, n: usize, k: usize
) {
    if let MatWeight::G4 { mut w, mut scales } = mat {
        let mut px = x_f16; let mut ph = fk.h256_f16.as_ptr();
        let mut nblk = (4 * (k / 256)) as c_int;
        let mut ah: [*mut c_void; 3] = [
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut nblk as *mut c_int) as *mut c_void,
        ];
        fk.fwht256_f16_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, s, &mut ah);
        let mut py = y; let mut ni = n as c_int; let mut ki = k as c_int;
        if k == 2048 && n >= 2048 {
            let mut agp: [*mut c_void; 5] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
            ];
            fk.g4_persistent_k2048_m4.launch((160, 1, 1), (256, 1, 1), 0, s, &mut agp);
        } else {
            let mut ag: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            fk.g4_wave32_fdot2_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut ag);
        }
        return;
    }
    if let MatWeight::Fp8 { mut w, mut scales } = mat {
        let mut xf = x_f16; let mut py = y; let mut ni = n as c_int; let mut ki = k as c_int;
        let mut args: [*mut c_void; 6] = [
            (&mut w as *mut *mut c_void) as *mut c_void,
            (&mut scales as *mut *mut c_void) as *mut c_void,
            (&mut xf as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut ni as *mut c_int) as *mut c_void,
            (&mut ki as *mut c_int) as *mut c_void,
        ];
        fk.fp8_fdot2_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
        return;
    }
    if let MatWeight::Nvfp4 { mut packed, mut scales, mut ts } = mat {
        let mut xf = x_f16; let mut py = y; let mut ni = n as c_int; let mut ki = k as c_int;
        let mut args: [*mut c_void; 7] = [
            (&mut packed as *mut *mut c_void) as *mut c_void,
            (&mut scales as *mut *mut c_void) as *mut c_void,
            (&mut ts as *mut f32) as *mut c_void,
            (&mut xf as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut ni as *mut c_int) as *mut c_void,
            (&mut ki as *mut c_int) as *mut c_void,
        ];
        fk.nvfp4_dense_fdot2_m4.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
        return;
    }
    launch_mat_gemv_m4(fk, s, mat, x_f32, y, n, k);
}

unsafe fn run_hc_m4(engine: &Qwen4HipEngine, ws: &FastWorkspace, hc: &HcWeights, mut has_prev: c_int) {
    if let (
        MatWeight::G4 { w: mut wd, scales: mut sd },
        MatWeight::G4 { w: mut wu, scales: mut su },
    ) = (hc.down, hc.up) {
        let mut php = ws.h_stream.as_ptr();
        let mut pbo = ws.block_out.as_ptr();
        let mut ppi = ws.inj.as_ptr();
        let mut pnw = hc.norm;
        let mut pxn = ws.xn.as_ptr();
        let mut ph = ws.fk.h256_f16.as_ptr();
        let mut pinjp = ws.fk.hc_inj_part.as_ptr();
        let mut fused_ok = false;
        if let MatWeight::Fp8 { w: mut winj, scales: mut sinj } = hc.inject {
            let mut a1: [*mut c_void; 11] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut winj as *mut *mut c_void) as *mut c_void, (&mut sinj as *mut *mut c_void) as *mut c_void,
                (&mut php as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
            ];
            ws.fk.hc_combine_norm_h256_inj_fp8_m4.launch((16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a1);
            fused_ok = true;
        } else if let MatWeight::Bf16(mut winj) = hc.inject {
            let mut a1: [*mut c_void; 10] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut winj as *mut *mut c_void) as *mut c_void, (&mut php as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
            ];
            ws.fk.hc_combine_norm_h256_inj_m4.launch((16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a1);
            fused_ok = true;
        }
        if fused_ok {
            let mut plr = ws.hc_lowrank.as_ptr();
            let mut a2: [*mut c_void; 6] = [
                (&mut wd as *mut *mut c_void) as *mut c_void, (&mut sd as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pinjp as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void, (&mut ppi as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.hc_down_silu_g4_m4.launch((128, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a2);

            let mut py = ws.block_in.as_ptr();
            let mut py16 = ws.fk.block_in_f16.as_ptr();
            let mut a3: [*mut c_void; 6] = [
                (&mut wu as *mut *mut c_void) as *mut c_void, (&mut su as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void, (&mut py16 as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.hc_up_mix_g4_m4.launch((128, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a3);
            return;
        }
    }
    let mut php = ws.h_stream.as_ptr();
    let mut pbo = ws.block_out.as_ptr();
    let mut ppi = ws.inj.as_ptr();
    let mut pnw = hc.norm;
    let mut pxn = ws.xn.as_ptr();
    let mut pxn16 = ws.fk.xn_f16.as_ptr();
    let mut a_hc: [*mut c_void; 8] = [
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
        (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut pxn16 as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
    ];
    ws.fk.hc_combine_norm_f16.launch((16, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_hc);
    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, hc.down, pxn16, pxn, ws.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
    let mut plr = ws.hc_lowrank.as_ptr();
    let mut plr16 = ws.fk.hc_lowrank_f16.as_ptr();
    let mut a_ls: [*mut c_void; 2] = [(&mut plr as *mut *mut c_void) as *mut c_void, (&mut plr16 as *mut *mut c_void) as *mut c_void];
    ws.fk.hc_lowrank_silu_m_f16.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, hc.up, plr16, ws.hc_lowrank.as_ptr(), ws.hc_gate.as_ptr(), HC_DIM, HC_RANK);
    let mut pg = ws.hc_gate.as_ptr();
    let mut py = ws.block_in.as_ptr();
    let mut py16 = ws.fk.block_in_f16.as_ptr();
    let mut a_um: [*mut c_void; 4] = [
        (&mut pg as *mut *mut c_void) as *mut c_void,
        (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
        (&mut py16 as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.hc_up_mix_m_f16.launch((8, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);
    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, hc.inject, pxn16, pxn, ws.inj.as_ptr(), HC_STREAMS, HC_DIM);
}

/// Execute 4 tokens in parallel across all 40 layers + Final HC + LM Head + Argmax!
/// Saves GDN snapshots so `commit_m4(engine, ws, n_acc)` can rollback exact state if n_acc < 4.
/// If `dflash_ctx_out` is Some(ptr), captures the 5 target tap layers [20, 24, 28, 32, 36] (post-attn-HC `block_in`)
/// into `[4, 10240]` for DFlash2!
pub unsafe fn step_tokens_m4(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    tokens: &[u32; 4],
    dflash_ctx_out: Option<*mut f32>,
) -> [u32; 4] {
    let start_pos = engine.slot.pos;
    ws.last_start_pos = start_pos;
    engine.d_pos.as_mut_slice()[0] = start_pos as i32;

    // Embed all 4 tokens -> replicate across 4 HC streams (zero-copy UnifiedBuf!)
    if let Some(ple) = engine.ple.as_mut() { ple.fill_ple_vecs(tokens, false); }
    if !ws.snap_ptrs_init {
        for g in 0..30 {
            ws.snap_conv_src_ptrs.as_mut_slice()[g] = engine.slot.gdn_conv[g].as_ptr() as u64;
            ws.snap_conv_dst_ptrs.as_mut_slice()[g] = ws.snap_gdn_conv[g].as_ptr() as u64;
            ws.snap_temp_src_ptrs.as_mut_slice()[g] = engine.slot.gdn_temporal[g].as_ptr() as u64;
            ws.snap_temp_dst_ptrs.as_mut_slice()[g] = ws.snap_gdn_temporal[g].as_ptr() as u64;
        }
        ws.snap_ptrs_init = true;
    }
    let h_slice = ws.h_stream_host.as_mut_slice();
    for m in 0..4 {
        let emb_row = std::slice::from_raw_parts(engine.embed_bf16.add((tokens[m] as usize) * HIDDEN), HIDDEN);
        for s in 0..HC_STREAMS {
            let base = m * HC_DIM + s * HIDDEN;
            for i in 0..HIDDEN {
                h_slice[base + i] = f32::from_bits((emb_row[i] as u32) << 16);
            }
        }
    }
    engine.stream.memcpy_d2d_async(ws.h_stream.as_ptr(), ws.h_stream_host.as_ptr(), 4 * HC_DIM * 4);

    if std::env::var("BRANE_PROF").is_ok() {
        enqueue_m4_body_prof(engine, ws, dflash_ctx_out);
    } else if std::env::var("BRANE_NOGRAPH").is_ok() {
        enqueue_m4_body(engine, ws, dflash_ctx_out);
    } else {
        let ctx_key = dflash_ctx_out.map(|p| p as usize).unwrap_or(0);
        if ws.m4_graph.is_none() || ws.m4_graph_ctx != ctx_key {
            engine.stream.begin_capture();
            enqueue_m4_body(engine, ws, dflash_ctx_out);
            ws.m4_graph = Some(engine.stream.end_capture());
            ws.m4_graph_ctx = ctx_key;
        }
        ws.m4_graph.as_ref().unwrap().launch(&engine.stream);
    }
    engine.stream.sync();

    let s = ws.out_toks_m4.as_slice();
    [s[0] as u32, s[1] as u32, s[2] as u32, s[3] as u32]
}

unsafe fn enqueue_m4_body(engine: &Qwen4HipEngine, ws: &FastWorkspace, dflash_ctx_out: Option<*mut f32>) {
    if let Some(ple) = engine.ple.as_ref() { ple.snapshot(&engine.stream); }
    // 1. Single-kernel vectorized u32x4 snapshot of all 30 GDN states (~0.16 ms vs 3.0 ms!)
    let mut pcs = ws.snap_conv_src_ptrs.as_ptr();
    let mut pcd = ws.snap_conv_dst_ptrs.as_ptr();
    let mut pts = ws.snap_temp_src_ptrs.as_ptr();
    let mut ptd = ws.snap_temp_dst_ptrs.as_ptr();
    let mut a_sn: [*mut c_void; 4] = [
        (&mut pcs as *mut *mut c_void) as *mut c_void,
        (&mut pcd as *mut *mut c_void) as *mut c_void,
        (&mut pts as *mut *mut c_void) as *mut c_void,
        (&mut ptd as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.snap_gdn_all.launch((30, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_sn);

    let mut has_prev: c_int = 0;
    let mut m_four: c_int = 4;
    let mut pdpos = engine.d_pos.as_ptr();
    let mut n_inter: c_int = MOE_INTER as c_int;
    let mut n_hidden: c_int = HIDDEN as c_int;

    for (lidx, layer) in engine.layers.iter().enumerate() {
        if lidx == 1 {
            if let Some(ple) = engine.ple.as_ref() {
                ple.apply_layer1(&engine.k, Some(&ws.fk), &engine.stream, ws.h_stream.as_ptr(), ws.block_out.as_ptr(), ws.inj.as_ptr(), 4);
                has_prev = 0;
            }
        }
        run_hc_m4(engine, ws, &layer.attn_hc, has_prev);
        has_prev = 1;

        // Capture DFlash2 tap_mode=1 (layers 20, 24, 28, 32, 36 post-attn-HC block_in -> [4, 10240])
        if let Some(ctx_ptr) = dflash_ctx_out {
            if let Some(slot) = [20usize, 24, 28, 32, 36].iter().position(|&x| x == lidx) {
                for m in 0..4 {
                    let src = (ws.block_in.as_ptr() as *const f32).add(m * HIDDEN) as *const c_void;
                    let dst = ctx_ptr.add(m * 10240 + slot * HIDDEN) as *mut c_void;
                    engine.stream.memcpy_d2d_async(dst, src, HIDDEN * 4);
                }
            }
        }

        match &layer.attn {
            AttnWeights::Gdn { gdn_idx, in_qkv, w_conv, a_log, dt_bias, norm_w, out_proj, .. } => {
                let qkv_ptr = ws.saved_qkvzab_m4[*gdn_idx].as_ptr();
                launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *in_qkv, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), qkv_ptr, 12352, HIDDEN);

                let mut pqkv = qkv_ptr;
                let mut pwc = *w_conv;
                let mut pcs = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                let mut pqn = ws.qn.as_ptr();
                let mut pkn = ws.kn.as_ptr();
                let mut pvv = ws.vv.as_ptr();
                let mut a_conv: [*mut c_void; 7] = [
                    (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                    (&mut pcs as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                    (&mut m_four as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                let mut pal = *a_log;
                let mut pdt = *dt_bias;
                let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                let mut pco = ws.gdn_core.as_ptr();
                let mut a_tem: [*mut c_void; 9] = [
                    (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                    (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                    (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                    (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                    (&mut m_four as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_temporal_fast_lds_m4.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);

                let mut pnw = *norm_w;
                if let MatWeight::G4 { mut w, mut scales } = *out_proj {
                    let mut ph = ws.fk.h256_f16.as_ptr();
                    let mut a_gat: [*mut c_void; 4] = [
                        (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                    ];
                    ws.fk.gdn_rmsnorm_h256_f16.launch((16, 4, 1), (32, 1, 1), 0, &engine.stream, &mut a_gat);
                    let mut py = ws.block_out.as_ptr();
                    let mut ni: c_int = HIDDEN as c_int;
                    let mut ki: c_int = 4096;
                    let mut ag: [*mut c_void; 6] = [
                        (&mut w as *mut *mut c_void) as *mut c_void, (&mut scales as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                        (&mut ni as *mut c_int) as *mut c_void, (&mut ki as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.g4_wave32_fdot2_m4.launch((((HIDDEN + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut ag);
                } else {
                    let mut pgo = ws.fk.gdn_gated_f16.as_ptr();
                    let mut a_gat: [*mut c_void; 4] = [
                        (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut pgo as *mut *mut c_void) as *mut c_void,
                    ];
                    ws.fk.gdn_rmsnorm_strided_f16.launch((32, 4, 1), (32, 1, 1), 0, &engine.stream, &mut a_gat);
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *out_proj, ws.fk.gdn_gated_f16.as_ptr(), ws.gdn_gated.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
                }
            }
            AttnWeights::Qsa { qsa_idx, q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, .. } => {
                if let (
                    MatWeight::G4 { w: mut wq, scales: mut sq },
                    MatWeight::G4 { w: mut wk, scales: mut sk },
                    MatWeight::G4 { w: mut wv, scales: mut sv },
                ) = (*q_proj, *k_proj, *v_proj) {
                    let mut px = ws.fk.block_in_f16.as_ptr();
                    let mut ph = ws.fk.h256_f16.as_ptr();
                    let mut nblk: c_int = (4 * (HIDDEN / 256)) as c_int;
                    let mut ah: [*mut c_void; 3] = [
                        (&mut px as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void,
                        (&mut nblk as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.fwht256_f16_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
                    let mut pyq = ws.qsa_qg.as_ptr();
                    let mut pyk = ws.qsa_k.as_ptr();
                    let mut pyv = ws.qsa_v.as_ptr();
                    let mut aqkv: [*mut c_void; 10] = [
                        (&mut wq as *mut *mut c_void) as *mut c_void, (&mut sq as *mut *mut c_void) as *mut c_void,
                        (&mut wk as *mut *mut c_void) as *mut c_void, (&mut sk as *mut *mut c_void) as *mut c_void,
                        (&mut wv as *mut *mut c_void) as *mut c_void, (&mut sv as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void,
                        (&mut pyq as *mut *mut c_void) as *mut c_void, (&mut pyk as *mut *mut c_void) as *mut c_void,
                        (&mut pyv as *mut *mut c_void) as *mut c_void,
                    ];
                    ws.fk.g4_qkv_k2048_m4.launch((160, 1, 1), (256, 1, 1), 0, &engine.stream, &mut aqkv);
                } else {
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *q_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_qg.as_ptr(), 8192, HIDDEN);
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *k_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_k.as_ptr(), 512, HIDDEN);
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *v_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_v.as_ptr(), 512, HIDDEN);
                }

                let mut pqr = ws.qsa_qg.as_ptr(); let mut pkr = ws.qsa_k.as_ptr(); let mut pvr = ws.qsa_v.as_ptr();
                let mut pqn = *q_norm; let mut pkn = *k_norm;
                let mut pcos = engine.rope.cos.as_ptr(); let mut psin = engine.rope.sin.as_ptr();
                let mut pqp = ws.qsa_q_post.as_ptr();
                let mut pkc = engine.slot.qsa_k[*qsa_idx].as_ptr();
                let mut pvc = engine.slot.qsa_v[*qsa_idx].as_ptr();
                let mut a_rk: [*mut c_void; 11] = [
                    (&mut pqr as *mut *mut c_void) as *mut c_void, (&mut pkr as *mut *mut c_void) as *mut c_void,
                    (&mut pvr as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pcos as *mut *mut c_void) as *mut c_void,
                    (&mut psin as *mut *mut c_void) as *mut c_void, (&mut pqp as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_qk_norm_rope_kv_m_dyn.launch((18, 4, 1), (32, 1, 1), 0, &engine.stream, &mut a_rk);

                let mut pao = ws.qsa_attn.as_ptr();
                let mut a_qa: [*mut c_void; 6] = [
                    (&mut pqp as *mut *mut c_void) as *mut c_void, (&mut pqr as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pao as *mut *mut c_void) as *mut c_void, (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_causal_attn_m_dyn.launch((16, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_qa);
                launch_mat_gemv_m4(&ws.fk, &engine.stream, *o_proj, ws.qsa_attn.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
            }
        }
        // MLP Hyper-Connection + MoE (M=4)
        run_hc_m4(engine, ws, &layer.mlp_hc, 1);

        // Fork Shared Expert (NVFP4) onto aux_stream to overlap completely with MoE!
        let mut shared_async = false;
        if matches!(layer.moe.dn_fmt, super::engine::MoeFmt::G3 | super::engine::MoeFmt::G4) {
            if let (
                MatWeight::Nvfp4 { packed: mut sgp, scales: mut sgs, ts: mut sgts },
                MatWeight::Nvfp4 { packed: mut sup, scales: mut sus, ts: mut suts },
                MatWeight::Nvfp4 { packed: mut sdp, scales: mut sds, ts: mut sdts },
            ) = (layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down) {
                ws.ev_mlp_ready.record(&engine.stream);
                ws.aux_stream.wait_event(&ws.ev_mlp_ready);
                let mut pxh_f16 = ws.fk.block_in_f16.as_ptr();
                let mut pxh_f32 = ws.block_in.as_ptr();
                let mut psgw = layer.moe.shared_gate_w;
                let mut psg_f16 = ws.shared_g.as_ptr();
                let mut psig = (ws.shared_g.as_ptr() as *mut u8).add(4 * MOE_INTER * 2) as *mut c_void;
                let mut pso = ws.shared_out.as_ptr();
                let mut a_sgu: [*mut c_void; 13] = [
                    (&mut sgp as *mut *mut c_void) as *mut c_void, (&mut sgs as *mut *mut c_void) as *mut c_void,
                    (&mut sgts as *mut f32) as *mut c_void, (&mut sup as *mut *mut c_void) as *mut c_void,
                    (&mut sus as *mut *mut c_void) as *mut c_void, (&mut suts as *mut f32) as *mut c_void,
                    (&mut pxh_f16 as *mut *mut c_void) as *mut c_void, (&mut pxh_f32 as *mut *mut c_void) as *mut c_void,
                    (&mut psgw as *mut *mut c_void) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                    (&mut psig as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.shared_gu_silu_f16_m4.launch(((MOE_INTER / 4) as u32, 1, 1), (128, 1, 1), 0, &ws.aux_stream, &mut a_sgu);
                let mut a_sdn: [*mut c_void; 8] = [
                    (&mut sdp as *mut *mut c_void) as *mut c_void, (&mut sds as *mut *mut c_void) as *mut c_void,
                    (&mut sdts as *mut f32) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                    (&mut psig as *mut *mut c_void) as *mut c_void, (&mut pso as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                ws.fk.shared_dn_out_f16_m4.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &ws.aux_stream, &mut a_sdn);
                ws.ev_shared_done.record(&ws.aux_stream);
                shared_async = true;
            }
        }

        launch_mat_gemv_m4(&ws.fk, &engine.stream, MatWeight::Bf16(layer.moe.router), ws.block_in.as_ptr(), ws.router_logits.as_ptr(), NUM_EXPERTS, HIDDEN);
        let mut prl = ws.router_logits.as_ptr();
        let mut pei = ws.expert_ids.as_ptr();
        let mut pew = ws.top8_w.as_ptr();
        let mut a_t8: [*mut c_void; 3] = [
            (&mut prl as *mut *mut c_void) as *mut c_void,
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pew as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.topk8_softmax_m.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_t8);

        let mut pce = ws.uniq_eids.as_ptr();
        let mut pct = ws.uniq_slots.as_ptr();
        let mut a_bc: [*mut c_void; 3] = [
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pce as *mut *mut c_void) as *mut c_void,
            (&mut pct as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.moe_build_unique_m4.launch((1, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_bc);

        match layer.moe.gu_fmt {
            super::engine::MoeFmt::G3 | super::engine::MoeFmt::G4 => {
                let mut px = ws.fk.block_in_f16.as_ptr();
                let mut ph = ws.fk.h256_f16.as_ptr();
                let mut nb1: c_int = (4 * (HIDDEN / 256)) as c_int;
                let mut ah1: [*mut c_void; 3] = [
                    (&mut px as *mut *mut c_void) as *mut c_void,
                    (&mut ph as *mut *mut c_void) as *mut c_void,
                    (&mut nb1 as *mut c_int) as *mut c_void,
                ];
                ws.fk.fwht256_f16_to_f16.launch((nb1 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah1);

                let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s;
                let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s;
                let mut pinter = ws.moe_inter.as_ptr();
                let mut a_gu: [*mut c_void; 10] = [
                    (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                    (&mut pup as *mut *mut c_void) as *mut c_void, (&mut pus as *mut *mut c_void) as *mut c_void,
                    (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                    (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                if layer.moe.gu_fmt == super::engine::MoeFmt::G4 {
                    ws.fk.moe_gu_silu_g4_dedup_m4.launch(((MOE_INTER / 8) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
                } else {
                    ws.fk.moe_gu_silu_g3_dedup_m4.launch(((MOE_INTER / 8) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
                }
            }
            super::engine::MoeFmt::Nvfp4 => {
                let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s; let mut pgts = layer.moe.g_ts;
                let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s; let mut puts = layer.moe.u_ts;
                let mut px = ws.block_in.as_ptr();
                let mut pinter = ws.moe_inter.as_ptr();
                let mut a_gu: [*mut c_void; 12] = [
                    (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                    (&mut pgts as *mut *mut c_void) as *mut c_void, (&mut pup as *mut *mut c_void) as *mut c_void,
                    (&mut pus as *mut *mut c_void) as *mut c_void, (&mut puts as *mut *mut c_void) as *mut c_void,
                    (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_gu_silu_dedup_m4.launch(((MOE_INTER / 8) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
            }
        }
        match layer.moe.dn_fmt {
            super::engine::MoeFmt::G3 | super::engine::MoeFmt::G4 => {
                let mut pinter = ws.moe_inter.as_ptr();
                let mut ph = ws.fk.h256_f16.as_ptr();
                let mut nb2: c_int = (32 * (MOE_INTER / 256)) as c_int;
                let mut ah2: [*mut c_void; 3] = [
                    (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut ph as *mut *mut c_void) as *mut c_void,
                    (&mut nb2 as *mut c_int) as *mut c_void,
                ];
                ws.fk.fwht256_f32_to_f16.launch((nb2 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah2);

                let mut pslots = ws.fk.moe_slot_out.as_ptr();
                let mut py = ws.block_out.as_ptr();
                let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s;
                let mut a_dn: [*mut c_void; 9] = [
                    (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                    (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                    (&mut pew as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                    (&mut pslots as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                if layer.moe.dn_fmt == super::engine::MoeFmt::G4 {
                    ws.fk.moe_dn_g4_dedup_m4.launch(((HIDDEN / 32) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
                } else {
                    ws.fk.moe_dn_g3_dedup_m4.launch(((HIDDEN / 64) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
                }
                if shared_async {
                    engine.stream.wait_event(&ws.ev_shared_done);
                    let mut pso = ws.shared_out.as_ptr();
                    let mut a_r8a: [*mut c_void; 4] = [
                        (&mut pslots as *mut *mut c_void) as *mut c_void,
                        (&mut pso as *mut *mut c_void) as *mut c_void,
                        (&mut py as *mut *mut c_void) as *mut c_void,
                        (&mut n_hidden as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.moe_reduce8_add_m4.launch(((HIDDEN / 256) as u32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_r8a);
                } else {
                    let mut a_r8: [*mut c_void; 3] = [
                        (&mut pslots as *mut *mut c_void) as *mut c_void,
                        (&mut py as *mut *mut c_void) as *mut c_void,
                        (&mut n_hidden as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.moe_reduce8_m4.launch(((HIDDEN / 256) as u32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_r8);
                }
            }
            super::engine::MoeFmt::Nvfp4 => {
                let mut pinter = ws.moe_inter.as_ptr();
                let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s; let mut pdts = layer.moe.d_ts;
                let mut py = ws.block_out.as_ptr();
                let mut a_dn: [*mut c_void; 9] = [
                    (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                    (&mut pdts as *mut *mut c_void) as *mut c_void, (&mut pei as *mut *mut c_void) as *mut c_void,
                    (&mut pew as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_down_wsum_m.launch(((HIDDEN / 16) as u32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
            }
        }
        // Fused Shared Expert M=4 (serial fallback when not overlapped via aux_stream)
        if !shared_async {
        if let (
            MatWeight::Nvfp4 { packed: mut sgp, scales: mut sgs, ts: mut sgts },
            MatWeight::Nvfp4 { packed: mut sup, scales: mut sus, ts: mut suts },
            MatWeight::Nvfp4 { packed: mut sdp, scales: mut sds, ts: mut sdts },
        ) = (layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down) {
            let mut pxh_f16 = ws.fk.block_in_f16.as_ptr();
            let mut pxh_f32 = ws.block_in.as_ptr();
            let mut psgw = layer.moe.shared_gate_w;
            let mut psg_f16 = ws.shared_g.as_ptr();
            let mut psig = (ws.shared_g.as_ptr() as *mut u8).add(4 * MOE_INTER * 2) as *mut c_void;
            let mut pyh = ws.block_out.as_ptr();
            let mut a_sgu: [*mut c_void; 13] = [
                (&mut sgp as *mut *mut c_void) as *mut c_void, (&mut sgs as *mut *mut c_void) as *mut c_void,
                (&mut sgts as *mut f32) as *mut c_void, (&mut sup as *mut *mut c_void) as *mut c_void,
                (&mut sus as *mut *mut c_void) as *mut c_void, (&mut suts as *mut f32) as *mut c_void,
                (&mut pxh_f16 as *mut *mut c_void) as *mut c_void, (&mut pxh_f32 as *mut *mut c_void) as *mut c_void,
                (&mut psgw as *mut *mut c_void) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                (&mut psig as *mut *mut c_void) as *mut c_void,
                (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            ws.fk.shared_gu_silu_f16_m4.launch(((MOE_INTER / 4) as u32, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_sgu);
            let mut a_sdn: [*mut c_void; 8] = [
                (&mut sdp as *mut *mut c_void) as *mut c_void, (&mut sds as *mut *mut c_void) as *mut c_void,
                (&mut sdts as *mut f32) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                (&mut psig as *mut *mut c_void) as *mut c_void, (&mut pyh as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
            ];
            ws.fk.shared_dn_add_f16_m4.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sdn);
        }
        }

        // Tap target hidden states for DFlash2 (layers 19, 23, 27, 31, 35)
        let _ = lidx;
    }

    // Final HC + LM Head M=4 + Argmax M=4
    let mut php = ws.h_stream.as_ptr();
    let mut pbo = ws.block_out.as_ptr();
    let mut ppi = ws.inj.as_ptr();
    let mut pnw = engine.final_hc_norm;
    let mut pxn = ws.xn.as_ptr();
    let mut m_one: c_int = 1;
    let mut a_fhc: [*mut c_void; 7] = [
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
        (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut m_one as *mut c_int) as *mut c_void,
    ];
    engine.k.hc_combine_norm.launch((16, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_fhc);
    launch_mat_gemv_m4(&ws.fk, &engine.stream, engine.final_hc_down, pxn, ws.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
    let mut plr = ws.hc_lowrank.as_ptr();
    let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
    ws.fk.hc_lowrank_silu_m.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
    launch_mat_gemv_m4(&ws.fk, &engine.stream, engine.final_hc_up, ws.hc_lowrank.as_ptr(), ws.hc_gate.as_ptr(), HC_DIM, HC_RANK);
    let mut pg = ws.hc_gate.as_ptr();
    let mut py = ws.block_in.as_ptr();
    let mut a_um: [*mut c_void; 3] = [
        (&mut pg as *mut *mut c_void) as *mut c_void,
        (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.hc_up_mix_m.launch((8, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);

    if let MatWeight::G4 { mut w, mut scales } = engine.lm_head {
        let mut px = ws.block_in.as_ptr();
        let mut ph = ws.fk.h256_f16.as_ptr();
        let mut nblk: c_int = (4 * (HIDDEN / 256)) as c_int;
        let mut ah: [*mut c_void; 3] = [
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut nblk as *mut c_int) as *mut c_void,
        ];
        ws.fk.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
        let mut pv = ws.logits_m4.as_ptr();
        let mut pi = (ws.logits_m4.as_ptr() as *mut f32).add(640) as *mut c_void;
        let mut nv = VOCAB_SIZE as c_int;
        let mut a_lm: [*mut c_void; 6] = [
            (&mut w as *mut *mut c_void) as *mut c_void,
            (&mut scales as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut pv as *mut *mut c_void) as *mut c_void,
            (&mut pi as *mut *mut c_void) as *mut c_void,
            (&mut nv as *mut c_int) as *mut c_void,
        ];
        ws.fk.g4_lm_head_argmax_m4.launch((160, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_lm);
        let mut pout = ws.out_toks_m4.as_ptr();
        let mut a_r: [*mut c_void; 3] = [
            (&mut pv as *mut *mut c_void) as *mut c_void,
            (&mut pi as *mut *mut c_void) as *mut c_void,
            (&mut pout as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.argmax_part160_m4.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_r);
    } else {
        launch_mat_gemv_m4(&ws.fk, &engine.stream, engine.lm_head, ws.block_in.as_ptr(), ws.logits_m4.as_ptr(), VOCAB_SIZE, HIDDEN);
        let mut plog = ws.logits_m4.as_ptr();
        let mut nv = VOCAB_SIZE as c_int;
        let mut pout = ws.out_toks_m4.as_ptr();
        let mut a_am: [*mut c_void; 3] = [
            (&mut plog as *mut *mut c_void) as *mut c_void,
            (&mut nv as *mut c_int) as *mut c_void,
            (&mut pout as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.argmax_m.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_am);
    }
}

unsafe fn enqueue_m4_body_prof(engine: &Qwen4HipEngine, ws: &FastWorkspace, dflash_ctx_out: Option<*mut f32>) {
    use super::HipEvent;
    let mut evs: Vec<(usize, HipEvent)> = Vec::with_capacity(512);
    let rec = |evs: &mut Vec<(usize, HipEvent)>, cat: usize, s: &HipStream| {
        let e = HipEvent::new();
        e.record(s);
        evs.push((cat, e));
    };
    rec(&mut evs, 0, &engine.stream);
    if let Some(ple) = engine.ple.as_ref() { ple.snapshot(&engine.stream); }
    // 1. Single-kernel vectorized u32x4 snapshot of all 30 GDN states (~0.16 ms vs 3.0 ms!)
    let mut pcs = ws.snap_conv_src_ptrs.as_ptr();
    let mut pcd = ws.snap_conv_dst_ptrs.as_ptr();
    let mut pts = ws.snap_temp_src_ptrs.as_ptr();
    let mut ptd = ws.snap_temp_dst_ptrs.as_ptr();
    let mut a_sn: [*mut c_void; 4] = [
        (&mut pcs as *mut *mut c_void) as *mut c_void,
        (&mut pcd as *mut *mut c_void) as *mut c_void,
        (&mut pts as *mut *mut c_void) as *mut c_void,
        (&mut ptd as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.snap_gdn_all.launch((30, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_sn);

    // cat: 0=snap 1=hc 2=gdn_in 3=gdn_ct 4=gdn_out 5=qsa_qkv 6=qsa_ao 7=moe_rt 8=moe_gu 9=moe_dn 10=shared 11=fhc 12=lm
    rec(&mut evs, 1, &engine.stream);
    let mut has_prev: c_int = 0;
    let mut m_four: c_int = 4;
    let mut pdpos = engine.d_pos.as_ptr();
    let mut n_inter: c_int = MOE_INTER as c_int;
    let mut n_hidden: c_int = HIDDEN as c_int;

    for (lidx, layer) in engine.layers.iter().enumerate() {
        if lidx == 1 {
            if let Some(ple) = engine.ple.as_ref() {
                ple.apply_layer1(&engine.k, Some(&ws.fk), &engine.stream, ws.h_stream.as_ptr(), ws.block_out.as_ptr(), ws.inj.as_ptr(), 4);
                has_prev = 0;
            }
        }
        rec(&mut evs, 1, &engine.stream);
        run_hc_m4(engine, ws, &layer.attn_hc, has_prev);
        has_prev = 1;

        // Capture DFlash2 tap_mode=1 (layers 20, 24, 28, 32, 36 post-attn-HC block_in -> [4, 10240])
        if let Some(ctx_ptr) = dflash_ctx_out {
            if let Some(slot) = [20usize, 24, 28, 32, 36].iter().position(|&x| x == lidx) {
                for m in 0..4 {
                    let src = (ws.block_in.as_ptr() as *const f32).add(m * HIDDEN) as *const c_void;
                    let dst = ctx_ptr.add(m * 10240 + slot * HIDDEN) as *mut c_void;
                    engine.stream.memcpy_d2d_async(dst, src, HIDDEN * 4);
                }
            }
        }

        match &layer.attn {
            AttnWeights::Gdn { gdn_idx, in_qkv, w_conv, a_log, dt_bias, norm_w, out_proj, .. } => {
                rec(&mut evs, 2, &engine.stream);
                let qkv_ptr = ws.saved_qkvzab_m4[*gdn_idx].as_ptr();
                launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *in_qkv, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), qkv_ptr, 12352, HIDDEN);
                rec(&mut evs, 3, &engine.stream);

                let mut pqkv = qkv_ptr;
                let mut pwc = *w_conv;
                let mut pcs = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                let mut pqn = ws.qn.as_ptr();
                let mut pkn = ws.kn.as_ptr();
                let mut pvv = ws.vv.as_ptr();
                let mut a_conv: [*mut c_void; 7] = [
                    (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                    (&mut pcs as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                    (&mut m_four as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                let mut pal = *a_log;
                let mut pdt = *dt_bias;
                let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                let mut pco = ws.gdn_core.as_ptr();
                let mut a_tem: [*mut c_void; 9] = [
                    (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                    (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                    (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                    (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                    (&mut m_four as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_temporal_fast_lds_m4.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);

                let mut pnw = *norm_w;
                if let MatWeight::G4 { mut w, mut scales } = *out_proj {
                    let mut ph = ws.fk.h256_f16.as_ptr();
                    let mut a_gat: [*mut c_void; 4] = [
                        (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                    ];
                    ws.fk.gdn_rmsnorm_h256_f16.launch((16, 4, 1), (32, 1, 1), 0, &engine.stream, &mut a_gat);
                    let mut py = ws.block_out.as_ptr();
                    let mut ni: c_int = HIDDEN as c_int;
                    let mut ki: c_int = 4096;
                    let mut ag: [*mut c_void; 6] = [
                        (&mut w as *mut *mut c_void) as *mut c_void, (&mut scales as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void, (&mut py as *mut *mut c_void) as *mut c_void,
                        (&mut ni as *mut c_int) as *mut c_void, (&mut ki as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.g4_wave32_fdot2_m4.launch((((HIDDEN + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut ag);
                } else {
                    let mut pgo = ws.fk.gdn_gated_f16.as_ptr();
                    let mut a_gat: [*mut c_void; 4] = [
                        (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut pgo as *mut *mut c_void) as *mut c_void,
                    ];
                    ws.fk.gdn_rmsnorm_strided_f16.launch((32, 4, 1), (32, 1, 1), 0, &engine.stream, &mut a_gat);
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *out_proj, ws.fk.gdn_gated_f16.as_ptr(), ws.gdn_gated.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
                }
            }
            AttnWeights::Qsa { qsa_idx, q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, .. } => {
                rec(&mut evs, 5, &engine.stream);
                if let (
                    MatWeight::G4 { w: mut wq, scales: mut sq },
                    MatWeight::G4 { w: mut wk, scales: mut sk },
                    MatWeight::G4 { w: mut wv, scales: mut sv },
                ) = (*q_proj, *k_proj, *v_proj) {
                    let mut px = ws.fk.block_in_f16.as_ptr();
                    let mut ph = ws.fk.h256_f16.as_ptr();
                    let mut nblk: c_int = (4 * (HIDDEN / 256)) as c_int;
                    let mut ah: [*mut c_void; 3] = [
                        (&mut px as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void,
                        (&mut nblk as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.fwht256_f16_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
                    let mut pyq = ws.qsa_qg.as_ptr();
                    let mut pyk = ws.qsa_k.as_ptr();
                    let mut pyv = ws.qsa_v.as_ptr();
                    let mut aqkv: [*mut c_void; 10] = [
                        (&mut wq as *mut *mut c_void) as *mut c_void, (&mut sq as *mut *mut c_void) as *mut c_void,
                        (&mut wk as *mut *mut c_void) as *mut c_void, (&mut sk as *mut *mut c_void) as *mut c_void,
                        (&mut wv as *mut *mut c_void) as *mut c_void, (&mut sv as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void,
                        (&mut pyq as *mut *mut c_void) as *mut c_void, (&mut pyk as *mut *mut c_void) as *mut c_void,
                        (&mut pyv as *mut *mut c_void) as *mut c_void,
                    ];
                    ws.fk.g4_qkv_k2048_m4.launch((160, 1, 1), (256, 1, 1), 0, &engine.stream, &mut aqkv);
                } else {
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *q_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_qg.as_ptr(), 8192, HIDDEN);
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *k_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_k.as_ptr(), 512, HIDDEN);
                    launch_mat_fdot2_m4_pre(&ws.fk, &engine.stream, *v_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_v.as_ptr(), 512, HIDDEN);
                }
                rec(&mut evs, 6, &engine.stream);

                let mut pqr = ws.qsa_qg.as_ptr(); let mut pkr = ws.qsa_k.as_ptr(); let mut pvr = ws.qsa_v.as_ptr();
                let mut pqn = *q_norm; let mut pkn = *k_norm;
                let mut pcos = engine.rope.cos.as_ptr(); let mut psin = engine.rope.sin.as_ptr();
                let mut pqp = ws.qsa_q_post.as_ptr();
                let mut pkc = engine.slot.qsa_k[*qsa_idx].as_ptr();
                let mut pvc = engine.slot.qsa_v[*qsa_idx].as_ptr();
                let mut a_rk: [*mut c_void; 11] = [
                    (&mut pqr as *mut *mut c_void) as *mut c_void, (&mut pkr as *mut *mut c_void) as *mut c_void,
                    (&mut pvr as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pcos as *mut *mut c_void) as *mut c_void,
                    (&mut psin as *mut *mut c_void) as *mut c_void, (&mut pqp as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_qk_norm_rope_kv_m_dyn.launch((18, 4, 1), (32, 1, 1), 0, &engine.stream, &mut a_rk);

                let mut pao = ws.qsa_attn.as_ptr();
                let mut a_qa: [*mut c_void; 6] = [
                    (&mut pqp as *mut *mut c_void) as *mut c_void, (&mut pqr as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pao as *mut *mut c_void) as *mut c_void, (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_causal_attn_m_dyn.launch((16, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_qa);
                launch_mat_gemv_m4(&ws.fk, &engine.stream, *o_proj, ws.qsa_attn.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
            }
        }
        rec(&mut evs, 1, &engine.stream);
        run_hc_m4(engine, ws, &layer.mlp_hc, 1);
        rec(&mut evs, 7, &engine.stream);

        launch_mat_gemv_m4(&ws.fk, &engine.stream, MatWeight::Bf16(layer.moe.router), ws.block_in.as_ptr(), ws.router_logits.as_ptr(), NUM_EXPERTS, HIDDEN);
        let mut prl = ws.router_logits.as_ptr();
        let mut pei = ws.expert_ids.as_ptr();
        let mut pew = ws.top8_w.as_ptr();
        let mut a_t8: [*mut c_void; 3] = [
            (&mut prl as *mut *mut c_void) as *mut c_void,
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pew as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.topk8_softmax_m.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_t8);

        let mut pce = ws.uniq_eids.as_ptr();
        let mut pct = ws.uniq_slots.as_ptr();
        let mut a_bc: [*mut c_void; 3] = [
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pce as *mut *mut c_void) as *mut c_void,
            (&mut pct as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.moe_build_unique_m4.launch((1, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_bc);

        match layer.moe.gu_fmt {
            super::engine::MoeFmt::G3 | super::engine::MoeFmt::G4 => {
                let mut px = ws.fk.block_in_f16.as_ptr();
                let mut ph = ws.fk.h256_f16.as_ptr();
                let mut nb1: c_int = (4 * (HIDDEN / 256)) as c_int;
                let mut ah1: [*mut c_void; 3] = [
                    (&mut px as *mut *mut c_void) as *mut c_void,
                    (&mut ph as *mut *mut c_void) as *mut c_void,
                    (&mut nb1 as *mut c_int) as *mut c_void,
                ];
                ws.fk.fwht256_f16_to_f16.launch((nb1 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah1);

                let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s;
                let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s;
                let mut pinter = ws.moe_inter.as_ptr();
                let mut a_gu: [*mut c_void; 10] = [
                    (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                    (&mut pup as *mut *mut c_void) as *mut c_void, (&mut pus as *mut *mut c_void) as *mut c_void,
                    (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                    (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                if layer.moe.gu_fmt == super::engine::MoeFmt::G4 {
                    ws.fk.moe_gu_silu_g4_dedup_m4.launch(((MOE_INTER / 8) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
                } else {
                    ws.fk.moe_gu_silu_g3_dedup_m4.launch(((MOE_INTER / 8) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
                }
            }
            super::engine::MoeFmt::Nvfp4 => {
                let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s; let mut pgts = layer.moe.g_ts;
                let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s; let mut puts = layer.moe.u_ts;
                let mut px = ws.block_in.as_ptr();
                let mut pinter = ws.moe_inter.as_ptr();
                let mut a_gu: [*mut c_void; 12] = [
                    (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                    (&mut pgts as *mut *mut c_void) as *mut c_void, (&mut pup as *mut *mut c_void) as *mut c_void,
                    (&mut pus as *mut *mut c_void) as *mut c_void, (&mut puts as *mut *mut c_void) as *mut c_void,
                    (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_gu_silu_dedup_m4.launch(((MOE_INTER / 8) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
            }
        }
        match layer.moe.dn_fmt {
            super::engine::MoeFmt::G3 | super::engine::MoeFmt::G4 => {
                let mut pinter = ws.moe_inter.as_ptr();
                let mut ph = ws.fk.h256_f16.as_ptr();
                let mut nb2: c_int = (32 * (MOE_INTER / 256)) as c_int;
                let mut ah2: [*mut c_void; 3] = [
                    (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut ph as *mut *mut c_void) as *mut c_void,
                    (&mut nb2 as *mut c_int) as *mut c_void,
                ];
                ws.fk.fwht256_f32_to_f16.launch((nb2 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah2);

                let mut pslots = ws.fk.moe_slot_out.as_ptr();
                let mut py = ws.block_out.as_ptr();
                let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s;
                let mut a_dn: [*mut c_void; 9] = [
                    (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                    (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                    (&mut pew as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                    (&mut pslots as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                if layer.moe.dn_fmt == super::engine::MoeFmt::G4 {
                    ws.fk.moe_dn_g4_dedup_m4.launch(((HIDDEN / 32) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
                } else {
                    ws.fk.moe_dn_g3_dedup_m4.launch(((HIDDEN / 64) as u32, 32, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
                }
                let mut a_r8: [*mut c_void; 3] = [
                    (&mut pslots as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_reduce8_m4.launch(((HIDDEN / 256) as u32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_r8);
            }
            super::engine::MoeFmt::Nvfp4 => {
                let mut pinter = ws.moe_inter.as_ptr();
                let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s; let mut pdts = layer.moe.d_ts;
                let mut py = ws.block_out.as_ptr();
                let mut a_dn: [*mut c_void; 9] = [
                    (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                    (&mut pdts as *mut *mut c_void) as *mut c_void, (&mut pei as *mut *mut c_void) as *mut c_void,
                    (&mut pew as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_down_wsum_m.launch(((HIDDEN / 16) as u32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
            }
        }
        rec(&mut evs, 10, &engine.stream);
        // Fused Shared Expert M=4
        if let (
            MatWeight::Nvfp4 { packed: mut sgp, scales: mut sgs, ts: mut sgts },
            MatWeight::Nvfp4 { packed: mut sup, scales: mut sus, ts: mut suts },
            MatWeight::Nvfp4 { packed: mut sdp, scales: mut sds, ts: mut sdts },
        ) = (layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down) {
            let mut pxh_f16 = ws.fk.block_in_f16.as_ptr();
            let mut pxh_f32 = ws.block_in.as_ptr();
            let mut psgw = layer.moe.shared_gate_w;
            let mut psg_f16 = ws.shared_g.as_ptr();
            let mut psig = (ws.shared_g.as_ptr() as *mut u8).add(4 * MOE_INTER * 2) as *mut c_void;
            let mut pyh = ws.block_out.as_ptr();
            let mut a_sgu: [*mut c_void; 13] = [
                (&mut sgp as *mut *mut c_void) as *mut c_void, (&mut sgs as *mut *mut c_void) as *mut c_void,
                (&mut sgts as *mut f32) as *mut c_void, (&mut sup as *mut *mut c_void) as *mut c_void,
                (&mut sus as *mut *mut c_void) as *mut c_void, (&mut suts as *mut f32) as *mut c_void,
                (&mut pxh_f16 as *mut *mut c_void) as *mut c_void, (&mut pxh_f32 as *mut *mut c_void) as *mut c_void,
                (&mut psgw as *mut *mut c_void) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                (&mut psig as *mut *mut c_void) as *mut c_void,
                (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            ws.fk.shared_gu_silu_f16_m4.launch(((MOE_INTER / 4) as u32, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_sgu);
            let mut a_sdn: [*mut c_void; 8] = [
                (&mut sdp as *mut *mut c_void) as *mut c_void, (&mut sds as *mut *mut c_void) as *mut c_void,
                (&mut sdts as *mut f32) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                (&mut psig as *mut *mut c_void) as *mut c_void, (&mut pyh as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
            ];
            ws.fk.shared_dn_add_f16_m4.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sdn);
        }

        // Tap target hidden states for DFlash2 (layers 19, 23, 27, 31, 35)
        let _ = lidx;
    }

    // Final HC + LM Head M=4 + Argmax M=4
    let mut php = ws.h_stream.as_ptr();
    let mut pbo = ws.block_out.as_ptr();
    let mut ppi = ws.inj.as_ptr();
    let mut pnw = engine.final_hc_norm;
    let mut pxn = ws.xn.as_ptr();
    rec(&mut evs, 11, &engine.stream);
    let mut m_one: c_int = 1;
    let mut a_fhc: [*mut c_void; 7] = [
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
        (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut m_one as *mut c_int) as *mut c_void,
    ];
    engine.k.hc_combine_norm.launch((16, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_fhc);
    launch_mat_gemv_m4(&ws.fk, &engine.stream, engine.final_hc_down, pxn, ws.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
    let mut plr = ws.hc_lowrank.as_ptr();
    let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
    ws.fk.hc_lowrank_silu_m.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
    launch_mat_gemv_m4(&ws.fk, &engine.stream, engine.final_hc_up, ws.hc_lowrank.as_ptr(), ws.hc_gate.as_ptr(), HC_DIM, HC_RANK);
    let mut pg = ws.hc_gate.as_ptr();
    let mut py = ws.block_in.as_ptr();
    let mut a_um: [*mut c_void; 3] = [
        (&mut pg as *mut *mut c_void) as *mut c_void,
        (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.hc_up_mix_m.launch((8, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);

    rec(&mut evs, 12, &engine.stream);
    if let MatWeight::G4 { mut w, mut scales } = engine.lm_head {
        let mut px = ws.block_in.as_ptr();
        let mut ph = ws.fk.h256_f16.as_ptr();
        let mut nblk: c_int = (4 * (HIDDEN / 256)) as c_int;
        let mut ah: [*mut c_void; 3] = [
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut nblk as *mut c_int) as *mut c_void,
        ];
        ws.fk.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
        let mut pv = ws.logits_m4.as_ptr();
        let mut pi = (ws.logits_m4.as_ptr() as *mut f32).add(640) as *mut c_void;
        let mut nv = VOCAB_SIZE as c_int;
        let mut a_lm: [*mut c_void; 6] = [
            (&mut w as *mut *mut c_void) as *mut c_void,
            (&mut scales as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut pv as *mut *mut c_void) as *mut c_void,
            (&mut pi as *mut *mut c_void) as *mut c_void,
            (&mut nv as *mut c_int) as *mut c_void,
        ];
        ws.fk.g4_lm_head_argmax_m4.launch((160, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_lm);
        let mut pout = ws.out_toks_m4.as_ptr();
        let mut a_r: [*mut c_void; 3] = [
            (&mut pv as *mut *mut c_void) as *mut c_void,
            (&mut pi as *mut *mut c_void) as *mut c_void,
            (&mut pout as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.argmax_part160_m4.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_r);
    } else {
        launch_mat_gemv_m4(&ws.fk, &engine.stream, engine.lm_head, ws.block_in.as_ptr(), ws.logits_m4.as_ptr(), VOCAB_SIZE, HIDDEN);
        let mut plog = ws.logits_m4.as_ptr();
        let mut nv = VOCAB_SIZE as c_int;
        let mut pout = ws.out_toks_m4.as_ptr();
        let mut a_am: [*mut c_void; 3] = [
            (&mut plog as *mut *mut c_void) as *mut c_void,
            (&mut nv as *mut c_int) as *mut c_void,
            (&mut pout as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.argmax_m.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_am);
    }
    rec(&mut evs, 13, &engine.stream);
    engine.stream.sync();
    let mut sums = [0.0f64; 13];
    for w in evs.windows(2) {
        let cat = w[0].0;
        if cat < 13 { sums[cat] += w[0].1.elapsed_ms(&w[1].1) as f64; }
    }
    let tot: f64 = sums.iter().sum();
    eprintln!("[M4 GPU PROF] snap={:.2} hc={:.2} gdn_in={:.2} gdn_rest={:.2} qsa_qkv={:.2} qsa_ao={:.2} moe={:.2} shared={:.2} fhc={:.2} lm={:.2} SUM={:.2}ms",
        sums[0], sums[1], sums[2], sums[3]+sums[4], sums[5], sums[6], sums[7]+sums[8]+sums[9], sums[10], sums[11], sums[12], tot);
}
/// Commit `n_acc` (1..=4) accepted tokens after `step_tokens_m4`.
/// If n_acc == 4: zero rollback! If n_acc < 4: restores GDN snapshot and replays ONLY the `n_acc` GDN recurrence steps (<0.3ms).
pub unsafe fn commit_m4(engine: &mut Qwen4HipEngine, ws: &mut FastWorkspace, n_acc: usize) {
    assert!(n_acc >= 1 && n_acc <= 4);
    if n_acc < 4 {
        let gidx = n_acc - 1;
        if ws.commit_graphs[gidx].is_none() {
            let mut m_acc = n_acc as c_int;
            engine.stream.begin_capture();
            // Restore all 30 GDN conv+temporal states in 1 vectorized kernel (dst -> src)
            let mut pcs = ws.snap_conv_dst_ptrs.as_ptr();
            let mut pcd = ws.snap_conv_src_ptrs.as_ptr();
            let mut pts = ws.snap_temp_dst_ptrs.as_ptr();
            let mut ptd = ws.snap_temp_src_ptrs.as_ptr();
            let mut a_sn: [*mut c_void; 4] = [
                (&mut pcs as *mut *mut c_void) as *mut c_void,
                (&mut pcd as *mut *mut c_void) as *mut c_void,
                (&mut pts as *mut *mut c_void) as *mut c_void,
                (&mut ptd as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.snap_gdn_all.launch((30, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_sn);

            for layer in &engine.layers {
                if let AttnWeights::Gdn { gdn_idx, w_conv, a_log, dt_bias, .. } = &layer.attn {
                    let mut pqkv = ws.saved_qkvzab_m4[*gdn_idx].as_ptr();
                    let mut pwc = *w_conv;
                    let mut pcs_l = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                    let mut pqn = ws.qn.as_ptr();
                    let mut pkn = ws.kn.as_ptr();
                    let mut pvv = ws.vv.as_ptr();
                    let mut a_conv: [*mut c_void; 7] = [
                        (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                        (&mut pcs_l as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                        (&mut m_acc as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                    let mut pal = *a_log;
                    let mut pdt = *dt_bias;
                    let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                    let mut pco = ws.gdn_core.as_ptr();
                    let mut a_tem: [*mut c_void; 9] = [
                        (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                        (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                        (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                        (&mut m_acc as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_temporal_fast_lds.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);
                }
            }
            ws.commit_graphs[gidx] = Some(engine.stream.end_capture());
        }
        ws.commit_graphs[gidx].as_ref().unwrap().launch(&engine.stream);
        engine.stream.sync();
    }
    engine.slot.pos = ws.last_start_pos + n_acc;
}

unsafe fn run_hc_m8(engine: &Qwen4HipEngine, ws: &FastWorkspace, hc: &HcWeights, mut has_prev: c_int) {
    if let (
        MatWeight::G4 { w: mut wd, scales: mut sd },
        MatWeight::G4 { w: mut wu, scales: mut su },
    ) = (hc.down, hc.up) {
        let mut php = ws.h_stream.as_ptr();
        let mut pbo = ws.block_out.as_ptr();
        let mut ppi = ws.inj.as_ptr();
        let mut pnw = hc.norm;
        let mut pxn = ws.xn.as_ptr();
        let mut ph = ws.fk.h256_f16.as_ptr();
        let mut pinjp = ws.fk.hc_inj_part.as_ptr();
        let mut fused_ok = false;
        if let MatWeight::Fp8 { w: mut winj, scales: mut sinj } = hc.inject {
            let mut a1: [*mut c_void; 11] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut winj as *mut *mut c_void) as *mut c_void, (&mut sinj as *mut *mut c_void) as *mut c_void,
                (&mut php as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
            ];
            ws.fk.hc_combine_norm_h256_inj_fp8_m4.launch((32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a1);
            fused_ok = true;
        } else if let MatWeight::Bf16(mut winj) = hc.inject {
            let mut a1: [*mut c_void; 10] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut winj as *mut *mut c_void) as *mut c_void, (&mut php as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
            ];
            ws.fk.hc_combine_norm_h256_inj_m4.launch((32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a1);
            fused_ok = true;
        }
        if fused_ok {
            let mut plr = ws.hc_lowrank.as_ptr();
            let mut a2: [*mut c_void; 6] = [
                (&mut wd as *mut *mut c_void) as *mut c_void, (&mut sd as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pinjp as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void, (&mut ppi as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.hc_down_silu_g4_m8.launch((256, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a2);

            let mut py = ws.block_in.as_ptr();
            let mut py16 = ws.fk.block_in_f16.as_ptr();
            let mut a3: [*mut c_void; 6] = [
                (&mut wu as *mut *mut c_void) as *mut c_void, (&mut su as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void, (&mut py16 as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.hc_up_mix_g4_m8.launch((128, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a3);
            return;
        }
    }
    let mut php = ws.h_stream.as_ptr();
    let mut pbo = ws.block_out.as_ptr();
    let mut ppi = ws.inj.as_ptr();
    let mut pnw = hc.norm;
    let mut pxn = ws.xn.as_ptr();
    let mut pxn16 = ws.fk.xn_f16.as_ptr();
    let mut a_hc: [*mut c_void; 8] = [
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
        (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut pxn16 as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
    ];
    ws.fk.hc_combine_norm_f16.launch((32, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_hc);
    launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, hc.down, pxn16, pxn, ws.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
    let mut plr = ws.hc_lowrank.as_ptr();
    let mut plr16 = ws.fk.hc_lowrank_f16.as_ptr();
    let mut a_ls: [*mut c_void; 2] = [(&mut plr as *mut *mut c_void) as *mut c_void, (&mut plr16 as *mut *mut c_void) as *mut c_void];
    ws.fk.hc_lowrank_silu_m_f16.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
    launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, hc.up, plr16, ws.hc_lowrank.as_ptr(), ws.hc_gate.as_ptr(), HC_DIM, HC_RANK);
    let mut pg = ws.hc_gate.as_ptr();
    let mut py = ws.block_in.as_ptr();
    let mut py16 = ws.fk.block_in_f16.as_ptr();
    let mut a_um: [*mut c_void; 4] = [
        (&mut pg as *mut *mut c_void) as *mut c_void,
        (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
        (&mut py16 as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.hc_up_mix_m_f16.launch((8, 8, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);
    launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, hc.inject, pxn16, pxn, ws.inj.as_ptr(), HC_STREAMS, HC_DIM);
}

pub unsafe fn step_tokens_m8(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    tokens: &[u32; 8],
) -> [u32; 8] {
    let start_pos = engine.slot.pos;
    ws.last_start_pos = start_pos;
    engine.d_pos.as_mut_slice()[0] = start_pos as i32;

    if let Some(ple) = engine.ple.as_mut() { ple.fill_ple_vecs(tokens, false); }
    if !ws.snap_ptrs_init {
        for g in 0..30 {
            ws.snap_conv_src_ptrs.as_mut_slice()[g] = engine.slot.gdn_conv[g].as_ptr() as u64;
            ws.snap_conv_dst_ptrs.as_mut_slice()[g] = ws.snap_gdn_conv[g].as_ptr() as u64;
            ws.snap_temp_src_ptrs.as_mut_slice()[g] = engine.slot.gdn_temporal[g].as_ptr() as u64;
            ws.snap_temp_dst_ptrs.as_mut_slice()[g] = ws.snap_gdn_temporal[g].as_ptr() as u64;
        }
        ws.snap_ptrs_init = true;
    }
    let h_slice = ws.h_stream_host.as_mut_slice();
    for m in 0..8 {
        let emb_row = std::slice::from_raw_parts(engine.embed_bf16.add((tokens[m] as usize) * HIDDEN), HIDDEN);
        for s in 0..HC_STREAMS {
            let base = m * HC_DIM + s * HIDDEN;
            for i in 0..HIDDEN {
                h_slice[base + i] = f32::from_bits((emb_row[i] as u32) << 16);
            }
        }
    }
    engine.stream.memcpy_d2d_async(ws.h_stream.as_ptr(), ws.h_stream_host.as_ptr(), 8 * HC_DIM * 4);

    if std::env::var("BRANE_NOGRAPH").is_ok() {
        enqueue_m8_body(engine, ws);
    } else {
        if ws.m8_graph.is_none() {
            engine.stream.begin_capture();
            enqueue_m8_body(engine, ws);
            ws.m8_graph = Some(engine.stream.end_capture());
        }
        ws.m8_graph.as_ref().unwrap().launch(&engine.stream);
    }
    engine.stream.sync();

    let s = ws.out_toks_m4.as_slice();
    [s[0] as u32, s[1] as u32, s[2] as u32, s[3] as u32, s[4] as u32, s[5] as u32, s[6] as u32, s[7] as u32]
}

unsafe fn enqueue_m8_body(engine: &Qwen4HipEngine, ws: &FastWorkspace) {
    if let Some(ple) = engine.ple.as_ref() { ple.snapshot(&engine.stream); }
    let mut pcs = ws.snap_conv_src_ptrs.as_ptr();
    let mut pcd = ws.snap_conv_dst_ptrs.as_ptr();
    let mut pts = ws.snap_temp_src_ptrs.as_ptr();
    let mut ptd = ws.snap_temp_dst_ptrs.as_ptr();
    let mut a_sn: [*mut c_void; 4] = [
        (&mut pcs as *mut *mut c_void) as *mut c_void,
        (&mut pcd as *mut *mut c_void) as *mut c_void,
        (&mut pts as *mut *mut c_void) as *mut c_void,
        (&mut ptd as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.snap_gdn_all.launch((30, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_sn);

    let mut has_prev: c_int = 0;
    let mut m_eight: c_int = 8;
    let mut pdpos = engine.d_pos.as_ptr();
    let mut n_inter: c_int = MOE_INTER as c_int;
    let mut n_hidden: c_int = HIDDEN as c_int;

    for (lidx, layer) in engine.layers.iter().enumerate() {
        if lidx == 1 {
            if let Some(ple) = engine.ple.as_ref() {
                ple.apply_layer1(&engine.k, Some(&ws.fk), &engine.stream, ws.h_stream.as_ptr(), ws.block_out.as_ptr(), ws.inj.as_ptr(), 8);
                has_prev = 0;
            }
        }
        run_hc_m8(engine, ws, &layer.attn_hc, has_prev);
        has_prev = 1;

        match &layer.attn {
            AttnWeights::Gdn { gdn_idx, in_qkv, w_conv, a_log, dt_bias, norm_w, out_proj, .. } => {
                let qkv_ptr = ws.saved_qkvzab_m4[*gdn_idx].as_ptr();
                launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, *in_qkv, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), qkv_ptr, 12352, HIDDEN);

                let mut pqkv = qkv_ptr;
                let mut pwc = *w_conv;
                let mut pcs_l = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                let mut pqn = ws.qn.as_ptr();
                let mut pkn = ws.kn.as_ptr();
                let mut pvv = ws.vv.as_ptr();
                let mut a_conv: [*mut c_void; 7] = [
                    (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                    (&mut pcs_l as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                    (&mut m_eight as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                let mut pal = *a_log;
                let mut pdt = *dt_bias;
                let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                let mut pco = ws.gdn_core.as_ptr();
                let mut a_tem: [*mut c_void; 9] = [
                    (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                    (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                    (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                    (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                    (&mut m_eight as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_temporal_fast_lds.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);

                let mut pnw = *norm_w;
                let mut pgo = ws.fk.gdn_gated_f16.as_ptr();
                let mut a_gat: [*mut c_void; 4] = [
                    (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                    (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut pgo as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.gdn_rmsnorm_strided_f16.launch((32, 8, 1), (32, 1, 1), 0, &engine.stream, &mut a_gat);

                launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, *out_proj, ws.fk.gdn_gated_f16.as_ptr(), ws.gdn_gated.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
            }
            AttnWeights::Qsa { qsa_idx, q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, .. } => {
                launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, *q_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_qg.as_ptr(), 8192, HIDDEN);
                launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, *k_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_k.as_ptr(), 512, HIDDEN);
                launch_mat_fdot2_m8_pre(&ws.fk, &engine.stream, *v_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_v.as_ptr(), 512, HIDDEN);

                let mut pqr = ws.qsa_qg.as_ptr(); let mut pkr = ws.qsa_k.as_ptr(); let mut pvr = ws.qsa_v.as_ptr();
                let mut pqn = *q_norm; let mut pkn = *k_norm;
                let mut pcos = engine.rope.cos.as_ptr(); let mut psin = engine.rope.sin.as_ptr();
                let mut pqp = ws.qsa_q_post.as_ptr();
                let mut pkc = engine.slot.qsa_k[*qsa_idx].as_ptr();
                let mut pvc = engine.slot.qsa_v[*qsa_idx].as_ptr();
                let mut a_rk: [*mut c_void; 11] = [
                    (&mut pqr as *mut *mut c_void) as *mut c_void, (&mut pkr as *mut *mut c_void) as *mut c_void,
                    (&mut pvr as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pcos as *mut *mut c_void) as *mut c_void,
                    (&mut psin as *mut *mut c_void) as *mut c_void, (&mut pqp as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_qk_norm_rope_kv_m_dyn.launch((18, 8, 1), (32, 1, 1), 0, &engine.stream, &mut a_rk);

                let mut pao = ws.qsa_attn.as_ptr();
                let mut a_qa: [*mut c_void; 6] = [
                    (&mut pqp as *mut *mut c_void) as *mut c_void, (&mut pqr as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pao as *mut *mut c_void) as *mut c_void, (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_causal_attn_m_dyn.launch((16, 8, 1), (256, 1, 1), 0, &engine.stream, &mut a_qa);
                launch_mat_gemv_m8(&ws.fk, &engine.stream, *o_proj, ws.qsa_attn.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
            }
        }
        run_hc_m8(engine, ws, &layer.mlp_hc, 1);

        launch_mat_gemv_m8(&ws.fk, &engine.stream, MatWeight::Bf16(layer.moe.router), ws.block_in.as_ptr(), ws.router_logits.as_ptr(), NUM_EXPERTS, HIDDEN);
        let mut prl = ws.router_logits.as_ptr();
        let mut pei = ws.expert_ids.as_ptr();
        let mut pew = ws.top8_w.as_ptr();
        let mut a_t8: [*mut c_void; 3] = [
            (&mut prl as *mut *mut c_void) as *mut c_void,
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pew as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.topk8_softmax_m.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_t8);

        let mut pce = ws.uniq_eids8.as_ptr();
        let mut pct = ws.uniq_slots8.as_ptr();
        let mut a_bc: [*mut c_void; 3] = [
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pce as *mut *mut c_void) as *mut c_void,
            (&mut pct as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.moe_build_unique_m8.launch((1, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_bc);

        {
            let mut px = ws.block_in.as_ptr();
            let mut ph = ws.fk.h256_f16.as_ptr();
            let mut nb1: c_int = (8 * (HIDDEN / 256)) as c_int;
            let mut ah1: [*mut c_void; 3] = [
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nb1 as *mut c_int) as *mut c_void,
            ];
            ws.fk.fwht256_f32_to_f16.launch((nb1 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah1);

            let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s;
            let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s;
            let mut pinter = ws.moe_inter.as_ptr();
            let mut a_gu: [*mut c_void; 10] = [
                (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                (&mut pup as *mut *mut c_void) as *mut c_void, (&mut pus as *mut *mut c_void) as *mut c_void,
                (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            if layer.moe.gu_fmt == super::engine::MoeFmt::G4 {
                ws.fk.moe_gu_silu_g4_dedup_m8.launch(((MOE_INTER / 8) as u32, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
            } else {
                ws.fk.moe_gu_silu_g3_dedup_m8.launch(((MOE_INTER / 8) as u32, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
            }
        }
        {
            let mut pinter = ws.moe_inter.as_ptr();
            let mut ph = ws.fk.h256_f16.as_ptr();
            let mut nb2: c_int = (64 * (MOE_INTER / 256)) as c_int;
            let mut ah2: [*mut c_void; 3] = [
                (&mut pinter as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nb2 as *mut c_int) as *mut c_void,
            ];
            ws.fk.fwht256_f32_to_f16.launch((nb2 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah2);

            let mut pslots = ws.fk.moe_slot_out.as_ptr();
            let mut py = ws.block_out.as_ptr();
            let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s;
            let mut a_dn: [*mut c_void; 9] = [
                (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                (&mut pew as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pslots as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
            ];
            ws.fk.moe_dn_g4_dedup_m8.launch(((HIDDEN / 32) as u32, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
            let mut a_r8: [*mut c_void; 3] = [
                (&mut pslots as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            ws.fk.moe_reduce8_m8.launch(((HIDDEN / 256) as u32, 8, 1), (256, 1, 1), 0, &engine.stream, &mut a_r8);
        }
        if let (
            MatWeight::Nvfp4 { packed: mut sgp, scales: mut sgs, ts: mut sgts },
            MatWeight::Nvfp4 { packed: mut sup, scales: mut sus, ts: mut suts },
            MatWeight::Nvfp4 { packed: mut sdp, scales: mut sds, ts: mut sdts },
        ) = (layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down) {
            for half in 0..2usize {
                let mut pxh = (ws.block_in.as_ptr() as *mut f32).add(half * 4 * HIDDEN) as *mut c_void;
                let mut psg = (ws.shared_g.as_ptr() as *mut f32).add(half * 4 * MOE_INTER) as *mut c_void;
                let mut pyh = (ws.block_out.as_ptr() as *mut f32).add(half * 4 * HIDDEN) as *mut c_void;
                let mut a_sgu: [*mut c_void; 10] = [
                    (&mut sgp as *mut *mut c_void) as *mut c_void, (&mut sgs as *mut *mut c_void) as *mut c_void,
                    (&mut sgts as *mut f32) as *mut c_void, (&mut sup as *mut *mut c_void) as *mut c_void,
                    (&mut sus as *mut *mut c_void) as *mut c_void, (&mut suts as *mut f32) as *mut c_void,
                    (&mut pxh as *mut *mut c_void) as *mut c_void, (&mut psg as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.shared_gu_silu_m4.launch(((MOE_INTER / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sgu);
                let mut psgw = layer.moe.shared_gate_w;
                let mut a_sdn: [*mut c_void; 9] = [
                    (&mut sdp as *mut *mut c_void) as *mut c_void, (&mut sds as *mut *mut c_void) as *mut c_void,
                    (&mut sdts as *mut f32) as *mut c_void, (&mut psg as *mut *mut c_void) as *mut c_void,
                    (&mut pxh as *mut *mut c_void) as *mut c_void, (&mut psgw as *mut *mut c_void) as *mut c_void,
                    (&mut pyh as *mut *mut c_void) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                ws.fk.shared_dn_add_m4.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sdn);
            }
        }
    }

    let mut php = ws.h_stream.as_ptr();
    let mut pbo = ws.block_out.as_ptr();
    let mut ppi = ws.inj.as_ptr();
    let mut pnw = engine.final_hc_norm;
    let mut pxn = ws.xn.as_ptr();
    let mut m_one: c_int = 1;
    let mut a_fhc: [*mut c_void; 7] = [
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
        (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut m_one as *mut c_int) as *mut c_void,
    ];
    engine.k.hc_combine_norm.launch((32, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_fhc);
    launch_mat_gemv_m8(&ws.fk, &engine.stream, engine.final_hc_down, pxn, ws.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
    let mut plr = ws.hc_lowrank.as_ptr();
    let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
    ws.fk.hc_lowrank_silu_m.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
    launch_mat_gemv_m8(&ws.fk, &engine.stream, engine.final_hc_up, ws.hc_lowrank.as_ptr(), ws.hc_gate.as_ptr(), HC_DIM, HC_RANK);
    let mut pg = ws.hc_gate.as_ptr();
    let mut py = ws.block_in.as_ptr();
    let mut a_um: [*mut c_void; 3] = [
        (&mut pg as *mut *mut c_void) as *mut c_void,
        (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.hc_up_mix_m.launch((8, 8, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);

    launch_mat_gemv_m8(&ws.fk, &engine.stream, engine.lm_head, ws.block_in.as_ptr(), ws.logits_m4.as_ptr(), VOCAB_SIZE, HIDDEN);
    let mut plog = ws.logits_m4.as_ptr();
    let mut nv = VOCAB_SIZE as c_int;
    let mut pout = ws.out_toks_m4.as_ptr();
    let mut a_am: [*mut c_void; 3] = [
        (&mut plog as *mut *mut c_void) as *mut c_void,
        (&mut nv as *mut c_int) as *mut c_void,
        (&mut pout as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.argmax_m.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_am);
}

pub unsafe fn commit_m8(engine: &mut Qwen4HipEngine, ws: &mut FastWorkspace, n_acc: usize) {
    assert!(n_acc >= 1 && n_acc <= 8);
    if n_acc < 8 {
        let gidx = n_acc - 1;
        if ws.commit_graphs[gidx].is_none() {
            let mut m_acc = n_acc as c_int;
            engine.stream.begin_capture();
            let mut pcs = ws.snap_conv_dst_ptrs.as_ptr();
            let mut pcd = ws.snap_conv_src_ptrs.as_ptr();
            let mut pts = ws.snap_temp_dst_ptrs.as_ptr();
            let mut ptd = ws.snap_temp_src_ptrs.as_ptr();
            let mut a_sn: [*mut c_void; 4] = [
                (&mut pcs as *mut *mut c_void) as *mut c_void,
                (&mut pcd as *mut *mut c_void) as *mut c_void,
                (&mut pts as *mut *mut c_void) as *mut c_void,
                (&mut ptd as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.snap_gdn_all.launch((30, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_sn);

            for layer in &engine.layers {
                if let AttnWeights::Gdn { gdn_idx, w_conv, a_log, dt_bias, .. } = &layer.attn {
                    let mut pqkv = ws.saved_qkvzab_m4[*gdn_idx].as_ptr();
                    let mut pwc = *w_conv;
                    let mut pcs_l = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                    let mut pqn = ws.qn.as_ptr();
                    let mut pkn = ws.kn.as_ptr();
                    let mut pvv = ws.vv.as_ptr();
                    let mut a_conv: [*mut c_void; 7] = [
                        (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                        (&mut pcs_l as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                        (&mut m_acc as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                    let mut pal = *a_log;
                    let mut pdt = *dt_bias;
                    let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                    let mut pco = ws.gdn_core.as_ptr();
                    let mut a_tem: [*mut c_void; 9] = [
                        (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                        (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                        (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                        (&mut m_acc as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_temporal_fast_lds.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);
                }
            }
            ws.commit_graphs[gidx] = Some(engine.stream.end_capture());
        }
        ws.commit_graphs[gidx].as_ref().unwrap().launch(&engine.stream);
        engine.stream.sync();
    }
    engine.slot.pos = ws.last_start_pos + n_acc;
}

/// High-speed chunked hipBLASLt BF16 WMMA Prefill (26-38.6 TFLOPS on gfx1151)!
/// Processes arbitrary prompt length in chunks of up to 256 tokens and returns the next greedy token.
pub unsafe fn prefill_tokens_fast(engine: &mut Qwen4HipEngine, ws: &mut FastWorkspace, token_ids: &[u32]) -> u32 {
    prefill_tokens_fast_df(engine, ws, token_ids, None)
}

pub unsafe fn prefill_tokens_fast_df(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    token_ids: &[u32],
    dflash: Option<&mut super::dflash::DFlash2Hip>,
) -> u32 {
    prefill_tokens_fast_all(engine, ws, token_ids, dflash, None)
}

pub unsafe fn prefill_tokens_fast_all(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    token_ids: &[u32],
    mut dflash: Option<&mut super::dflash::DFlash2Hip>,
    mut mtp: Option<&mut super::mtp::MtpHip>,
) -> u32 {
    if token_ids.is_empty() { return 0; }
    if ws.blaslt.is_none() || token_ids.len() < 8 {
        let mut next = token_ids[0];
        for &id in token_ids {
            next = engine.step_token(id);
        }
        return next;
    }

    let mut offset = 0usize;
    let total = token_ids.len();
    while offset < total {
        let c = (total - offset).min(PREFILL_MAX_CHUNK);
        let is_last_chunk = (offset + c) == total;
        let start_pos = engine.slot.pos;
        let mut c_i = c as c_int;
        let mut sp_i = start_pos as c_int;
        let mut n_inter = MOE_INTER as c_int;
        let mut n_hidden = HIDDEN as c_int;

        // Embed chunk tokens -> 4 HC streams
        if let Some(ple) = engine.ple.as_mut() { ple.fill_ple_vecs(&token_ids[offset..offset + c], true); }
        let h_slice = ws.h_stream_host.as_mut_slice();
        for m in 0..c {
            let tid = token_ids[offset + m] as usize;
            let emb_row = std::slice::from_raw_parts(engine.embed_bf16.add(tid * HIDDEN), HIDDEN);
            for s in 0..HC_STREAMS {
                let base = m * HC_DIM + s * HIDDEN;
                for i in 0..HIDDEN {
                    h_slice[base + i] = f32::from_bits((emb_row[i] as u32) << 16);
                }
            }
        }
        engine.stream.memcpy_d2d_async(ws.h_stream.as_ptr(), ws.h_stream_host.as_ptr(), c * HC_DIM * 4);

        let mut t_dense = 0.0f64;
        let mut t_gdn = 0.0f64;
        let mut t_qsa = 0.0f64;
        let mut t_moe = 0.0f64;
        let prof = std::env::var("QWEN4_PROF_PF").is_ok();

        let mut has_prev: c_int = 0;
        for (lidx, layer) in engine.layers.iter().enumerate() {
            if lidx == 1 {
                if let Some(ple) = engine.ple.as_ref() {
                    ple.apply_layer1(&engine.k, Some(&ws.fk), &engine.stream, ws.h_stream.as_ptr(), ws.block_out.as_ptr(), ws.inj.as_ptr(), c);
                    has_prev = 0;
                }
            }
            let t0 = if prof { engine.stream.sync(); Some(std::time::Instant::now()) } else { None };
            // --- Attn HC (hipBLASLt WMMA) ---
            run_hc_blaslt(engine, ws, &layer.attn_hc, c, has_prev);
            has_prev = 1;
            if dflash.is_some() {
                if let Some(slot) = [20usize, 24, 28, 32, 36].iter().position(|&x| x == lidx) {
                    let mut psrc = ws.block_in.as_ptr();
                    let mut pdst = ws.pf_tap_ctx.as_ptr();
                    let mut c_i = c as c_int;
                    let mut sl_i = slot as c_int;
                    let mut a_st: [*mut c_void; 4] = [
                        (&mut psrc as *mut *mut c_void) as *mut c_void,
                        (&mut pdst as *mut *mut c_void) as *mut c_void,
                        (&mut c_i as *mut c_int) as *mut c_void,
                        (&mut sl_i as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.scatter_tap_slot.launch((((c * HIDDEN + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_st);
                }
            }
            if let Some(t) = t0 { engine.stream.sync(); t_dense += t.elapsed().as_secs_f64(); }

            let t1 = if prof { Some(std::time::Instant::now()) } else { None };
            match &layer.attn {
                AttnWeights::Gdn { gdn_idx, in_qkv, w_conv, a_log, dt_bias, norm_w, out_proj, .. } => {
                    launch_mat_gemm_blaslt(ws, &engine.stream, *in_qkv, ws.block_in.as_ptr(), ws.qkvzab.as_ptr(), c, 12352, HIDDEN);

                    let mut pqkv = ws.qkvzab.as_ptr();
                    let mut pwc = *w_conv;
                    let mut pcs = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                    let mut pqn = ws.qn.as_ptr();
                    let mut pkn = ws.kn.as_ptr();
                    let mut pvv = ws.vv.as_ptr();
                    let mut a_conv: [*mut c_void; 7] = [
                        (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                        (&mut pcs as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                        (&mut c_i as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                    let mut pal = *a_log;
                    let mut pdt = *dt_bias;
                    let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                    let mut pco = ws.gdn_core.as_ptr();
                    let mut a_tem: [*mut c_void; 9] = [
                        (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                        (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                        (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                        (&mut c_i as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_temporal_fast_lds.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);

                    let mut pnw = *norm_w;
                    let mut pgo = ws.gdn_gated.as_ptr();
                    let mut a_gat: [*mut c_void; 4] = [
                        (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut pgo as *mut *mut c_void) as *mut c_void,
                    ];
                    ws.fk.gdn_rmsnorm_strided.launch((32, c as u32, 1), (32, 1, 1), 0, &engine.stream, &mut a_gat);

                    launch_mat_gemm_blaslt(ws, &engine.stream, *out_proj, ws.gdn_gated.as_ptr(), ws.block_out.as_ptr(), c, HIDDEN, 4096);
                    if let Some(t) = t1 { engine.stream.sync(); t_gdn += t.elapsed().as_secs_f64(); }
                }
                AttnWeights::Qsa { qsa_idx, q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, .. } => {
                    launch_mat_gemm_blaslt(ws, &engine.stream, *q_proj, ws.block_in.as_ptr(), ws.qsa_qg.as_ptr(), c, 8192, HIDDEN);
                    launch_mat_gemm_blaslt(ws, &engine.stream, *k_proj, ws.block_in.as_ptr(), ws.qsa_k.as_ptr(), c, 512, HIDDEN);
                    launch_mat_gemm_blaslt(ws, &engine.stream, *v_proj, ws.block_in.as_ptr(), ws.qsa_v.as_ptr(), c, 512, HIDDEN);

                    let mut pqr = ws.qsa_qg.as_ptr(); let mut pkr = ws.qsa_k.as_ptr(); let mut pvr = ws.qsa_v.as_ptr();
                    let mut pqn = *q_norm; let mut pkn = *k_norm;
                    let mut pcos = engine.rope.cos.as_ptr(); let mut psin = engine.rope.sin.as_ptr();
                    let mut pqp = ws.qsa_q_post.as_ptr();
                    let mut pkc = engine.slot.qsa_k[*qsa_idx].as_ptr();
                    let mut pvc = engine.slot.qsa_v[*qsa_idx].as_ptr();
                    let mut a_rk: [*mut c_void; 11] = [
                        (&mut pqr as *mut *mut c_void) as *mut c_void, (&mut pkr as *mut *mut c_void) as *mut c_void,
                        (&mut pvr as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pcos as *mut *mut c_void) as *mut c_void,
                        (&mut psin as *mut *mut c_void) as *mut c_void, (&mut pqp as *mut *mut c_void) as *mut c_void,
                        (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                        (&mut sp_i as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.qsa_qk_norm_rope_kv_m.launch((18, c as u32, 1), (32, 1, 1), 0, &engine.stream, &mut a_rk);

                    if start_pos == 0 && c >= 64 {
                        // hipBLASLt WMMA Causal FlashAttention (10x faster than scalar O(M^2)!)
                        let mut pqb = ws.qsa_q_bf16.as_ptr();
                        let mut a_pq: [*mut c_void; 3] = [
                            (&mut pqp as *mut *mut c_void) as *mut c_void,
                            (&mut pqb as *mut *mut c_void) as *mut c_void,
                            (&mut c_i as *mut c_int) as *mut c_void,
                        ];
                        ws.fk.qsa_pack_q.launch((((c * 16 * 256 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_pq);

                        let mut pkb = ws.qsa_k_bf16.as_ptr();
                        let mut pvb = ws.qsa_v_bf16.as_ptr();
                        let mut a_pkv: [*mut c_void; 5] = [
                            (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                            (&mut pkb as *mut *mut c_void) as *mut c_void, (&mut pvb as *mut *mut c_void) as *mut c_void,
                            (&mut c_i as *mut c_int) as *mut c_void,
                        ];
                        ws.fk.qsa_pack_kv.launch((((c * 2 * 256 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_pkv);

                        for kv in 0..2usize {
                            let q_ptr = (ws.qsa_q_bf16.as_ptr() as *const u16).add(kv * 8 * c * 256) as *const c_void;
                            let k_ptr = (ws.qsa_k_bf16.as_ptr() as *const u16).add(kv * c * 256) as *const c_void;
                            let v_ptr = (ws.qsa_v_bf16.as_ptr() as *const u16).add(kv * c * 256) as *const c_void;
                            let o_ptr = (ws.qsa_o_bf16.as_ptr() as *mut u16).add(kv * 8 * c * 256) as *mut c_void;
                            // S[8*c, c] = Q[8*c, 256] @ K[c, 256]^T
                            ws.blaslt.as_mut().unwrap().gemm_bf16_nt(q_ptr, k_ptr, ws.qsa_s_bf16.as_ptr(), 8 * c, c, 256, engine.stream.raw()).unwrap();
                            // Causal mask + softmax
                            let mut psb = ws.qsa_s_bf16.as_ptr();
                            let mut a_sm: [*mut c_void; 2] = [
                                (&mut psb as *mut *mut c_void) as *mut c_void,
                                (&mut c_i as *mut c_int) as *mut c_void,
                            ];
                            ws.fk.qsa_causal_softmax.launch(((8 * c) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sm);
                            // O[8*c, 256] = P[8*c, c] @ V[c, 256]
                            ws.blaslt.as_mut().unwrap().gemm_bf16_nn(ws.qsa_s_bf16.as_ptr(), v_ptr, o_ptr, 8 * c, 256, c, engine.stream.raw()).unwrap();
                        }
                        let mut pob = ws.qsa_o_bf16.as_ptr();
                        let mut pao = ws.qsa_attn.as_ptr();
                        let mut a_ug: [*mut c_void; 4] = [
                            (&mut pob as *mut *mut c_void) as *mut c_void, (&mut pqr as *mut *mut c_void) as *mut c_void,
                            (&mut pao as *mut *mut c_void) as *mut c_void, (&mut c_i as *mut c_int) as *mut c_void,
                        ];
                        ws.fk.qsa_unpack_gate.launch((((c * 16 * 256 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ug);
                    } else {
                        let mut pao = ws.qsa_attn.as_ptr();
                        let mut a_qa: [*mut c_void; 6] = [
                            (&mut pqp as *mut *mut c_void) as *mut c_void, (&mut pqr as *mut *mut c_void) as *mut c_void,
                            (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                            (&mut pao as *mut *mut c_void) as *mut c_void, (&mut sp_i as *mut c_int) as *mut c_void,
                        ];
                        ws.fk.qsa_causal_attn_m.launch((16, c as u32, 1), (256, 1, 1), 0, &engine.stream, &mut a_qa);
                    }
                    launch_mat_gemm_blaslt(ws, &engine.stream, *o_proj, ws.qsa_attn.as_ptr(), ws.block_out.as_ptr(), c, HIDDEN, 4096);
                    if let Some(t) = t1 { engine.stream.sync(); t_qsa += t.elapsed().as_secs_f64(); }
                }
            }

            let t2 = if prof { Some(std::time::Instant::now()) } else { None };
            // --- MLP HC + MoE + Shared Expert ---
            run_hc_blaslt(engine, ws, &layer.mlp_hc, c, 1);

            launch_mat_gemm_blaslt(ws, &engine.stream, MatWeight::Bf16(layer.moe.router), ws.block_in.as_ptr(), ws.router_logits.as_ptr(), c, NUM_EXPERTS, HIDDEN);
            let mut prl = ws.router_logits.as_ptr();
            let mut pei = ws.expert_ids.as_ptr();
            let mut pew = ws.top8_w.as_ptr();
            let mut a_t8: [*mut c_void; 3] = [
                (&mut prl as *mut *mut c_void) as *mut c_void,
                (&mut pei as *mut *mut c_void) as *mut c_void,
                (&mut pew as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.topk8_softmax_m.launch((c as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_t8);

            // Strided-Batched hipBLASLt BF16 WMMA MoE (c >= 32): 7 GPU launches/layer, ZERO atomics!
            if c < 32 && layer.moe.gu_fmt == super::engine::MoeFmt::Nvfp4 && layer.moe.dn_fmt == super::engine::MoeFmt::Nvfp4 {
                let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s; let mut pgts = layer.moe.g_ts;
                let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s; let mut puts = layer.moe.u_ts;
                let mut px = ws.block_in.as_ptr();
                let mut pinter = ws.moe_inter.as_ptr();
                let mut a_gu: [*mut c_void; 11] = [
                    (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                    (&mut pgts as *mut *mut c_void) as *mut c_void, (&mut pup as *mut *mut c_void) as *mut c_void,
                    (&mut pus as *mut *mut c_void) as *mut c_void, (&mut puts as *mut *mut c_void) as *mut c_void,
                    (&mut pei as *mut *mut c_void) as *mut c_void, (&mut px as *mut *mut c_void) as *mut c_void,
                    (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_gate_up_silu_b.launch(((MOE_INTER / 8) as u32, TOP_K as u32, c as u32), (256, 1, 1), 0, &engine.stream, &mut a_gu);
                let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s; let mut pdts = layer.moe.d_ts;
                let mut py = ws.block_out.as_ptr();
                let mut a_dn: [*mut c_void; 9] = [
                    (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                    (&mut pdts as *mut *mut c_void) as *mut c_void, (&mut pei as *mut *mut c_void) as *mut c_void,
                    (&mut pew as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_down_wsum_m.launch(((HIDDEN / 16) as u32, c as u32, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
            } else {
                let cap: usize = if c >= 1024 { 64 } else if c >= 256 { 32 } else { 16 };
                let total_rows = NUM_EXPERTS * cap;
                let mut cap_i = cap as c_int;
                let mut peid_r = ws.expert_ids.as_ptr();
                let mut pbidx_r = ws.bmm_tok_idx.as_ptr();
                let mut pt2g_r = ws.tok_to_grp.as_ptr();
                let mut a_rt: [*mut c_void; 5] = [
                    (&mut peid_r as *mut *mut c_void) as *mut c_void,
                    (&mut pbidx_r as *mut *mut c_void) as *mut c_void,
                    (&mut pt2g_r as *mut *mut c_void) as *mut c_void,
                    (&mut c_i as *mut c_int) as *mut c_void,
                    (&mut cap_i as *mut c_int) as *mut c_void,
                ];
                ws.fk.build_bmm_routing.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_rt);

                // 1. Gather x[c, H] -> bmm_a_bf16[256, cap, H]
                let mut px = ws.block_in.as_ptr();
                let mut pbidx = ws.bmm_tok_idx.as_ptr();
                let mut pba = ws.bmm_a_bf16.as_ptr();
                let mut tr_i = total_rows as c_int;
                let mut a_gb: [*mut c_void; 5] = [
                    (&mut px as *mut *mut c_void) as *mut c_void, (&mut pbidx as *mut *mut c_void) as *mut c_void,
                    (&mut pba as *mut *mut c_void) as *mut c_void, (&mut tr_i as *mut c_int) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.gather_bmm.launch((((total_rows * HIDDEN + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_gb);

                // 2-5. L3(MALL)-Resident Tiled Strided-Batched hipBLASLt MoE (TILE_E=8 => 16 MB fits 100% in 32 MB L3!)
                const TILE_E: usize = 4;
                let g_p_es = MOE_INTER * (HIDDEN / 2);
                let g_s_es = MOE_INTER * (HIDDEN / 16);
                let d_p_es = HIDDEN * (MOE_INTER / 2);
                let d_s_es = HIDDEN * (MOE_INTER / 16);
                let mut te_i = TILE_E as c_int;
                let mut pw = ws.w_bf16.as_ptr();
                let dq_blocks_gu = ((TILE_E * MOE_INTER * HIDDEN + 2047) / 2048) as u32;
                let dq_blocks_dn = ((TILE_E * HIDDEN * MOE_INTER + 2047) / 2048) as u32;

                for e0 in (0..NUM_EXPERTS).step_by(TILE_E) {
                    let a_off = e0 * cap * HIDDEN;
                    let g_off = e0 * cap * MOE_INTER;
                    let a_ptr = (ws.bmm_a_bf16.as_ptr() as *const u16).add(a_off) as *const c_void;
                    let g_ptr = (ws.bmm_g_bf16.as_ptr() as *mut u16).add(g_off) as *mut c_void;
                    let u_ptr = (ws.bmm_u_bf16.as_ptr() as *mut u16).add(g_off) as *mut c_void;
                    let o_ptr = (ws.bmm_o_bf16.as_ptr() as *mut u16).add(a_off) as *mut c_void;

                    match layer.moe.gu_fmt {
                        super::engine::MoeFmt::G3 | super::engine::MoeFmt::G4 => {
                            let mut pa = a_ptr as *mut c_void;
                            let mut nba = (TILE_E * cap * (HIDDEN / 256)) as c_int;
                            let mut aha: [*mut c_void; 2] = [(&mut pa as *mut *mut c_void) as *mut c_void, (&mut nba as *mut c_int) as *mut c_void];
                            ws.fk.fwht256_bf16_inplace.launch((nba as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut aha);
                            if layer.moe.gu_fmt == super::engine::MoeFmt::G4 {
                                let g4_gu_w_es = MOE_INTER * (HIDDEN / 2);
                                let g4_gu_s_es = MOE_INTER * (HIDDEN / 64) * 2;
                                let mut n_all = (TILE_E * MOE_INTER) as c_int;
                                let blks = ((TILE_E * MOE_INTER * HIDDEN) / 2 + 255) / 256;
                                let mut pgp = (layer.moe.g_p as *const u8).add(e0 * g4_gu_w_es) as *mut c_void;
                                let mut pgs = (layer.moe.g_s as *const u8).add(e0 * g4_gu_s_es) as *mut c_void;
                                let mut adqg: [*mut c_void; 5] = [(&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut n_all as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void];
                                ws.fk.dequant_g4_to_bf16.launch((blks as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut adqg);
                                ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(a_ptr, ws.w_bf16.as_ptr(), g_ptr, TILE_E, cap, MOE_INTER, HIDDEN, engine.stream.raw()).unwrap();
                                let mut pup = (layer.moe.u_p as *const u8).add(e0 * g4_gu_w_es) as *mut c_void;
                                let mut pus = (layer.moe.u_s as *const u8).add(e0 * g4_gu_s_es) as *mut c_void;
                                let mut adqu: [*mut c_void; 5] = [(&mut pup as *mut *mut c_void) as *mut c_void, (&mut pus as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut n_all as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void];
                                ws.fk.dequant_g4_to_bf16.launch((blks as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut adqu);
                                ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(a_ptr, ws.w_bf16.as_ptr(), u_ptr, TILE_E, cap, MOE_INTER, HIDDEN, engine.stream.raw()).unwrap();
                            } else {
                                let g3_gu_w_es = MOE_INTER * (HIDDEN / 128) * 48;
                                let g3_gu_s_es = MOE_INTER * (HIDDEN / 128) * 2;
                                let grps_gu = (TILE_E * MOE_INTER * (HIDDEN / 128)) as u32;
                                let mut pgp = (layer.moe.g_p as *const u8).add(e0 * g3_gu_w_es) as *mut c_void;
                                let mut pgs = (layer.moe.g_s as *const u8).add(e0 * g3_gu_s_es) as *mut c_void;
                                let mut adqg: [*mut c_void; 6] = [(&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut te_i as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void];
                                ws.fk.g3_dequant_experts_bf16.launch((grps_gu, 1, 1), (128, 1, 1), 0, &engine.stream, &mut adqg);
                                ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(a_ptr, ws.w_bf16.as_ptr(), g_ptr, TILE_E, cap, MOE_INTER, HIDDEN, engine.stream.raw()).unwrap();
                                let mut pup = (layer.moe.u_p as *const u8).add(e0 * g3_gu_w_es) as *mut c_void;
                                let mut pus = (layer.moe.u_s as *const u8).add(e0 * g3_gu_s_es) as *mut c_void;
                                let mut adqu: [*mut c_void; 6] = [(&mut pup as *mut *mut c_void) as *mut c_void, (&mut pus as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut te_i as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void];
                                ws.fk.g3_dequant_experts_bf16.launch((grps_gu, 1, 1), (128, 1, 1), 0, &engine.stream, &mut adqu);
                                ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(a_ptr, ws.w_bf16.as_ptr(), u_ptr, TILE_E, cap, MOE_INTER, HIDDEN, engine.stream.raw()).unwrap();
                            }
                        }
                        super::engine::MoeFmt::Nvfp4 => {
                            let mut pgp = (layer.moe.g_p as *const u8).add(e0 * g_p_es) as *mut c_void;
                            let mut pgs = (layer.moe.g_s as *const u8).add(e0 * g_s_es) as *mut c_void;
                            let mut pgts = (layer.moe.g_ts as *const f32).add(e0) as *mut c_void;
                            let mut a_dqg: [*mut c_void; 7] = [(&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void, (&mut pgts as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut te_i as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void];
                            ws.fk.nvfp4_dequant_experts.launch((dq_blocks_gu, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_dqg);
                            ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(a_ptr, ws.w_bf16.as_ptr(), g_ptr, TILE_E, cap, MOE_INTER, HIDDEN, engine.stream.raw()).unwrap();
                            let mut pup = (layer.moe.u_p as *const u8).add(e0 * g_p_es) as *mut c_void;
                            let mut pus = (layer.moe.u_s as *const u8).add(e0 * g_s_es) as *mut c_void;
                            let mut puts = (layer.moe.u_ts as *const f32).add(e0) as *mut c_void;
                            let mut a_dqu: [*mut c_void; 7] = [(&mut pup as *mut *mut c_void) as *mut c_void, (&mut pus as *mut *mut c_void) as *mut c_void, (&mut puts as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut te_i as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void];
                            ws.fk.nvfp4_dequant_experts.launch((dq_blocks_gu, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_dqu);
                            ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(a_ptr, ws.w_bf16.as_ptr(), u_ptr, TILE_E, cap, MOE_INTER, HIDDEN, engine.stream.raw()).unwrap();
                        }
                    }
                    let mut pbg = g_ptr; let mut pbu = u_ptr;
                    let n_tile = TILE_E * cap * MOE_INTER;
                    let mut n_sm_b = n_tile as c_int;
                    let mut a_smb: [*mut c_void; 4] = [(&mut pbg as *mut *mut c_void) as *mut c_void, (&mut pbu as *mut *mut c_void) as *mut c_void, (&mut pbg as *mut *mut c_void) as *mut c_void, (&mut n_sm_b as *mut c_int) as *mut c_void];
                    ws.fk.silu_mul_bf16.launch((((n_tile + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_smb);
                    match layer.moe.dn_fmt {
                        super::engine::MoeFmt::G3 | super::engine::MoeFmt::G4 => {
                            let mut nbg = (TILE_E * cap * (MOE_INTER / 256)) as c_int;
                            let mut ahg: [*mut c_void; 2] = [(&mut pbg as *mut *mut c_void) as *mut c_void, (&mut nbg as *mut c_int) as *mut c_void];
                            ws.fk.fwht256_bf16_inplace.launch((nbg as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ahg);
                            if layer.moe.dn_fmt == super::engine::MoeFmt::G4 {
                                let g4_dn_w_es = HIDDEN * (MOE_INTER / 2);
                                let g4_dn_s_es = HIDDEN * (MOE_INTER / 64) * 2;
                                let mut n_all = (TILE_E * HIDDEN) as c_int;
                                let blks = ((TILE_E * HIDDEN * MOE_INTER) / 2 + 255) / 256;
                                let mut pdp = (layer.moe.d_p as *const u8).add(e0 * g4_dn_w_es) as *mut c_void;
                                let mut pds = (layer.moe.d_s as *const u8).add(e0 * g4_dn_s_es) as *mut c_void;
                                let mut adqd: [*mut c_void; 5] = [(&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut n_all as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void];
                                ws.fk.dequant_g4_to_bf16.launch((blks as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut adqd);
                            } else {
                                let g3_dn_w_es = HIDDEN * (MOE_INTER / 128) * 48;
                                let g3_dn_s_es = HIDDEN * (MOE_INTER / 128) * 2;
                                let grps_dn = (TILE_E * HIDDEN * (MOE_INTER / 128)) as u32;
                                let mut pdp = (layer.moe.d_p as *const u8).add(e0 * g3_dn_w_es) as *mut c_void;
                                let mut pds = (layer.moe.d_s as *const u8).add(e0 * g3_dn_s_es) as *mut c_void;
                                let mut adqd: [*mut c_void; 6] = [(&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut te_i as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void];
                                ws.fk.g3_dequant_experts_bf16.launch((grps_dn, 1, 1), (128, 1, 1), 0, &engine.stream, &mut adqd);
                            }
                            ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(g_ptr, ws.w_bf16.as_ptr(), o_ptr, TILE_E, cap, HIDDEN, MOE_INTER, engine.stream.raw()).unwrap();
                        }
                        super::engine::MoeFmt::Nvfp4 => {
                            let mut pdp = (layer.moe.d_p as *const u8).add(e0 * d_p_es) as *mut c_void;
                            let mut pds = (layer.moe.d_s as *const u8).add(e0 * d_s_es) as *mut c_void;
                            let mut pdts = (layer.moe.d_ts as *const f32).add(e0) as *mut c_void;
                            let mut a_dqd: [*mut c_void; 7] = [(&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void, (&mut pdts as *mut *mut c_void) as *mut c_void, (&mut pw as *mut *mut c_void) as *mut c_void, (&mut te_i as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void];
                            ws.fk.nvfp4_dequant_experts.launch((dq_blocks_dn, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_dqd);
                            ws.blaslt.as_mut().unwrap().gemm_bf16_nt_batched(g_ptr, ws.w_bf16.as_ptr(), o_ptr, TILE_E, cap, HIDDEN, MOE_INTER, engine.stream.raw()).unwrap();
                        }
                    }
                }

                // 6. Non-atomic Top-8 weighted reduction -> block_out[c, H]!
                let mut pbo_b = ws.bmm_o_bf16.as_ptr();
                let mut pt2g = ws.tok_to_grp.as_ptr();
                let mut ptw = ws.top8_w.as_ptr();
                let mut pbo = ws.block_out.as_ptr();
                let mut a_red: [*mut c_void; 5] = [
                    (&mut pbo_b as *mut *mut c_void) as *mut c_void, (&mut pt2g as *mut *mut c_void) as *mut c_void,
                    (&mut ptw as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.reduce_top8_bmm.launch((c as u32, (HIDDEN / 256) as u32, 1), (256, 1, 1), 0, &engine.stream, &mut a_red);
            }

            // Shared expert via hipBLASLt WMMA + 1 batched shared_gate_add_m launch!
            launch_mat_gemm_blaslt(ws, &engine.stream, layer.moe.shared_gate, ws.block_in.as_ptr(), ws.shared_g.as_ptr(), c, MOE_INTER, HIDDEN);
            launch_mat_gemm_blaslt(ws, &engine.stream, layer.moe.shared_up,   ws.block_in.as_ptr(), ws.shared_u.as_ptr(), c, MOE_INTER, HIDDEN);
            let mut psg = ws.shared_g.as_ptr(); let mut psu = ws.shared_u.as_ptr();
            let mut n_sm = (c * MOE_INTER) as c_int;
            let mut a_sm: [*mut c_void; 4] = [
                (&mut psg as *mut *mut c_void) as *mut c_void, (&mut psu as *mut *mut c_void) as *mut c_void,
                (&mut psg as *mut *mut c_void) as *mut c_void, (&mut n_sm as *mut c_int) as *mut c_void,
            ];
            engine.k.silu_mul.launch((((c * MOE_INTER + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sm);
            launch_mat_gemm_blaslt(ws, &engine.stream, layer.moe.shared_down, ws.shared_g.as_ptr(), ws.shared_out.as_ptr(), c, HIDDEN, MOE_INTER);
            let mut pxm = ws.block_in.as_ptr();
            let mut psgw = layer.moe.shared_gate_w;
            let mut psom = ws.shared_out.as_ptr();
            let mut pym = ws.block_out.as_ptr();
            let mut a_sa: [*mut c_void; 5] = [
                (&mut pxm as *mut *mut c_void) as *mut c_void, (&mut psgw as *mut *mut c_void) as *mut c_void,
                (&mut psom as *mut *mut c_void) as *mut c_void, (&mut pym as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            ws.fk.shared_gate_add_m.launch((c as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sa);
            if let Some(t) = t2 { engine.stream.sync(); t_moe += t.elapsed().as_secs_f64(); }
        }
        if prof {
            eprintln!(
                "[prefill prof c={c}] HC={:.1}ms GDN={:.1}ms QSA={:.1}ms MoE+Sh={:.1}ms TOTAL={:.1}ms ({:.0} tok/s)",
                t_dense*1000.0, t_gdn*1000.0, t_qsa*1000.0, t_moe*1000.0,
                (t_dense+t_gdn+t_qsa+t_moe)*1000.0, c as f64 / (t_dense+t_gdn+t_qsa+t_moe)
            );
        }

        if let Some(df) = dflash.as_deref_mut() {
            df.inject_ctx_buf(engine, &ws.fk, ws.pf_tap_ctx.as_ptr() as *const f32, c, start_pos);
        }
        let mtp_combined = if let Some(m) = mtp.as_deref_mut() {
            // Combine layer 39 MoE block_out into ws.h_stream for ALL c tokens so multi[0..c] is ready!
            let mut ph_all = ws.h_stream.as_ptr();
            let mut pbo_all = ws.block_out.as_ptr();
            let mut pinj_all = ws.inj.as_ptr();
            let mut a_co: [*mut c_void; 3] = [
                (&mut ph_all as *mut *mut c_void) as *mut c_void,
                (&mut pbo_all as *mut *mut c_void) as *mut c_void,
                (&mut pinj_all as *mut *mut c_void) as *mut c_void,
            ];
            m.hc_combine_only.launch(((4 * c) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_co);
            for i in 0..c {
                if start_pos + i + 1 < token_ids.len() {
                    let multi_i = (ws.h_stream.as_ptr() as *const f32).add(i * HC_DIM) as *const c_void;
                    m.kv_step(engine, multi_i, token_ids[start_pos + i + 1], start_pos + i);
                }
            }
            if is_last_chunk {
                let last_multi = (ws.h_stream.as_ptr() as *const f32).add((c - 1) * HC_DIM) as *const c_void;
                m.set_multi_from_dev(engine, last_multi);
            }
            true
        } else {
            false
        };
        engine.slot.pos += c;
        offset += c;

        if is_last_chunk {
            // Only compute Final HC + LM Head for the LAST token (index c - 1)!
            let last = c - 1;
            let mut php = (ws.h_stream.as_ptr() as *mut f32).add(last * HC_DIM) as *mut c_void;
            let mut pbo = (ws.block_out.as_ptr() as *mut f32).add(last * HIDDEN) as *mut c_void;
            let mut ppi = (ws.inj.as_ptr() as *mut f32).add(last * HC_STREAMS) as *mut c_void;
            let mut pnw = engine.final_hc_norm;
            let mut pxn = engine.scratch.xn.as_ptr();
            let mut m_one: c_int = if mtp_combined { 0 } else { 1 };
            let mut a_fhc: [*mut c_void; 7] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
                (&mut m_one as *mut c_int) as *mut c_void,
            ];
            engine.k.hc_combine_norm.launch((4, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_fhc);
            super::engine::launch_mat_gemv(&engine.k, &engine.stream, engine.final_hc_down, pxn, engine.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
            let mut plr = engine.hc_lowrank.as_ptr();
            let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
            engine.k.hc_lowrank_silu.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
            super::engine::launch_mat_gemv(&engine.k, &engine.stream, engine.final_hc_up, engine.hc_lowrank.as_ptr(), engine.hc_gate.as_ptr(), HC_DIM, HC_RANK);
            let mut pg = engine.hc_gate.as_ptr();
            let mut py = engine.scratch.block_in.as_ptr();
            let mut a_um: [*mut c_void; 3] = [
                (&mut pg as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
            ];
            engine.k.hc_up_mix.launch((8, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);
            super::engine::launch_mat_gemv(&engine.k, &engine.stream, engine.lm_head, engine.scratch.block_in.as_ptr(), engine.scratch.logits.as_ptr(), VOCAB_SIZE, HIDDEN);
            super::engine::launch_argmax(&engine.k, &engine.stream, engine.scratch.logits.as_ptr(), VOCAB_SIZE, engine.scratch.out_tok.as_ptr());
            engine.stream.sync();
            return engine.scratch.out_tok.as_slice()[0] as u32;
        }
    }
    0
}

unsafe fn run_hc_blaslt(engine: &Qwen4HipEngine, ws: &mut FastWorkspace, hc: &HcWeights, c: usize, mut has_prev: c_int) {
    let mut php = ws.h_stream.as_ptr();
    let mut pbo = ws.block_out.as_ptr();
    let mut ppi = ws.inj.as_ptr();
    let mut pnw = hc.norm;
    let mut pxn = ws.xn.as_ptr();
    let mut a_hc: [*mut c_void; 7] = [
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
        (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut has_prev as *mut c_int) as *mut c_void,
    ];
    engine.k.hc_combine_norm.launch(((4 * c) as u32, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_hc);
    launch_mat_gemm_blaslt(ws, &engine.stream, hc.down, pxn, ws.hc_lowrank.as_ptr(), c, HC_RANK, HC_DIM);
    let mut plr = ws.hc_lowrank.as_ptr();
    let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
    ws.fk.hc_lowrank_silu_m.launch((c as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
    launch_mat_gemm_blaslt(ws, &engine.stream, hc.up, ws.hc_lowrank.as_ptr(), ws.hc_gate.as_ptr(), c, HC_DIM, HC_RANK);
    let mut pg = ws.hc_gate.as_ptr();
    let mut py = ws.block_in.as_ptr();
    let mut a_um: [*mut c_void; 3] = [
        (&mut pg as *mut *mut c_void) as *mut c_void,
        (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.hc_up_mix_m.launch((8, c as u32, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);
    launch_mat_gemm_blaslt(ws, &engine.stream, hc.inject, pxn, ws.inj.as_ptr(), c, HC_STREAMS, HC_DIM);
}



// ============================================================================
// M=5 Speculative Verification (draft_4 + verify_m5)
// ============================================================================
pub unsafe fn launch_mat_gemv_m5(
    fk: &FastKernels,
    s: &HipStream,
    mat: MatWeight,
    x: *mut c_void,
    y: *mut c_void,
    n: usize,
    k: usize,
) {
    let mut ni = n as c_int;
    let mut ki = k as c_int;
    let mut px = x;
    let mut py = y;
    match mat {
        MatWeight::Bf16(mut w) => {
            let mut args: [*mut c_void; 5] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void,
                (&mut ni as *mut c_int) as *mut c_void,
                (&mut ki as *mut c_int) as *mut c_void,
            ];
            fk.bf16_gemv_m5.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut args);
        }
        MatWeight::G4 { mut w, mut scales } => {
            let mut px_g = x; let mut ph = fk.h256_f16.as_ptr();
            let mut nblk = (5 * (k / 256)) as c_int;
            let mut ah: [*mut c_void; 3] = [
                (&mut px_g as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nblk as *mut c_int) as *mut c_void,
            ];
            fk.fwht256_f32_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, s, &mut ah);
            let mut py_g = y; let mut ni_g = n as c_int; let mut ki_g = k as c_int;
            let mut ag: [*mut c_void; 6] = [
                (&mut w as *mut *mut c_void) as *mut c_void,
                (&mut scales as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut py_g as *mut *mut c_void) as *mut c_void,
                (&mut ni_g as *mut c_int) as *mut c_void,
                (&mut ki_g as *mut c_int) as *mut c_void,
            ];
            fk.g4_wave32_fdot2_m5.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut ag);
        }
        MatWeight::Nvfp4 { .. } | MatWeight::Fp8 { .. } => {
            launch_mat_gemv_m8(fk, s, mat, x, y, n, k);
        }
    }
}

pub unsafe fn launch_mat_fdot2_m5_pre(
    fk: &FastKernels, s: &HipStream, mat: MatWeight,
    x_f16: *mut c_void, x_f32: *mut c_void, y: *mut c_void, n: usize, k: usize
) {
    if let MatWeight::G4 { mut w, mut scales } = mat {
        let mut px = x_f16; let mut ph = fk.h256_f16.as_ptr();
        let mut nblk = (5 * (k / 256)) as c_int;
        let mut ah: [*mut c_void; 3] = [
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut nblk as *mut c_int) as *mut c_void,
        ];
        fk.fwht256_f16_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, s, &mut ah);
        let mut py = y; let mut ni = n as c_int; let mut ki = k as c_int;
        let mut ag: [*mut c_void; 6] = [
            (&mut w as *mut *mut c_void) as *mut c_void,
            (&mut scales as *mut *mut c_void) as *mut c_void,
            (&mut ph as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut ni as *mut c_int) as *mut c_void,
            (&mut ki as *mut c_int) as *mut c_void,
        ];
        fk.g4_wave32_fdot2_m5.launch((((n + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, s, &mut ag);
        return;
    }
    launch_mat_gemv_m5(fk, s, mat, x_f32, y, n, k);
}

unsafe fn run_hc_m5(engine: &Qwen4HipEngine, ws: &FastWorkspace, hc: &HcWeights, mut has_prev: c_int) {
    if let (
        MatWeight::G4 { w: mut wd, scales: mut sd },
        MatWeight::G4 { w: mut wu, scales: mut su },
    ) = (hc.down, hc.up) {
        let mut php = ws.h_stream.as_ptr();
        let mut pbo = ws.block_out.as_ptr();
        let mut ppi = ws.inj.as_ptr();
        let mut pnw = hc.norm;
        let mut pxn = ws.xn.as_ptr();
        let mut ph = ws.fk.h256_f16.as_ptr();
        let mut pinjp = ws.fk.hc_inj_part.as_ptr();
        let mut fused_ok = false;
        if let MatWeight::Fp8 { w: mut winj, scales: mut sinj } = hc.inject {
            let mut a1: [*mut c_void; 11] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut winj as *mut *mut c_void) as *mut c_void, (&mut sinj as *mut *mut c_void) as *mut c_void,
                (&mut php as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
            ];
            ws.fk.hc_combine_norm_h256_inj_fp8_m4.launch((20, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a1);
            fused_ok = true;
        } else if let MatWeight::Bf16(mut winj) = hc.inject {
            let mut a1: [*mut c_void; 10] = [
                (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
                (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
                (&mut winj as *mut *mut c_void) as *mut c_void, (&mut php as *mut *mut c_void) as *mut c_void,
                (&mut pxn as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pinjp as *mut *mut c_void) as *mut c_void, (&mut has_prev as *mut c_int) as *mut c_void,
            ];
            ws.fk.hc_combine_norm_h256_inj_m4.launch((20, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a1);
            fused_ok = true;
        }
        if fused_ok {
            let mut plr = ws.hc_lowrank.as_ptr();
            let mut a2: [*mut c_void; 6] = [
                (&mut wd as *mut *mut c_void) as *mut c_void, (&mut sd as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pinjp as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void, (&mut ppi as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.hc_down_silu_g4_m5.launch((256, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a2);

            let mut py = ws.block_in.as_ptr();
            let mut py16 = ws.fk.block_in_f16.as_ptr();
            let mut a3: [*mut c_void; 6] = [
                (&mut wu as *mut *mut c_void) as *mut c_void, (&mut su as *mut *mut c_void) as *mut c_void,
                (&mut plr as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
                (&mut py as *mut *mut c_void) as *mut c_void, (&mut py16 as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.hc_up_mix_g4_m5.launch((128, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a3);
            return;
        }
    }
    run_hc_m8(engine, ws, hc, has_prev);
}

pub unsafe fn step_tokens_m5(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    tokens: &[u32; 5],
) -> [u32; 5] {
    let start_pos = engine.slot.pos;
    ws.last_start_pos = start_pos;
    engine.d_pos.as_mut_slice()[0] = start_pos as i32;

    if let Some(ple) = engine.ple.as_mut() { ple.fill_ple_vecs(tokens, false); }
    if !ws.snap_ptrs_init {
        for g in 0..30 {
            ws.snap_conv_src_ptrs.as_mut_slice()[g] = engine.slot.gdn_conv[g].as_ptr() as u64;
            ws.snap_conv_dst_ptrs.as_mut_slice()[g] = ws.snap_gdn_conv[g].as_ptr() as u64;
            ws.snap_temp_src_ptrs.as_mut_slice()[g] = engine.slot.gdn_temporal[g].as_ptr() as u64;
            ws.snap_temp_dst_ptrs.as_mut_slice()[g] = ws.snap_gdn_temporal[g].as_ptr() as u64;
        }
        ws.snap_ptrs_init = true;
    }
    let h_slice = ws.h_stream_host.as_mut_slice();
    for m in 0..5 {
        let emb_row = std::slice::from_raw_parts(engine.embed_bf16.add((tokens[m] as usize) * HIDDEN), HIDDEN);
        for s in 0..HC_STREAMS {
            let base = m * HC_DIM + s * HIDDEN;
            for i in 0..HIDDEN {
                h_slice[base + i] = f32::from_bits((emb_row[i] as u32) << 16);
            }
        }
    }
    engine.stream.memcpy_d2d_async(ws.h_stream.as_ptr(), ws.h_stream_host.as_ptr(), 5 * HC_DIM * 4);

    if std::env::var("BRANE_NOGRAPH").is_ok() {
        enqueue_m5_body(engine, ws);
    } else {
        if ws.m5_graph.is_none() {
            engine.stream.begin_capture();
            enqueue_m5_body(engine, ws);
            ws.m5_graph = Some(engine.stream.end_capture());
        }
        ws.m5_graph.as_ref().unwrap().launch(&engine.stream);
    }
    engine.stream.sync();

    let s = ws.out_toks_m4.as_slice();
    [s[0] as u32, s[1] as u32, s[2] as u32, s[3] as u32, s[4] as u32]
}

unsafe fn enqueue_m5_body(engine: &Qwen4HipEngine, ws: &FastWorkspace) {
    if let Some(ple) = engine.ple.as_ref() { ple.snapshot(&engine.stream); }
    let mut pcs = ws.snap_conv_src_ptrs.as_ptr();
    let mut pcd = ws.snap_conv_dst_ptrs.as_ptr();
    let mut pts = ws.snap_temp_src_ptrs.as_ptr();
    let mut ptd = ws.snap_temp_dst_ptrs.as_ptr();
    let mut a_sn: [*mut c_void; 4] = [
        (&mut pcs as *mut *mut c_void) as *mut c_void,
        (&mut pcd as *mut *mut c_void) as *mut c_void,
        (&mut pts as *mut *mut c_void) as *mut c_void,
        (&mut ptd as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.snap_gdn_all.launch((30, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_sn);

    let mut has_prev: c_int = 0;
    let mut m_five: c_int = 5;
    let mut pdpos = engine.d_pos.as_ptr();
    let mut n_inter: c_int = MOE_INTER as c_int;
    let mut n_hidden: c_int = HIDDEN as c_int;

    for (lidx, layer) in engine.layers.iter().enumerate() {
        if lidx == 1 {
            if let Some(ple) = engine.ple.as_ref() {
                ple.apply_layer1(&engine.k, Some(&ws.fk), &engine.stream, ws.h_stream.as_ptr(), ws.block_out.as_ptr(), ws.inj.as_ptr(), 5);
                has_prev = 0;
            }
        }
        run_hc_m5(engine, ws, &layer.attn_hc, has_prev);
        has_prev = 1;

        match &layer.attn {
            AttnWeights::Gdn { gdn_idx, in_qkv, w_conv, a_log, dt_bias, norm_w, out_proj, .. } => {
                let qkv_ptr = ws.saved_qkvzab_m4[*gdn_idx].as_ptr();
                launch_mat_fdot2_m5_pre(&ws.fk, &engine.stream, *in_qkv, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), qkv_ptr, 12352, HIDDEN);

                let mut pqkv = qkv_ptr;
                let mut pwc = *w_conv;
                let mut pcs_l = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                let mut pqn = ws.qn.as_ptr();
                let mut pkn = ws.kn.as_ptr();
                let mut pvv = ws.vv.as_ptr();
                let mut a_conv: [*mut c_void; 7] = [
                    (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                    (&mut pcs_l as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                    (&mut m_five as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                let mut pal = *a_log;
                let mut pdt = *dt_bias;
                let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                let mut pco = ws.gdn_core.as_ptr();
                let mut a_tem: [*mut c_void; 9] = [
                    (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                    (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                    (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                    (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                    (&mut m_five as *mut c_int) as *mut c_void,
                ];
                ws.fk.gdn_temporal_fast_lds_m5.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);

                let mut pnw = *norm_w;
                let mut pgo = ws.fk.gdn_gated_f16.as_ptr();
                let mut a_gat: [*mut c_void; 4] = [
                    (&mut pco as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                    (&mut pnw as *mut *mut c_void) as *mut c_void, (&mut pgo as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.gdn_rmsnorm_strided_f16.launch((32, 5, 1), (32, 1, 1), 0, &engine.stream, &mut a_gat);

                launch_mat_fdot2_m5_pre(&ws.fk, &engine.stream, *out_proj, ws.fk.gdn_gated_f16.as_ptr(), ws.gdn_gated.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
            }
            AttnWeights::Qsa { qsa_idx, q_proj, k_proj, v_proj, q_norm, k_norm, o_proj, .. } => {
                if let (
                    MatWeight::G4 { w: mut qw, scales: mut qs },
                    MatWeight::G4 { w: mut kw, scales: mut ks },
                    MatWeight::G4 { w: mut vw, scales: mut vs },
                ) = (*q_proj, *k_proj, *v_proj) {
                    let mut px = ws.fk.block_in_f16.as_ptr();
                    let mut ph = ws.fk.h256_f16.as_ptr();
                    let mut nblk = (5 * (HIDDEN / 256)) as c_int;
                    let mut ah: [*mut c_void; 3] = [
                        (&mut px as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void,
                        (&mut nblk as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.fwht256_f16_to_f16.launch((nblk as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah);
                    let mut ki = HIDDEN as c_int;
                    let mut pyq = ws.qsa_qg.as_ptr(); let mut niq = 8192 as c_int;
                    let mut agq: [*mut c_void; 6] = [
                        (&mut qw as *mut *mut c_void) as *mut c_void, (&mut qs as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pyq as *mut *mut c_void) as *mut c_void,
                        (&mut niq as *mut c_int) as *mut c_void, (&mut ki as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.g4_wave32_fdot2_m5.launch((((8192 + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut agq);
                    let mut pyk = ws.qsa_k.as_ptr(); let mut nik = 512 as c_int;
                    let mut agk: [*mut c_void; 6] = [
                        (&mut kw as *mut *mut c_void) as *mut c_void, (&mut ks as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pyk as *mut *mut c_void) as *mut c_void,
                        (&mut nik as *mut c_int) as *mut c_void, (&mut ki as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.g4_wave32_fdot2_m5.launch((((512 + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut agk);
                    let mut pyv = ws.qsa_v.as_ptr(); let mut niv = 512 as c_int;
                    let mut agv: [*mut c_void; 6] = [
                        (&mut vw as *mut *mut c_void) as *mut c_void, (&mut vs as *mut *mut c_void) as *mut c_void,
                        (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pyv as *mut *mut c_void) as *mut c_void,
                        (&mut niv as *mut c_int) as *mut c_void, (&mut ki as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.g4_wave32_fdot2_m5.launch((((512 + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut agv);
                } else {
                    launch_mat_fdot2_m5_pre(&ws.fk, &engine.stream, *q_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_qg.as_ptr(), 8192, HIDDEN);
                    launch_mat_fdot2_m5_pre(&ws.fk, &engine.stream, *k_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_k.as_ptr(), 512, HIDDEN);
                    launch_mat_fdot2_m5_pre(&ws.fk, &engine.stream, *v_proj, ws.fk.block_in_f16.as_ptr(), ws.block_in.as_ptr(), ws.qsa_v.as_ptr(), 512, HIDDEN);
                }

                let mut pqr = ws.qsa_qg.as_ptr(); let mut pkr = ws.qsa_k.as_ptr(); let mut pvr = ws.qsa_v.as_ptr();
                let mut pqn = *q_norm; let mut pkn = *k_norm;
                let mut pcos = engine.rope.cos.as_ptr(); let mut psin = engine.rope.sin.as_ptr();
                let mut pqp = ws.qsa_q_post.as_ptr();
                let mut pkc = engine.slot.qsa_k[*qsa_idx].as_ptr();
                let mut pvc = engine.slot.qsa_v[*qsa_idx].as_ptr();
                let mut a_rk: [*mut c_void; 11] = [
                    (&mut pqr as *mut *mut c_void) as *mut c_void, (&mut pkr as *mut *mut c_void) as *mut c_void,
                    (&mut pvr as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                    (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pcos as *mut *mut c_void) as *mut c_void,
                    (&mut psin as *mut *mut c_void) as *mut c_void, (&mut pqp as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_qk_norm_rope_kv_m_dyn.launch((18, 5, 1), (32, 1, 1), 0, &engine.stream, &mut a_rk);

                let mut pao = ws.qsa_attn.as_ptr();
                let mut a_qa: [*mut c_void; 6] = [
                    (&mut pqp as *mut *mut c_void) as *mut c_void, (&mut pqr as *mut *mut c_void) as *mut c_void,
                    (&mut pkc as *mut *mut c_void) as *mut c_void, (&mut pvc as *mut *mut c_void) as *mut c_void,
                    (&mut pao as *mut *mut c_void) as *mut c_void, (&mut pdpos as *mut *mut c_void) as *mut c_void,
                ];
                ws.fk.qsa_causal_attn_m_dyn.launch((16, 5, 1), (256, 1, 1), 0, &engine.stream, &mut a_qa);
                launch_mat_gemv_m5(&ws.fk, &engine.stream, *o_proj, ws.qsa_attn.as_ptr(), ws.block_out.as_ptr(), HIDDEN, 4096);
            }
        }
        run_hc_m5(engine, ws, &layer.mlp_hc, 1);

        // Fork Shared Expert (NVFP4) onto aux_stream to overlap completely with MoE!
        let mut shared_overlapped = false;
        if let (
            MatWeight::Nvfp4 { packed: mut sgp, scales: mut sgs, ts: mut sgts },
            MatWeight::Nvfp4 { packed: mut sup, scales: mut sus, ts: mut suts },
            MatWeight::Nvfp4 { packed: mut sdp, scales: mut sds, ts: mut sdts },
        ) = (layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down) {
            ws.ev_mlp_ready.record(&engine.stream);
            ws.aux_stream.wait_event(&ws.ev_mlp_ready);
            let mut pxh_f16 = ws.fk.block_in_f16.as_ptr();
            let mut pxh_f32 = ws.block_in.as_ptr();
            let mut psgw = layer.moe.shared_gate_w;
            let mut psg_f16 = ws.shared_g.as_ptr();
            let mut psig = (ws.shared_g.as_ptr() as *mut u8).add(5 * MOE_INTER * 2) as *mut c_void;
            let mut pso = ws.shared_out.as_ptr();
            let mut a_sgu: [*mut c_void; 13] = [
                (&mut sgp as *mut *mut c_void) as *mut c_void, (&mut sgs as *mut *mut c_void) as *mut c_void,
                (&mut sgts as *mut f32) as *mut c_void, (&mut sup as *mut *mut c_void) as *mut c_void,
                (&mut sus as *mut *mut c_void) as *mut c_void, (&mut suts as *mut f32) as *mut c_void,
                (&mut pxh_f16 as *mut *mut c_void) as *mut c_void, (&mut pxh_f32 as *mut *mut c_void) as *mut c_void,
                (&mut psgw as *mut *mut c_void) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                (&mut psig as *mut *mut c_void) as *mut c_void,
                (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            ws.fk.shared_gu_silu_f16_m5.launch(((MOE_INTER / 4) as u32, 1, 1), (128, 1, 1), 0, &ws.aux_stream, &mut a_sgu);
            let mut a_sdn: [*mut c_void; 8] = [
                (&mut sdp as *mut *mut c_void) as *mut c_void, (&mut sds as *mut *mut c_void) as *mut c_void,
                (&mut sdts as *mut f32) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                (&mut psig as *mut *mut c_void) as *mut c_void, (&mut pso as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
            ];
            ws.fk.shared_dn_out_f16_m5.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &ws.aux_stream, &mut a_sdn);
            ws.ev_shared_done.record(&ws.aux_stream);
            shared_overlapped = true;
        }

        launch_mat_gemv_m5(&ws.fk, &engine.stream, MatWeight::Bf16(layer.moe.router), ws.block_in.as_ptr(), ws.router_logits.as_ptr(), NUM_EXPERTS, HIDDEN);
        let mut prl = ws.router_logits.as_ptr();
        let mut pei = ws.expert_ids.as_ptr();
        let mut pew = ws.top8_w.as_ptr();
        let mut a_t8: [*mut c_void; 3] = [
            (&mut prl as *mut *mut c_void) as *mut c_void,
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pew as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.topk8_softmax_m.launch((5, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_t8);

        let mut pce = ws.uniq_eids8.as_ptr();
        let mut pct = ws.uniq_slots8.as_ptr();
        let mut a_bc: [*mut c_void; 3] = [
            (&mut pei as *mut *mut c_void) as *mut c_void,
            (&mut pce as *mut *mut c_void) as *mut c_void,
            (&mut pct as *mut *mut c_void) as *mut c_void,
        ];
        ws.fk.moe_build_unique_m5.launch((1, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_bc);

        {
            let mut px = ws.fk.block_in_f16.as_ptr();
            let mut ph = ws.fk.h256_f16.as_ptr();
            let mut nb1: c_int = (5 * (HIDDEN / 256)) as c_int;
            let mut ah1: [*mut c_void; 3] = [
                (&mut px as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nb1 as *mut c_int) as *mut c_void,
            ];
            ws.fk.fwht256_f16_to_f16.launch((nb1 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah1);

            let mut pgp = layer.moe.g_p; let mut pgs = layer.moe.g_s;
            let mut pup = layer.moe.u_p; let mut pus = layer.moe.u_s;
            let mut pinter = ws.moe_inter.as_ptr();
            let mut a_gu: [*mut c_void; 10] = [
                (&mut pgp as *mut *mut c_void) as *mut c_void, (&mut pgs as *mut *mut c_void) as *mut c_void,
                (&mut pup as *mut *mut c_void) as *mut c_void, (&mut pus as *mut *mut c_void) as *mut c_void,
                (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void, (&mut pinter as *mut *mut c_void) as *mut c_void,
                (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
            ];
            if layer.moe.gu_fmt == super::engine::MoeFmt::G4 {
                ws.fk.moe_gu_silu_g4_dedup_m5.launch(((MOE_INTER / 8) as u32, 40, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
            } else {
                ws.fk.moe_gu_silu_g3_dedup_m5.launch(((MOE_INTER / 8) as u32, 40, 1), (256, 1, 1), 0, &engine.stream, &mut a_gu);
            }
        }
        {
            let mut pinter = ws.moe_inter.as_ptr();
            let mut ph = ws.fk.h256_f16.as_ptr();
            let mut nb2: c_int = (40 * (MOE_INTER / 256)) as c_int;
            let mut ah2: [*mut c_void; 3] = [
                (&mut pinter as *mut *mut c_void) as *mut c_void,
                (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut nb2 as *mut c_int) as *mut c_void,
            ];
            ws.fk.fwht256_f32_to_f16.launch((nb2 as u32, 1, 1), (32, 1, 1), 0, &engine.stream, &mut ah2);

            let mut pslots = ws.fk.moe_slot_out.as_ptr();
            let mut py = ws.block_out.as_ptr();
            let mut pdp = layer.moe.d_p; let mut pds = layer.moe.d_s;
            let mut a_dn: [*mut c_void; 9] = [
                (&mut pdp as *mut *mut c_void) as *mut c_void, (&mut pds as *mut *mut c_void) as *mut c_void,
                (&mut pce as *mut *mut c_void) as *mut c_void, (&mut pct as *mut *mut c_void) as *mut c_void,
                (&mut pew as *mut *mut c_void) as *mut c_void, (&mut ph as *mut *mut c_void) as *mut c_void,
                (&mut pslots as *mut *mut c_void) as *mut c_void,
                (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
            ];
            if layer.moe.dn_fmt == super::engine::MoeFmt::G4 {
                ws.fk.moe_dn_g4_dedup_m5.launch(((HIDDEN / 32) as u32, 40, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
            } else {
                ws.fk.moe_dn_g3_dedup_m5.launch(((HIDDEN / 64) as u32, 40, 1), (256, 1, 1), 0, &engine.stream, &mut a_dn);
            }
            if shared_overlapped {
                engine.stream.wait_event(&ws.ev_shared_done);
                let mut pso = ws.shared_out.as_ptr();
                let mut a_r8a: [*mut c_void; 4] = [
                    (&mut pslots as *mut *mut c_void) as *mut c_void,
                    (&mut pso as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_reduce8_add_m4.launch(((HIDDEN / 256) as u32, 5, 1), (256, 1, 1), 0, &engine.stream, &mut a_r8a);
            } else {
                let mut a_r8: [*mut c_void; 3] = [
                    (&mut pslots as *mut *mut c_void) as *mut c_void,
                    (&mut py as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.moe_reduce8_m8.launch(((HIDDEN / 256) as u32, 5, 1), (256, 1, 1), 0, &engine.stream, &mut a_r8);
            }
        }
        if !shared_overlapped {
            if let (
                MatWeight::Nvfp4 { packed: mut sgp, scales: mut sgs, ts: mut sgts },
                MatWeight::Nvfp4 { packed: mut sup, scales: mut sus, ts: mut suts },
                MatWeight::Nvfp4 { packed: mut sdp, scales: mut sds, ts: mut sdts },
            ) = (layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down) {
                let mut pxh_f16 = ws.fk.block_in_f16.as_ptr();
                let mut pxh_f32 = ws.block_in.as_ptr();
                let mut psgw = layer.moe.shared_gate_w;
                let mut psg_f16 = ws.shared_g.as_ptr();
                let mut psig = (ws.shared_g.as_ptr() as *mut u8).add(5 * MOE_INTER * 2) as *mut c_void;
                let mut pyh = ws.block_out.as_ptr();
                let mut a_sgu: [*mut c_void; 13] = [
                    (&mut sgp as *mut *mut c_void) as *mut c_void, (&mut sgs as *mut *mut c_void) as *mut c_void,
                    (&mut sgts as *mut f32) as *mut c_void, (&mut sup as *mut *mut c_void) as *mut c_void,
                    (&mut sus as *mut *mut c_void) as *mut c_void, (&mut suts as *mut f32) as *mut c_void,
                    (&mut pxh_f16 as *mut *mut c_void) as *mut c_void, (&mut pxh_f32 as *mut *mut c_void) as *mut c_void,
                    (&mut psgw as *mut *mut c_void) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                    (&mut psig as *mut *mut c_void) as *mut c_void,
                    (&mut n_inter as *mut c_int) as *mut c_void, (&mut n_hidden as *mut c_int) as *mut c_void,
                ];
                ws.fk.shared_gu_silu_f16_m5.launch(((MOE_INTER / 4) as u32, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_sgu);
                let mut a_sdn: [*mut c_void; 8] = [
                    (&mut sdp as *mut *mut c_void) as *mut c_void, (&mut sds as *mut *mut c_void) as *mut c_void,
                    (&mut sdts as *mut f32) as *mut c_void, (&mut psg_f16 as *mut *mut c_void) as *mut c_void,
                    (&mut psig as *mut *mut c_void) as *mut c_void, (&mut pyh as *mut *mut c_void) as *mut c_void,
                    (&mut n_hidden as *mut c_int) as *mut c_void, (&mut n_inter as *mut c_int) as *mut c_void,
                ];
                ws.fk.shared_dn_add_f16_m5.launch(((HIDDEN / 16) as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_sdn);
            }
        }
    }

    let mut php = ws.h_stream.as_ptr();
    let mut pbo = ws.block_out.as_ptr();
    let mut ppi = ws.inj.as_ptr();
    let mut pnw = engine.final_hc_norm;
    let mut pxn = ws.xn.as_ptr();
    let mut m_one: c_int = 1;
    let mut a_fhc: [*mut c_void; 7] = [
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pbo as *mut *mut c_void) as *mut c_void,
        (&mut ppi as *mut *mut c_void) as *mut c_void, (&mut pnw as *mut *mut c_void) as *mut c_void,
        (&mut php as *mut *mut c_void) as *mut c_void, (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut m_one as *mut c_int) as *mut c_void,
    ];
    engine.k.hc_combine_norm.launch((20, 1, 1), (128, 1, 1), 0, &engine.stream, &mut a_fhc);
    launch_mat_gemv_m5(&ws.fk, &engine.stream, engine.final_hc_down, pxn, ws.hc_lowrank.as_ptr(), HC_RANK, HC_DIM);
    let mut plr = ws.hc_lowrank.as_ptr();
    let mut a_ls: [*mut c_void; 1] = [(&mut plr as *mut *mut c_void) as *mut c_void];
    ws.fk.hc_lowrank_silu_m.launch((5, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_ls);
    launch_mat_gemv_m5(&ws.fk, &engine.stream, engine.final_hc_up, ws.hc_lowrank.as_ptr(), ws.hc_gate.as_ptr(), HC_DIM, HC_RANK);
    let mut pg = ws.hc_gate.as_ptr();
    let mut py = ws.block_in.as_ptr();
    let mut a_um: [*mut c_void; 3] = [
        (&mut pg as *mut *mut c_void) as *mut c_void,
        (&mut pxn as *mut *mut c_void) as *mut c_void,
        (&mut py as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.hc_up_mix_m.launch((8, 5, 1), (256, 1, 1), 0, &engine.stream, &mut a_um);

    launch_mat_gemv_m5(&ws.fk, &engine.stream, engine.lm_head, ws.block_in.as_ptr(), ws.logits_m4.as_ptr(), VOCAB_SIZE, HIDDEN);
    let mut plog = ws.logits_m4.as_ptr();
    let mut nv = VOCAB_SIZE as c_int;
    let mut pout = ws.out_toks_m4.as_ptr();
    let mut a_am: [*mut c_void; 3] = [
        (&mut plog as *mut *mut c_void) as *mut c_void,
        (&mut nv as *mut c_int) as *mut c_void,
        (&mut pout as *mut *mut c_void) as *mut c_void,
    ];
    ws.fk.argmax_m.launch((5, 1, 1), (256, 1, 1), 0, &engine.stream, &mut a_am);
}

pub unsafe fn commit_m5(engine: &mut Qwen4HipEngine, ws: &mut FastWorkspace, n_acc: usize) {
    assert!(n_acc >= 1 && n_acc <= 5);
    if n_acc < 5 {
        let gidx = n_acc - 1;
        if ws.commit_graphs[gidx].is_none() {
            let mut m_acc = n_acc as c_int;
            engine.stream.begin_capture();
            let mut pcs = ws.snap_conv_dst_ptrs.as_ptr();
            let mut pcd = ws.snap_conv_src_ptrs.as_ptr();
            let mut pts = ws.snap_temp_dst_ptrs.as_ptr();
            let mut ptd = ws.snap_temp_src_ptrs.as_ptr();
            let mut a_sn: [*mut c_void; 4] = [
                (&mut pcs as *mut *mut c_void) as *mut c_void,
                (&mut pcd as *mut *mut c_void) as *mut c_void,
                (&mut pts as *mut *mut c_void) as *mut c_void,
                (&mut ptd as *mut *mut c_void) as *mut c_void,
            ];
            ws.fk.snap_gdn_all.launch((30, 64, 1), (256, 1, 1), 0, &engine.stream, &mut a_sn);

            for layer in &engine.layers {
                if let AttnWeights::Gdn { gdn_idx, w_conv, a_log, dt_bias, .. } = &layer.attn {
                    let mut pqkv = ws.saved_qkvzab_m4[*gdn_idx].as_ptr();
                    let mut pwc = *w_conv;
                    let mut pcs_l = engine.slot.gdn_conv[*gdn_idx].as_ptr();
                    let mut pqn = ws.qn.as_ptr();
                    let mut pkn = ws.kn.as_ptr();
                    let mut pvv = ws.vv.as_ptr();
                    let mut a_conv: [*mut c_void; 7] = [
                        (&mut pqkv as *mut *mut c_void) as *mut c_void, (&mut pwc as *mut *mut c_void) as *mut c_void,
                        (&mut pcs_l as *mut *mut c_void) as *mut c_void, (&mut pqn as *mut *mut c_void) as *mut c_void,
                        (&mut pkn as *mut *mut c_void) as *mut c_void, (&mut pvv as *mut *mut c_void) as *mut c_void,
                        (&mut m_acc as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_conv_qk_strided.launch((64, 1, 1), (32, 1, 1), 0, &engine.stream, &mut a_conv);

                    let mut pal = *a_log;
                    let mut pdt = *dt_bias;
                    let mut ptem = engine.slot.gdn_temporal[*gdn_idx].as_ptr();
                    let mut pco = ws.gdn_core.as_ptr();
                    let mut a_tem: [*mut c_void; 9] = [
                        (&mut pqn as *mut *mut c_void) as *mut c_void, (&mut pkn as *mut *mut c_void) as *mut c_void,
                        (&mut pvv as *mut *mut c_void) as *mut c_void, (&mut pqkv as *mut *mut c_void) as *mut c_void,
                        (&mut pal as *mut *mut c_void) as *mut c_void, (&mut pdt as *mut *mut c_void) as *mut c_void,
                        (&mut ptem as *mut *mut c_void) as *mut c_void, (&mut pco as *mut *mut c_void) as *mut c_void,
                        (&mut m_acc as *mut c_int) as *mut c_void,
                    ];
                    ws.fk.gdn_temporal_fast_lds.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut a_tem);
                }
            }
            ws.commit_graphs[gidx] = Some(engine.stream.end_capture());
        }
        ws.commit_graphs[gidx].as_ref().unwrap().launch(&engine.stream);
        engine.stream.sync();
    }
    engine.slot.pos = ws.last_start_pos + n_acc;
}
