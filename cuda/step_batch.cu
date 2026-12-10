// Included from engine.cu after m4_extra.cu. Chunk forward for M = 1..16.
// do_lm == 2 writes an argmax for every token and keeps each final-mixer stream.

__global__ void f32_to_bf16_kernel(const float* src, __nv_bfloat16* dst, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = __float2bfloat16(src[j]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = __bfloat162float(src[j]);
}

__global__ void mean4_pos_k_bf(const __nv_bfloat16* h, float* tap, const int* dpos, int slot, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 2048) return;
    int m = i / 2048;
    int c = i - m * 2048;
    int pos = *dpos + m;
    if (pos < 0 || pos >= kMaxSeq) return;
    const __nv_bfloat16* row = h + (size_t)m * 8192;
    float v = 0.25f * (__bfloat162float(row[c]) + __bfloat162float(row[2048 + c]) + __bfloat162float(row[4096 + c]) + __bfloat162float(row[6144 + c]));
    tap[((size_t)slot * kMaxSeq + pos) * 2048 + c] = v;
}

__global__ void mean4_pos_k(const float* h, float* tap, const int* dpos, int slot, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 2048) return;
    int m = i / 2048;
    int c = i - m * 2048;
    int pos = *dpos + m;
    if (pos < 0 || pos >= kMaxSeq) return;
    const float* row = h + (size_t)m * 8192;
    float v = 0.25f * (row[c] + row[2048 + c] + row[4096 + c] + row[6144 + c]);
    tap[((size_t)slot * kMaxSeq + pos) * 2048 + c] = v;
}

__global__ void capture_pos_k(const float* src, float* tap, const int* dpos, int slot, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 2048) return;
    int m = i / 2048;
    int c = i - m * 2048;
    int pos = *dpos + m;
    if (pos < 0 || pos >= kMaxSeq) return;
    tap[((size_t)slot * kMaxSeq + pos) * 2048 + c] = src[i];
}

static int tap_slot_of(int layer) {
    switch (layer) {
        case 19: return 0;
        case 23: return 1;
        case 27: return 2;
        case 31: return 3;
        case 35: return 4;
        default: return -1;
    }
}

static int tap_next_slot(int layer) {
    switch (layer) {
        case 20: return 0;
        case 24: return 1;
        case 28: return 2;
        case 32: return 3;
        case 36: return 4;
        default: return -1;
    }
}

static void capture_block(Persist* p, int slot, int M) {
    if (slot < 0 || !p->tap || p->tap_mode < 0) return;
    capture_pos_k<<<(M * 2048 + 255) / 256, 256>>>(p->bblock, p->tap, g_dpos, slot, M);
}

static void capture_mean4(Persist* p, const float* src, int slot, int M) {
    if (slot < 0 || !p->tap || p->tap_mode < 0 || !src) return;
    mean4_pos_k<<<(M * 2048 + 255) / 256, 256>>>(src, p->tap, g_dpos, slot, M);
}

static void capture_mean4_bf(Persist* p, const __nv_bfloat16* src, int slot, int M) {
    if (slot < 0 || !p->tap || p->tap_mode < 0 || !src) return;
    mean4_pos_k_bf<<<(M * 2048 + 255) / 256, 256>>>(src, p->tap, g_dpos, slot, M);
}

extern "C" void qwen4_loop_workspace_entry(
    const float* anchor, const float* s, const float* gs, const float* gm,
    const float* a, const float* b, float* out, float* pair_buf, float* z_buf,
    int M, int r, int delta_rms_match, int zero_mode);
extern "C" void qwen4_loop_cd_hidden(
    const float* final_h, const float* ref_h, float* out, int M, float omega);

// ---- recurrent-depth loop helpers (Loop Core L24..35) ----------------------

static void loop_save_pass0(Persist* p) {
    int gi = 0, qi = 0;
    for (int li = 24; li < 36; li++) {
        Layer& L = p->layers[li];
        if (!L.is_qsa) {
            p->loop_saved_conv[gi] = L.conv_a;
            p->loop_saved_tem[gi] = L.tem_a;
            gi++;
        } else {
            p->loop_saved_k[qi] = L.k_cache;
            p->loop_saved_v[qi] = L.v_cache;
            p->loop_saved_raw[qi] = L.idx_raw;
            p->loop_saved_comp[qi] = L.idx_comp;
            p->loop_saved_len[qi] = L.cache_len;
            p->loop_saved_ncomp[qi] = L.idx_ncomp;
            qi++;
        }
    }
}

static void loop_restore_pass0(Persist* p) {
    int gi = 0, qi = 0;
    for (int li = 24; li < 36; li++) {
        Layer& L = p->layers[li];
        if (!L.is_qsa) {
            L.conv_a = p->loop_saved_conv[gi];
            L.conv_b = L.conv_a;
            L.conv_in = L.conv_a;
            L.conv_out = L.conv_b;
            L.tem_a = p->loop_saved_tem[gi];
            L.tem_b = L.tem_a;
            L.tem_in = L.tem_a;
            L.tem_out = L.tem_b;
            gi++;
        } else {
            L.k_cache = p->loop_saved_k[qi];
            L.v_cache = p->loop_saved_v[qi];
            L.idx_raw = p->loop_saved_raw[qi];
            L.idx_comp = p->loop_saved_comp[qi];
            L.cache_len = p->loop_saved_len[qi];
            L.idx_ncomp = p->loop_saved_ncomp[qi];
            qi++;
        }
    }
}

static void loop_bind_pass(Persist* p, int pass) {
    LoopPassState& S = p->loop_passes[pass - 1];
    int gi = 0, qi = 0;
    for (int li = 24; li < 36; li++) {
        Layer& L = p->layers[li];
        if (!L.is_qsa) {
            L.conv_a = S.conv_a[gi];
            L.conv_b = S.conv_a[gi];
            L.conv_in = L.conv_a;
            L.conv_out = L.conv_b;
            L.tem_a = S.tem_a[gi];
            L.tem_b = S.tem_a[gi];
            L.tem_in = L.tem_a;
            L.tem_out = L.tem_b;
            gi++;
        } else {
            L.k_cache = S.k_cache[qi];
            L.v_cache = S.v_cache[qi];
            L.idx_raw = S.idx_raw[qi];
            L.idx_comp = S.idx_comp[qi];
            L.cache_len = S.cache_len[qi];
            L.idx_ncomp = S.idx_ncomp[qi];
            qi++;
        }
    }
}

static void loop_save_pass(Persist* p, int pass) {
    int qi = 0;
    if (pass == 0) {
        for (int li = 24; li < 36; li++) {
            Layer& L = p->layers[li];
            if (!L.is_qsa) continue;
            p->loop_saved_len[qi] = L.cache_len;
            p->loop_saved_ncomp[qi] = L.idx_ncomp;
            qi++;
        }
        return;
    }
    LoopPassState& S = p->loop_passes[pass - 1];
    for (int li = 24; li < 36; li++) {
        Layer& L = p->layers[li];
        if (!L.is_qsa) continue;
        S.cache_len[qi] = L.cache_len;
        S.idx_ncomp[qi] = L.idx_ncomp;
        qi++;
    }
}

extern "C" int qwen4_lm_a4_active(void);
extern "C" int qwen4_lm_a4_gemm(const float* x, float* y, int M);
extern "C" int qwen4_lm_nvfp4_active(void);
extern "C" int qwen4_lm_nvfp4_argmax(const float* x, int* tok_out, int M);
extern "C" int qwen4_lm_a4_argmax(const float* x, int* tok_out, int M);
extern "C" void a4_set_force_sk1(int on);
extern "C" int a4_get_force_sk1(void);
static void run_lm_head(Persist* p, const float* x, float* y, int M) {
    if (qwen4_lm_a4_active() && M >= 1 && M <= 256 && qwen4_lm_a4_gemm(x, y, M) == 0) return;
    gemm_cs(p->lm_head, x, y, M);
}
static void run_layer_range(Persist* p, int li0, int li1, int pos_start, int M, int capture, int merge_first) {
    float* h_cur = p->bh;
    float* h_next = p->bH;
    for (int li = li0; li < li1; li++) {
        g_cur_layer = li;
        Layer& L = p->layers[li];
        const float* src;
        if (li == li0 && !merge_first && !L.has_ple) {
            begin_span(p, 3);
            run_hc(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, M, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            end_span(p);
            src = h_cur;
        } else if (L.has_ple) {
            begin_span(p, 3);
            combine_4stream_m_kernel<<<dim3((kHC * kH + 255) / 256, M), 256>>>(h_cur, p->bmoe, p->binj2, p->bh2, M);
            end_span(p);
            begin_span(p, 4);
            ple_forward(p, p->bh2, h_cur, p->bple, M);
            end_span(p);
            begin_span(p, 3);
            run_hc(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, M, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            end_span(p);
            src = h_cur;
        } else {
            begin_span(p, 3);
            run_hc(p, h_cur, p->bmoe, p->binj2, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, M, 1, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            end_span(p);
            src = p->bh2;
        }
        if (capture && p->tap_mode == 5) capture_mean4(p, p->bh2, tap_slot_of(li), M);
        if (capture && p->tap_mode == 4) capture_mean4(p, p->bh2, tap_next_slot(li), M);
        if (capture && p->tap_mode == 2) capture_block(p, tap_slot_of(li), M);
        if (capture && p->tap_mode == 1) capture_block(p, tap_next_slot(li), M);
        if (L.is_qsa) {
            begin_span(p, 1);
            run_qsa(p, L, pos_start, M);
            end_span(p);
        } else {
            begin_span(p, 0);
            run_gdn(p, L, M);
            end_span(p);
        }
        begin_span(p, 3);
        run_hc(p, src, p->battn, p->binj, L.mlp_norm, L.hc_mlp, (const unsigned short*)L.mlp_up.w,
               h_next, p->bblock, p->binj2, M, 1, 1, L.hc_mlp_fp8, L.hc_mlp_s, L.mlp_up_fp8, L.mlp_up_s);
        end_span(p);
        if (capture && p->tap_mode == 3) capture_block(p, tap_slot_of(li), M);
        begin_span(p, 2);
        run_moe(p, L, M);
        end_span(p);
        float* tmp = h_cur;
        h_cur = h_next;
        h_next = tmp;
        if (capture && p->tap_mode == 0) capture_mean4(p, h_cur, tap_slot_of(li), M);
    }
    if (h_cur != p->bh) {
        copy_f_kernel<<<(M * kH4 + 255) / 256, 256>>>(h_cur, p->bh, M * kH4);
    }
}

// Sprint 3B: bf16 residual-stream variant of run_layer_range (M > 64 only).
// The fp32 path above is untouched. In bf16 mode:
//   p->bh (fp32) -> p->bh_bf (bf16) once at the start;
//   the loop runs fully on bf16 streams (h_cur_bf / h_next_bf / bh2_bf);
//   final h_cur_bf -> p->bh (fp32) once at the end.
// All gemm/norm math stays fp32 internally (lossless).
static void run_layer_range_bf16(Persist* p, int li0, int li1, int pos_start, int M, int capture, int merge_first) {
    const __nv_bfloat16* bh_bf = p->bh_bf;
    __nv_bfloat16* bH_bf = p->bH_bf;
    f32_to_bf16_kernel<<<(M * kH4 + 255) / 256, 256>>>(p->bh, p->bh_bf, M * kH4);
    __nv_bfloat16* h_cur = p->bh_bf;
    __nv_bfloat16* h_next = p->bH_bf;
    for (int li = li0; li < li1; li++) {
        g_cur_layer = li;
        Layer& L = p->layers[li];
        const __nv_bfloat16* src_bf;
        if (li == li0 && !merge_first && !L.has_ple) {
            begin_span(p, 3);
            run_hc_bf(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                      p->bh2_bf, p->bblock, p->binj, M, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            end_span(p);
            src_bf = h_cur;
        } else if (L.has_ple) {
            begin_span(p, 3);
            combine_4stream_m_kernel_bf<<<dim3((kHC * kH + 255) / 256, M), 256>>>(h_cur, p->bmoe, p->binj2, p->bh2_bf, M);
            end_span(p);
            begin_span(p, 4);
            ple_forward_bf(p, p->bh2_bf, h_cur, p->bple, M);
            end_span(p);
            begin_span(p, 3);
            run_hc_bf(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                      p->bh2_bf, p->bblock, p->binj, M, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            end_span(p);
            src_bf = h_cur;
        } else {
            begin_span(p, 3);
            run_hc_bf(p, h_cur, p->bmoe, p->binj2, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                      p->bh2_bf, p->bblock, p->binj, M, 1, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            end_span(p);
            src_bf = p->bh2_bf;
        }
        if (capture && p->tap_mode == 5) capture_mean4_bf(p, p->bh2_bf, tap_slot_of(li), M);
        if (capture && p->tap_mode == 4) capture_mean4_bf(p, p->bh2_bf, tap_next_slot(li), M);
        if (capture && p->tap_mode == 2) capture_block(p, tap_slot_of(li), M);
        if (capture && p->tap_mode == 1) capture_block(p, tap_next_slot(li), M);
        if (L.is_qsa) {
            begin_span(p, 1);
            run_qsa(p, L, pos_start, M);
            end_span(p);
        } else {
            begin_span(p, 0);
            run_gdn(p, L, M);
            end_span(p);
        }
        begin_span(p, 3);
        run_hc_bf(p, src_bf, p->battn, p->binj, L.mlp_norm, L.hc_mlp, (const unsigned short*)L.mlp_up.w,
                  h_next, p->bblock, p->binj2, M, 1, 1, L.hc_mlp_fp8, L.hc_mlp_s, L.mlp_up_fp8, L.mlp_up_s);
        end_span(p);
        if (capture && p->tap_mode == 3) capture_block(p, tap_slot_of(li), M);
        begin_span(p, 2);
        run_moe(p, L, M);
        end_span(p);
        __nv_bfloat16* tmp = h_cur;
        h_cur = h_next;
        h_next = tmp;
        if (capture && p->tap_mode == 0) capture_mean4_bf(p, h_cur, tap_slot_of(li), M);
    }
    bf16_to_f32_kernel<<<(M * kH4 + 255) / 256, 256>>>(h_cur, p->bh, M * kH4);
}

static void loop_step_device(Persist* p, int pos_start, int M) {
    // Stem L0..23: runs once.
    run_layer_range(p, 0, 24, pos_start, M, 0, 0);
    loop_save_pass0(p);
    int R = p->loop_depth;
    if (p->loop_zero) {
        CHECK_CUDA(cudaMemcpyAsync(p->loop_anchor, p->bh, (size_t)M * kH4 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        CHECK_CUDA(cudaMemcpyAsync(p->loop_anchor_bmoe, p->bmoe, (size_t)M * kH * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        CHECK_CUDA(cudaMemcpyAsync(p->loop_anchor_binj2, p->binj2, (size_t)M * kHC * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        for (int pass = 0; pass < R; pass++) {
            if (pass >= 1) {
                loop_bind_pass(p, pass);
                CHECK_CUDA(cudaMemcpyAsync(p->bmoe, p->loop_anchor_bmoe, (size_t)M * kH * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                CHECK_CUDA(cudaMemcpyAsync(p->binj2, p->loop_anchor_binj2, (size_t)M * kHC * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                qwen4_loop_workspace_entry(p->loop_anchor, p->loop_s, nullptr, nullptr, nullptr, nullptr,
                                           p->bh, nullptr, nullptr, M, 0, 0, 1);
            }
            run_layer_range(p, 24, 36, pos_start, M, 0, 1);
            loop_save_pass(p, pass);
        }
        loop_restore_pass0(p);
        run_layer_range(p, 36, 40, pos_start, M, 0, 1);
        return;
    }
    // Non-zero recurrent loop: materialize combined 4-stream post-L23 state once.
    combine_4stream_m_kernel<<<dim3((kHC * kH + 255) / 256, M), 256>>>(p->bh, p->bmoe, p->binj2, p->loop_anchor, M);
    for (int pass = 0; pass < R; pass++) {
        if (pass == 0) {
            run_layer_range(p, 24, 36, pos_start, M, 0, 1);
        } else {
            LoopPassState& S = p->loop_passes[pass - 1];
            loop_bind_pass(p, pass);
            qwen4_loop_workspace_entry(p->loop_anchor, p->loop_s, S.gs, S.gm, S.a, S.b,
                                       p->bh, S.pair_buf, S.z_buf, M, S.entry_rank, S.delta_rms_match, 0);
            run_layer_range(p, 24, 36, pos_start, M, 0, 0);
        }
        combine_4stream_m_kernel<<<dim3((kHC * kH + 255) / 256, M), 256>>>(p->bh, p->bmoe, p->binj2, p->loop_s, M);
        if ((pass == 0 && p->loop_cd_ref == 1) || (pass == R - 2 && p->loop_cd_ref == 0)) {
            CHECK_CUDA(cudaMemcpyAsync(p->loop_ref, p->loop_s, (size_t)M * kH4 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        }
        loop_save_pass(p, pass);
    }
    loop_restore_pass0(p);
    if (p->loop_cd_omega != 0.0f) {
        qwen4_loop_cd_hidden(p->loop_s, p->loop_ref, p->bh, M, p->loop_cd_omega);
        run_layer_range(p, 36, 40, pos_start, M, 0, 0);
    } else {
        run_layer_range(p, 36, 40, pos_start, M, 0, 1);
    }
}

// ---- dump-stem: Stem L0..23 forward, emit post-L23 anchor bf16 -------------

__global__ void stem_to_bf16_kernel(const float* __restrict__ in, unsigned short* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __nv_bfloat16 v = __float2bfloat16(in[i]);
    out[i] = *reinterpret_cast<unsigned short*>(&v);
}

static float* g_stem_f = nullptr;
static int g_stem_f_cap = 0;
static unsigned short* g_stem_b = nullptr;
static int g_stem_b_cap = 0;

static void stem_alloc(int m) {
    if (m <= g_stem_f_cap) return;
    if (g_stem_f) cudaFree(g_stem_f);
    cudaMalloc(&g_stem_f, (size_t)m * kH4 * sizeof(float));
    g_stem_f_cap = m;
}
static void stem_alloc_b(int m) {
    if (m <= g_stem_b_cap) return;
    if (g_stem_b) cudaFree(g_stem_b);
    cudaMalloc(&g_stem_b, (size_t)m * kH4 * sizeof(unsigned short));
    g_stem_b_cap = m;
}

extern "C" void qwen4_persist_step_stem(Persist* p, const float* embeds, const float* ples,
                                        int pos_start, int m, unsigned short* out_bf16) {
    if (!p || m < 1 || m > kChunk) {
        fprintf(stderr, "step_stem M=%d\n", m);
        exit(3);
    }
    if (pos_start < 0 || pos_start + m > kMaxSeq) {
        fprintf(stderr, "step_stem pos %d M %d\n", pos_start, m);
        exit(3);
    }
    stem_alloc(m);
    stem_alloc_b(m);
    CHECK_CUDA(cudaMemcpyAsync(p->bembed, embeds, (size_t)m * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->bple, ples, (size_t)m * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(g_dpos, &pos_start, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    repeat4_m_kernel<<<dim3((kH + 255) / 256, m), 256>>>(p->bembed, p->bh, m);
    run_layer_range(p, 0, 24, pos_start, m, 0, 0);
    combine_4stream_m_kernel<<<dim3((kHC * kH + 255) / 256, m), 256>>>(p->bh, p->bmoe, p->binj2, g_stem_f, m);
    stem_to_bf16_kernel<<<(m * kH4 + 255) / 256, 256>>>(g_stem_f, g_stem_b, m * kH4);
    CHECK_CUDA(cudaMemcpy(out_bf16, g_stem_b, (size_t)m * kH4 * sizeof(unsigned short), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaGetLastError());
}

static int hc_bf16_enabled() {
    static int g_hc_bf16 = -1;
    if (g_hc_bf16 < 0) {
        const char* e = getenv("QWEN4_HC_BF16");
        g_hc_bf16 = (e && e[0] == '0') ? 0 : 1;
    }
    return g_hc_bf16;
}

static void step_device(Persist* p, int pos_start, int M, int do_lm) {
    repeat4_m_kernel<<<dim3((kH + 255) / 256, M), 256>>>(p->bembed, p->bh, M);
    if (p->loop_depth <= 1) {
        int nlayers = kLayers;
        if (const char* env_n = getenv("QWEN4_LAYERS")) {
            int n = atoi(env_n);
            if (n > 0 && n <= kLayers) nlayers = n;
        }
        if (M > 64 && hc_bf16_enabled()) {
            run_layer_range_bf16(p, 0, nlayers, pos_start, M, 1, 0);
        } else {
            run_layer_range(p, 0, nlayers, pos_start, M, 1, 0);
        }
    } else {
        // Recurrent-depth loop: L0..23 once, L24..35 per pass, L36..39 once.
        // QWEN4_LAYERS is intentionally ignored in loop mode (core must stay L24..35).
        loop_step_device(p, pos_start, M);
    }
    if (do_lm == 3 || do_lm == 4) {
        begin_span(p, 3);
        run_hc(p, p->bh, p->bmoe, p->binj2, p->final_norm, (const unsigned short*)p->final_down.w,
               (const unsigned short*)p->final_up.w, p->bh2, p->bsample, nullptr, M, 1, 0);
        end_span(p);
        CHECK_CUDA(cudaMemcpyAsync(p->multi_batch, p->bh2, (size_t)M * kH4 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        CHECK_CUDA(cudaMemcpyAsync(p->multi_keep, p->bh2 + (size_t)(M - 1) * kH4, (size_t)kH4 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        if (do_lm == 4) {
            begin_span(p, 5);
            run_lm_head(p, p->bsample + (size_t)(M - 1) * kH, p->blm, 1);
            argmax_m(p->blm, p->lm_head.N, p->btok + (M - 1), 1);
            end_span(p);
        } else if (true) {
            CHECK_CUDA(cudaMemsetAsync(p->btok, 0, (size_t)M * sizeof(int), cudaStreamPerThread));
        }
    } else if (do_lm == 2) {
        begin_span(p, 3);
        run_hc(p, p->bh, p->bmoe, p->binj2, p->final_norm, (const unsigned short*)p->final_down.w,
               (const unsigned short*)p->final_up.w, p->bh2, p->bsample, nullptr, M, 1, 0);
        end_span(p);
        CHECK_CUDA(cudaMemcpyAsync(p->multi_batch, p->bh2, (size_t)M * kH4 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        begin_span(p, 5);
        run_lm_head(p, p->bsample, p->blm, M);
        argmax_m(p->blm, p->lm_head.N, p->btok, M);
        end_span(p);
    } else if (do_lm) {
        int m = M - 1;
        begin_span(p, 3);
        run_hc(p, p->bh + (size_t)m * kH4, p->bmoe + (size_t)m * kH, p->binj2 + (size_t)m * kHC,
               p->final_norm, (const unsigned short*)p->final_down.w, (const unsigned short*)p->final_up.w,
               p->bh2 + (size_t)m * kH4, p->bsample, nullptr, 1, 1, 0);
        end_span(p);
        CHECK_CUDA(cudaMemcpyAsync(p->multi_keep, p->bh2 + (size_t)m * kH4, (size_t)kH4 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        begin_span(p, 5);
        run_lm_head(p, p->bsample, p->blm, 1);
        argmax_m(p->blm, p->lm_head.N, p->btok + m, 1);
        end_span(p);
    } else {
        CHECK_CUDA(cudaMemsetAsync(p->btok, 0, (size_t)M * sizeof(int), cudaStreamPerThread));
    }
}

static void note_pos(Persist* p, int pos, int M) {
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) continue;
        L.cache_len = pos + M;
        L.idx_ncomp = (pos + M) / 4;
    }
    p->ple_in = p->ple_sa;
    p->ple_out = p->ple_sb;
    if (p->save_snaps) {
        int n = M < 8 ? M : 8;
        for (int m = 0; m < n; m++) p->snap_ple_which[m] = 0;
    }
}

struct GSlot {
    int key;
    int state;
    cudaGraphExec_t exec;
};
static GSlot g_slots[32];
static GSlot g_ms_slots[256];
static GSlot g_round_slots[512];

static int gkey(int M, int do_lm, int snaps, int regime, int tap) {
    return (M & 255) | ((do_lm & 15) << 8) | ((snaps & 1) << 12) | ((regime & 3) << 13) | (((tap + 2) & 63) << 16);
}

static int regime_of(int pos, int M) {
    if (pos + M <= 2048) return 0;
    if (pos >= 2048) return 1;
    return -1;
}

static int graphable(int M, int do_lm, int snaps) {
    if (!qwen4_graph_on || g_profile) return 0;
    if (snaps && do_lm == 2 && M >= 4 && M <= 8) return 1;
    if (!snaps && do_lm == 1 && M == 1) return 1;
    return 0;
}

static GSlot* slot_for(int key) {
    for (int i = 0; i < 32; i++) {
        if (g_slots[i].key == key && g_slots[i].state != 0) return &g_slots[i];
    }
    for (int i = 0; i < 32; i++) {
        if (g_slots[i].state == 0) {
            g_slots[i].key = key;
            return &g_slots[i];
        }
    }
    return nullptr;
}

extern "C" void qwen4_sub_reset(Persist* p);
extern "C" int qwen4_sub_used_count(void);
extern "C" void dfa4_set_graph(int on);
extern "C" void dfa4_graph_reset(void);
extern "C" float* dfa4_ctx_dev(void);
extern "C" int dfa4_extend_batch_dev(int total_n, const int* row_slots, const int* row_pos);
extern "C" int dfa4_draft_batch_prepare(int B, const int* slot_ids, const int* pos_arr, const int* anchor_ids, const float* emb_m);
extern "C" int dfa4_draft_batch_kernels(int B);
extern "C" int dfa4_draft_batch_kernels_k(int B, int k_draft);
extern "C" int qwen4_lm_a4_topk128(const float* x, int* tok_out, int* top_ids_out, float* top_vals_out, int M);

static int g_df_timing = -1;
static void ensure_df_timing_env(void) {
    if (g_df_timing >= 0) return;
    const char* e = getenv("QWEN4_DF_TIMING");
    g_df_timing = (e && e[0] == '1') ? 1 : 0;
}

static GSlot* ms_slot_for(int key) {
    for (int i = 0; i < 256; i++) {
        if (g_ms_slots[i].key == key && g_ms_slots[i].state != 0) return &g_ms_slots[i];
    }
    for (int i = 0; i < 256; i++) {
        if (g_ms_slots[i].state == 0) {
            g_ms_slots[i].key = key;
            return &g_ms_slots[i];
        }
    }
    return nullptr;
}

static GSlot* round_slot_for(int key) {
    for (int i = 0; i < 512; i++) {
        if (g_round_slots[i].key == key && g_round_slots[i].state != 0) return &g_round_slots[i];
    }
    for (int i = 0; i < 512; i++) {
        if (g_round_slots[i].state == 0) {
            g_round_slots[i].key = key;
            return &g_round_slots[i];
        }
    }
    return nullptr;
}

extern "C" void qwen4_graph_reset(void) {
    for (int i = 0; i < 32; i++) {
        if (g_slots[i].state == 2) cudaGraphExecDestroy(g_slots[i].exec);
        g_slots[i].state = 0;
        g_slots[i].key = 0;
    }
    for (int i = 0; i < 64; i++) {
        if (g_ms_slots[i].state == 2) cudaGraphExecDestroy(g_ms_slots[i].exec);
        g_ms_slots[i].state = 0;
        g_ms_slots[i].key = 0;
    }
    for (int i = 0; i < 512; i++) {
        if (g_round_slots[i].state == 2) cudaGraphExecDestroy(g_round_slots[i].exec);
        g_round_slots[i].state = 0;
        g_round_slots[i].key = 0;
    }
    dfa4_graph_reset();
}

__global__ void gather_taps_kernel(const float* __restrict__ tap, float* __restrict__ dst, int pos0, int n) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = n * 5 * kH;
    if (idx >= total) return;
    int t = idx / (5 * kH);
    int rem = idx - t * (5 * kH);
    int s = rem / kH;
    int d = rem - s * kH;
    dst[idx] = tap[((size_t)s * kMaxSeq + (pos0 + t)) * kH + d];
}

extern "C" void qwen4_gather_taps_dev(Persist* p, int pos0, int n, float* dst) {
    if (n <= 0 || !p || !p->tap || !dst) return;
    int total = n * 5 * kH;
    gather_taps_kernel<<<(total + 255) / 256, 256, 0, cudaStreamPerThread>>>(p->tap, dst, pos0, n);
}

__global__ void gather_prefill_embed_ple_k(
    const uint16_t* __restrict__ embed_tbl,
    const unsigned char* const* __restrict__ ple_shards,
    const int64_t* __restrict__ mult3,
    const int64_t* __restrict__ sizes16,
    const int64_t* __restrict__ offs16,
    float ple_weight_scale,
    int ple_shard_size,
    int ple_eos,
    const int* __restrict__ tok_ids,
    int prev0,
    int prev1,
    int M,
    float* __restrict__ out_emb,
    float* __restrict__ out_ple)
{
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int by = (int)blockIdx.y;
    int tid = (int)threadIdx.x;

    int tk = tok_ids[m];
    if (tk < 0 || tk >= 248320) tk = 0;

    if (by >= 16) {
        int base = (by - 16) * 256;
        const uint16_t* src = embed_tbl + (size_t)tk * kH + base;
        float* dst = out_emb + (size_t)m * kH + base;
        dst[tid] = __uint_as_float((unsigned int)src[tid] << 16);
        dst[tid + 128] = __uint_as_float((unsigned int)src[tid + 128] << 16);
        return;
    }

    __shared__ const unsigned char* s_row;
    if (tid == 0) {
        int h = by;
        int64_t p2 = (m == 0) ? (int64_t)prev0 : (m == 1) ? (int64_t)prev1 : (int64_t)tok_ids[m - 2];
        int64_t p1 = (m == 0) ? (int64_t)prev1 : (int64_t)tok_ids[m - 1];
        int ngram_order = (h >> 3) + 2;
        int64_t cand1 = p1;
        int64_t cand2 = (cand1 == (int64_t)ple_eos) ? (int64_t)ple_eos : p2;
        uint64_t uterm = (uint64_t)(int64_t)tk * (uint64_t)mult3[0];
        uterm ^= (uint64_t)cand1 * (uint64_t)mult3[1];
        if (ngram_order > 2) {
            uterm ^= (uint64_t)cand2 * (uint64_t)mult3[2];
        }
        int64_t term = (int64_t)uterm;
        int64_t sz = sizes16[h];
        int64_t off = offs16[h];
        int64_t rem = ((term % sz) + sz) % sz;
        int64_t gid = rem + off;
        int64_t shard_idx = gid / (int64_t)ple_shard_size;
        int64_t row = gid - shard_idx * (int64_t)ple_shard_size;
        s_row = ple_shards[shard_idx] + (size_t)row * 128;
    }
    __syncthreads();

    unsigned char raw = s_row[tid];
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)raw, __NV_E4M3);
    out_ple[(size_t)m * kH + by * 128 + tid] = __half2float(__half(hr)) * ple_weight_scale;
}

static void step_batch_validate_and_prep(Persist* p, int pos_start, int M) {
    if (M < 1 || M > kChunk || (p->save_snaps && M > 8)) {
        fprintf(stderr, "step_batch M=%d snaps %d\n", M, p->save_snaps);
        exit(3);
    }
    if (pos_start < 0 || pos_start + M > kMaxSeq) {
        fprintf(stderr, "step_batch pos %d M %d\n", pos_start, M);
        exit(3);
    }
    if (p && p->active_slot >= 0 && p->active_slot < p->max_batch &&
        p->slots[p->active_slot].max_seq > 0 &&
        pos_start + M > p->slots[p->active_slot].max_seq) {
        fprintf(stderr, "step_batch slot %d max_seq %d pos %d M %d\n",
                p->active_slot, p->slots[p->active_slot].max_seq, pos_start, M);
        exit(3);
    }
    p->nspan = 0;
    qwen4_sub_reset(p);
}

static void step_batch_exec(
    Persist* p, int pos_start, int M, int* token_out, float* stage_ms, int do_lm)
{
    CHECK_CUDA(cudaMemcpyAsync(g_dpos, &pos_start, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    g_cur_layer = -1;
    int regime = regime_of(pos_start, M);
    int use = graphable(M, do_lm, p->save_snaps) && regime >= 0 && p->loop_depth <= 1;
    if (!use) {
        step_device(p, pos_start, M, do_lm);
    } else {
        int key = gkey(M, do_lm, p->save_snaps, regime, p->tap_mode);
        GSlot* s = slot_for(key);
        if (!s || s->state == 3) {
            step_device(p, pos_start, M, do_lm);
        } else if (s->state == 0) {
            s->state = 1;
            step_device(p, pos_start, M, do_lm);
        } else if (s->state == 1 || s->state == 4) {
            const int retry_sk1 = (s->state == 4);
            CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
            cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
            if (be != cudaSuccess) {
                fprintf(stderr, "GRAPH_FALLBACK begin %s\n", cudaGetErrorString(be));
                s->state = 3;
                step_device(p, pos_start, M, do_lm);
            } else {
                const int prev_sk1 = a4_get_force_sk1();
                if (retry_sk1) a4_set_force_sk1(1);
                step_device(p, pos_start, M, do_lm);
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (retry_sk1) a4_set_force_sk1(prev_sk1);
                if (ee != cudaSuccess || !g) {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    if (!retry_sk1) {
                        s->state = 4;
                    } else {
                        fprintf(stderr, "GRAPH_FALLBACK end M=%d lm=%d reg=%d %s\n", M, do_lm, regime, cudaGetErrorString(ee));
                        s->state = 3;
                    }
                    step_device(p, pos_start, M, do_lm);
                } else {
                    cudaError_t ie = cudaGraphInstantiate(&s->exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) {
                        cudaGetLastError();
                        if (!retry_sk1) {
                            s->state = 4;
                        } else {
                            fprintf(stderr, "GRAPH_FALLBACK inst %s\n", cudaGetErrorString(ie));
                            s->state = 3;
                        }
                        step_device(p, pos_start, M, do_lm);
                    } else {
                        s->state = 2;
                        fprintf(stderr, "GRAPH_CAPTURE M=%d lm=%d snaps=%d reg=%d tap=%d\n", M, do_lm, p->save_snaps, regime, p->tap_mode);
                        CHECK_CUDA(cudaGraphLaunch(s->exec, cudaStreamPerThread));
                    }
                }
            }
        } else {
            CHECK_CUDA(cudaGraphLaunch(s->exec, cudaStreamPerThread));
        }
    }
    note_pos(p, pos_start, M);
    if (token_out) {
        CHECK_CUDA(cudaMemcpy(token_out, p->btok, (size_t)M * sizeof(int), cudaMemcpyDeviceToHost));
    } else {
        CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    }
    CHECK_CUDA(cudaGetLastError());
    float acc[6] = {0, 0, 0, 0, 0, 0};
    float sub_acc[256] = {};
    for (int i = 0; i < p->nspan; i++) {
        float ms = 0.f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, p->t0[i], p->t1[i]));
        int st = p->stage_of[i];
        if (st >= 0 && st < 6) acc[st] += ms;
    }
    int sub_used = qwen4_sub_used_count();
    for (int j = 0; j < sub_used; j++) {
        int i = 128 + j;
        float ms = 0.f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, p->t0[i], p->t1[i]));
        int st = p->stage_of[i];
        if (st >= 100 && st < 256) sub_acc[st] += ms;
    }
    if (stage_ms) {
        for (int i = 0; i < 6; i++) stage_ms[i] = acc[i];
    }
    static const char* sub_names[256] = {
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        "gdn-qkv-gemm",
        "gdn-ab-gemm",
        "gdn-conv-ssm",
        "gdn-out-proj",
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        "hc-wide",
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        "moe-router",
        "moe-shared",
        "moe-top8",
        "moe-tf-shared",
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        "qsa-qkv-rope",
        "qsa-idx-score",
        "qsa-attention",
        "qsa-o-proj",
        "qsa-topk",
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr
    };
    int any_sub = 0;
    for (int code = 100; code < 256; code++) if (sub_acc[code] > 0.f) any_sub = 1;
    if (any_sub) {
        fprintf(stderr, "SUBPROFILE M=%d pos=%d\n", M, pos_start);
        for (int code = 100; code < 256; code++) {
            if (sub_acc[code] > 0.f) {
                fprintf(stderr, "  %-14s %8.3f ms\n", sub_names[code] ? sub_names[code] : "?", sub_acc[code]);
            }
        }
        fflush(stderr);
    }
}

extern "C" void qwen4_persist_step_batch(
    Persist* p, const float* embeds, const float* ples, int pos_start, int M, int* token_out, float* stage_ms, int do_lm)
{
    step_batch_validate_and_prep(p, pos_start, M);
    CHECK_CUDA(cudaMemcpyAsync(p->bembed, embeds, (size_t)M * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->bple, ples, (size_t)M * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    step_batch_exec(p, pos_start, M, token_out, stage_ms, do_lm);
}

extern "C" void qwen4_persist_step_batch_gpu(
    Persist* p, const int* tok_ids, int prev0, int prev1, int pos_start, int M, int* token_out, float* stage_ms, int do_lm)
{
    step_batch_validate_and_prep(p, pos_start, M);
    ensure_pinned_staging(p);
    memcpy(p->h_pin_prefill_toks, tok_ids, (size_t)M * sizeof(int));
    CHECK_CUDA(cudaMemcpyAsync(p->d_prefill_toks, p->h_pin_prefill_toks, (size_t)M * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    gather_prefill_embed_ple_k<<<dim3(M, 24), 128, 0, cudaStreamPerThread>>>(
        p->gpu_embed, p->d_ple_shards, p->d_ple_mult, p->d_ple_sizes, p->d_ple_offs,
        p->ple_weight_scale, p->ple_shard_size, p->ple_eos,
        p->d_prefill_toks, prev0, prev1, M, p->bembed, p->bple);
    step_batch_exec(p, pos_start, M, token_out, stage_ms, do_lm);
}

// ---- teacher-forced prompt log-softmax (echo) --------------------------------

// Per-row numerically-stable log_softmax gather:
//   out[row] = x[row][targets[row]] - (max(x[row]) + log(sum(exp(x[row] - max))))
__global__ void log_softmax_gather_kernel(const float* __restrict__ logits, int N,
                                          const int* __restrict__ targets,
                                          float* __restrict__ out, int rows) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* x = logits + (size_t)row * (size_t)N;
    int tid = threadIdx.x;
    float mx = -INFINITY;
    for (int j = tid; j < N; j += blockDim.x) mx = fmaxf(mx, x[j]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid < 8) {
        mx = sm[tid];
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0x0ffu, mx, off));
        if (tid == 0) sm[0] = mx;
    }
    __syncthreads();
    mx = sm[0];
    float s = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) s += expf(x[j] - mx);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    __syncthreads();
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0x0ffu, v, off);
        if (tid == 0) {
            int t = targets[row];
            if (t < 0) t = 0;
            if (t >= N) t = N - 1;
            out[row] = x[t] - (mx + logf(v));
        }
    }
}

static void step_batch_echo_exec(
    Persist* p, int pos_start, int M,
    const int* targets, float* logprobs_out, int n_targets, int* token_out, float* stage_ms)
{
    CHECK_CUDA(cudaMemcpyAsync(g_dpos, &pos_start, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    // Stem + coda (identical to step_device forward path).
    repeat4_m_kernel<<<dim3((kH + 255) / 256, M), 256>>>(p->bembed, p->bh, M);
    if (p->loop_depth <= 1) {
        int nlayers = kLayers;
        if (const char* env_n = getenv("QWEN4_LAYERS")) {
            int n = atoi(env_n);
            if (n > 0 && n <= kLayers) nlayers = n;
        }
        run_layer_range(p, 0, nlayers, pos_start, M, 1, 0);
    } else {
        loop_step_device(p, pos_start, M);
    }
    // Final mixer for every position in the chunk (same as do_lm==2).
    begin_span(p, 3);
    run_hc(p, p->bh, p->bmoe, p->binj2, p->final_norm, (const unsigned short*)p->final_down.w,
           (const unsigned short*)p->final_up.w, p->bh2, p->bsample, nullptr, M, 1, 0);
    end_span(p);
    // Targets live on device scratch: the kernel must never dereference raw
    // host pointers. Hidden rows are sliced straight from p->bsample.
    const int N = p->lm_head.N;
    CHECK_CUDA(cudaMemcpyAsync(p->echo_targets, targets, (size_t)n_targets * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    for (int off = 0; off < n_targets; off += kMaxBatchM) {
        int rows = n_targets - off;
        if (rows > kMaxBatchM) rows = kMaxBatchM;
        gemm_cs(p->lm_head, p->bsample + (size_t)off * kH, p->blm, rows);
        log_softmax_gather_kernel<<<rows, 256>>>(p->blm, N, p->echo_targets + off, p->echo_logprobs + off, rows);
    }
    // Last-position argmax (kept in btok[M-1]; blm ends holding that single row).
    begin_span(p, 5);
    gemm_cs(p->lm_head, p->bsample + (size_t)(M - 1) * kH, p->blm, 1);
    argmax_m(p->blm, p->lm_head.N, p->btok + (M - 1), 1);
    end_span(p);
    note_pos(p, pos_start, M);
    if (n_targets > 0) {
        CHECK_CUDA(cudaMemcpyAsync(logprobs_out, p->echo_logprobs, (size_t)n_targets * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    // All async copies/kernels are stream-ordered; drain before the host reads.
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    if (token_out) {
        // Only the last position has a real sampled id; the rest are stale.
        for (int i = 0; i < M - 1; i++) token_out[i] = 0;
        CHECK_CUDA(cudaMemcpy(token_out + (M - 1), p->btok + (M - 1), sizeof(int), cudaMemcpyDeviceToHost));
    }
    CHECK_CUDA(cudaGetLastError());
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < p->nspan; i++) {
        float ms = 0.f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, p->t0[i], p->t1[i]));
        int st = p->stage_of[i];
        if (st >= 0 && st < 6) acc[st] += ms;
    }
    if (stage_ms) {
        for (int i = 0; i < 6; i++) stage_ms[i] = acc[i];
    }
}

extern "C" void qwen4_persist_step_batch_echo(
    Persist* p, const float* embeds, const float* ples, int pos_start, int M,
    const int* targets, float* logprobs_out, int n_targets, int* token_out, float* stage_ms)
{
    if (M < 1 || M > kChunk || (p->save_snaps && M > 8)) {
        fprintf(stderr, "step_batch_echo M=%d snaps %d\n", M, p->save_snaps);
        exit(3);
    }
    if (pos_start < 0 || pos_start + M > kMaxSeq) {
        fprintf(stderr, "step_batch_echo pos %d M %d\n", pos_start, M);
        exit(3);
    }
    if (n_targets < 0) n_targets = 0;
    if (n_targets > M) n_targets = M;
    p->nspan = 0;
    CHECK_CUDA(cudaMemcpyAsync(p->bembed, embeds, (size_t)M * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->bple, ples, (size_t)M * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    step_batch_echo_exec(p, pos_start, M, targets, logprobs_out, n_targets, token_out, stage_ms);
}

extern "C" void qwen4_persist_step_batch_echo_gpu(
    Persist* p, const int* tok_ids, int prev0, int prev1, int pos_start, int M,
    const int* targets, float* logprobs_out, int n_targets, int* token_out, float* stage_ms)
{
    if (M < 1 || M > kChunk || (p->save_snaps && M > 8)) {
        fprintf(stderr, "step_batch_echo_gpu M=%d snaps %d\n", M, p->save_snaps);
        exit(3);
    }
    if (pos_start < 0 || pos_start + M > kMaxSeq) {
        fprintf(stderr, "step_batch_echo_gpu pos %d M %d\n", pos_start, M);
        exit(3);
    }
    if (n_targets < 0) n_targets = 0;
    if (n_targets > M) n_targets = M;
    p->nspan = 0;
    ensure_pinned_staging(p);
    memcpy(p->h_pin_prefill_toks, tok_ids, (size_t)M * sizeof(int));
    CHECK_CUDA(cudaMemcpyAsync(p->d_prefill_toks, p->h_pin_prefill_toks, (size_t)M * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    gather_prefill_embed_ple_k<<<dim3(M, 24), 128, 0, cudaStreamPerThread>>>(
        p->gpu_embed, p->d_ple_shards, p->d_ple_mult, p->d_ple_sizes, p->d_ple_offs,
        p->ple_weight_scale, p->ple_shard_size, p->ple_eos,
        p->d_prefill_toks, prev0, prev1, M, p->bembed, p->bple);
    step_batch_echo_exec(p, pos_start, M, targets, logprobs_out, n_targets, token_out, stage_ms);
}

extern "C" void qwen4_persist_logits(Persist* p, float* host, int n) {
    int cap = 8 * p->lm_head.N;
    int ncopy = n < cap ? n : cap;
    CHECK_CUDA(cudaMemcpy(host, p->blm, (size_t)ncopy * sizeof(float), cudaMemcpyDeviceToHost));
}

extern "C" void qwen4_persist_token(
    Persist* p, const float* embed, const float* ple, int position, int* token_out, float* stage_ms)
{
    qwen4_persist_step_batch(p, embed, ple, position, 1, token_out, stage_ms, 1);
}

extern "C" void qwen4_keep_multi(Persist* p, int index) {
    if (index < 0 || index >= kChunk) {
        fprintf(stderr, "keep_multi %d\n", index);
        exit(3);
    }
    CHECK_CUDA(cudaMemcpy(p->multi_keep, p->multi_batch + (size_t)index * kH4, (size_t)kH4 * sizeof(float), cudaMemcpyDeviceToDevice));
}

extern "C" void qwen4_copy_multi(Persist* p, float* host) {
    CHECK_CUDA(cudaMemcpy(host, p->multi_keep, (size_t)kH4 * sizeof(float), cudaMemcpyDeviceToHost));
}

extern "C" void qwen4_copy_multi_n(Persist* p, float* host, int n) {
    if (n < 1 || n > kChunk) return;
    CHECK_CUDA(cudaMemcpy(host, p->multi_batch, (size_t)n * kH4 * sizeof(float), cudaMemcpyDeviceToHost));
}

extern "C" void qwen4_copy_taps(Persist* p, int pos0, int n, float* host) {
    for (int t = 0; t < n; t++) {
        for (int s = 0; s < 5; s++) {
            CHECK_CUDA(cudaMemcpy(
                host + ((size_t)t * 5 + s) * 2048,
                p->tap + ((size_t)s * kMaxSeq + (pos0 + t)) * 2048,
                2048 * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
}


extern "C" float* qwen4_multi_dev(Persist* p) { return p->multi_keep; }

extern "C" int qwen4_mtp_a4_active(void);
extern "C" int qwen4_mtp_a4_gemv(const float* x, float* y);
extern "C" void qwen4_lm_argmax_dev(void* persist, const float* sample, int* tok_dev) {
    Persist* p = (Persist*)persist;
    CHECK_CUDA(cudaMemcpyAsync(p->bsample, sample, (size_t)kH * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    if (!(qwen4_mtp_a4_active() && qwen4_mtp_a4_gemv(p->bsample, p->blm) == 0) && !(qwen4_lm_a4_active() && qwen4_lm_a4_gemm(p->bsample, p->blm, 1) == 0)) {
        int saved_m1 = g_fp8_m1_mma;
        g_fp8_m1_mma = 1;
        gemm_cs(p->lm_head, p->bsample, p->blm, 1);
        g_fp8_m1_mma = saved_m1;
    }
    argmax_m(p->blm, p->lm_head.N, tok_dev, 1);
}
extern "C" void qwen4_lm_argmax(Persist* p, const float* host, int* tok) {
    CHECK_CUDA(cudaMemcpy(p->bsample, host, (size_t)kH * sizeof(float), cudaMemcpyHostToDevice));
    run_lm_head(p, p->bsample, p->blm, 1);
    argmax_m(p->blm, p->lm_head.N, p->btok, 1);
    CHECK_CUDA(cudaMemcpy(tok, p->btok, sizeof(int), cudaMemcpyDeviceToHost));
}

extern "C" void qwen4_set_cuda_graph(int on) { qwen4_graph_on = on ? 1 : 0; dfa4_set_graph(qwen4_graph_on); }
extern "C" void qwen4_set_profile(int on) {
    g_profile = on ? 1 : 0;
    if (g_profile) { qwen4_graph_on = 0; dfa4_set_graph(0); }
}

static __device__ __forceinline__ bool fp32_tk_better(float v, int id, float best, int best_id) {
    return (v > best) || (v == best && id < best_id);
}

static __device__ __forceinline__ void fp32_tk_bitonic_desc(float* sv, int* si, int N, int tid, int nt) {
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = tid; t < N; t += nt) {
                int ixj = t ^ j;
                if (ixj > t) {
                    bool swap_it = ((t & k) == 0)
                        ? !fp32_tk_better(sv[t], si[t], sv[ixj], si[ixj])
                        : !fp32_tk_better(sv[ixj], si[ixj], sv[t], si[t]);
                    if (swap_it) {
                        float tf = sv[t]; sv[t] = sv[ixj]; sv[ixj] = tf;
                        int ti = si[t]; si[t] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) topk128_fp32_part_k(
    const float* __restrict__ y, int V, int* __restrict__ p_ids, float* __restrict__ p_vals)
{
    const int m = (int)blockIdx.y;
    const int seg = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* row = y + (size_t)m * (size_t)V;
    const int c0 = (int)(((size_t)seg * (size_t)V) / 8);
    const int c1 = (int)(((size_t)(seg + 1) * (size_t)V) / 8);

    __shared__ float sv[512];
    __shared__ int si[512];
    __shared__ float cv[384];
    __shared__ int ci[384];
    __shared__ int ncand;

    if (tid < 128) {
        int col = c0 + tid;
        if (col < c1) { sv[tid] = row[col]; si[tid] = col; }
        else { sv[tid] = -1.0e38f; si[tid] = 0x7fffffff; }
    }
    if (tid == 0) ncand = 0;
    __syncthreads();
    fp32_tk_bitonic_desc(sv, si, 128, tid, 256);

    auto merge_512 = [&]() {
        int nc = ncand;
        for (int i = tid; i < 384; i += 256) {
            if (i < nc) { sv[128 + i] = cv[i]; si[128 + i] = ci[i]; }
            else { sv[128 + i] = -1.0e38f; si[128 + i] = 0x7fffffff; }
        }
        __syncthreads();
        fp32_tk_bitonic_desc(sv, si, 512, tid, 256);
        if (tid == 0) ncand = 0;
        __syncthreads();
    };

    for (int base = c0 + 128; base < c1; base += 256) {
        float th_v = sv[127];
        int th_i = si[127];
        int col = base + tid;
        if (col < c1) {
            float v = row[col];
            if (fp32_tk_better(v, col, th_v, th_i)) {
                int pos = atomicAdd(&ncand, 1);
                cv[pos] = v; ci[pos] = col;
            }
        }
        __syncthreads();
        if (ncand >= 128) merge_512();
    }
    if (ncand > 0) merge_512();

    if (tid < 128) {
        int ob = (m * 8 + seg) * 128 + tid;
        p_ids[ob] = si[tid]; p_vals[ob] = sv[tid];
    }
}

__global__ void __launch_bounds__(256) topk128_fp32_merge_k(
    const int* __restrict__ p_ids, const float* __restrict__ p_vals,
    int* __restrict__ tok_out, int* __restrict__ top_ids_out, float* __restrict__ top_vals_out)
{
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ float sv[1024];
    __shared__ int si[1024];
    for (int i = tid; i < 1024; i += 256) {
        int idx = m * 1024 + i;
        sv[i] = p_vals[idx]; si[i] = p_ids[idx];
    }
    __syncthreads();
    fp32_tk_bitonic_desc(sv, si, 1024, tid, 256);
    if (tid < 128) {
        top_ids_out[m * 128 + tid] = si[tid];
        top_vals_out[m * 128 + tid] = sv[tid];
    }
    if (tid == 0) tok_out[m] = (si[0] == 0x7fffffff) ? 0 : si[0];
}

extern "C" void qwen4_persist_step_multi_slot(
    Persist* p, const int* slot_ids, const float* embeds, const float* ples, const int* pos_arr,
    int B, int* tokens_out, float* logits_out, int want_logits)
{
    if (!p || B < 1 || B > 32) {
        fprintf(stderr, "step_multi_slot invalid B=%d\n", B);
        exit(3);
    }
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= p->max_batch || !p->slots[sid].allocated) {
            fprintf(stderr, "step_multi_slot invalid slot %d\n", sid);
            exit(3);
        }
        if (pos_arr[b] < 0 || pos_arr[b] >= p->slots[sid].max_seq) {
            fprintf(stderr, "step_multi_slot pos %d >= max_seq %d (slot %d)\n", pos_arr[b], p->slots[sid].max_seq, sid);
            exit(3);
        }
    }
    CHECK_CUDA(cudaMemcpyAsync(p->bembed, embeds, (size_t)B * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->bple, ples, (size_t)B * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->dpos_slots, pos_arr, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    float* h_cur = p->bh;
    float* h_next = p->bH;
    repeat4_m_kernel<<<dim3((kH + 255) / 256, B), 256>>>(p->bembed, h_cur, B);
    for (int li = 0; li < kLayers; li++) {
        Layer& L = p->layers[li];
        const float* src;
        if (li == 0) {
            run_hc(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, B, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            src = h_cur;
        } else if (L.has_ple) {
            combine_4stream_m_kernel<<<dim3((kHC * kH + 255) / 256, B), 256>>>(h_cur, p->bmoe, p->binj2, p->bh2, B);
            gemm_cs(p->ple_key, p->bple, p->ple_k, B);
            gemm_cs(p->ple_value, p->bple, p->ple_v, B);
            ple_gate_kernel<<<dim3(4, B), 256>>>(p->ple_k, p->ple_v, p->bh2, p->ple_nk, p->ple_nq, p->ple_nc, p->ple_gated, p->ple_normed);
            for (int b = 0; b < B; b++) {
                SlotState& S = p->slots[slot_ids[b]];
                ple_conv_seq_kernel<<<(kH4 + 255) / 256, 256>>>(
                    p->ple_normed + (size_t)b * kH4, p->ple_conv_w, S.ple_in, p->ple_cb + (size_t)b * kH4, nullptr, 1, 0);
            }
            ple_add_m_kernel<<<(B * kH4 + 255) / 256, 256>>>(p->bh2, p->ple_gated, p->ple_cb, h_cur, B * kH4);
            run_hc(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, B, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            src = h_cur;
        } else {
            run_hc(p, h_cur, p->bmoe, p->binj2, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, B, 1, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            src = p->bh2;
        }
        if (!L.is_qsa) {
            int g = gdn_index(p, L);
            if (L.gdn_qkvz.w) {
                gemm_cs(L.gdn_qkvz, p->bblock, p->bgdn_qkvz, B);
            } else {
                gemm_cs(L.qkv, p->bblock, p->bqkv, B);
                gemm_cs(L.z, p->bblock, p->bz, B);
            }
            if (L.gdn_ab.w) {
                gemm_cs(L.gdn_ab, p->bblock, p->bgdn_ab, B);
            } else {
                gemm_cs(L.a, p->bblock, p->ba, B);
                gemm_cs(L.b, p->bblock, p->bpb, B);
            }
            for (int b = 0; b < B; b++) {
                SlotState& S = p->slots[slot_ids[b]];
                Qwen4GdnCoreParams gp{};
                gp.qkv = L.gdn_qkvz.w ? (p->bgdn_qkvz + (size_t)b * 12288) : (p->bqkv + (size_t)b * 8192);
                gp.z = L.gdn_qkvz.w ? (p->bgdn_qkvz + (size_t)b * 12288 + 8192) : (p->bz + (size_t)b * 4096);
                gp.a = L.gdn_ab.w ? (p->bgdn_ab + (size_t)b * 64) : (p->ba + (size_t)b * 32);
                gp.b = L.gdn_ab.w ? (p->bgdn_ab + (size_t)b * 64 + 32) : (p->bpb + (size_t)b * 32);
                gp.w_conv = L.conv_w;
                gp.A_log = L.A_log;
                gp.dt_bias = L.dt_bias;
                gp.norm_w = L.gdn_norm;
                gp.conv_state = S.conv_a[g];
                gp.temporal = S.tem_a[g];
                gp.gated_out = p->bncore + (size_t)b * 4096;
                gp.M = 1;
                gp.ssm_bf16 = p->ssm_bf16;
                qwen4_gdn_core_bind_scratch(&gp, p->gdn_scratch);
                ck_launch(qwen4_launch_gdn_core(&gp), "gdn-ms");
            }
            gemm_cs(L.out_proj, p->bncore, p->battn, B);
        } else {
            int q = qsa_index(p, L);
            const float* bq_p = p->bq;
            float* bk_p = p->bk;
            const float* bv_p = p->bv;
            if (L.qsa_qkv.w) {
                gemm_cs(L.qsa_qkv, p->bblock, p->bqsa_qkv, B);
                if (B == 1) {
                    bq_p = p->bqsa_qkv;
                    bk_p = p->bqsa_qkv + 8192;
                    bv_p = p->bqsa_qkv + 8704;
                } else {
                    split_qsa_qkv_kernel<<<dim3((9216 + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(p->bqsa_qkv, p->bq, p->bk, p->bv, B);
                }
            } else {
                gemm_cs(L.q, p->bblock, p->bq, B);
                gemm_cs(L.k, p->bblock, p->bk, B);
                gemm_cs(L.v, p->bblock, p->bv, B);
            }
            if (L.idx_qk.w) gemm_cs(L.idx_qk, p->bblock, p->bidx, B);
            qsa_split_m_kernel<<<dim3(16, B), 256>>>(bq_p, p->bqrope, p->bqgate, B);
            for (int b = 0; b < B; b++) {
                SlotState& S = p->slots[slot_ids[b]];
                int* dp = p->dpos_slots + b;
                rms_rope_m_kernel<<<dim3(16, 1), 256>>>(p->bqrope + (size_t)b * 4096, L.q_norm, p->rope, dp, 4096, 1);
                rms_rope_m_kernel<<<dim3(2, 1), 256>>>(bk_p + (size_t)b * 512, L.k_norm, p->rope, dp, 512, 1);
                cache_write_m_kernel<<<dim3(2, 1), 256>>>(bk_p + (size_t)b * 512, bv_p + (size_t)b * 512, S.k_cache[q], S.v_cache[q], dp, 1);
                if (S.idx_raw[q]) {
                    copy_idx_m_kernel<<<1, 128>>>(p->bidx + (size_t)b * 640, S.idx_raw[q], dp, 1);
                    idx_compress_m_kernel<<<1, 32>>>(S.idx_raw[q], L.idx_kln, S.idx_comp[q], dp, 1);
                }
                if (pos_arr[b] < 2048 || !L.idx_qk.w) {
                    qsa_flash_pos_kernel<<<dim3(16, 1), 128>>>(
                        p->bqrope + (size_t)b * 4096, S.k_cache[q], S.v_cache[q],
                        p->bncore + (size_t)b * 4096, dp, 1);
                    sigmoid_mul_vec_kernel<<<16, 256>>>(
                        p->bqgate + (size_t)b * 4096, p->bncore + (size_t)b * 4096,
                        p->bahead + (size_t)b * 4096, 4096);
                } else {
                    idx_q_m_kernel<<<1, 128>>>(p->bidx + (size_t)b * 640, L.idx_qln, p->idx_q, dp, 0, 1);
                    ck_launch(qwen4_launch_qsa_score_topk_pos_m(
                        p->idx_q, S.idx_comp[q], p->idx_scores, p->idx_blocks, p->idx_exp, dp, 0, 1), "qsa-score-ms");
                    qsa_sparse_m_kernel<<<dim3(16, 1), 512>>>(
                        p->bqrope + (size_t)b * 4096, p->bqgate + (size_t)b * 4096,
                        S.k_cache[q], S.v_cache[q], p->idx_exp, p->bahead + (size_t)b * 4096, dp, 0, 1);
                }
                S.cache_len[q] = pos_arr[b] + 1;
                S.idx_ncomp[q] = (pos_arr[b] + 1) / 4;
                if (slot_ids[b] == p->active_slot) {
                    L.cache_len = S.cache_len[q];
                    L.idx_ncomp = S.idx_ncomp[q];
                }
            }
            gemm_cs(L.o, p->bahead, p->battn, B);
        }
        run_hc(p, src, p->battn, p->binj, L.mlp_norm, L.hc_mlp, (const unsigned short*)L.mlp_up.w,
               h_next, p->bblock, p->binj2, B, 1, 1, L.hc_mlp_fp8, L.hc_mlp_s, L.mlp_up_fp8, L.mlp_up_s);
        run_moe(p, L, B);
        std::swap(h_cur, h_next);
    }
    run_hc(p, h_cur, p->bmoe, p->binj2, p->final_norm, (const unsigned short*)p->final_down.w,
           (const unsigned short*)p->final_up.w, p->bh2, p->bsample, nullptr, B, 1, 0);
    if (want_logits == 0 && qwen4_lm_nvfp4_active() && B >= 1 && B <= 256 && qwen4_lm_nvfp4_argmax(p->bsample, p->btok, B) == 0) {
        return;
    }
    if (want_logits == 0 && qwen4_lm_a4_active() && B >= 1 && B <= 256 && qwen4_lm_a4_argmax(p->bsample, p->btok, B) == 0) {
    } else if (want_logits == 2 && qwen4_lm_a4_active() && B >= 1 && B <= 256 &&
               qwen4_lm_a4_topk128(p->bsample, p->btok, p->d_top_ids, p->d_top_vals, B) == 0) {
    } else if (want_logits == 2) {
        run_lm_head(p, p->bsample, p->blm, B);
        topk128_fp32_part_k<<<dim3(8, B), 256, 0, cudaStreamPerThread>>>(
            p->blm, p->lm_head.N, p->d_fp32_tk_ids, p->d_fp32_tk_vals);
        topk128_fp32_merge_k<<<B, 256, 0, cudaStreamPerThread>>>(
            p->d_fp32_tk_ids, p->d_fp32_tk_vals, p->btok, p->d_top_ids, p->d_top_vals);
    } else {
        run_lm_head(p, p->bsample, p->blm, B);
        argmax_m(p->blm, p->lm_head.N, p->btok, B);
    }
    CHECK_CUDA(cudaMemcpyAsync(tokens_out, p->btok, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (want_logits && logits_out) {
        CHECK_CUDA(cudaMemcpyAsync(logits_out, p->blm, (size_t)B * (size_t)p->lm_head.N * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    CHECK_CUDA(cudaGetLastError());
}

__global__ void ple_conv_multi_kernel(
    const float* __restrict__ normed, const float* __restrict__ w, float* __restrict__ y,
    const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids, int K)
{
    int b = (int)blockIdx.y;
    int j = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (j >= kH4) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    float* state = S.ple_sa;
    float* snap = S.snap_ple;
    float s0 = state[j * 9 + 0], s1 = state[j * 9 + 1], s2 = state[j * 9 + 2];
    float s3 = state[j * 9 + 3], s4 = state[j * 9 + 4], s5 = state[j * 9 + 5];
    float s6 = state[j * 9 + 6], s7 = state[j * 9 + 7], s8 = state[j * 9 + 8];
    float w0 = w[j * 4 + 0], w1 = w[j * 4 + 1], w2 = w[j * 4 + 2], w3 = w[j * 4 + 3];
    for (int t = 0; t < K; t++) {
        float cur = normed[((size_t)b * K + t) * kH4 + j];
        float acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * cur;
        y[((size_t)b * K + t) * kH4 + j] = acc / (1.f + expf(-acc));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
        float* o = snap + ((size_t)t * kH4 + j) * 9;
        o[0] = s0; o[1] = s1; o[2] = s2; o[3] = s3; o[4] = s4;
        o[5] = s5; o[6] = s6; o[7] = s7; o[8] = s8;
    }
    state[j * 9 + 0] = s0; state[j * 9 + 1] = s1; state[j * 9 + 2] = s2;
    state[j * 9 + 3] = s3; state[j * 9 + 4] = s4; state[j * 9 + 5] = s5;
    state[j * 9 + 6] = s6; state[j * 9 + 7] = s7; state[j * 9 + 8] = s8;
}

__global__ void capture_spec_multi_k(
    const float* __restrict__ src, const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids,
    int tap_slot, int K)
{
    int b = (int)blockIdx.y;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= K * kH) return;
    int t = idx / kH;
    int d = idx - t * kH;
    float* dst = tbl[d_slot_ids[b]].spec_tap;
    dst[((size_t)tap_slot * 16 + t) * kH + d] = src[((size_t)b * K + t) * kH + d];
}

__global__ void mean4_spec_multi_k(
    const float* __restrict__ h, const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids,
    int tap_slot, int K)
{
    int b = (int)blockIdx.y;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= K * kH) return;
    int t = idx / kH;
    int d = idx - t * kH;
    const float* row = h + ((size_t)b * K + t) * kH4;
    float v = 0.25f * (row[d] + row[kH + d] + row[2 * kH + d] + row[3 * kH + d]);
    float* dst = tbl[d_slot_ids[b]].spec_tap;
    dst[((size_t)tap_slot * 16 + t) * kH + d] = v;
}

__global__ void gather_spec_taps_kernel(const float* __restrict__ spec_tap, float* __restrict__ dst, int n) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = n * 5 * kH;
    if (idx >= total) return;
    int t = idx / (5 * kH);
    int rem = idx - t * (5 * kH);
    int s = rem / kH;
    int d = rem - s * kH;
    dst[idx] = spec_tap[((size_t)s * 16 + t) * kH + d];
}

extern "C" void qwen4_gather_spec_taps_dev(Persist* p, int slot, int n, float* dst) {
    if (!p || slot < 0 || slot >= 16 || !p->slots[slot].allocated || !p->slots[slot].spec_tap || n <= 0 || !dst) return;
    int total = n * 5 * kH;
    gather_spec_taps_kernel<<<(total + 255) / 256, 256, 0, cudaStreamPerThread>>>(p->slots[slot].spec_tap, dst, n);
}

__global__ void rms_rope_multi_kernel(float* x, const float* w, const float* rope, const int* dpos_slots, int stride, int K) {
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    int th = (int)threadIdx.x;
    int position = dpos_slots[b] + t;
    const float* cos = rope + (size_t)position * 64;
    const float* sin = cos + 32;
    float* row = x + ((size_t)b * K + t) * stride + h * 256;
    __shared__ float red[256];
    __shared__ float tmp[256];
    float v = row[th];
    red[th] = v * v;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (th < k) red[th] += red[th + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / 256.f + 1e-6f);
    tmp[th] = v * inv * (1.f + w[th]);
    __syncthreads();
    if (th < 32) {
        float r1 = tmp[th];
        float r2 = tmp[32 + th];
        float c = cos[th];
        float s = sin[th];
        tmp[th] = r1 * c - r2 * s;
        tmp[32 + th] = r2 * c + r1 * s;
    }
    __syncthreads();
    row[th] = tmp[th];
}

__global__ void cache_write_multi_kernel(
    const float* k, const float* v, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids,
    int q, const int* dpos_slots, int K)
{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (i >= 512) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    __nv_bfloat16* dk = (__nv_bfloat16*)S.k_cache[q];
    __nv_bfloat16* dv = (__nv_bfloat16*)S.v_cache[q];
    int seq = dpos_slots[b] + t;
    size_t m = (size_t)b * K + t;
    dk[(size_t)seq * 512 + i] = __float2bfloat16(k[m * 512 + i]);
    dv[(size_t)seq * 512 + i] = __float2bfloat16(v[m * 512 + i]);
}

__global__ void copy_idx_multi_kernel(
    const float* src, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids,
    int q, const int* dpos_slots, int K)
{
    int t = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int i = (int)threadIdx.x;
    if (i >= 128) return;
    float* raw = tbl[d_slot_ids[b]].idx_raw[q];
    int position = dpos_slots[b] + t;
    raw[(size_t)(position & kIdxRawMask) * 128 + i] = src[((size_t)b * K + t) * 640 + 512 + i];
}

__global__ void idx_compress_multi_kernel(
    const float* k_ln, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids,
    int q, const int* dpos_slots, int K)
{
    int t = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int position = dpos_slots[b] + t;
    if ((position + 1) % 4 != 0) return;
    int group = (position + 1) / 4 - 1;
    const int lane = (int)threadIdx.x;
    if (lane >= 32) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const float* raw = S.idx_raw[q];
    float* k_out = S.idx_comp[q];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int j = 0; j < 4; j++) {
        const float* s = raw + (size_t)((group * 4 + j) & kIdxRawMask) * 128;
        a0 += s[lane]; a1 += s[lane + 32]; a2 += s[lane + 64]; a3 += s[lane + 96];
    }
    a0 *= 0.25f; a1 *= 0.25f; a2 *= 0.25f; a3 *= 0.25f;
    float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    float* dst = k_out + (size_t)group * 128;
    dst[lane] = a0 * inv * (1.f + k_ln[lane]);
    dst[lane + 32] = a1 * inv * (1.f + k_ln[lane + 32]);
    dst[lane + 64] = a2 * inv * (1.f + k_ln[lane + 64]);
    dst[lane + 96] = a3 * inv * (1.f + k_ln[lane + 96]);
    __syncwarp();
    int pos = group * 4;
    double ang = (double)pos * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang), s = (float)sin(ang);
    float x1 = dst[lane], x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__global__ void idx_snap_multi_kernel(
    const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids, int q, const int* dpos_slots, int K)
{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (i >= 512) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    int position = dpos_slots[b] + t;
    int base = (position & ~3) & kIdxRawMask;
    S.snap_idx[((size_t)t * 10 + q) * 4 * 128 + i] = S.idx_raw[q][(size_t)base * 128 + i];
}

__global__ void qsa_flash_multi_kernel(
    const float* q_buf, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids,
    int q, const int* dpos_slots, float* out, int K)
{
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    int seq = dpos_slots[b] + t + 1;
    int kv = h >> 3;
    size_t m = (size_t)b * K + t;
    qsa_flash_one(q_buf + m * 4096 + h * 256,
                  (const __nv_bfloat16*)S.k_cache[q],
                  (const __nv_bfloat16*)S.v_cache[q],
                  out + m * 4096 + h * 256, seq, kv);
}

__global__ void qsa_flash_multi_gated_kernel(
    const float* q_buf, const float* gate_buf, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids,
    int q, const int* dpos_slots, float* out, int K, int sparse_guard)
{
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    int position = dpos_slots[b] + t;
    if (sparse_guard && position >= 2048) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    int seq = position + 1;
    int kv = h >> 3;
    size_t m = (size_t)b * K + t;
    const float* qq = q_buf + m * 4096 + h * 256;
    const float* gg = gate_buf + m * 4096 + h * 256;
    const __nv_bfloat16* kc = (const __nv_bfloat16*)S.k_cache[q];
    const __nv_bfloat16* vc = (const __nv_bfloat16*)S.v_cache[q];
    float* oo = out + m * 4096 + h * 256;

    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    float qv[8], acc[8];
#pragma unroll
    for (int u = 0; u < 8; u++) {
        qv[u] = qq[u * 32 + lane];
        acc[u] = 0.f;
    }
    float m_i = -1e30f, l_i = 0.f;
    for (int j = warp; j < seq; j += nwarps) {
        const __nv_bfloat16* krow = kc + ((size_t)j * 512 + kv * 256);
        const __nv_bfloat16* vrow = vc + ((size_t)j * 512 + kv * 256);
        float part = 0.f;
#pragma unroll
        for (int u = 0; u < 8; u++) part = fmaf(__bfloat162float(krow[u * 32 + lane]), qv[u], part);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
        float score = part * 0.0625f;
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float prob = __expf(score - m_new);
#pragma unroll
        for (int u = 0; u < 8; u++) acc[u] = acc[u] * alpha + prob * __bfloat162float(vrow[u * 32 + lane]);
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }
    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float sacc[8][8][32];
    if (lane == 0) {
        sm[warp] = m_i;
        sl[warp] = l_i;
    }
#pragma unroll
    for (int u = 0; u < 8; u++) sacc[warp][u][lane] = acc[u];
    __syncthreads();
    if (warp == 0) {
        float mg = sm[0];
        for (int w = 1; w < nwarps; w++) mg = fmaxf(mg, sm[w]);
        float acc2[8];
#pragma unroll
        for (int u = 0; u < 8; u++) acc2[u] = 0.f;
        float lg = 0.f;
        for (int w = 0; w < nwarps; w++) {
            float alpha = __expf(sm[w] - mg);
            lg += sl[w] * alpha;
#pragma unroll
            for (int u = 0; u < 8; u++) acc2[u] += sacc[w][u][lane] * alpha;
        }
        float inv = 1.f / lg;
#pragma unroll
        for (int u = 0; u < 8; u++) {
            int d = u * 32 + lane;
            float sg = 1.f / (1.f + expf(-gg[d]));
            oo[d] = acc2[u] * inv * sg;
        }
    }
}


__global__ void qsa_flash_multi_gated_gqa8_kernel(
    const float* __restrict__ q_buf, const float* __restrict__ gate_buf,
    const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids,
    int q, const int* __restrict__ dpos_slots, float* __restrict__ out, int K, int sparse_guard)
{
    const int kv = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (sparse_guard && position >= 2048) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const int seq = position + 1;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5; // 0..7 -> Q head within GQA group
    const int h = kv * 8 + warp;
    const size_t m = (size_t)b * K + t;
    const float* qq = q_buf + m * 4096 + h * 256;
    const float* gg = gate_buf + m * 4096 + h * 256;
    const __nv_bfloat16* kc = (const __nv_bfloat16*)S.k_cache[q];
    const __nv_bfloat16* vc = (const __nv_bfloat16*)S.v_cache[q];
    float* oo = out + m * 4096 + h * 256;

    const float4 q0 = reinterpret_cast<const float4*>(qq)[lane * 2 + 0];
    const float4 q1 = reinterpret_cast<const float4*>(qq)[lane * 2 + 1];
    float qv0 = q0.x, qv1 = q0.y, qv2 = q0.z, qv3 = q0.w;
    float qv4 = q1.x, qv5 = q1.y, qv6 = q1.z, qv7 = q1.w;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    float m_i = -1e30f, l_i = 0.f;

    __shared__ uint4 sk[8][32];
    __shared__ uint4 sv[8][32];

    for (int j0 = 0; j0 < seq; j0 += 8) {
        int j_ld = j0 + warp;
        if (j_ld < seq) {
            sk[warp][lane] = reinterpret_cast<const uint4*>(kc + ((size_t)j_ld * 512 + kv * 256))[lane];
            sv[warp][lane] = reinterpret_cast<const uint4*>(vc + ((size_t)j_ld * 512 + kv * 256))[lane];
        }
        __syncthreads();
        int n_tile = seq - j0;
        if (n_tile > 8) n_tile = 8;
        #pragma unroll 1
        for (int s = 0; s < n_tile; s++) {
            uint4 kv4 = sk[s][lane];
            float2 fk0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
            float2 fk1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
            float2 fk2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
            float2 fk3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));
            float part = fmaf(fk0.x, qv0, fmaf(fk0.y, qv1,
                         fmaf(fk1.x, qv2, fmaf(fk1.y, qv3,
                         fmaf(fk2.x, qv4, fmaf(fk2.y, qv5,
                         fmaf(fk3.x, qv6, fk3.y * qv7)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
            float score = part * 0.0625f;
            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float prob = __expf(score - m_new);
            uint4 vv4 = sv[s][lane];
            float2 fv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
            float2 fv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
            float2 fv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
            float2 fv3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));
            a0 = fmaf(a0, alpha, prob * fv0.x);
            a1 = fmaf(a1, alpha, prob * fv0.y);
            a2 = fmaf(a2, alpha, prob * fv1.x);
            a3 = fmaf(a3, alpha, prob * fv1.y);
            a4 = fmaf(a4, alpha, prob * fv2.x);
            a5 = fmaf(a5, alpha, prob * fv2.y);
            a6 = fmaf(a6, alpha, prob * fv3.x);
            a7 = fmaf(a7, alpha, prob * fv3.y);
            l_i = fmaf(l_i, alpha, prob);
            m_i = m_new;
        }
        __syncthreads();
    }

    const float inv = 1.f / l_i;
    const float4 g0 = reinterpret_cast<const float4*>(gg)[lane * 2 + 0];
    const float4 g1 = reinterpret_cast<const float4*>(gg)[lane * 2 + 1];
    float4 o0, o1;
    o0.x = a0 * inv / (1.f + expf(-g0.x));
    o0.y = a1 * inv / (1.f + expf(-g0.y));
    o0.z = a2 * inv / (1.f + expf(-g0.z));
    o0.w = a3 * inv / (1.f + expf(-g0.w));
    o1.x = a4 * inv / (1.f + expf(-g1.x));
    o1.y = a5 * inv / (1.f + expf(-g1.y));
    o1.z = a6 * inv / (1.f + expf(-g1.z));
    o1.w = a7 * inv / (1.f + expf(-g1.w));
    reinterpret_cast<float4*>(oo)[lane * 2 + 0] = o0;
    reinterpret_cast<float4*>(oo)[lane * 2 + 1] = o1;
}

static __global__ void qsa_flash_split_gqa8_kernel(
    const float* __restrict__ q_buf,
    const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids,
    int q, const int* __restrict__ dpos_slots,
    float* __restrict__ pa, float* __restrict__ pm, float* __restrict__ pl,
    int K, int splits, int sparse_guard)
{
    const int kv = (int)blockIdx.x / splits;
    const int sp = (int)blockIdx.x - kv * splits;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (sparse_guard && position >= 2048) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const int seq = position + 1;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int h = kv * 8 + warp;
    const size_t m = (size_t)b * K + t;
    const size_t slot = (m * 16 + h) * (size_t)splits + (size_t)sp;

    const int n_tiles = (seq + 7) >> 3;
    const int t_per = (n_tiles + splits - 1) / splits;
    const int j_start = sp * t_per * 8;
    int j_end = (sp + 1) * t_per * 8;
    if (j_end > seq) j_end = seq;
    if (j_start >= seq) {
        if (lane == 0) {
            pm[slot] = -1e30f;
            pl[slot] = 0.f;
        }
        return;
    }

    const float* qq = q_buf + m * 4096 + h * 256;
    const __nv_bfloat16* kc = (const __nv_bfloat16*)S.k_cache[q];
    const __nv_bfloat16* vc = (const __nv_bfloat16*)S.v_cache[q];

    const float4 q0 = reinterpret_cast<const float4*>(qq)[lane * 2 + 0];
    const float4 q1 = reinterpret_cast<const float4*>(qq)[lane * 2 + 1];
    float qv0 = q0.x, qv1 = q0.y, qv2 = q0.z, qv3 = q0.w;
    float qv4 = q1.x, qv5 = q1.y, qv6 = q1.z, qv7 = q1.w;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    float m_i = -1e30f, l_i = 0.f;

    __shared__ uint4 sk[8][32];
    __shared__ uint4 sv[8][32];

    for (int j0 = j_start; j0 < j_end; j0 += 8) {
        int j_ld = j0 + warp;
        if (j_ld < j_end) {
            sk[warp][lane] = reinterpret_cast<const uint4*>(kc + ((size_t)j_ld * 512 + kv * 256))[lane];
            sv[warp][lane] = reinterpret_cast<const uint4*>(vc + ((size_t)j_ld * 512 + kv * 256))[lane];
        }
        __syncthreads();
        int n_tile = j_end - j0;
        if (n_tile > 8) n_tile = 8;
        #pragma unroll 1
        for (int s = 0; s < n_tile; s++) {
            uint4 kv4 = sk[s][lane];
            float2 fk0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
            float2 fk1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
            float2 fk2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
            float2 fk3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));
            float part = fmaf(fk0.x, qv0, fmaf(fk0.y, qv1,
                         fmaf(fk1.x, qv2, fmaf(fk1.y, qv3,
                         fmaf(fk2.x, qv4, fmaf(fk2.y, qv5,
                         fmaf(fk3.x, qv6, fk3.y * qv7)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
            float score = part * 0.0625f;
            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float prob = __expf(score - m_new);
            uint4 vv4 = sv[s][lane];
            float2 fv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
            float2 fv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
            float2 fv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
            float2 fv3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));
            a0 = fmaf(a0, alpha, prob * fv0.x);
            a1 = fmaf(a1, alpha, prob * fv0.y);
            a2 = fmaf(a2, alpha, prob * fv1.x);
            a3 = fmaf(a3, alpha, prob * fv1.y);
            a4 = fmaf(a4, alpha, prob * fv2.x);
            a5 = fmaf(a5, alpha, prob * fv2.y);
            a6 = fmaf(a6, alpha, prob * fv3.x);
            a7 = fmaf(a7, alpha, prob * fv3.y);
            l_i = fmaf(l_i, alpha, prob);
            m_i = m_new;
        }
        __syncthreads();
    }

    float4 p0 = make_float4(a0, a1, a2, a3);
    float4 p1 = make_float4(a4, a5, a6, a7);
    reinterpret_cast<float4*>(pa + slot * 256)[lane * 2 + 0] = p0;
    reinterpret_cast<float4*>(pa + slot * 256)[lane * 2 + 1] = p1;
    if (lane == 0) {
        pm[slot] = m_i;
        pl[slot] = l_i;
    }
}

static __global__ void qsa_flash_merge_gqa8_kernel(
    const float* __restrict__ gate_buf,
    const int* __restrict__ dpos_slots,
    const float* __restrict__ pa, const float* __restrict__ pm, const float* __restrict__ pl,
    float* __restrict__ out, int K, int splits, int sparse_guard)
{
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (sparse_guard && position >= 2048) return;
    const int lane = (int)threadIdx.x;
    const size_t m = (size_t)b * K + t;
    const size_t base = (m * 16 + h) * (size_t)splits;

    float m_max = -1e30f;
    for (int s = 0; s < splits; ++s) {
        if (pl[base + s] > 0.f) {
            float ms = pm[base + s];
            if (ms > m_max) m_max = ms;
        }
    }
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    float l_sum = 0.f;
    for (int s = 0; s < splits; ++s) {
        float ls = pl[base + s];
        if (ls <= 0.f) continue;
        float w = __expf(pm[base + s] - m_max);
        l_sum = fmaf(ls, w, l_sum);
        const float* psrc = pa + (base + s) * 256;
        float4 p0 = reinterpret_cast<const float4*>(psrc)[lane * 2 + 0];
        float4 p1 = reinterpret_cast<const float4*>(psrc)[lane * 2 + 1];
        a0 = fmaf(p0.x, w, a0);
        a1 = fmaf(p0.y, w, a1);
        a2 = fmaf(p0.z, w, a2);
        a3 = fmaf(p0.w, w, a3);
        a4 = fmaf(p1.x, w, a4);
        a5 = fmaf(p1.y, w, a5);
        a6 = fmaf(p1.z, w, a6);
        a7 = fmaf(p1.w, w, a7);
    }

    const float inv = 1.f / l_sum;
    const float* gg = gate_buf + m * 4096 + h * 256;
    float* oo = out + m * 4096 + h * 256;
    const float4 g0 = reinterpret_cast<const float4*>(gg)[lane * 2 + 0];
    const float4 g1 = reinterpret_cast<const float4*>(gg)[lane * 2 + 1];
    float4 o0, o1;
    o0.x = a0 * inv / (1.f + expf(-g0.x));
    o0.y = a1 * inv / (1.f + expf(-g0.y));
    o0.z = a2 * inv / (1.f + expf(-g0.z));
    o0.w = a3 * inv / (1.f + expf(-g0.w));
    o1.x = a4 * inv / (1.f + expf(-g1.x));
    o1.y = a5 * inv / (1.f + expf(-g1.y));
    o1.z = a6 * inv / (1.f + expf(-g1.z));
    o1.w = a7 * inv / (1.f + expf(-g1.w));
    reinterpret_cast<float4*>(oo)[lane * 2 + 0] = o0;
    reinterpret_cast<float4*>(oo)[lane * 2 + 1] = o1;
}

static float *g_qsa_split_pa = nullptr;
static float *g_qsa_split_pm = nullptr;
static float *g_qsa_split_pl = nullptr;
static int g_qsa_split_cap_m = 0;
static int g_qsa_split_cap_s = 0;

static void launch_qsa_flash_multi_gated_gqa8(
    const float* q_buf, const float* gate_buf,
    const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids,
    int q, const int* dpos_slots, float* out, int B, int K, int sparse_guard)
{
    static int env_splits = -1;
    if (env_splits < 0) {
        const char* s = std::getenv("QWEN4_QSA_SPLITS");
        env_splits = (s && *s) ? std::atoi(s) : 8;
        if (env_splits > 16) env_splits = 16;
        std::fprintf(stderr, "QSA_FLASH_SPLITS %d\n", env_splits);
    }
    int M = B * K;
    int splits = 1;
    if (env_splits > 1 && M <= 16) {
        splits = (M <= 8) ? env_splits : (env_splits >= 4 ? 4 : env_splits);
    }
    if (splits > 1) {
        if (!g_qsa_split_pa) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(cudaStreamPerThread, &cs);
            if (cs == cudaStreamCaptureStatusNone) {
                int cap_m = 64, cap_s = 16;
                size_t slots = (size_t)cap_m * 16 * cap_s;
                if (cudaMalloc(&g_qsa_split_pa, slots * 256 * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&g_qsa_split_pm, slots * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&g_qsa_split_pl, slots * sizeof(float)) == cudaSuccess) {
                    g_qsa_split_cap_m = cap_m;
                    g_qsa_split_cap_s = cap_s;
                }
            }
        }
        if (g_qsa_split_pa && M <= g_qsa_split_cap_m && splits <= g_qsa_split_cap_s) {
            qsa_flash_split_gqa8_kernel<<<dim3(2 * splits, K, B), 256, 0, cudaStreamPerThread>>>(
                q_buf, tbl, d_slot_ids, q, dpos_slots,
                g_qsa_split_pa, g_qsa_split_pm, g_qsa_split_pl, K, splits, sparse_guard);
            qsa_flash_merge_gqa8_kernel<<<dim3(16, K, B), 32, 0, cudaStreamPerThread>>>(
                gate_buf, dpos_slots,
                g_qsa_split_pa, g_qsa_split_pm, g_qsa_split_pl, out, K, splits, sparse_guard);
            return;
        }
    }
    qsa_flash_multi_gated_gqa8_kernel<<<dim3(2, K, B), 256, 0, cudaStreamPerThread>>>(
        q_buf, gate_buf, tbl, d_slot_ids, q, dpos_slots, out, K, sparse_guard);
}

__global__ void idx_q_multi_kernel(
    const float* proj, const float* q_ln, float* q_post, const int* dpos_slots, int K)
{
    int t = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int position = dpos_slots[b] + t;
    if (position < 2048) return;
    const int lane = (int)threadIdx.x & 31;
    const int h = (int)threadIdx.x >> 5;
    if (h >= 4) return;
    size_t m = (size_t)b * K + t;
    const float* src = proj + m * 640 + h * 128;
    float* dst = q_post + m * 512 + h * 128;
    float r0 = src[lane], r1 = src[lane + 32], r2 = src[lane + 64], r3 = src[lane + 96];
    float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * (1.f + q_ln[lane]);
    dst[lane + 32] = r1 * inv * (1.f + q_ln[lane + 32]);
    dst[lane + 64] = r2 * inv * (1.f + q_ln[lane + 64]);
    dst[lane + 96] = r3 * inv * (1.f + q_ln[lane + 96]);
    __syncwarp();
    double ang = (double)position * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = dst[lane];
    float x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__global__ void qsa_sparse_multi_kernel(
    const float* q_post, const float* gate,
    const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids, int q,
    const int* expanded, float* attn_gated, const int* dpos_slots, int K)
{
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (h >= 16 || position < 2048) return;
    const int seq = position + 1;
    const size_t m = (size_t)b * K + t;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const __nv_bfloat16* k_cache = (const __nv_bfloat16*)S.k_cache[q];
    const __nv_bfloat16* v_cache = (const __nv_bfloat16*)S.v_cache[q];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    const int kv = h >> 3;
    const float* qh = q_post + m * 4096;
    const float* gh = gate + m * 4096;
    const int* exp = expanded + m * 2052;
    float* out = attn_gated + m * 4096;

    __shared__ float qsh[256];
    __shared__ float gsh[256];
    __shared__ float scores[2051];
    __shared__ float pacc[16][256];
    __shared__ float psum[16];
    __shared__ float mx_s;
    __shared__ int nsel_s;

    if (tid == 0) {
        int n = exp[2051];
        if (n < 0) n = 0;
        if (n > 2051) n = 2051;
        nsel_s = n;
    }
    if (tid < 256) {
        qsh[tid] = qh[h * 256 + tid];
        gsh[tid] = gh[h * 256 + tid];
    }
    __syncthreads();
    const int n_sel = nsel_s;
    for (int i = warp; i < n_sel; i += nwarps) {
        int idx = exp[i];
        float partial = 0.f;
        if (idx >= 0 && idx < seq) {
            const __nv_bfloat16* k = k_cache + ((size_t)idx * 2 + (size_t)kv) * 256;
            for (int u = 0; u < 8; ++u)
                partial += qsh[lane + u * 32] * __bfloat162float(k[lane + u * 32]);
        }
        float dot = spm_sum(partial);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        if (lane == 0) scores[i] = (idx >= 0 && idx < seq) ? dot * 0.0625f : -1.0e30f;
    }
    __syncthreads();
    float my = -1.0e30f;
    for (int i = tid; i < n_sel; i += (int)blockDim.x) my = fmaxf(my, scores[i]);
    my = spm_max(my);
    if (lane == 0) psum[warp] = my;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < nwarps) ? psum[lane] : -1.0e30f;
        mx = spm_max(mx);
        if (lane == 0) mx_s = mx;
    }
    __syncthreads();
    const float mx = mx_s;
    for (int d = lane; d < 256; d += 32) pacc[warp][d] = 0.f;
    if (lane == 0) psum[warp] = 0.f;
    __syncwarp();
    for (int i = warp; i < n_sel; i += nwarps) {
        float w = expf(scores[i] - mx);
        if (lane == 0) psum[warp] += w;
        int idx = exp[i];
        if (idx >= 0 && idx < seq) {
            const __nv_bfloat16* v = v_cache + ((size_t)idx * 2 + (size_t)kv) * 256;
            for (int u = 0; u < 8; ++u) {
                int d = lane + u * 32;
                pacc[warp][d] += w * __bfloat162float(v[d]);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int w = 0; w < nwarps; ++w) s += psum[w];
        psum[0] = s;
    }
    __syncthreads();
    if (tid < 256) {
        float inv = (psum[0] > 0.f) ? (1.f / psum[0]) : 0.f;
        float sig = 1.f / (1.f + expf(-gsh[tid]));
        float a = 0.f;
        for (int w = 0; w < nwarps; ++w) a += pacc[w][tid];
        out[h * 256 + tid] = a * inv * sig;
    }
}


__global__ void qsa_sparse_multi_vec_kernel(
    const float* __restrict__ q_post, const float* __restrict__ gate,
    const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids, int q,
    const int* __restrict__ expanded, float* __restrict__ attn_gated, const int* __restrict__ dpos_slots, int K)
{
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (h >= 16 || position < 2048) return;
    const int seq = position + 1;
    const size_t m = (size_t)b * K + t;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const __nv_bfloat16* k_cache = (const __nv_bfloat16*)S.k_cache[q];
    const __nv_bfloat16* v_cache = (const __nv_bfloat16*)S.v_cache[q];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int nwarps = 8;
    const int kv = h >> 3;
    const float* qq = q_post + m * 4096 + (size_t)h * 256;
    const float* gg = gate + m * 4096 + (size_t)h * 256;
    const int* exp = expanded + m * 2052;
    float* out = attn_gated + m * 4096 + (size_t)h * 256;

    __shared__ union {
        float scores[2051];
        float pacc[8][256];
    } sm;
    __shared__ float psum[8];
    __shared__ float mx_s;

    int n_sel = exp[2051];
    if (n_sel < 0) n_sel = 0;
    if (n_sel > 2051) n_sel = 2051;

    const float4 q0 = reinterpret_cast<const float4*>(qq)[lane * 2 + 0];
    const float4 q1 = reinterpret_cast<const float4*>(qq)[lane * 2 + 1];
    const float qv0 = q0.x, qv1 = q0.y, qv2 = q0.z, qv3 = q0.w;
    const float qv4 = q1.x, qv5 = q1.y, qv6 = q1.z, qv7 = q1.w;

    for (int i = warp; i < n_sel; i += nwarps) {
        int idx = exp[i];
        float dot = -1.0e30f;
        if (idx >= 0 && idx < seq) {
            uint4 kv4 = reinterpret_cast<const uint4*>(k_cache + ((size_t)idx * 2 + (size_t)kv) * 256)[lane];
            float2 fk0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
            float2 fk1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
            float2 fk2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
            float2 fk3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));
            float part = fmaf(fk0.x, qv0, fmaf(fk0.y, qv1,
                         fmaf(fk1.x, qv2, fmaf(fk1.y, qv3,
                         fmaf(fk2.x, qv4, fmaf(fk2.y, qv5,
                         fmaf(fk3.x, qv6, fk3.y * qv7)))))));
            dot = spm_sum(part) * 0.0625f;
        }
        if (lane == 0) sm.scores[i] = dot;
    }
    __syncthreads();

    float my = -1.0e30f;
    for (int i = tid; i < n_sel; i += 256) my = fmaxf(my, sm.scores[i]);
    my = spm_max(my);
    if (lane == 0) psum[warp] = my;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < nwarps) ? psum[lane] : -1.0e30f;
        mx = spm_max(mx);
        if (lane == 0) mx_s = mx;
    }
    __syncthreads();
    const float mx = mx_s;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    float wsum = 0.f;
    for (int i = warp; i < n_sel; i += nwarps) {
        float diff = sm.scores[i] - mx;
        if (diff < -18.0f) continue;
        float w = expf(diff);
        wsum += w;
        int idx = exp[i];
        if (idx >= 0 && idx < seq) {
            uint4 vv4 = reinterpret_cast<const uint4*>(v_cache + ((size_t)idx * 2 + (size_t)kv) * 256)[lane];
            float2 fv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
            float2 fv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
            float2 fv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
            float2 fv3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));
            a0 = fmaf(w, fv0.x, a0);
            a1 = fmaf(w, fv0.y, a1);
            a2 = fmaf(w, fv1.x, a2);
            a3 = fmaf(w, fv1.y, a3);
            a4 = fmaf(w, fv2.x, a4);
            a5 = fmaf(w, fv2.y, a5);
            a6 = fmaf(w, fv3.x, a6);
            a7 = fmaf(w, fv3.y, a7);
        }
    }
    __syncthreads();

    reinterpret_cast<float4*>(sm.pacc[warp])[lane * 2 + 0] = make_float4(a0, a1, a2, a3);
    reinterpret_cast<float4*>(sm.pacc[warp])[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) psum[warp] = wsum;
    __syncthreads();

    float stot = psum[0] + psum[1] + psum[2] + psum[3] + psum[4] + psum[5] + psum[6] + psum[7];
    float inv = (stot > 0.f) ? (1.f / stot) : 0.f;
    float a = sm.pacc[0][tid] + sm.pacc[1][tid] + sm.pacc[2][tid] + sm.pacc[3][tid]
            + sm.pacc[4][tid] + sm.pacc[5][tid] + sm.pacc[6][tid] + sm.pacc[7][tid];
    float sig = 1.f / (1.f + expf(-gg[tid]));
    out[tid] = a * inv * sig;
}

__global__ void qsa_sparse_multi_gqa8_kernel(
    const float* __restrict__ q_post, const float* __restrict__ gate,
    const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids, int q,
    const int* __restrict__ expanded, float* __restrict__ attn_gated, const int* __restrict__ dpos_slots, int K)
{
    const int kv = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (position < 2048) return;
    const int seq = position + 1;
    const size_t m = (size_t)b * K + t;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const __nv_bfloat16* k_cache = (const __nv_bfloat16*)S.k_cache[q];
    const __nv_bfloat16* v_cache = (const __nv_bfloat16*)S.v_cache[q];

    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int h = kv * 8 + warp;
    const float* qq = q_post + m * 4096 + h * 256;
    const float* gg = gate + m * 4096 + h * 256;
    const int* exp = expanded + m * 2052;
    float* oo = attn_gated + m * 4096 + h * 256;

    int n_sel = exp[2051];
    if (n_sel < 0) n_sel = 0;
    if (n_sel > 2051) n_sel = 2051;

    const float4 q0 = reinterpret_cast<const float4*>(qq)[lane * 2 + 0];
    const float4 q1 = reinterpret_cast<const float4*>(qq)[lane * 2 + 1];
    float qv0 = q0.x, qv1 = q0.y, qv2 = q0.z, qv3 = q0.w;
    float qv4 = q1.x, qv5 = q1.y, qv6 = q1.z, qv7 = q1.w;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    float m_i = -1e30f, l_i = 0.f;

    __shared__ uint4 sk[8][32];
    __shared__ uint4 sv[8][32];
    __shared__ int s_valid[8];

    for (int i0 = 0; i0 < n_sel; i0 += 8) {
        int i_ld = i0 + warp;
        int idx = (i_ld < n_sel) ? exp[i_ld] : -1;
        int valid = (idx >= 0 && idx < seq) ? 1 : 0;
        if (lane == 0) s_valid[warp] = valid;
        if (valid) {
            sk[warp][lane] = reinterpret_cast<const uint4*>(k_cache + ((size_t)idx * 2 + (size_t)kv) * 256)[lane];
            sv[warp][lane] = reinterpret_cast<const uint4*>(v_cache + ((size_t)idx * 2 + (size_t)kv) * 256)[lane];
        }
        __syncthreads();
        int n_tile = n_sel - i0;
        if (n_tile > 8) n_tile = 8;
        #pragma unroll 1
        for (int s = 0; s < n_tile; s++) {
            if (!s_valid[s]) continue;
            uint4 kv4 = sk[s][lane];
            float2 fk0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
            float2 fk1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
            float2 fk2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
            float2 fk3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));
            float part = fmaf(fk0.x, qv0, fmaf(fk0.y, qv1,
                         fmaf(fk1.x, qv2, fmaf(fk1.y, qv3,
                         fmaf(fk2.x, qv4, fmaf(fk2.y, qv5,
                         fmaf(fk3.x, qv6, fk3.y * qv7)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
            float score = part * 0.0625f;
            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float prob = __expf(score - m_new);
            uint4 vv4 = sv[s][lane];
            float2 fv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
            float2 fv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
            float2 fv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
            float2 fv3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));
            a0 = fmaf(a0, alpha, prob * fv0.x);
            a1 = fmaf(a1, alpha, prob * fv0.y);
            a2 = fmaf(a2, alpha, prob * fv1.x);
            a3 = fmaf(a3, alpha, prob * fv1.y);
            a4 = fmaf(a4, alpha, prob * fv2.x);
            a5 = fmaf(a5, alpha, prob * fv2.y);
            a6 = fmaf(a6, alpha, prob * fv3.x);
            a7 = fmaf(a7, alpha, prob * fv3.y);
            l_i = fmaf(l_i, alpha, prob);
            m_i = m_new;
        }
        __syncthreads();
    }

    const float inv = (l_i > 0.f) ? (1.f / l_i) : 0.f;
    const float4 g0 = reinterpret_cast<const float4*>(gg)[lane * 2 + 0];
    const float4 g1 = reinterpret_cast<const float4*>(gg)[lane * 2 + 1];
    float4 o0, o1;
    o0.x = a0 * inv / (1.f + expf(-g0.x));
    o0.y = a1 * inv / (1.f + expf(-g0.y));
    o0.z = a2 * inv / (1.f + expf(-g0.z));
    o0.w = a3 * inv / (1.f + expf(-g0.w));
    o1.x = a4 * inv / (1.f + expf(-g1.x));
    o1.y = a5 * inv / (1.f + expf(-g1.y));
    o1.z = a6 * inv / (1.f + expf(-g1.z));
    o1.w = a7 * inv / (1.f + expf(-g1.w));
    reinterpret_cast<float4*>(oo)[lane * 2 + 0] = o0;
    reinterpret_cast<float4*>(oo)[lane * 2 + 1] = o1;
}


static constexpr int kQsaSplitK = 4;

__global__ void qsa_sparse_split_gqa8_kernel(
    const float* __restrict__ q_post,
    const Qwen4SlotDevPtrs* __restrict__ tbl, const int* __restrict__ d_slot_ids, int q,
    const int* __restrict__ expanded,
    float* __restrict__ part_acc, float* __restrict__ part_ml,
    const int* __restrict__ dpos_slots, int K)
{
    const int kv = (int)blockIdx.x / kQsaSplitK;
    const int sp = (int)blockIdx.x % kQsaSplitK;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (position < 2048) return;
    const int seq = position + 1;
    const size_t m = (size_t)b * K + t;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const __nv_bfloat16* k_cache = (const __nv_bfloat16*)S.k_cache[q];
    const __nv_bfloat16* v_cache = (const __nv_bfloat16*)S.v_cache[q];

    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int h = kv * 8 + warp;
    const float* qq = q_post + m * 4096 + h * 256;
    const int* exp = expanded + m * 2052;

    int n_sel = exp[2051];
    if (n_sel < 0) n_sel = 0;
    if (n_sel > 2051) n_sel = 2051;

    const int per = (n_sel + kQsaSplitK - 1) / kQsaSplitK;
    const int i_beg = sp * per;
    int i_end = i_beg + per;
    if (i_end > n_sel) i_end = n_sel;

    const float4 q0 = reinterpret_cast<const float4*>(qq)[lane * 2 + 0];
    const float4 q1 = reinterpret_cast<const float4*>(qq)[lane * 2 + 1];
    float qv0 = q0.x, qv1 = q0.y, qv2 = q0.z, qv3 = q0.w;
    float qv4 = q1.x, qv5 = q1.y, qv6 = q1.z, qv7 = q1.w;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    float m_i = -1e30f, l_i = 0.f;

    __shared__ uint4 sk[8][32];
    __shared__ uint4 sv[8][32];
    __shared__ int s_valid[8];

    for (int i0 = i_beg; i0 < i_end; i0 += 8) {
        int i_ld = i0 + warp;
        int idx = (i_ld < i_end) ? exp[i_ld] : -1;
        int valid = (idx >= 0 && idx < seq) ? 1 : 0;
        if (lane == 0) s_valid[warp] = valid;
        if (valid) {
            sk[warp][lane] = reinterpret_cast<const uint4*>(k_cache + ((size_t)idx * 2 + (size_t)kv) * 256)[lane];
            sv[warp][lane] = reinterpret_cast<const uint4*>(v_cache + ((size_t)idx * 2 + (size_t)kv) * 256)[lane];
        }
        __syncthreads();
        int n_tile = i_end - i0;
        if (n_tile > 8) n_tile = 8;
        #pragma unroll 1
        for (int s = 0; s < n_tile; s++) {
            if (!s_valid[s]) continue;
            uint4 kv4 = sk[s][lane];
            float2 fk0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
            float2 fk1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
            float2 fk2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
            float2 fk3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));
            float part = fmaf(fk0.x, qv0, fmaf(fk0.y, qv1,
                         fmaf(fk1.x, qv2, fmaf(fk1.y, qv3,
                         fmaf(fk2.x, qv4, fmaf(fk2.y, qv5,
                         fmaf(fk3.x, qv6, fk3.y * qv7)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
            float score = part * 0.0625f;
            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float prob = __expf(score - m_new);
            uint4 vv4 = sv[s][lane];
            float2 fv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
            float2 fv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
            float2 fv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
            float2 fv3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));
            a0 = fmaf(a0, alpha, prob * fv0.x);
            a1 = fmaf(a1, alpha, prob * fv0.y);
            a2 = fmaf(a2, alpha, prob * fv1.x);
            a3 = fmaf(a3, alpha, prob * fv1.y);
            a4 = fmaf(a4, alpha, prob * fv2.x);
            a5 = fmaf(a5, alpha, prob * fv2.y);
            a6 = fmaf(a6, alpha, prob * fv3.x);
            a7 = fmaf(a7, alpha, prob * fv3.y);
            l_i = fmaf(l_i, alpha, prob);
            m_i = m_new;
        }
        __syncthreads();
    }

    const size_t slot = (m * 16 + (size_t)h) * kQsaSplitK + (size_t)sp;
    if (lane == 0) {
        part_ml[slot * 2 + 0] = m_i;
        part_ml[slot * 2 + 1] = l_i;
    }
    float4 o0 = make_float4(a0, a1, a2, a3);
    float4 o1 = make_float4(a4, a5, a6, a7);
    float* p_out = part_acc + slot * 256;
    reinterpret_cast<float4*>(p_out)[lane * 2 + 0] = o0;
    reinterpret_cast<float4*>(p_out)[lane * 2 + 1] = o1;
}

__global__ void qsa_sparse_combine_gqa8_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml,
    const float* __restrict__ gate, float* __restrict__ attn_gated,
    const int* __restrict__ dpos_slots, int K)
{
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int position = dpos_slots[b] + t;
    if (position < 2048) return;
    const int d = (int)threadIdx.x;
    const size_t m = (size_t)b * K + t;
    const size_t base_slot = (m * 16 + (size_t)h) * kQsaSplitK;

    float m_max = -1e30f;
    float ms[kQsaSplitK], ls[kQsaSplitK];
    #pragma unroll
    for (int s = 0; s < kQsaSplitK; s++) {
        ms[s] = part_ml[(base_slot + s) * 2 + 0];
        ls[s] = part_ml[(base_slot + s) * 2 + 1];
        if (ls[s] > 0.f && ms[s] > m_max) m_max = ms[s];
    }
    float l_tot = 0.f;
    float acc = 0.f;
    #pragma unroll
    for (int s = 0; s < kQsaSplitK; s++) {
        if (ls[s] > 0.f) {
            float w = __expf(ms[s] - m_max);
            l_tot += ls[s] * w;
            acc += part_acc[(base_slot + s) * 256 + d] * w;
        }
    }
    float inv = (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
    float g = gate[m * 4096 + (size_t)h * 256 + d];
    attn_gated[m * 4096 + (size_t)h * 256 + d] = (acc * inv) / (1.f + expf(-g));
}

__global__ void restore_conv_multi_kernel(
    const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids, const int* d_acc_slots, int K)
{
    int g = (int)blockIdx.x;
    int blk = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    int acc = d_acc_slots[b];
    if (acc >= K || acc < 1) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const int n = kH4 * 3;
    const int per_blk = (n + 7) / 8;
    const float* src = S.snap_conv + ((size_t)(acc - 1) * 30 + g) * n;
    float* dst = S.conv_a[g];
    for (int i = blk * per_blk + (int)threadIdx.x; i < min(n, (blk + 1) * per_blk); i += 256) {
        dst[i] = src[i];
    }
}

__global__ void restore_ple_multi_kernel(
    const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids, const int* d_acc_slots, int K)
{
    int blk = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int acc = d_acc_slots[b];
    if (acc >= K || acc < 1) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    const int n = kH4 * 9;
    const int per_blk = (n + 7) / 8;
    const float* src = S.snap_ple + (size_t)(acc - 1) * n;
    float* dst = S.ple_sa;
    for (int i = blk * per_blk + (int)threadIdx.x; i < min(n, (blk + 1) * per_blk); i += 256) {
        dst[i] = src[i];
    }
}

__global__ void restore_idx_multi_kernel(
    const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids, const int* d_acc_slots, const int* d_cache_len_slots, int K)
{
    int q = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int acc = d_acc_slots[b];
    if (acc >= K || acc < 1) return;
    const Qwen4SlotDevPtrs& S = tbl[d_slot_ids[b]];
    if (!S.idx_raw[q] || !S.snap_idx) return;
    int cl = d_cache_len_slots[b];
    int base = cl > 0 ? ((cl - 1) & ~3) & kIdxRawMask : 0;
    const float* src = S.snap_idx + ((size_t)(acc - 1) * 10 + q) * 512;
    float* dst = S.idx_raw[q] + (size_t)base * 128;
    for (int i = (int)threadIdx.x; i < 512; i += 256) {
        dst[i] = src[i];
    }
}

static void capture_ms_block(Persist* p, int slot, int B, int K) {
    if (slot < 0 || p->tap_mode < 0) return;
    capture_spec_multi_k<<<dim3((K * kH + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(
        p->bblock, p->d_slot_table, p->d_slot_ids, slot, K);
}

static void capture_ms_mean4(Persist* p, const float* src, int slot, int B, int K) {
    if (slot < 0 || p->tap_mode < 0 || !src) return;
    mean4_spec_multi_k<<<dim3((K * kH + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(
        src, p->d_slot_table, p->d_slot_ids, slot, K);
}

static void step_multi_spec_device(
    Persist* p, const int* slot_ids, const int* pos_arr, int B, int K, int regime, int want_logits)
{
    (void)slot_ids;
    (void)pos_arr;
    int M = B * K;
    float* h_cur = p->bh;
    float* h_next = p->bH;
    repeat4_m_kernel<<<dim3((kH + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(p->bembed, h_cur, M);
    for (int li = 0; li < kLayers; li++) {
        Layer& L = p->layers[li];
        const float* src;
        if (li == 0 && !L.has_ple) {
            run_hc(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, M, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            src = h_cur;
        } else if (L.has_ple) {
            combine_4stream_m_kernel<<<dim3((kHC * kH + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                h_cur, p->bmoe, p->binj2, p->bh2, M);
            gemm_cs(p->ple_key, p->bple, p->ple_k, M);
            gemm_cs(p->ple_value, p->bple, p->ple_v, M);
            ple_gate_kernel<<<dim3(4, M), 256, 0, cudaStreamPerThread>>>(
                p->ple_k, p->ple_v, p->bh2, p->ple_nk, p->ple_nq, p->ple_nc, p->ple_gated, p->ple_normed);
            ple_conv_multi_kernel<<<dim3((kH4 + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(
                p->ple_normed, p->ple_conv_w, p->ple_cb, p->d_slot_table, p->d_slot_ids, K);
            ple_add_m_kernel<<<(M * kH4 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                p->bh2, p->ple_gated, p->ple_cb, h_cur, M * kH4);
            run_hc(p, h_cur, nullptr, nullptr, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, M, 0, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            src = h_cur;
        } else {
            run_hc(p, h_cur, p->bmoe, p->binj2, L.attn_norm, L.hc_attn, (const unsigned short*)L.attn_up.w,
                   p->bh2, p->bblock, p->binj, M, 1, 1, L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
            src = p->bh2;
        }
        if (p->tap_mode == 5) capture_ms_mean4(p, p->bh2, tap_slot_of(li), B, K);
        if (p->tap_mode == 4) capture_ms_mean4(p, p->bh2, tap_next_slot(li), B, K);
        if (p->tap_mode == 2) capture_ms_block(p, tap_slot_of(li), B, K);
        if (p->tap_mode == 1) capture_ms_block(p, tap_next_slot(li), B, K);
        if (!L.is_qsa) {
            int g = gdn_index(p, L);
            const float *qkv_p = p->bqkv, *z_p = p->bz, *a_p = p->ba, *b_p = p->bpb;
            if (L.gdn_qkvz.w) {
                gemm_cs(L.gdn_qkvz, p->bblock, p->bgdn_qkvz, M);
                if (M == 1) {
                    qkv_p = p->bgdn_qkvz;
                    z_p = p->bgdn_qkvz + 8192;
                } else {
                    split_gdn_qkvz_kernel<<<dim3((12288 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                        p->bgdn_qkvz, p->bqkv, p->bz, M);
                }
            } else {
                gemm_cs(L.qkv, p->bblock, p->bqkv, M);
                gemm_cs(L.z, p->bblock, p->bz, M);
            }
            if (L.gdn_ab.w) {
                gemm_cs(L.gdn_ab, p->bblock, p->bgdn_ab, M);
                if (M == 1) {
                    a_p = p->bgdn_ab;
                    b_p = p->bgdn_ab + 32;
                } else {
                    split_gdn_ab_kernel<<<dim3(1, M), 64, 0, cudaStreamPerThread>>>(p->bgdn_ab, p->ba, p->bpb, M);
                }
            } else {
                gemm_cs(L.a, p->bblock, p->ba, M);
                gemm_cs(L.b, p->bblock, p->bpb, M);
            }
            ck_launch(qwen4_launch_gdn_core_multi(
                p->d_slot_table, p->d_slot_ids, g, qkv_p, z_p, a_p, b_p,
                L.conv_w, L.A_log, L.dt_bias, L.gdn_norm, p->bncore, p->gdn_scratch_multi,
                B, K, p->ssm_bf16), "gdn-ms-spec");
            gemm_cs(L.out_proj, p->bncore, p->battn, M);
        } else {
            int q = qsa_index(p, L);
            const float* bq_p = p->bq;
            float* bk_p = p->bk;
            const float* bv_p = p->bv;
            if (L.qsa_qkv.w) {
                gemm_cs(L.qsa_qkv, p->bblock, p->bqsa_qkv, M);
                if (M == 1) {
                    bq_p = p->bqsa_qkv;
                    bk_p = p->bqsa_qkv + 8192;
                    bv_p = p->bqsa_qkv + 8704;
                } else {
                    split_qsa_qkv_kernel<<<dim3((9216 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                        p->bqsa_qkv, p->bq, p->bk, p->bv, M);
                }
            } else {
                gemm_cs(L.q, p->bblock, p->bq, M);
                gemm_cs(L.k, p->bblock, p->bk, M);
                gemm_cs(L.v, p->bblock, p->bv, M);
            }
            if (L.idx_qk.w) gemm_cs(L.idx_qk, p->bblock, p->bidx, M);
            qsa_split_m_kernel<<<dim3(16, M), 256, 0, cudaStreamPerThread>>>(bq_p, p->bqrope, p->bqgate, M);
            rms_rope_multi_kernel<<<dim3(16, K, B), 256, 0, cudaStreamPerThread>>>(
                p->bqrope, L.q_norm, p->rope, p->dpos_slots, 4096, K);
            rms_rope_multi_kernel<<<dim3(2, K, B), 256, 0, cudaStreamPerThread>>>(
                bk_p, L.k_norm, p->rope, p->dpos_slots, 512, K);
            cache_write_multi_kernel<<<dim3(2, K, B), 256, 0, cudaStreamPerThread>>>(
                bk_p, bv_p, p->d_slot_table, p->d_slot_ids, q, p->dpos_slots, K);
            if (L.idx_raw) {
                copy_idx_multi_kernel<<<dim3(K, B), 128, 0, cudaStreamPerThread>>>(
                    p->bidx, p->d_slot_table, p->d_slot_ids, q, p->dpos_slots, K);
                idx_compress_multi_kernel<<<dim3(K, B), 32, 0, cudaStreamPerThread>>>(
                    L.idx_kln, p->d_slot_table, p->d_slot_ids, q, p->dpos_slots, K);
                idx_snap_multi_kernel<<<dim3(2, K, B), 256, 0, cudaStreamPerThread>>>(
                    p->d_slot_table, p->d_slot_ids, q, p->dpos_slots, K);
            }
            if (regime == 0 || !L.idx_qk.w) {
                launch_qsa_flash_multi_gated_gqa8(
                    p->bqrope, p->bqgate, p->d_slot_table, p->d_slot_ids, q, p->dpos_slots, p->bahead, B, K, 0);
            } else {
                idx_q_multi_kernel<<<dim3(K, B), 128, 0, cudaStreamPerThread>>>(
                    p->bidx, L.idx_qln, p->idx_q, p->dpos_slots, K);
                ck_launch(qwen4_launch_qsa_score_topk_multi(
                    p->idx_q, p->d_slot_table, p->d_slot_ids, q,
                    p->idx_scores, p->idx_blocks, p->idx_exp, p->dpos_slots, B, K), "qsa-ms-multi");
                launch_qsa_flash_multi_gated_gqa8(
                    p->bqrope, p->bqgate, p->d_slot_table, p->d_slot_ids, q, p->dpos_slots, p->bahead, B, K, 1);
                qsa_sparse_multi_vec_kernel<<<dim3(16, K, B), 256, 0, cudaStreamPerThread>>>(
                    p->bqrope, p->bqgate, p->d_slot_table, p->d_slot_ids, q,
                    p->idx_exp, p->bahead, p->dpos_slots, K);
            }
            gemm_cs(L.o, p->bahead, p->battn, M);
        }
        run_hc(p, src, p->battn, p->binj, L.mlp_norm, L.hc_mlp, (const unsigned short*)L.mlp_up.w,
               h_next, p->bblock, p->binj2, M, 1, 1, L.hc_mlp_fp8, L.hc_mlp_s, L.mlp_up_fp8, L.mlp_up_s);
        if (p->tap_mode == 3) capture_ms_block(p, tap_slot_of(li), B, K);
        run_moe(p, L, M);
        std::swap(h_cur, h_next);
        if (p->tap_mode == 0) capture_ms_mean4(p, h_cur, tap_slot_of(li), B, K);
    }
    run_hc(p, h_cur, p->bmoe, p->binj2, p->final_norm, (const unsigned short*)p->final_down.w,
           (const unsigned short*)p->final_up.w, p->bh2, p->bsample, nullptr, M, 1, 0);
    if (want_logits == 0 && qwen4_lm_nvfp4_active() && M >= 1 && M <= 256 && qwen4_lm_nvfp4_argmax(p->bsample, p->btok, M) == 0) {
        return;
    }
    if (want_logits == 0 && qwen4_lm_a4_active() && M >= 1 && M <= 256 && qwen4_lm_a4_argmax(p->bsample, p->btok, M) == 0) {
    } else if (want_logits == 2 && qwen4_lm_a4_active() && M >= 1 && M <= 256 &&
               qwen4_lm_a4_topk128(p->bsample, p->btok, p->d_top_ids, p->d_top_vals, M) == 0) {
    } else if (want_logits == 2) {
        run_lm_head(p, p->bsample, p->blm, M);
        topk128_fp32_part_k<<<dim3(8, M), 256, 0, cudaStreamPerThread>>>(
            p->blm, p->lm_head.N, p->d_fp32_tk_ids, p->d_fp32_tk_vals);
        topk128_fp32_merge_k<<<M, 256, 0, cudaStreamPerThread>>>(
            p->d_fp32_tk_ids, p->d_fp32_tk_vals, p->btok, p->d_top_ids, p->d_top_vals);
    } else {
        run_lm_head(p, p->bsample, p->blm, M);
        argmax_m(p->blm, p->lm_head.N, p->btok, M);
    }
}

extern "C" {
float* dfa4_anchor_dev(void);
const int* dfa4_tok_dev(void);
int dfa4_draft_batch_dev_async(int B, const int* slot_ids, const int* pos_arr,
                               const int* anchor_ids, const float* emb_m);
}

__global__ void gather_anchor_embed_k(
    const uint16_t* __restrict__ embed_tbl,
    const int* __restrict__ tok_ids,
    float* __restrict__ out)
{
    int b = (int)blockIdx.x;
    int tk = tok_ids[b];
    if (tk < 0 || tk >= 248320) tk = 0;
    const uint16_t* src = embed_tbl + (size_t)tk * kH;
    float* dst = out + (size_t)b * kH;
    for (int i = (int)threadIdx.x; i < kH; i += (int)blockDim.x) {
        dst[i] = __uint_as_float((unsigned int)src[i] << 16);
    }
}

__global__ void gather_round_embed_ple_k(
    const uint16_t* __restrict__ embed_tbl,
    const unsigned char* const* __restrict__ ple_shards,
    const int64_t* __restrict__ mult3,
    const int64_t* __restrict__ sizes16,
    const int64_t* __restrict__ offs16,
    float ple_weight_scale,
    int ple_shard_size,
    int ple_eos,
    const int* __restrict__ anchor_ids,
    const int* __restrict__ draft_toks,
    const int* __restrict__ prev2_ids,
    int B,
    int K,
    int draft_stride,
    float* __restrict__ out_emb,
    float* __restrict__ out_ple)
{
    int m = (int)blockIdx.x;
    int b = m / K;
    int k = m - b * K;
    int by = (int)blockIdx.y;
    int tid = (int)threadIdx.x;

    int tk = (k == 0 || !draft_toks) ? anchor_ids[b] : draft_toks[b * draft_stride + (k - 1)];
    if (tk < 0 || tk >= 248320) tk = 0;

    if (by >= 16) {
        int base = (by - 16) * 256;
        const uint16_t* src = embed_tbl + (size_t)tk * kH + base;
        float* dst = out_emb + (size_t)m * kH + base;
        dst[tid] = __uint_as_float((unsigned int)src[tid] << 16);
        dst[tid + 128] = __uint_as_float((unsigned int)src[tid + 128] << 16);
        return;
    }

    __shared__ const unsigned char* s_row;
    if (tid == 0) {
        int h = by;
        int64_t p2, p1;
        if (k == 0 || !draft_toks) {
            p2 = (int64_t)prev2_ids[b * 2 + 0];
            p1 = (int64_t)prev2_ids[b * 2 + 1];
        } else if (k == 1) {
            p2 = (int64_t)prev2_ids[b * 2 + 1];
            p1 = (int64_t)anchor_ids[b];
        } else if (k == 2) {
            p2 = (int64_t)anchor_ids[b];
            p1 = (int64_t)draft_toks[b * draft_stride + 0];
        } else {
            p2 = (int64_t)draft_toks[b * draft_stride + (k - 3)];
            p1 = (int64_t)draft_toks[b * draft_stride + (k - 2)];
        }
        int ngram_order = (h >> 3) + 2;
        int64_t cand1 = p1;
        int64_t cand2 = (cand1 == (int64_t)ple_eos) ? (int64_t)ple_eos : p2;
        uint64_t uterm = (uint64_t)(int64_t)tk * (uint64_t)mult3[0];
        uterm ^= (uint64_t)cand1 * (uint64_t)mult3[1];
        if (ngram_order > 2) {
            uterm ^= (uint64_t)cand2 * (uint64_t)mult3[2];
        }
        int64_t term = (int64_t)uterm;
        int64_t sz = sizes16[h];
        int64_t off = offs16[h];
        int64_t rem = ((term % sz) + sz) % sz;
        int64_t gid = rem + off;
        int64_t shard_idx = gid / (int64_t)ple_shard_size;
        int64_t row = gid - shard_idx * (int64_t)ple_shard_size;
        s_row = ple_shards[shard_idx] + (size_t)row * 128;
    }
    __syncthreads();

    unsigned char raw = s_row[tid];
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)raw, __NV_E4M3);
    out_ple[(size_t)m * kH + by * 128 + tid] = __half2float(__half(hr)) * ple_weight_scale;
}

static void launch_multi_spec_core_ex(
    Persist* p, const int* slot_ids, const int* pos_arr, int B, int K, int regime,
    int* tokens_out, float* logits_out, int* top_ids_out, float* top_vals_out, int want_logits)
{
    int M = B * K;
    int use_graph = (qwen4_graph_on && !g_profile && (regime == 0 || regime == 1) && p->loop_depth <= 1) ? 1 : 0;
    if (!use_graph) {
        step_multi_spec_device(p, slot_ids, pos_arr, B, K, regime, want_logits);
    } else {
        int key = (B & 63) | (((K - 1) & 15) << 6) | (((p->tap_mode + 2) & 15) << 10) | ((regime & 1) << 14) | ((want_logits & 3) << 15);
        GSlot* s = ms_slot_for(key);
        if (!s || s->state == 3) {
            step_multi_spec_device(p, slot_ids, pos_arr, B, K, regime, want_logits);
        } else if (s->state == 0) {
            s->state = 1;
            step_multi_spec_device(p, slot_ids, pos_arr, B, K, regime, want_logits);
        } else if (s->state == 1 || s->state == 4) {
            const int retry_sk1 = (s->state == 4);
            CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
            cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
            if (be != cudaSuccess) {
                fprintf(stderr, "GRAPH_FALLBACK ms begin B=%d K=%d reg=%d %s\n", B, K, regime, cudaGetErrorString(be));
                cudaGetLastError();
                s->state = 3;
                step_multi_spec_device(p, slot_ids, pos_arr, B, K, regime, want_logits);
            } else {
                const int prev_sk1 = a4_get_force_sk1();
                if (retry_sk1) a4_set_force_sk1(1);
                step_multi_spec_device(p, slot_ids, pos_arr, B, K, regime, want_logits);
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (retry_sk1) a4_set_force_sk1(prev_sk1);
                if (ee != cudaSuccess || !g) {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    if (!retry_sk1) {
                        s->state = 4;
                    } else {
                        fprintf(stderr, "GRAPH_FALLBACK ms end B=%d K=%d reg=%d %s\n", B, K, regime, cudaGetErrorString(ee));
                        s->state = 3;
                    }
                    step_multi_spec_device(p, slot_ids, pos_arr, B, K, regime, want_logits);
                } else {
                    cudaError_t ie = cudaGraphInstantiate(&s->exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) {
                        cudaGetLastError();
                        if (!retry_sk1) {
                            s->state = 4;
                        } else {
                            fprintf(stderr, "GRAPH_FALLBACK ms inst B=%d K=%d reg=%d %s\n", B, K, regime, cudaGetErrorString(ie));
                            s->state = 3;
                        }
                        step_multi_spec_device(p, slot_ids, pos_arr, B, K, regime, want_logits);
                    } else {
                        s->state = 2;
                        fprintf(stderr, "GRAPH_CAPTURE ms B %d K %d reg %d wl %d\n", B, K, regime, want_logits);
                        CHECK_CUDA(cudaGraphLaunch(s->exec, cudaStreamPerThread));
                    }
                }
            }
        } else {
            CHECK_CUDA(cudaGraphLaunch(s->exec, cudaStreamPerThread));
        }
    }
    CHECK_CUDA(cudaMemcpyAsync(tokens_out, p->btok, (size_t)M * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (want_logits == 1 && logits_out) {
        CHECK_CUDA(cudaMemcpyAsync(logits_out, p->blm, (size_t)M * (size_t)p->lm_head.N * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    } else if (want_logits == 2 && top_ids_out && top_vals_out) {
        CHECK_CUDA(cudaMemcpyAsync(top_ids_out, p->d_top_ids, (size_t)M * 128 * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CHECK_CUDA(cudaMemcpyAsync(top_vals_out, p->d_top_vals, (size_t)M * 128 * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    CHECK_CUDA(cudaGetLastError());
}

static void launch_multi_spec_core(
    Persist* p, const int* slot_ids, const int* pos_arr, int B, int K, int regime,
    int* tokens_out, float* logits_out, int want_logits)
{
    launch_multi_spec_core_ex(p, slot_ids, pos_arr, B, K, regime, tokens_out, logits_out, nullptr, nullptr, want_logits);
}

extern "C" void qwen4_persist_step_multi_spec(
    Persist* p, const int* slot_ids, const float* embeds, const float* ples, const int* pos_arr,
    int B, int K, int* tokens_out, float* logits_out, int want_logits)
{
    if (!p || B < 1 || B > 32 || K < 1 || K > 16 || B * K > 256) {
        fprintf(stderr, "step_multi_spec invalid B=%d K=%d\n", B, K);
        exit(3);
    }
    int regime = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= p->max_batch || !p->slots[sid].allocated) {
            fprintf(stderr, "step_multi_spec invalid slot %d\n", sid);
            exit(3);
        }
        if (pos_arr[b] < 0 || pos_arr[b] + K > p->slots[sid].max_seq) {
            fprintf(stderr, "step_multi_spec pos %d K %d >= max_seq %d (slot %d)\n",
                    pos_arr[b], K, p->slots[sid].max_seq, sid);
            exit(3);
        }
        if (pos_arr[b] + K > 2048) regime = 1;
    }
    int M = B * K;
    CHECK_CUDA(cudaMemcpyAsync(p->bembed, embeds, (size_t)M * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->bple, ples, (size_t)M * kH * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_slot_ids, slot_ids, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->dpos_slots, pos_arr, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));

    launch_multi_spec_core(p, slot_ids, pos_arr, B, K, regime, tokens_out, logits_out, want_logits);
}
extern "C" int qwen4_verify_gpu_tables(
    Persist* p, const int* toks, const int* prev2_pairs, int n,
    const float* expected_emb, const float* expected_ple)
{
    int max_b = (p && p->max_batch > 32) ? p->max_batch : 32;
    if (!p || !p->gpu_tables_ready || n < 1 || n > max_b || !toks || !prev2_pairs || !expected_emb || !expected_ple) {
        return 1;
    }
    CHECK_CUDA(cudaMemcpyAsync(p->d_anchor_ids, toks, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_prev2_ids, prev2_pairs, (size_t)n * 2 * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    gather_round_embed_ple_k<<<dim3(n, 24), 128, 0, cudaStreamPerThread>>>(
        p->gpu_embed, p->d_ple_shards, p->d_ple_mult, p->d_ple_sizes, p->d_ple_offs,
        p->ple_weight_scale, p->ple_shard_size, p->ple_eos,
        p->d_anchor_ids, nullptr, p->d_prev2_ids,
        n, 1, 0, p->bembed, p->bple);
    std::vector<float> got_emb((size_t)n * kH);
    std::vector<float> got_ple((size_t)n * kH);
    CHECK_CUDA(cudaMemcpyAsync(got_emb.data(), p->bembed, (size_t)n * kH * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(got_ple.data(), p->bple, (size_t)n * kH * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    float max_abs_emb = 0.f;
    float max_abs_ple = 0.f;
    int shown = 0;
    size_t tot = (size_t)n * kH;
    for (size_t i = 0; i < tot; i++) {
        float a = got_emb[i], b = expected_emb[i];
        bool na = (a != a), nb = (b != b);
        float d = (na || nb) ? (na && nb ? 0.f : 1e9f) : fabsf(a - b);
        if (d > 0.f && shown < 5) {
            fprintf(stderr, "GPU_TABLE_MISMATCH emb %zu %zu %zu %.6e %.6e\n", i, i / kH, i % kH, a, b);
            shown++;
        }
        if (d > max_abs_emb) max_abs_emb = d;
        float pa = got_ple[i], pb = expected_ple[i];
        bool pna = (pa != pa), pnb = (pb != pb);
        float pd = (pna || pnb) ? (pna && pnb ? 0.f : 1e9f) : fabsf(pa - pb);
        if (pd > 0.f && shown < 5) {
            fprintf(stderr, "GPU_TABLE_MISMATCH ple %zu %zu %zu %.6e %.6e\n", i, i / kH, i % kH, pa, pb);
            shown++;
        }
        if (pd > max_abs_ple) max_abs_ple = pd;
    }
    fprintf(stderr, "GPU_TABLE_DIFF max_abs_emb %.6e max_abs_ple %.6e\n", max_abs_emb, max_abs_ple);
    return (max_abs_emb > 0.f || max_abs_ple > 0.f) ? 2 : 0;
}

static int dflash_batch_round_ex(
    Persist* p,
    const int* slot_ids,
    const int* pos_arr,
    const int* anchor_ids,
    const int* prev2_pairs,
    const float* emb_m,
    int B,
    int k_step,
    int* draft_toks_out,
    int* verify_toks_out,
    float* logits_out,
    int* top_ids_out,
    float* top_vals_out,
    int want_logits)
{
    if (!p || !p->gpu_tables_ready || B < 1 || B > 32 || !slot_ids || !pos_arr ||
        !anchor_ids || !prev2_pairs || !emb_m || !draft_toks_out || !verify_toks_out) {
        return 1;
    }
    int regime = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= p->max_batch || !p->slots[sid].allocated) {
            fprintf(stderr, "dflash_batch_round invalid slot %d\n", sid);
            return 2;
        }
        if (pos_arr[b] < 0 || pos_arr[b] + k_step > p->slots[sid].max_seq) {
            fprintf(stderr, "dflash_batch_round pos %d + %d > max_seq %d (slot %d)\n",
                    pos_arr[b], k_step, p->slots[sid].max_seq, sid);
            return 3;
        }
        if (pos_arr[b] + k_step > 2048) regime = 1;
    }
    float* d_anchor = dfa4_anchor_dev();
    const int* d_draft = dfa4_tok_dev();
    if (!d_anchor || !d_draft) return 4;

    int prep_rc = dfa4_draft_batch_prepare(B, slot_ids, pos_arr, anchor_ids, emb_m);
    if (prep_rc) return 10 + prep_rc;

    ensure_pinned_staging(p);
    int* pin_a = p->h_pin_h2d;
    int* pin_p2 = pin_a + 32;
    int* pin_sl = pin_p2 + 64;
    int* pin_po = pin_sl + 32;
    memcpy(pin_a, anchor_ids, (size_t)B * sizeof(int));
    memcpy(pin_p2, prev2_pairs, (size_t)B * 2 * sizeof(int));
    memcpy(pin_sl, slot_ids, (size_t)B * sizeof(int));
    memcpy(pin_po, pos_arr, (size_t)B * sizeof(int));
    CHECK_CUDA(cudaMemcpyAsync(p->d_anchor_ids, pin_a, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_prev2_ids, pin_p2, (size_t)B * 2 * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_slot_ids, pin_sl, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->dpos_slots, pin_po, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));

    ensure_df_timing_env();
    cudaEvent_t df_ev0 = nullptr, df_ev1 = nullptr, df_ev2 = nullptr;
    int df_timing_on = (g_df_timing && B == 1) ? 1 : 0;
    if (df_timing_on) {
        cudaEventCreate(&df_ev0); cudaEventCreate(&df_ev1); cudaEventCreate(&df_ev2);
    }
    auto run_round = [&]() -> int {
        if (df_timing_on) cudaEventRecord(df_ev0, cudaStreamPerThread);
        gather_anchor_embed_k<<<B, 256, 0, cudaStreamPerThread>>>(p->gpu_embed, p->d_anchor_ids, d_anchor);
        int rc = dfa4_draft_batch_kernels_k(B, k_step - 1);
        if (rc) return rc;
        gather_round_embed_ple_k<<<dim3(B * k_step, 24), 128, 0, cudaStreamPerThread>>>(
            p->gpu_embed, p->d_ple_shards, p->d_ple_mult, p->d_ple_sizes, p->d_ple_offs,
            p->ple_weight_scale, p->ple_shard_size, p->ple_eos,
            p->d_anchor_ids, d_draft, p->d_prev2_ids,
            B, k_step, 7, p->bembed, p->bple);
        if (df_timing_on) cudaEventRecord(df_ev1, cudaStreamPerThread);
        step_multi_spec_device(p, slot_ids, pos_arr, B, k_step, regime, want_logits);
        if (df_timing_on) cudaEventRecord(df_ev2, cudaStreamPerThread);
        return 0;
    };

    int use_graph = (qwen4_graph_on && !g_profile && !g_df_timing && (regime == 0 || regime == 1) && p->loop_depth <= 1) ? 1 : 0;
    if (!use_graph) {
        int rc = run_round();
        if (rc) return 20 + rc;
    } else {
        int key = (B & 63) | (((p->tap_mode + 2) & 15) << 6) | ((regime & 1) << 10) | ((want_logits & 3) << 11) | ((k_step & 31) << 13);
        GSlot* s = round_slot_for(key);
        if (!s || s->state == 3) {
            int rc = run_round();
            if (rc) return 20 + rc;
        } else if (s->state == 0) {
            s->state = 1;
            int rc = run_round();
            if (rc) return 20 + rc;
        } else if (s->state == 1 || s->state == 4) {
            const int retry_sk1 = (s->state == 4);
            CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
            cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
            if (be != cudaSuccess) {
                fprintf(stderr, "GRAPH_FALLBACK round begin B=%d reg=%d %s\n", B, regime, cudaGetErrorString(be));
                cudaGetLastError();
                s->state = 3;
                int rc = run_round();
                if (rc) return 20 + rc;
            } else {
                const int prev_sk1 = a4_get_force_sk1();
                if (retry_sk1) a4_set_force_sk1(1);
                int rc = run_round();
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (retry_sk1) a4_set_force_sk1(prev_sk1);
                if (rc || ee != cudaSuccess || !g) {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    if (!retry_sk1) {
                        s->state = 4;
                    } else {
                        fprintf(stderr, "GRAPH_FALLBACK round end B=%d reg=%d %s\n", B, regime, cudaGetErrorString(ee));
                        s->state = 3;
                    }
                    int rc2 = run_round();
                    if (rc2) return 20 + rc2;
                } else {
                    cudaError_t ie = cudaGraphInstantiate(&s->exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) {
                        cudaGetLastError();
                        if (!retry_sk1) {
                            s->state = 4;
                        } else {
                            fprintf(stderr, "GRAPH_FALLBACK round inst B=%d reg=%d %s\n", B, regime, cudaGetErrorString(ie));
                            s->state = 3;
                        }
                        int rc2 = run_round();
                        if (rc2) return 20 + rc2;
                    } else {
                        s->state = 2;
                        fprintf(stderr, "GRAPH_CAPTURE round B %d reg %d wl %d\n", B, regime, want_logits);
                        CHECK_CUDA(cudaGraphLaunch(s->exec, cudaStreamPerThread));
                    }
                }
            }
        } else {
            CHECK_CUDA(cudaGraphLaunch(s->exec, cudaStreamPerThread));
        }
    }

    CHECK_CUDA(cudaMemcpyAsync(p->h_pin_draft_out, d_draft, (size_t)B * 7 * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->h_pin_verify_out, p->btok, (size_t)(B * k_step) * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (want_logits == 1 && logits_out) {
        CHECK_CUDA(cudaMemcpyAsync(logits_out, p->blm, (size_t)(B * k_step) * (size_t)p->lm_head.N * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    } else if (want_logits == 2 && top_ids_out && top_vals_out) {
        CHECK_CUDA(cudaMemcpyAsync(p->h_pin_top_ids, p->d_top_ids, (size_t)(B * k_step) * 128 * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CHECK_CUDA(cudaMemcpyAsync(p->h_pin_top_vals, p->d_top_vals, (size_t)(B * k_step) * 128 * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    memcpy(draft_toks_out, p->h_pin_draft_out, (size_t)B * 7 * sizeof(int));
    memcpy(verify_toks_out, p->h_pin_verify_out, (size_t)(B * k_step) * sizeof(int));
    if (want_logits == 2 && top_ids_out && top_vals_out) {
        memcpy(top_ids_out, p->h_pin_top_ids, (size_t)(B * k_step) * 128 * sizeof(int));
        memcpy(top_vals_out, p->h_pin_top_vals, (size_t)(B * k_step) * 128 * sizeof(float));
    }
    if (df_timing_on) {
        cudaEventSynchronize(df_ev2);
        float draft_ms = 0.f, verify_ms = 0.f;
        cudaEventElapsedTime(&draft_ms, df_ev0, df_ev1);
        cudaEventElapsedTime(&verify_ms, df_ev1, df_ev2);
        printf("DF_TIMING B=%d k_step=%d draft=%.3fms verify=%.3fms\n", B, k_step, draft_ms, verify_ms);
        fflush(stdout);
        cudaEventDestroy(df_ev0); cudaEventDestroy(df_ev1); cudaEventDestroy(df_ev2);
    }
    CHECK_CUDA(cudaGetLastError());
    return 0;
}

extern "C" int qwen4_dflash_batch_round(
    Persist* p, const int* slot_ids, const int* pos_arr, const int* anchor_ids,
    const int* prev2_pairs, const float* emb_m, int B, int k_step,
    int* draft_toks_out, int* verify_toks_out, float* logits_out, int want_logits)
{
    return dflash_batch_round_ex(
        p, slot_ids, pos_arr, anchor_ids, prev2_pairs, emb_m, B, k_step,
        draft_toks_out, verify_toks_out, logits_out, nullptr, nullptr, want_logits);
}

extern "C" int qwen4_dflash_batch_round_topk(
    Persist* p, const int* slot_ids, const int* pos_arr, const int* anchor_ids,
    const int* prev2_pairs, const float* emb_m, int B, int k_step,
    int* draft_toks_out, int* verify_toks_out, int* top_ids_out, float* top_vals_out)
{
    return dflash_batch_round_ex(
        p, slot_ids, pos_arr, anchor_ids, prev2_pairs, emb_m, B, k_step,
        draft_toks_out, verify_toks_out, nullptr, top_ids_out, top_vals_out, 2);
}

extern "C" int qwen4_ngram_batch_verify(
    Persist* p, const int* slot_ids, const int* pos_arr, const int* anchor_ids,
    const int* draft_ids, const int* prev2_pairs, int B, int k_step,
    int* verify_toks_out, float* logits_out, int* top_ids_out, float* top_vals_out, int want_logits)
{
    if (!p || !p->gpu_tables_ready || B < 1 || B > 32 || k_step < 2 || k_step > 16 ||
        !slot_ids || !pos_arr || !anchor_ids || !draft_ids || !prev2_pairs || !verify_toks_out) {
        return 1;
    }
    int regime = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= p->max_batch || !p->slots[sid].allocated) return 2;
        if (pos_arr[b] < 0 || pos_arr[b] + k_step > p->slots[sid].max_seq) return 3;
        if (pos_arr[b] + k_step > 2048) regime = 1;
    }
    ensure_pinned_staging(p);
    int* pin_a = p->h_pin_h2d;
    int* pin_p2 = pin_a + 32;
    int* pin_sl = pin_p2 + 64;
    int* pin_po = pin_sl + 32;
    memcpy(pin_a, anchor_ids, (size_t)B * sizeof(int));
    memcpy(pin_p2, prev2_pairs, (size_t)B * 2 * sizeof(int));
    memcpy(pin_sl, slot_ids, (size_t)B * sizeof(int));
    memcpy(pin_po, pos_arr, (size_t)B * sizeof(int));
    int n_dr = k_step - 1;
    int* pin_dr = p->h_pin_prefill_toks;
    memcpy(pin_dr, draft_ids, (size_t)B * (size_t)n_dr * sizeof(int));
    CHECK_CUDA(cudaMemcpyAsync(p->d_anchor_ids, pin_a, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_prev2_ids, pin_p2, (size_t)B * 2 * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_slot_ids, pin_sl, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->dpos_slots, pin_po, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_prefill_toks, pin_dr, (size_t)B * (size_t)n_dr * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));

    gather_round_embed_ple_k<<<dim3(B * k_step, 24), 128, 0, cudaStreamPerThread>>>(
        p->gpu_embed, p->d_ple_shards, p->d_ple_mult, p->d_ple_sizes, p->d_ple_offs,
        p->ple_weight_scale, p->ple_shard_size, p->ple_eos,
        p->d_anchor_ids, p->d_prefill_toks, p->d_prev2_ids,
        B, k_step, n_dr, p->bembed, p->bple);

    launch_multi_spec_core_ex(p, slot_ids, pos_arr, B, k_step, regime, verify_toks_out, logits_out, top_ids_out, top_vals_out, want_logits);
    return 0;
}

static int step_multi_spec_gpu_ex(
    Persist* p, const int* slot_ids, const int* pos_arr, const int* tok_ids, const int* prev2_pairs,
    int B, int* tokens_out, float* logits_out, int* top_ids_out, float* top_vals_out, int want_logits)
{
    if (!p || !p->gpu_tables_ready || B < 1 || B > 32 || !slot_ids || !pos_arr ||
        !tok_ids || !prev2_pairs || !tokens_out) {
        return 1;
    }
    int regime = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= p->max_batch || !p->slots[sid].allocated) {
            fprintf(stderr, "step_multi_spec_gpu invalid slot %d\n", sid);
            return 2;
        }
        if (pos_arr[b] < 0 || pos_arr[b] + 1 > p->slots[sid].max_seq) {
            fprintf(stderr, "step_multi_spec_gpu pos %d >= max_seq %d (slot %d)\n",
                    pos_arr[b], p->slots[sid].max_seq, sid);
            return 3;
        }
        if (pos_arr[b] + 1 > 2048) regime = 1;
    }
    ensure_pinned_staging(p);
    int* pin_k1 = p->h_pin_h2d;
    int* pin_p2 = pin_k1 + 32;
    int* pin_sl = pin_p2 + 64;
    int* pin_po = pin_sl + 32;
    memcpy(pin_k1, tok_ids, (size_t)B * sizeof(int));
    memcpy(pin_p2, prev2_pairs, (size_t)B * 2 * sizeof(int));
    memcpy(pin_sl, slot_ids, (size_t)B * sizeof(int));
    memcpy(pin_po, pos_arr, (size_t)B * sizeof(int));
    CHECK_CUDA(cudaMemcpyAsync(p->d_k1_toks, pin_k1, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_prev2_ids, pin_p2, (size_t)B * 2 * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_slot_ids, pin_sl, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->dpos_slots, pin_po, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));

    gather_round_embed_ple_k<<<dim3(B, 24), 128, 0, cudaStreamPerThread>>>(
        p->gpu_embed, p->d_ple_shards, p->d_ple_mult, p->d_ple_sizes, p->d_ple_offs,
        p->ple_weight_scale, p->ple_shard_size, p->ple_eos,
        p->d_k1_toks, nullptr, p->d_prev2_ids,
        B, 1, 0, p->bembed, p->bple);

    launch_multi_spec_core_ex(p, slot_ids, pos_arr, B, 1, regime, tokens_out, logits_out, top_ids_out, top_vals_out, want_logits);
    return 0;
}

extern "C" int qwen4_persist_step_multi_spec_gpu(
    Persist* p, const int* slot_ids, const int* pos_arr, const int* tok_ids, const int* prev2_pairs,
    int B, int* tokens_out, float* logits_out, int want_logits)
{
    return step_multi_spec_gpu_ex(
        p, slot_ids, pos_arr, tok_ids, prev2_pairs, B, tokens_out, logits_out, nullptr, nullptr, want_logits);
}

extern "C" int qwen4_persist_step_multi_spec_gpu_topk(
    Persist* p, const int* slot_ids, const int* pos_arr, const int* tok_ids, const int* prev2_pairs,
    int B, int* tokens_out, int* top_ids_out, float* top_vals_out)
{
    return step_multi_spec_gpu_ex(
        p, slot_ids, pos_arr, tok_ids, prev2_pairs, B, tokens_out, nullptr, top_ids_out, top_vals_out, 2);
}


extern "C" void qwen4_commit_multi_spec(
    Persist* p, const int* slot_ids, const int* acc_arr, const int* cache_len_arr, int B, int K)
{
    if (!p || B < 1 || B > 32 || K < 1 || K > 16) return;
    ensure_pinned_staging(p);
    int* pin_sl = p->h_pin_h2d + 256;
    int* pin_ac = pin_sl + 32;
    int* pin_cl = pin_ac + 32;
    memcpy(pin_sl, slot_ids, (size_t)B * sizeof(int));
    memcpy(pin_ac, acc_arr, (size_t)B * sizeof(int));
    memcpy(pin_cl, cache_len_arr, (size_t)B * sizeof(int));
    CHECK_CUDA(cudaMemcpyAsync(p->d_slot_ids, pin_sl, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_acc_slots, pin_ac, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_cache_len_slots, pin_cl, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    ck_launch(qwen4_launch_gdn_replay_multi(
        p->d_slot_table, p->d_slot_ids, p->d_acc_slots,
        p->gdn_alog_ptrs, p->gdn_dt_ptrs, B, 30, p->ssm_bf16), "gdn-replay-multi");
    int need_restore = 0;
    for (int b = 0; b < B; b++) {
        if (acc_arr[b] < K) { need_restore = 1; break; }
    }
    if (need_restore) {
        restore_conv_multi_kernel<<<dim3(30, 8, B), 256, 0, cudaStreamPerThread>>>(
            p->d_slot_table, p->d_slot_ids, p->d_acc_slots, K);
        restore_ple_multi_kernel<<<dim3(8, B), 256, 0, cudaStreamPerThread>>>(
            p->d_slot_table, p->d_slot_ids, p->d_acc_slots, K);
        restore_idx_multi_kernel<<<dim3(10, B), 256, 0, cudaStreamPerThread>>>(
            p->d_slot_table, p->d_slot_ids, p->d_acc_slots, p->d_cache_len_slots, K);
    }
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        SlotState& S = p->slots[sid];
        int cl = cache_len_arr[b];
        for (int q = 0; q < 10; q++) {
            S.cache_len[q] = cl;
            S.idx_ncomp[q] = cl / 4;
        }
        if (sid == p->active_slot) {
            for (int i = 0; i < kLayers; i++) {
                if (p->layers[i].is_qsa) {
                    p->layers[i].cache_len = cl;
                    p->layers[i].idx_ncomp = cl / 4;
                }
            }
        }
    }
}

__global__ void gather_spec_taps_packed_k(
    const Qwen4SlotDevPtrs* tbl, const int* d_ext_slots, const int* d_ext_t,
    float* dst, int total_n, int m_pad)
{
    int row = (int)blockIdx.y;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (row >= m_pad || idx >= 5 * kH) return;
    if (row >= total_n) {
        dst[(size_t)row * (5 * kH) + idx] = 0.f;
        return;
    }
    int sid = d_ext_slots[row];
    int t = d_ext_t[row];
    int s = idx / kH;
    int d = idx - s * kH;
    dst[(size_t)row * (5 * kH) + idx] = tbl[sid].spec_tap[((size_t)s * 16 + t) * kH + d];
}

extern "C" int qwen4_commit_and_extend_multi_spec(
    Persist* p, const int* slot_ids, const int* pos_arr, const int* acc_arr, const int* cache_len_arr, int B, int K)
{
    if (!p || B < 1 || B > 32 || K < 1 || K > 16) return 1;
    qwen4_commit_multi_spec(p, slot_ids, acc_arr, cache_len_arr, B, K);
    int hs[256], hp[256], ht[256];
    int total_n = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        int acc = acc_arr[b];
        for (int t = 0; t < acc && total_n < 256; t++) {
            int pos = pos_arr[b] + t;
            if (pos < p->slots[sid].max_seq) {
                hs[total_n] = sid;
                hp[total_n] = pos;
                ht[total_n] = t;
                total_n++;
            }
        }
    }
    if (total_n == 0) return 0;
    float* dst = dfa4_ctx_dev();
    if (!dst) return 2;
    int m_pad = ((total_n - 1) / 16 + 1) * 16;
    int* pin_es = p->h_pin_h2d + 384;
    int* pin_et = pin_es + 256;
    memcpy(pin_es, hs, (size_t)total_n * sizeof(int));
    memcpy(pin_et, ht, (size_t)total_n * sizeof(int));
    CHECK_CUDA(cudaMemcpyAsync(p->d_ext_slots, pin_es, (size_t)total_n * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CHECK_CUDA(cudaMemcpyAsync(p->d_ext_t, pin_et, (size_t)total_n * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    gather_spec_taps_packed_k<<<dim3((5 * kH + 255) / 256, m_pad), 256, 0, cudaStreamPerThread>>>(
        p->d_slot_table, p->d_ext_slots, p->d_ext_t, dst, total_n, m_pad);
    return dfa4_extend_batch_dev(total_n, hs, hp);
}
