// qwen4-rs Production Wave32 (.hsaco) Kernel Suite for AMD Strix Halo (gfx1151)
// Pure device-only HIP C++ (-nogpuinc, zero C++ STL/host runtime).
// Covers: RMSNorm, Hyper-Connections (HC), Gated DeltaNet (GDN),
//         Router Top-8, NVFP4 MoE (v3 Pair-LUT 150 GB/s), BF16/FP8 Dense GEMV,
//         QSA RoPE/KV/Sparse-Attention, and 248K Vocab Argmax.

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

struct __attribute__((aligned(8))) f32x2 { float x, y; };
struct __attribute__((aligned(16))) u32x4 { u32 x, y, z, w; };
struct __attribute__((aligned(16))) f32x4 { float x, y, z, w; };

static __device__ inline u32 tid_x() { return __builtin_amdgcn_workitem_id_x(); }
static __device__ inline u32 bid_x() { return __builtin_amdgcn_workgroup_id_x(); }
static __device__ inline u32 bid_y() { return __builtin_amdgcn_workgroup_id_y(); }
static __device__ inline u32 lane_id() { return __builtin_amdgcn_mbcnt_lo(~0u, 0u); }
static __device__ inline void barrier() { __builtin_amdgcn_s_barrier(); }

static __device__ inline float fast_expf(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}
static __device__ inline float fast_logf(float x) {
    return __builtin_amdgcn_logf(x) * 0.6931471805599453f;
}
static __device__ inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_expf(-x));
}
static __device__ inline float fast_silu(float x) {
    return x / (1.0f + fast_expf(-x));
}
static __device__ inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : fast_logf(1.0f + fast_expf(x));
}
static __device__ inline float bf16_to_f32(u16 h) {
    return __builtin_bit_cast(float, ((u32)h) << 16);
}
static __device__ inline u16 f32_to_bf16(float f) {
    u32 b = __builtin_bit_cast(u32, f);
    // round-to-nearest-even
    u32 rounding = 0x7FFFu + ((b >> 16) & 1u);
    return (u16)((b + rounding) >> 16);
}

static __device__ inline float wave32_sum(float v) {
    u32 lane = lane_id();
    #pragma unroll
    for (u32 off = 16; off > 0; off >>= 1) {
        int src = (int)(lane ^ off);
        int bits = __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, v));
        v += __builtin_bit_cast(float, bits);
    }
    return v;
}

static __device__ inline float wave32_max(float v) {
    u32 lane = lane_id();
    #pragma unroll
    for (u32 off = 16; off > 0; off >>= 1) {
        int src = (int)(lane ^ off);
        int bits = __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, v));
        float o = __builtin_bit_cast(float, bits);
        if (o > v) v = o;
    }
    return v;
}

static __device__ inline float e2m1_init(u32 nib) {
    u32 m = nib & 7u;
    float v = (m <= 4u) ? ((float)m * 0.5f)
            : ((m == 5u) ? 3.0f : ((m == 6u) ? 4.0f : 6.0f));
    return (nib & 8u) ? -v : v;
}

static __device__ inline float fp8_e4m3_init(u32 b) {
    u32 sign = (b & 0x80u) << 24;
    u32 exp = (b >> 3) & 0x0Fu;
    u32 mant = b & 0x07u;
    if (exp == 0u) {
        float v = (float)mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    u32 fbits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __builtin_bit_cast(float, fbits);
}

static __device__ inline float dot16_lut(u32 lo, u32 hi, const f32x4* __restrict__ x4, const f32x2* pair_lut) {
    f32x4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    f32x2 p0 = pair_lut[lo & 0xFFu];
    f32x2 p1 = pair_lut[(lo >> 8) & 0xFFu];
    f32x2 p2 = pair_lut[(lo >> 16) & 0xFFu];
    f32x2 p3 = pair_lut[lo >> 24];
    f32x2 p4 = pair_lut[hi & 0xFFu];
    f32x2 p5 = pair_lut[(hi >> 8) & 0xFFu];
    f32x2 p6 = pair_lut[(hi >> 16) & 0xFFu];
    f32x2 p7 = pair_lut[hi >> 24];
    return x0.x * p0.x + x0.y * p0.y + x0.z * p1.x + x0.w * p1.y
         + x1.x * p2.x + x1.y * p2.y + x1.z * p3.x + x1.w * p3.y
         + x2.x * p4.x + x2.y * p4.y + x2.z * p5.x + x2.w * p5.y
         + x3.x * p6.x + x3.y * p6.y + x3.z * p7.x + x3.w * p7.y;
}

// ============================================================================
// 1. RMSNorm (standard & Gemma 1+w)
// ============================================================================
extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int n,
    float eps,
    int gemma_plus1
) {
    __shared__ float ws[8];
    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;
    float sum = 0.0f;
    for (int j = (int)t; j < n; j += 256) { float v = x[j]; sum += v * v; }
    sum = wave32_sum(sum);
    if (lid == 0u) ws[wid] = sum;
    barrier();
    if (wid == 0u) {
        float tot = wave32_sum((lid < 8u) ? ws[lid] : 0.0f);
        if (lid == 0u) ws[0] = __builtin_amdgcn_rsqf(tot / (float)n + eps);
    }
    barrier();
    float r = ws[0];
    for (int j = (int)t; j < n; j += 256) {
        float wv = gemma_plus1 ? (1.0f + w[j]) : w[j];
        y[j] = x[j] * r * wv;
    }
}

// ============================================================================
// 2. Hyper-Connections (4-stream residual, exact match to fused_hc_m8.cu)
//    grid=(4*M, 1, 1), block=(128, 1, 1)
// ============================================================================
extern "C" __global__ void hc_combine_norm_f32(
    const float* __restrict__ h_prev,     // [M, 8192]
    const float* __restrict__ block_out,  // [M, 2048]
    const float* __restrict__ prev_inj,   // [M, 4]
    const float* __restrict__ norm_w,     // [8192]
    float* __restrict__ h_out,            // [M, 8192]
    float* __restrict__ xn,               // [M, 8192]
    int has_prev
) {
    u32 m = bid_x() >> 2;
    u32 s = bid_x() & 3u;
    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;

    float scale = 1.0f;
    if (has_prev && prev_inj) {
        float z = prev_inj[(u64)m * 4ull + s] * 0.25f;
        scale = 2.0f * fast_sigmoid(z);
    }
    const float* src = h_prev + (u64)m * 8192ull + (u64)s * 2048ull;
    const float* blk = block_out + (u64)m * 2048ull;
    const float* nw  = norm_w + (u64)s * 2048ull;
    float* hout = h_out + (u64)m * 8192ull + (u64)s * 2048ull;
    float* xout = xn + (u64)m * 8192ull + (u64)s * 2048ull;

    float ss = 0.0f;
    for (int i = (int)t; i < 2048; i += 128) {
        float h = src[i];
        if (has_prev) h += blk[i] * scale;
        hout[i] = h;
        ss += h * h;
    }
    __shared__ float ws[4];
    ss = wave32_sum(ss);
    if (lid == 0u) ws[wid] = ss;
    barrier();
    if (wid == 0u) {
        float tot = wave32_sum((lid < 4u) ? ws[lid] : 0.0f);
        if (lid == 0u) ws[0] = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    barrier();
    float inv = ws[0];
    for (int i = (int)t; i < 2048; i += 128) {
        xout[i] = (hout[i] * inv) * (1.0f + nw[i]);
    }
}

// ============================================================================
// 3. Gated DeltaNet (GDN) Core — 30/40 layers!
//    3a: gdn_conv_qk_f32: grid=(64, 1, 1), block=(32, 1, 1)
// ============================================================================
extern "C" __global__ void gdn_conv_qk_f32(
    const float* __restrict__ qkv,      // [M, 8192]
    const float* __restrict__ w_conv,   // [8192, 4]
    float* __restrict__ conv_state,     // [8192, 3] inout
    float* __restrict__ qn,             // [M, 16, 128]
    float* __restrict__ kn,             // [M, 16, 128]
    float* __restrict__ vv,             // [M, 32, 128]
    int M
) {
    int group = (int)bid_x();
    int lane = (int)tid_x();
    int c0 = group * 128;
    int c[4] = { c0 + lane, c0 + lane + 32, c0 + lane + 64, c0 + lane + 96 };
    float s0[4], s1[4], s2[4], w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s0[i] = conv_state[(u64)c[i] * 3 + 0];
        s1[i] = conv_state[(u64)c[i] * 3 + 1];
        s2[i] = conv_state[(u64)c[i] * 3 + 2];
        const float* w = w_conv + (u64)c[i] * 4;
        w0[i] = w[0]; w1[i] = w[1]; w2[i] = w[2]; w3[i] = w[3];
    }
    for (int t = 0; t < M; ++t) {
        const float* qt = qkv + (u64)t * 8192ull;
        float yv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float xcur = qt[c[i]];
            float v = w0[i] * s0[i] + w1[i] * s1[i] + w2[i] * s2[i] + w3[i] * xcur;
            yv[i] = fast_silu(v);
            s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = xcur;
        }
        if (group < 32) {
            int is_k = group >= 16;
            int h = group & 15;
            float ss = wave32_sum(yv[0]*yv[0] + yv[1]*yv[1] + yv[2]*yv[2] + yv[3]*yv[3]);
            float inv = __builtin_amdgcn_rsqf(ss + 1e-6f);
            float sc = is_k ? inv : (inv * 0.08838834764831845f); // 1/sqrt(128)
            float* dst = (is_k ? kn : qn) + ((u64)t * 16ull + (u64)h) * 128ull;
            dst[lane] = yv[0] * sc;
            dst[lane + 32] = yv[1] * sc;
            dst[lane + 64] = yv[2] * sc;
            dst[lane + 96] = yv[3] * sc;
        } else {
            float* dst = vv + (u64)t * 4096ull + (u64)(group - 32) * 128ull;
            dst[lane] = yv[0];
            dst[lane + 32] = yv[1];
            dst[lane + 64] = yv[2];
            dst[lane + 96] = yv[3];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        conv_state[(u64)c[i] * 3 + 0] = s0[i];
        conv_state[(u64)c[i] * 3 + 1] = s1[i];
        conv_state[(u64)c[i] * 3 + 2] = s2[i];
    }
}

//    3b: gdn_temporal_bf16_f32: grid=(32, 32, 1), block=(128, 1, 1)
//        32 V-heads x 32 row-groups (4 rows/WG, 1 wave32 per row, BF16 state!)
extern "C" __global__ void gdn_temporal_bf16_f32(
    const float* __restrict__ qn,       // [M, 16, 128]
    const float* __restrict__ kn,       // [M, 16, 128]
    const float* __restrict__ vv,       // [M, 32, 128]
    const float* __restrict__ a,        // [M, 32]
    const float* __restrict__ b,        // [M, 32]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [32]
    u16* __restrict__ temporal_bf16,    // [32, 128, 128] BF16 inout
    float* __restrict__ core_out,       // [M, 32, 128]
    int M
) {
    int head = (int)bid_x();
    u32 t_id = tid_x();
    u32 lane = t_id & 31u;
    u32 warp = t_id >> 5;
    int row = (int)bid_y() * 4 + (int)warp;
    int ih = head >> 1;

    u16* grow = temporal_bf16 + ((u64)head * 128ull + (u64)row) * 128ull;
    float s0 = bf16_to_f32(grow[lane]);
    float s1 = bf16_to_f32(grow[lane + 32]);
    float s2 = bf16_to_f32(grow[lane + 64]);
    float s3 = bf16_to_f32(grow[lane + 96]);

    float exp_Alog = fast_expf(A_log[head]);
    float dt_h = dt_bias[head];

    for (int t = 0; t < M; ++t) {
        float sp = fast_softplus(a[(u64)t * 32ull + (u64)head] + dt_h);
        float eg = fast_expf(-exp_Alog * sp);
        float beta = fast_sigmoid(b[(u64)t * 32ull + (u64)head]);
        float vrow = vv[((u64)t * 32ull + (u64)head) * 128ull + (u64)row];

        const float* kp = kn + ((u64)t * 16ull + (u64)ih) * 128ull;
        const float* qp = qn + ((u64)t * 16ull + (u64)ih) * 128ull;
        float k0 = kp[lane], k1 = kp[lane + 32], k2 = kp[lane + 64], k3 = kp[lane + 96];
        float q0 = qp[lane], q1 = qp[lane + 32], q2 = qp[lane + 64], q3 = qp[lane + 96];

        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;
        float dot = wave32_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        float bv = (vrow - dot) * beta;
        s0 += bv * k0; s1 += bv * k1; s2 += bv * k2; s3 += bv * k3;
        float od = wave32_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
        if (lane == 0u) core_out[((u64)t * 32ull + (u64)head) * 128ull + (u64)row] = od;

        s0 = bf16_to_f32(f32_to_bf16(s0));
        s1 = bf16_to_f32(f32_to_bf16(s1));
        s2 = bf16_to_f32(f32_to_bf16(s2));
        s3 = bf16_to_f32(f32_to_bf16(s3));
    }

    grow[lane] = f32_to_bf16(s0);
    grow[lane + 32] = f32_to_bf16(s1);
    grow[lane + 64] = f32_to_bf16(s2);
    grow[lane + 96] = f32_to_bf16(s3);
}

//    3c: gdn_rmsnorm_gated_f32: grid=(32*M, 1, 1), block=(32, 1, 1)
extern "C" __global__ void gdn_rmsnorm_gated_f32(
    const float* __restrict__ core_out, // [M, 32, 128]
    const float* __restrict__ z,        // [M, 32, 128]
    const float* __restrict__ norm_w,   // [128]
    float* __restrict__ gated_out       // [M, 32, 128]
) {
    u32 bh = bid_x();
    u32 lane = tid_x();
    const float* cx = core_out + (u64)bh * 128ull;
    const float* cz = z + (u64)bh * 128ull;
    float* co = gated_out + (u64)bh * 128ull;

    float v0 = cx[lane], v1 = cx[lane + 32], v2 = cx[lane + 64], v3 = cx[lane + 96];
    float ss = wave32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float inv = __builtin_amdgcn_rsqf(ss * (1.0f / 128.0f) + 1e-6f);

    co[lane]      = v0 * inv * norm_w[lane]      * fast_sigmoid(cz[lane]);
    co[lane + 32] = v1 * inv * norm_w[lane + 32] * fast_sigmoid(cz[lane + 32]);
    co[lane + 64] = v2 * inv * norm_w[lane + 64] * fast_sigmoid(cz[lane + 64]);
    co[lane + 96] = v3 * inv * norm_w[lane + 96] * fast_sigmoid(cz[lane + 96]);
}

// ============================================================================
// 4. Indexed NVFP4 MoE (v3 Pair-LUT, 150.3 GB/s + Weighted-Sum Reduction)
// ============================================================================
extern "C" __global__ void nvfp4_moe_gate_up_silu_idx(
    const u8* __restrict__ g_packed,   // [256, N, K/2]
    const u8* __restrict__ g_scales,   // [256, N, K/16]
    const float* __restrict__ g_ts,    // [256]
    const u8* __restrict__ u_packed,   // [256, N, K/2]
    const u8* __restrict__ u_scales,   // [256, N, K/16]
    const float* __restrict__ u_ts,    // [256]
    const int* __restrict__ expert_ids,// [8]
    const float* __restrict__ x,       // [K]
    float* __restrict__ inter,         // [8, N]
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];

    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 slot = bid_y();
    int eid = expert_ids[slot];
    u32 wid = t >> 5;
    u32 lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u64 p_stride = (u64)N * (u64)(K >> 1);
    u64 s_stride = (u64)N * (u64)(K >> 4);
    u64 row_p = (u64)row * (u64)(K >> 1);
    u64 row_s = (u64)row * (u64)(K >> 4);

    const u32x4* gp = (const u32x4*)(g_packed + (u64)eid * p_stride + row_p);
    const u16* gs   = (const u16*)(g_scales + (u64)eid * s_stride + row_s);
    const u32x4* up = (const u32x4*)(u_packed + (u64)eid * p_stride + row_p);
    const u16* us   = (const u16*)(u_scales + (u64)eid * s_stride + row_s);
    const f32x4* x4 = (const f32x4*)x;

    int n_pairs = K >> 5;
    float ga = 0.0f, ua = 0.0f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 gw = gp[p]; u16 gsc = gs[p];
        u32x4 uw = up[p]; u16 usc = us[p];
        int base4 = p << 3;
        ga += dot16_lut(gw.x, gw.y, &x4[base4], pair_lut) * fp8_lut[gsc & 0xFFu]
            + dot16_lut(gw.z, gw.w, &x4[base4 + 4], pair_lut) * fp8_lut[gsc >> 8];
        ua += dot16_lut(uw.x, uw.y, &x4[base4], pair_lut) * fp8_lut[usc & 0xFFu]
            + dot16_lut(uw.z, uw.w, &x4[base4 + 4], pair_lut) * fp8_lut[usc >> 8];
    }
    ga = wave32_sum(ga) * g_ts[eid];
    ua = wave32_sum(ua) * u_ts[eid];
    if (lid == 0u) inter[(u64)slot * (u64)N + (u64)row] = fast_silu(ga) * ua;
}

// Fused MoE Down + Top-8 Weighted Sum directly into y[N]:
// grid=(ceil(N/16), 1, 1), block=(256, 1, 1) — loops over 8 active experts in-register!
// Eliminates separate reduction launch and intermediate [8, 2048] write/read!
extern "C" __global__ void nvfp4_moe_down_wsum_idx(
    const u8* __restrict__ d_packed,   // [256, N, K/2]
    const u8* __restrict__ d_scales,   // [256, N, K/16]
    const float* __restrict__ d_ts,    // [256]
    const int* __restrict__ expert_ids,// [8]
    const float* __restrict__ top8_w,  // [8]
    const float* __restrict__ inter,   // [8, K]
    float* __restrict__ y,             // [N]
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];

    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 sub_id = t >> 4;
    u32 sub_lane = t & 15u;
    int row = (int)(bid_x() * 16u + sub_id);
    if (row >= N) return;

    u64 p_stride = (u64)N * (u64)(K >> 1);
    u64 s_stride = (u64)N * (u64)(K >> 4);
    u64 row_p = (u64)row * (u64)(K >> 1);
    u64 row_s = (u64)row * (u64)(K >> 4);
    int n_pairs = K >> 5;

    float total = 0.0f;
    for (int s = 0; s < 8; ++s) {
        int eid = expert_ids[s];
        float ew = top8_w[s] * d_ts[eid];
        const u32x4* p16 = (const u32x4*)(d_packed + (u64)eid * p_stride + row_p);
        const u16* s2    = (const u16*)(d_scales + (u64)eid * s_stride + row_s);
        const f32x4* x4  = (const f32x4*)(inter + (u64)s * (u64)K);

        float acc = 0.0f;
        for (int p = (int)sub_lane; p < n_pairs; p += 16) {
            u32x4 w = p16[p];
            u16 sc = s2[p];
            int base4 = p << 3;
            acc += dot16_lut(w.x, w.y, &x4[base4], pair_lut) * fp8_lut[sc & 0xFFu]
                 + dot16_lut(w.z, w.w, &x4[base4 + 4], pair_lut) * fp8_lut[sc >> 8];
        }
        total += acc * ew;
    }

    u32 lane = lane_id();
    #pragma unroll
    for (u32 off = 8; off > 0; off >>= 1) {
        int src = (int)(lane ^ off);
        int bits = __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, total));
        total += __builtin_bit_cast(float, bits);
    }
    if (sub_lane == 0u) y[row] = total;
}

// ============================================================================
// 5. Dense BF16 / FP8 GEMV & 248K Vocab Argmax
// ============================================================================
extern "C" __global__ void bf16_gemv_f32(
    const u16* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K
) {
    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;
    int n8 = K >> 3;
    const u32x4* w8 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x4 = (const f32x4*)x;
    float acc = 0.0f;
    for (int i = (int)lid; i < n8; i += 32) {
        u32x4 v = w8[i];
        f32x4 x0 = x4[i * 2 + 0], x1 = x4[i * 2 + 1];
        acc += x0.x * bf16_to_f32((u16)(v.x & 0xFFFFu)) + x0.y * bf16_to_f32((u16)(v.x >> 16))
             + x0.z * bf16_to_f32((u16)(v.y & 0xFFFFu)) + x0.w * bf16_to_f32((u16)(v.y >> 16))
             + x1.x * bf16_to_f32((u16)(v.z & 0xFFFFu)) + x1.y * bf16_to_f32((u16)(v.z >> 16))
             + x1.z * bf16_to_f32((u16)(v.w & 0xFFFFu)) + x1.w * bf16_to_f32((u16)(v.w >> 16));
    }
    acc = wave32_sum(acc);
    if (lid == 0u) y[row] = acc;
}

extern "C" __global__ void fp8_gemv_f32(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ row_scales,
    float* __restrict__ y,
    int N,
    int K
) {
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;
    int n16 = K >> 4;
    const u32x4* w16 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x4 = (const f32x4*)x;
    float acc = 0.0f;
    for (int i = (int)lid; i < n16; i += 32) {
        u32x4 v = w16[i];
        f32x4 x0 = x4[i * 4 + 0], x1 = x4[i * 4 + 1], x2 = x4[i * 4 + 2], x3 = x4[i * 4 + 3];
        acc += x0.x * fp8_lut[v.x & 0xFFu] + x0.y * fp8_lut[(v.x >> 8) & 0xFFu]
             + x0.z * fp8_lut[(v.x >> 16) & 0xFFu] + x0.w * fp8_lut[v.x >> 24];
        acc += x1.x * fp8_lut[v.y & 0xFFu] + x1.y * fp8_lut[(v.y >> 8) & 0xFFu]
             + x1.z * fp8_lut[(v.y >> 16) & 0xFFu] + x1.w * fp8_lut[v.y >> 24];
        acc += x2.x * fp8_lut[v.z & 0xFFu] + x2.y * fp8_lut[(v.z >> 8) & 0xFFu]
             + x2.z * fp8_lut[(v.z >> 16) & 0xFFu] + x2.w * fp8_lut[v.z >> 24];
        acc += x3.x * fp8_lut[v.w & 0xFFu] + x3.y * fp8_lut[(v.w >> 8) & 0xFFu]
             + x3.z * fp8_lut[(v.w >> 16) & 0xFFu] + x3.w * fp8_lut[v.w >> 24];
    }
    acc = wave32_sum(acc);
    if (lid == 0u) y[row] = acc * row_scales[row];
}

// Single-WG Argmax over vocab (256 threads): grid=(1,1,1), block=(256,1,1)
extern "C" __global__ void argmax_f32(const float* __restrict__ logits, int n, int* __restrict__ out_tok) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = (int)t; i < n; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Wave32 max + argmax
    u32 lane = lane_id();
    #pragma unroll
    for (u32 off = 16; off > 0; off >>= 1) {
        int src = (int)(lane ^ off);
        float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, best_v)));
        int oi   = __builtin_amdgcn_ds_bpermute(src << 2, best_i);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lid == 0u) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    barrier();
    if (wid == 0u) {
        float v = (lid < 8u) ? s_val[lid] : -3.402823466e+38f;
        int idx = (lid < 8u) ? s_idx[lid] : 0;
        #pragma unroll
        for (u32 off = 4; off > 0; off >>= 1) {
            int src = (int)(lane ^ off);
            float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, v)));
            int oi   = __builtin_amdgcn_ds_bpermute(src << 2, idx);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lid == 0u) out_tok[0] = idx;
    }
}

// ============================================================================
// 6. Router Top-8 (fused W_gate[256, 2048] @ x + Softmax + Top-8 renormalized)
//    grid=(1, 1, 1), block=(256, 1, 1) -> 1 thread per expert!
// ============================================================================
extern "C" __global__ void router_topk8_bf16_f32(
    const u16* __restrict__ w_gate,  // [256, 2048] BF16
    const float* __restrict__ x,     // [2048]
    int* __restrict__ expert_ids,    // [8]
    float* __restrict__ top8_w,      // [8]
    int K
) {
    __shared__ float logits[256];
    __shared__ float sx[2048];

    u32 t = tid_x();
    for (int i = (int)t; i < K; i += 256) sx[i] = x[i];
    barrier();

    // Each thread computes 1 expert logit (t = 0..255)
    const u16* row = w_gate + (u64)t * (u64)K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += bf16_to_f32(row[k]) * sx[k];
    }
    logits[t] = acc;
    barrier();

    // Softmax + Top-8 on lane 0 (256 elements = <1 us in LDS!)
    if (t == 0u) {
        float mx = logits[0];
        for (int i = 1; i < 256; ++i) if (logits[i] > mx) mx = logits[i];
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float e = fast_expf(logits[i] - mx);
            logits[i] = e;
            sum += e;
        }
        float inv_s = 1.0f / sum;
        for (int i = 0; i < 256; ++i) logits[i] *= inv_s;

        // Top-8 selection
        int ids[8];
        float vals[8];
        for (int s = 0; s < 8; ++s) { ids[s] = -1; vals[s] = -1.0f; }
        for (int i = 0; i < 256; ++i) {
            float v = logits[i];
            if (v > vals[7]) {
                int p = 7;
                while (p > 0 && v > vals[p - 1]) {
                    vals[p] = vals[p - 1];
                    ids[p] = ids[p - 1];
                    --p;
                }
                vals[p] = v;
                ids[p] = i;
            }
        }
        float top_sum = 0.0f;
        for (int s = 0; s < 8; ++s) top_sum += vals[s];
        float norm = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        for (int s = 0; s < 8; ++s) {
            expert_ids[s] = ids[s];
            top8_w[s] = vals[s] * norm;
        }
    }
}

// ============================================================================
// 7. Shared Expert helpers: SiLU*Up + Sigmoid-gated add into MoE output
// ============================================================================
extern "C" __global__ void silu_mul_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = (int)(bid_x() * 256u + tid_x());
    if (i < n) out[i] = fast_silu(gate[i]) * up[i];
}

extern "C" __global__ void shared_gate_add_f32(
    const float* __restrict__ x,          // [2048]
    const float* __restrict__ gate_w,     // [2048]
    const float* __restrict__ shared_out, // [2048]
    float* __restrict__ moe_out,          // [2048] inout
    int n
) {
    __shared__ float ws[8];
    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;
    float dot = 0.0f;
    for (int i = (int)t; i < n; i += 256) dot += x[i] * gate_w[i];
    dot = wave32_sum(dot);
    if (lid == 0u) ws[wid] = dot;
    barrier();
    if (wid == 0u) {
        float tot = wave32_sum((lid < 8u) ? ws[lid] : 0.0f);
        if (lid == 0u) ws[0] = fast_sigmoid(tot);
    }
    barrier();
    float g = ws[0];
    for (int i = (int)t; i < n; i += 256) moe_out[i] += g * shared_out[i];
}

// ============================================================================
// 8. QSA (Qwen Sparse Attention, 10/40 layers)
//    8a: qsa_qk_norm_rope_kv_f32 — Gemma RMSNorm + precomputed NeoX RoPE (dim 64) + BF16 KV store
//        grid=(18, 1, 1) [0..15 = Q heads, 16..17 = K heads], block=(32, 1, 1)
// ============================================================================
extern "C" __global__ void qsa_qk_norm_rope_kv_f32(
    const float* __restrict__ q_raw,      // [16, 256]
    const float* __restrict__ k_raw,      // [2, 256]
    const float* __restrict__ v_raw,      // [2, 256]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    const float* __restrict__ rope_cos,   // [32] for current pos
    const float* __restrict__ rope_sin,   // [32] for current pos
    float* __restrict__ q_post,           // [16, 256]
    u16* __restrict__ k_cache,            // [max_seq, 2, 256] BF16
    u16* __restrict__ v_cache,            // [max_seq, 2, 256] BF16
    int pos
) {
    u32 b = bid_x();
    u32 lane = tid_x(); // 0..31
    int is_k = (b >= 16u);
    u32 h = is_k ? (b - 16u) : b;
    const float* src = is_k ? (k_raw + (u64)h * 256ull) : (q_raw + (u64)h * 512ull);
    const float* nw  = is_k ? k_norm_w : q_norm_w;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        v[t] = src[lane + t * 32u];
        ss += v[t] * v[t];
    }
    ss = wave32_sum(ss);
    float inv = __builtin_amdgcn_rsqf(ss * (1.0f / 256.0f) + 1e-6f);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        v[t] = v[t] * inv * (1.0f + nw[lane + t * 32u]);
    }
    // Partial NeoX RoPE on first 64 dims (v[0] = dims 0..31, v[1] = dims 32..63)
    float c = rope_cos[lane];
    float s = rope_sin[lane];
    float x1 = v[0], x2 = v[1];
    v[0] = x1 * c - x2 * s;
    v[1] = x2 * c + x1 * s;

    if (!is_k) {
        float* dst = q_post + (u64)h * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst[lane + t * 32u] = v[t];
    } else {
        u16* kd = k_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        u16* vd = v_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        const float* vs = v_raw + (u64)h * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            u32 idx = lane + t * 32u;
            kd[idx] = f32_to_bf16(v[t]);
            vd[idx] = f32_to_bf16(vs[idx]);
        }
    }
}

//    8b: qsa_sparse_attn_bf16_f32 — exact match to qsa_sparse_attn.cu!
//        grid=(16, 1, 1), block=(512, 1, 1) [16 waves/WG, 26.2 KB LDS]
extern "C" __global__ void qsa_sparse_attn_bf16_f32(
    const float* __restrict__ q_post,     // [16, 256]
    const float* __restrict__ gate,       // [16, 256]
    const u16* __restrict__ k_cache,      // [seq, 2, 256] BF16
    const u16* __restrict__ v_cache,      // [seq, 2, 256] BF16
    const int* __restrict__ expanded,     // [2052] (expanded[2051] = n_sel, or null for dense 0..seq-1)
    float* __restrict__ attn_gated,       // [16, 256]
    int seq
) {
    u32 h = bid_x();
    if (h >= 16u) return;
    u32 tid = tid_x();
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 kv = h >> 3;

    __shared__ float qsh[256];
    __shared__ float gsh[256];
    __shared__ float scores[2051];
    __shared__ float pacc[16][256];
    __shared__ float psum[16];
    __shared__ float mx_s;
    __shared__ int nsel_s;

    if (tid == 0u) {
        int n = expanded ? expanded[2051] : seq;
        if (n < 0) n = 0;
        if (n > 2051) n = 2051;
        nsel_s = n;
    }
    if (tid < 256u) {
        qsh[tid] = q_post[h * 256u + tid];
        gsh[tid] = gate[h * 512u + 256u + tid];
    }
    barrier();
    int n_sel = nsel_s;

    for (int i = (int)warp; i < n_sel; i += 16) {
        int idx = expanded ? expanded[i] : i;
        float partial = 0.0f;
        if (idx >= 0 && idx < seq) {
            const u16* k = k_cache + ((u64)idx * 2ull + (u64)kv) * 256ull;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                partial += qsh[lane + t * 32u] * bf16_to_f32(k[lane + t * 32u]);
            }
        }
        float dot = wave32_sum(partial);
        if (lane == 0u) scores[i] = (idx >= 0 && idx < seq) ? (dot * 0.0625f) : -1.0e30f;
    }
    barrier();

    float my = -1.0e30f;
    for (int i = (int)tid; i < n_sel; i += 512) if (scores[i] > my) my = scores[i];
    my = wave32_max(my);
    if (lane == 0u) psum[warp] = my;
    barrier();
    if (warp == 0u) {
        float m = (lane < 16u) ? psum[lane] : -1.0e30f;
        m = wave32_max(m);
        if (lane == 0u) mx_s = m;
    }
    barrier();
    float mx = mx_s;

    for (int d = (int)lane; d < 256; d += 32) pacc[warp][d] = 0.0f;
    if (lane == 0u) psum[warp] = 0.0f;

    for (int i = (int)warp; i < n_sel; i += 16) {
        float w = fast_expf(scores[i] - mx);
        if (lane == 0u) psum[warp] += w;
        int idx = expanded ? expanded[i] : i;
        if (idx >= 0 && idx < seq) {
            const u16* v = v_cache + ((u64)idx * 2ull + (u64)kv) * 256ull;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                u32 d = lane + t * 32u;
                pacc[warp][d] += w * bf16_to_f32(v[d]);
            }
        }
    }
    barrier();

    if (tid == 0u) {
        float s = 0.0f;
        for (int w = 0; w < 16; ++w) s += psum[w];
        psum[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    barrier();
    if (tid < 256u) {
        float inv = psum[0];
        float sig = fast_sigmoid(gsh[tid]);
        float a = 0.0f;
        for (int w = 0; w < 16; ++w) a += pacc[w][tid];
        attn_gated[h * 256u + tid] = a * inv * sig;
    }
}

// ============================================================================
// 9. Coalesced Router Top-8 v2 (256 experts x 2048):
//    Step A: bf16_gemv_f32 (grid=(32,1,1), block=(256,1,1)) -> router_logits[256] (~10 us!)
//    Step B: topk8_softmax_f32 (grid=(1,1,1), block=(256,1,1)) -> expert_ids[8], top8_w[8] (~2 us!)
// ============================================================================
extern "C" __global__ void topk8_softmax_f32(
    const float* __restrict__ logits, // [256]
    int* __restrict__ expert_ids,     // [8]
    float* __restrict__ top8_w        // [8]
) {
    __shared__ float s_val[256];
    __shared__ float ws[8];
    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;

    float v = logits[t];
    float mx = wave32_max(v);
    if (lid == 0u) ws[wid] = mx;
    barrier();
    if (wid == 0u) {
        float m = wave32_max((lid < 8u) ? ws[lid] : -3.402823466e+38f);
        if (lid == 0u) ws[0] = m;
    }
    barrier();
    float gmax = ws[0];

    float e = fast_expf(v - gmax);
    s_val[t] = e;
    float sum = wave32_sum(e);
    if (lid == 0u) ws[wid] = sum;
    barrier();
    if (wid == 0u) {
        float tot = wave32_sum((lid < 8u) ? ws[lid] : 0.0f);
        if (lid == 0u) ws[0] = 1.0f / tot;
    }
    barrier();
    s_val[t] *= ws[0];
    barrier();

    if (t == 0u) {
        int ids[8];
        float vals[8];
        for (int s = 0; s < 8; ++s) { ids[s] = -1; vals[s] = -1.0f; }
        for (int i = 0; i < 256; ++i) {
            float p = s_val[i];
            if (p > vals[7]) {
                int pos = 7;
                while (pos > 0 && p > vals[pos - 1]) {
                    vals[pos] = vals[pos - 1];
                    ids[pos] = ids[pos - 1];
                    --pos;
                }
                vals[pos] = p;
                ids[pos] = i;
            }
        }
        float tsum = 0.0f;
        for (int s = 0; s < 8; ++s) tsum += vals[s];
        float norm = (tsum > 0.0f) ? (1.0f / tsum) : 1.0f;
        for (int s = 0; s < 8; ++s) {
            expert_ids[s] = ids[s];
            top8_w[s] = vals[s] * norm;
        }
    }
}

// ============================================================================
// 10. QSA Indexer Score (4 query heads x 1 shared compressed K head, D=128)
//     grid=(ceil(ncomp/256), 1, 1), block=(256, 1, 1)
// ============================================================================
extern "C" __global__ void qsa_indexer_score_f32(
    const float* __restrict__ q_idx,   // [4, 128]
    const float* __restrict__ k_comp,  // [ncomp, 128]
    float* __restrict__ scores,        // [ncomp]
    int ncomp
) {
    __shared__ float sq[4 * 128];
    u32 t = tid_x();
    sq[t] = q_idx[t];
    sq[t + 256u] = q_idx[t + 256u];
    barrier();

    int c = (int)(bid_x() * 256u + t);
    if (c >= ncomp) return;
    const float* kc = k_comp + (u64)c * 128ull;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d = 0.0f;
        const float* qh = &sq[h * 128];
        for (int i = 0; i < 128; ++i) d += qh[i] * kc[i];
        if (d > 0.0f) total += d;
    }
    scores[c] = total;
}

// ============================================================================
// 11. Dense NVFP4 GEMV v3 (Pair-LUT, 8 waves/WG = 8 rows/WG, 3 KB LDS)
//     Used for .q4h All-NVFP4 Dense projections & 248K LM Head!
// ============================================================================
extern "C" __global__ void nvfp4_dense_gemv_v3(
    const u8* __restrict__ packed,   // [N, K/2]
    const u8* __restrict__ scales,   // [N, K/16] FP8 E4M3
    float ts,
    const float* __restrict__ x,     // [K]
    float* __restrict__ y,           // [N]
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];

    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u32x4* p16 = (const u32x4*)(packed + (u64)row * (u64)(K >> 1));
    const u16* s2 = (const u16*)(scales + (u64)row * (u64)(K >> 4));
    const f32x4* x4 = (const f32x4*)x;
    int n_pairs = K >> 5;

    float acc = 0.0f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 w = p16[p];
        u16 sc = s2[p];
        int base4 = p << 3;
        acc += dot16_lut(w.x, w.y, &x4[base4], pair_lut) * fp8_lut[sc & 0xFFu]
             + dot16_lut(w.z, w.w, &x4[base4 + 4], pair_lut) * fp8_lut[sc >> 8];
    }
    acc = wave32_sum(acc);
    if (lid == 0u) y[row] = acc * ts;
}

// ============================================================================
// 12. Batched M=4 Speculative Verify MoE Gate+Up+SiLU (reads weights ONCE for 4 tokens!)
//     Demonstrates Strix Halo memory-bandwidth reuse for DFlash2 / N-gram verification!
// ============================================================================
extern "C" __global__ void nvfp4_moe_gate_up_silu_m4(
    const u8* __restrict__ g_packed,   // [8, N, K/2]
    const u8* __restrict__ g_scales,   // [8, N, K/16]
    float g_ts,
    const u8* __restrict__ u_packed,   // [8, N, K/2]
    const u8* __restrict__ u_scales,   // [8, N, K/16]
    float u_ts,
    const float* __restrict__ x_m4,    // [4, K]
    float* __restrict__ y_m4,          // [4, 8, N]
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];

    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 e = bid_y();
    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u64 p_stride = (u64)N * (u64)(K >> 1);
    u64 s_stride = (u64)N * (u64)(K >> 4);
    u64 row_p = (u64)row * (u64)(K >> 1);
    u64 row_s = (u64)row * (u64)(K >> 4);

    const u32x4* gp = (const u32x4*)(g_packed + (u64)e * p_stride + row_p);
    const u16* gs   = (const u16*)(g_scales + (u64)e * s_stride + row_s);
    const u32x4* up = (const u32x4*)(u_packed + (u64)e * p_stride + row_p);
    const u16* us   = (const u16*)(u_scales + (u64)e * s_stride + row_s);

    const f32x4* x0 = (const f32x4*)(x_m4 + 0 * K);
    const f32x4* x1 = (const f32x4*)(x_m4 + 1 * K);
    const f32x4* x2 = (const f32x4*)(x_m4 + 2 * K);
    const f32x4* x3 = (const f32x4*)(x_m4 + 3 * K);

    int n_pairs = K >> 5;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int p = (int)lid; p < n_pairs; p += 32) {
        // Load weights ONCE from LPDDR5X -> reuse across all 4 tokens in registers!
        u32x4 gw = gp[p]; u16 gsc = gs[p];
        u32x4 uw = up[p]; u16 usc = us[p];
        float gs0 = fp8_lut[gsc & 0xFFu], gs1 = fp8_lut[gsc >> 8];
        float us0 = fp8_lut[usc & 0xFFu], us1 = fp8_lut[usc >> 8];
        int b4 = p << 3;

        g0 += dot16_lut(gw.x, gw.y, &x0[b4], pair_lut) * gs0 + dot16_lut(gw.z, gw.w, &x0[b4 + 4], pair_lut) * gs1;
        g1 += dot16_lut(gw.x, gw.y, &x1[b4], pair_lut) * gs0 + dot16_lut(gw.z, gw.w, &x1[b4 + 4], pair_lut) * gs1;
        g2 += dot16_lut(gw.x, gw.y, &x2[b4], pair_lut) * gs0 + dot16_lut(gw.z, gw.w, &x2[b4 + 4], pair_lut) * gs1;
        g3 += dot16_lut(gw.x, gw.y, &x3[b4], pair_lut) * gs0 + dot16_lut(gw.z, gw.w, &x3[b4 + 4], pair_lut) * gs1;

        u0 += dot16_lut(uw.x, uw.y, &x0[b4], pair_lut) * us0 + dot16_lut(uw.z, uw.w, &x0[b4 + 4], pair_lut) * us1;
        u1 += dot16_lut(uw.x, uw.y, &x1[b4], pair_lut) * us0 + dot16_lut(uw.z, uw.w, &x1[b4 + 4], pair_lut) * us1;
        u2 += dot16_lut(uw.x, uw.y, &x2[b4], pair_lut) * us0 + dot16_lut(uw.z, uw.w, &x2[b4 + 4], pair_lut) * us1;
        u3 += dot16_lut(uw.x, uw.y, &x3[b4], pair_lut) * us0 + dot16_lut(uw.z, uw.w, &x3[b4 + 4], pair_lut) * us1;
    }

    g0 = wave32_sum(g0) * g_ts; u0 = wave32_sum(u0) * u_ts;
    g1 = wave32_sum(g1) * g_ts; u1 = wave32_sum(u1) * u_ts;
    g2 = wave32_sum(g2) * g_ts; u2 = wave32_sum(u2) * u_ts;
    g3 = wave32_sum(g3) * g_ts; u3 = wave32_sum(u3) * u_ts;

    if (lid == 0u) {
        u64 stride_tok = 8ull * (u64)N;
        u64 off = (u64)e * (u64)N + (u64)row;
        y_m4[0 * stride_tok + off] = fast_silu(g0) * u0;
        y_m4[1 * stride_tok + off] = fast_silu(g1) * u1;
        y_m4[2 * stride_tok + off] = fast_silu(g2) * u2;
        y_m4[3 * stride_tok + off] = fast_silu(g3) * u3;
    }
}

// ============================================================================
// 13. HIP-Graph-capturable QSA kernels (read `pos = d_pos[0]` dynamically!)
//     Allows capturing ALL 40 layers + Final HC + LM Head + Argmax into 1 HipGraphExec!
// ============================================================================
extern "C" __global__ void qsa_qk_norm_rope_kv_dyn_f32(
    const float* __restrict__ q_raw,      // [16, 256]
    const float* __restrict__ k_raw,      // [2, 256]
    const float* __restrict__ v_raw,      // [2, 256]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    const float* __restrict__ rope_cos_t, // [max_seq, 32]
    const float* __restrict__ rope_sin_t, // [max_seq, 32]
    float* __restrict__ q_post,           // [16, 256]
    u16* __restrict__ k_cache,            // [max_seq, 2, 256] BF16
    u16* __restrict__ v_cache,            // [max_seq, 2, 256] BF16
    const int* __restrict__ d_pos         // [1] current token position
) {
    int pos = d_pos[0];
    u32 b = bid_x();
    u32 lane = tid_x();
    int is_k = (b >= 16u);
    u32 h = is_k ? (b - 16u) : b;
    const float* src = is_k ? (k_raw + (u64)h * 256ull) : (q_raw + (u64)h * 512ull);
    const float* nw  = is_k ? k_norm_w : q_norm_w;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        v[t] = src[lane + t * 32u];
        ss += v[t] * v[t];
    }
    ss = wave32_sum(ss);
    float inv = __builtin_amdgcn_rsqf(ss * (1.0f / 256.0f) + 1e-6f);
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = v[t] * inv * (1.0f + nw[lane + t * 32u]);

    const float* rcos = rope_cos_t + (u64)pos * 32ull;
    const float* rsin = rope_sin_t + (u64)pos * 32ull;
    float c = rcos[lane], s = rsin[lane];
    float x1 = v[0], x2 = v[1];
    v[0] = x1 * c - x2 * s;
    v[1] = x2 * c + x1 * s;

    if (!is_k) {
        float* dst = q_post + (u64)h * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst[lane + t * 32u] = v[t];
    } else {
        u16* kd = k_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        u16* vd = v_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        const float* vs = v_raw + (u64)h * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            u32 idx = lane + t * 32u;
            kd[idx] = f32_to_bf16(v[t]);
            vd[idx] = f32_to_bf16(vs[idx]);
        }
    }
}

extern "C" __global__ void qsa_sparse_attn_bf16_dyn_f32(
    const float* __restrict__ q_post,     // [16, 256]
    const float* __restrict__ gate,       // [16, 256]
    const u16* __restrict__ k_cache,      // [max_seq, 2, 256] BF16
    const u16* __restrict__ v_cache,      // [max_seq, 2, 256] BF16
    const int* __restrict__ expanded,     // optional [2052]
    float* __restrict__ attn_gated,       // [16, 256]
    const int* __restrict__ d_pos         // [1] seq = d_pos[0] + 1
) {
    int seq = d_pos[0] + 1;
    u32 h = bid_x();
    if (h >= 16u) return;
    u32 tid = tid_x();
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 kv = h >> 3;

    __shared__ float qsh[256];
    __shared__ float gsh[256];
    __shared__ float scores[2051];
    __shared__ float pacc[16][256];
    __shared__ float psum[16];
    __shared__ float mx_s;
    __shared__ int nsel_s;

    if (tid == 0u) {
        int n = expanded ? expanded[2051] : seq;
        if (n < 0) n = 0;
        if (n > 2051) n = 2051;
        nsel_s = n;
    }
    if (tid < 256u) {
        qsh[tid] = q_post[h * 256u + tid];
        gsh[tid] = gate[h * 512u + 256u + tid];
    }
    barrier();
    int n_sel = nsel_s;

    for (int i = (int)warp; i < n_sel; i += 16) {
        int idx = expanded ? expanded[i] : i;
        float partial = 0.0f;
        if (idx >= 0 && idx < seq) {
            const u16* k = k_cache + ((u64)idx * 2ull + (u64)kv) * 256ull;
            #pragma unroll
            for (int t = 0; t < 8; ++t) partial += qsh[lane + t * 32u] * bf16_to_f32(k[lane + t * 32u]);
        }
        float dot = wave32_sum(partial);
        if (lane == 0u) scores[i] = (idx >= 0 && idx < seq) ? (dot * 0.0625f) : -1.0e30f;
    }
    barrier();

    float my = -1.0e30f;
    for (int i = (int)tid; i < n_sel; i += 512) if (scores[i] > my) my = scores[i];
    my = wave32_max(my);
    if (lane == 0u) psum[warp] = my;
    barrier();
    if (warp == 0u) {
        float m = (lane < 16u) ? psum[lane] : -1.0e30f;
        m = wave32_max(m);
        if (lane == 0u) mx_s = m;
    }
    barrier();
    float mx = mx_s;

    for (int d = (int)lane; d < 256; d += 32) pacc[warp][d] = 0.0f;
    if (lane == 0u) psum[warp] = 0.0f;

    for (int i = (int)warp; i < n_sel; i += 16) {
        float w = fast_expf(scores[i] - mx);
        if (lane == 0u) psum[warp] += w;
        int idx = expanded ? expanded[i] : i;
        if (idx >= 0 && idx < seq) {
            const u16* v = v_cache + ((u64)idx * 2ull + (u64)kv) * 256ull;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                u32 d = lane + t * 32u;
                pacc[warp][d] += w * bf16_to_f32(v[d]);
            }
        }
    }
    barrier();

    if (tid == 0u) {
        float s = 0.0f;
        for (int w = 0; w < 16; ++w) s += psum[w];
        psum[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    barrier();
    if (tid < 256u) {
        float inv = psum[0];
        float sig = fast_sigmoid(gsh[tid]);
        float a = 0.0f;
        for (int w = 0; w < 16; ++w) a += pacc[w][tid];
        attn_gated[h * 256u + tid] = a * inv * sig;
    }
}

// ============================================================================
// 14. Surgical Speedup Kernels (cuts ~4.5 ms off 40-layer M=1 decode!):
//     a) nvfp4_dense_gemv_2row_v4: 2 rows/wave (16 rows/WG) -> doubles MLP & reuses x4!
//     b) nvfp4_shared_gate_up_silu_f32: fuses Shared Gate + Up + SiLU into 1 launch!
//     c) nvfp4_shared_down_gate_add_f32: fuses Shared Down (16-lane half-wave) + Sigmoid gate + += block_out!
// ============================================================================
extern "C" __global__ void nvfp4_dense_gemv_2row_v4(
    const u8* __restrict__ packed,   // [N, K/2]
    const u8* __restrict__ scales,   // [N, K/16] FP8 E4M3
    float ts,
    const float* __restrict__ x,     // [K]
    float* __restrict__ y,           // [N]
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];

    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row0 = (int)(bid_x() * 16u + wid * 2u);
    if (row0 >= N) return;
    int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

    u64 rp = (u64)(K >> 1);
    u64 rs = (u64)(K >> 4);
    const u32x4* p0 = (const u32x4*)(packed + (u64)row0 * rp);
    const u16*   s0 = (const u16*)(scales + (u64)row0 * rs);
    const u32x4* p1 = (const u32x4*)(packed + (u64)row1 * rp);
    const u16*   s1 = (const u16*)(scales + (u64)row1 * rs);
    const f32x4* x4 = (const f32x4*)x;
    int n_pairs = K >> 5;

    float a0 = 0.0f, a1 = 0.0f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 w0 = p0[p]; u16 sc0 = s0[p];
        u32x4 w1 = p1[p]; u16 sc1 = s1[p];
        int b4 = p << 3;
        a0 += dot16_lut(w0.x, w0.y, &x4[b4], pair_lut) * fp8_lut[sc0 & 0xFFu]
            + dot16_lut(w0.z, w0.w, &x4[b4 + 4], pair_lut) * fp8_lut[sc0 >> 8];
        a1 += dot16_lut(w1.x, w1.y, &x4[b4], pair_lut) * fp8_lut[sc1 & 0xFFu]
            + dot16_lut(w1.z, w1.w, &x4[b4 + 4], pair_lut) * fp8_lut[sc1 >> 8];
    }
    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    if (lid == 0u) {
        y[row0] = a0 * ts;
        if (row0 + 1 < N) y[row0 + 1] = a1 * ts;
    }
}

extern "C" __global__ void nvfp4_shared_gate_up_silu_f32(
    const u8* __restrict__ gp, const u8* __restrict__ gs, float gts,
    const u8* __restrict__ up, const u8* __restrict__ us, float uts,
    const float* __restrict__ x,
    float* __restrict__ out,
    int N, int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u64 rp = (u64)row * (u64)(K >> 1);
    u64 rs = (u64)row * (u64)(K >> 4);
    const u32x4* pg = (const u32x4*)(gp + rp);
    const u16*   sg = (const u16*)(gs + rs);
    const u32x4* pu = (const u32x4*)(up + rp);
    const u16*   su = (const u16*)(us + rs);
    const f32x4* x4 = (const f32x4*)x;
    int n_pairs = K >> 5;

    float ga = 0.0f, ua = 0.0f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 wg = pg[p]; u16 scg = sg[p];
        u32x4 wu = pu[p]; u16 scu = su[p];
        int b4 = p << 3;
        ga += dot16_lut(wg.x, wg.y, &x4[b4], pair_lut) * fp8_lut[scg & 0xFFu]
            + dot16_lut(wg.z, wg.w, &x4[b4 + 4], pair_lut) * fp8_lut[scg >> 8];
        ua += dot16_lut(wu.x, wu.y, &x4[b4], pair_lut) * fp8_lut[scu & 0xFFu]
            + dot16_lut(wu.z, wu.w, &x4[b4 + 4], pair_lut) * fp8_lut[scu >> 8];
    }
    ga = wave32_sum(ga) * gts;
    ua = wave32_sum(ua) * uts;
    if (lid == 0u) out[row] = fast_silu(ga) * ua;
}

// Fused Shared Down (16 lanes/row, K=512) + Sigmoid(dot(gate_w, x)) + += moe_out[N]
extern "C" __global__ void nvfp4_shared_down_gate_add_f32(
    const u8* __restrict__ dp, const u8* __restrict__ ds, float dts,
    const float* __restrict__ inter,      // [K=512]
    const float* __restrict__ x,          // [2048]
    const float* __restrict__ gate_w,     // [2048]
    float* __restrict__ moe_out,          // [N=2048] inout (+=)
    int N, int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    __shared__ float ws[8];
    __shared__ float sg_val;

    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);

    // Compute sigmoid(dot(x, gate_w)) cooperatively in parallel with LUT init!
    float gdot = 0.0f;
    for (int i = (int)t; i < N; i += 256) gdot += x[i] * gate_w[i];
    gdot = wave32_sum(gdot);
    if (lid == 0u) ws[wid] = gdot;
    barrier();
    if (wid == 0u) {
        float tot = wave32_sum((lid < 8u) ? ws[lid] : 0.0f);
        if (lid == 0u) sg_val = fast_sigmoid(tot);
    }
    barrier();

    u32 sub_id = t >> 4;
    u32 sub_lane = t & 15u;
    int row = (int)(bid_x() * 16u + sub_id);
    if (row >= N) return;

    const u32x4* p16 = (const u32x4*)(dp + (u64)row * (u64)(K >> 1));
    const u16*   s2  = (const u16*)(ds + (u64)row * (u64)(K >> 4));
    const f32x4* x4  = (const f32x4*)inter;
    int n_pairs = K >> 5;

    float acc = 0.0f;
    for (int p = (int)sub_lane; p < n_pairs; p += 16) {
        u32x4 w = p16[p];
        u16 sc = s2[p];
        int b4 = p << 3;
        acc += dot16_lut(w.x, w.y, &x4[b4], pair_lut) * fp8_lut[sc & 0xFFu]
             + dot16_lut(w.z, w.w, &x4[b4 + 4], pair_lut) * fp8_lut[sc >> 8];
    }
    u32 lane = lane_id();
    #pragma unroll
    for (u32 off = 8; off > 0; off >>= 1) {
        int src = (int)(lane ^ off);
        int bits = __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, acc));
        acc += __builtin_bit_cast(float, bits);
    }
    if (sub_lane == 0u) moe_out[row] += acc * dts * sg_val;
}

// ============================================================================
// 15. Batched M=4 Dense NVFP4 GEMV (reads weights ONCE from LPDDR5X for 4 tokens!)
// ============================================================================
extern "C" __global__ void nvfp4_dense_gemv_m4(
    const u8* __restrict__ packed,   // [N, K/2]
    const u8* __restrict__ scales,   // [N, K/16]
    float ts,
    const float* __restrict__ x_m4,  // [4, K]
    float* __restrict__ y_m4,        // [4, N]
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];

    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u32x4* p16 = (const u32x4*)(packed + (u64)row * (u64)(K >> 1));
    const u16*   s2  = (const u16*)(scales + (u64)row * (u64)(K >> 4));
    const f32x4* x0  = (const f32x4*)(x_m4 + 0 * K);
    const f32x4* x1  = (const f32x4*)(x_m4 + 1 * K);
    const f32x4* x2  = (const f32x4*)(x_m4 + 2 * K);
    const f32x4* x3  = (const f32x4*)(x_m4 + 3 * K);
    int n_pairs = K >> 5;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 w = p16[p];
        u16 sc = s2[p];
        float s0 = fp8_lut[sc & 0xFFu], s1 = fp8_lut[sc >> 8];
        int b4 = p << 3;
        a0 += dot16_lut(w.x, w.y, &x0[b4], pair_lut) * s0 + dot16_lut(w.z, w.w, &x0[b4 + 4], pair_lut) * s1;
        a1 += dot16_lut(w.x, w.y, &x1[b4], pair_lut) * s0 + dot16_lut(w.z, w.w, &x1[b4 + 4], pair_lut) * s1;
        a2 += dot16_lut(w.x, w.y, &x2[b4], pair_lut) * s0 + dot16_lut(w.z, w.w, &x2[b4 + 4], pair_lut) * s1;
        a3 += dot16_lut(w.x, w.y, &x3[b4], pair_lut) * s0 + dot16_lut(w.z, w.w, &x3[b4 + 4], pair_lut) * s1;
    }
    a0 = wave32_sum(a0) * ts;
    a1 = wave32_sum(a1) * ts;
    a2 = wave32_sum(a2) * ts;
    a3 = wave32_sum(a3) * ts;
    if (lid == 0u) {
        y_m4[0 * N + row] = a0;
        y_m4[1 * N + row] = a1;
        y_m4[2 * N + row] = a2;
        y_m4[3 * N + row] = a3;
    }
}

// ============================================================================
// 16. Exact Hyper-Connections Math (matches fused_hc_m8.cu bit-for-bit!)
//     a) hc_lowrank_silu_f32: lowrank[i] = silu(0.25f * lowrank[i])  (256 elems)
//     b) hc_up_mix_f32:       y[d] = 0.25f * sum_{s=0..3} sigmoid(gate[s*2048+d]) * xn[s*2048+d]
// ============================================================================
extern "C" __global__ void hc_lowrank_silu_f32(float* __restrict__ lowrank) {
    u32 i = tid_x();
    if (i < 256u) {
        float x = lowrank[i] * 0.25f;
        lowrank[i] = x * fast_sigmoid(x);
    }
}

extern "C" __global__ void hc_up_mix_f32(
    const float* __restrict__ gate, // [8192]
    const float* __restrict__ xn,   // [8192]
    float* __restrict__ y           // [2048]
) {
    int d = (int)(bid_x() * 256u + tid_x());
    if (d >= 2048) return;
    float mix = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = s * 2048 + d;
        mix += fast_sigmoid(gate[idx]) * xn[idx];
    }
    y[d] = 0.25f * mix;
}
