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
typedef _Float16 f16;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

struct __attribute__((aligned(8))) f32x2 { float x, y; };
struct __attribute__((aligned(16))) u32x4 { u32 x, y, z, w; };
struct __attribute__((aligned(16))) f32x4 { float x, y, z, w; };

static __device__ inline u32 tid_x() { return __builtin_amdgcn_workitem_id_x(); }
static __device__ inline u32 bid_x() { return __builtin_amdgcn_workgroup_id_x(); }
static __device__ inline u32 bid_y() { return __builtin_amdgcn_workgroup_id_y(); }
static __device__ inline u32 lane_id() { return __builtin_amdgcn_mbcnt_lo(~0u, 0u); }
static __device__ inline void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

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

static __device__ inline void dequant16_lut(
    u32 w0, u32 w1, float sc, const f32x2* __restrict__ lut,
    f32x4& d0, f32x4& d1, f32x4& d2, f32x4& d3
) {
    f32x2 p0 = lut[w0 & 0xFFu], p1 = lut[(w0 >> 8) & 0xFFu];
    f32x2 p2 = lut[(w0 >> 16) & 0xFFu], p3 = lut[w0 >> 24];
    f32x2 p4 = lut[w1 & 0xFFu], p5 = lut[(w1 >> 8) & 0xFFu];
    f32x2 p6 = lut[(w1 >> 16) & 0xFFu], p7 = lut[w1 >> 24];
    d0 = { p0.x*sc, p0.y*sc, p1.x*sc, p1.y*sc };
    d1 = { p2.x*sc, p2.y*sc, p3.x*sc, p3.y*sc };
    d2 = { p4.x*sc, p4.y*sc, p5.x*sc, p5.y*sc };
    d3 = { p6.x*sc, p6.y*sc, p7.x*sc, p7.y*sc };
}
static __device__ inline float dot16_reg(
    f32x4 d0, f32x4 d1, f32x4 d2, f32x4 d3, const f32x4* __restrict__ xp
) {
    f32x4 a = xp[0], b = xp[1], c = xp[2], d = xp[3];
    return (d0.x*a.x + d0.y*a.y + d0.z*a.z + d0.w*a.w)
         + (d1.x*b.x + d1.y*b.y + d1.z*b.z + d1.w*b.w)
         + (d2.x*c.x + d2.y*c.y + d2.z*c.z + d2.w*c.w)
         + (d3.x*d.x + d3.y*d.y + d3.z*d.z + d3.w*d.w);
}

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
        f32x4 d0, d1, d2, d3;
        dequant16_lut(w.x, w.y, s0, pair_lut, d0, d1, d2, d3);
        a0 += dot16_reg(d0, d1, d2, d3, &x0[b4]); a1 += dot16_reg(d0, d1, d2, d3, &x1[b4]);
        a2 += dot16_reg(d0, d1, d2, d3, &x2[b4]); a3 += dot16_reg(d0, d1, d2, d3, &x3[b4]);
        dequant16_lut(w.z, w.w, s1, pair_lut, d0, d1, d2, d3);
        a0 += dot16_reg(d0, d1, d2, d3, &x0[b4 + 4]); a1 += dot16_reg(d0, d1, d2, d3, &x1[b4 + 4]);
        a2 += dot16_reg(d0, d1, d2, d3, &x2[b4 + 4]); a3 += dot16_reg(d0, d1, d2, d3, &x3[b4 + 4]);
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


// ============================================================================

static __device__ inline u32 bid_z() { return __builtin_amdgcn_workgroup_id_z(); }
static __device__ inline float wave16_sum(float v) {
    u32 lane = lane_id();
    #pragma unroll
    for (u32 off = 8; off > 0; off >>= 1) {
        int src = (int)(lane ^ off);
        int bits = __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, v));
        v += __builtin_bit_cast(float, bits);
    }
    return v;
}
static __device__ inline void init_pair_lut(f32x2* pair_lut, u32 tid) {
    if (tid < 256u) {
        pair_lut[tid] = { e2m1_init(tid & 0xFu), e2m1_init((tid >> 4) & 0xFu) };
    }
}

// 17. High-Speed Prefill (hipBLASLt) & DFlash2 M=4 Batched Verify Kernels
// ============================================================================

// Fast NVFP4 -> BF16 on-GPU dequantizer for hipBLASLt WMMA prefill.
// grid=((N*K + 2047)/2048, 1, 1), block=(128, 1, 1) -> 16 elems (1 FP4 block) per thread!
static __device__ inline u32 pack_2bf16(float a, float b) {
    u32 ha = __builtin_bit_cast(u32, a) >> 16;
    u32 hb = __builtin_bit_cast(u32, b) & 0xFFFF0000u;
    return ha | hb;
}

extern "C" __global__ void nvfp4_dequant_bf16(
    const u8* __restrict__ packed,   // [N, K/2]
    const u8* __restrict__ scales,   // [N, K/16] FP8 E4M3
    float ts,
    u16* __restrict__ out_bf16,      // [N, K]
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    u32 t = tid_x();
    pair_lut[t]       = { e2m1_init(t & 15u), e2m1_init((t >> 4) & 15u) };
    pair_lut[t + 128] = { e2m1_init((t + 128u) & 15u), e2m1_init(((t + 128u) >> 4) & 15u) };
    barrier();

    u64 blk = (u64)bid_x() * 128ull + (u64)t;
    u64 total_blks = ((u64)N * (u64)K) >> 4;
    if (blk >= total_blks) return;

    float s = fp8_e4m3_init(scales[blk]) * ts;
    const u32* p32 = reinterpret_cast<const u32*>(packed + blk * 8ull);
    u32 w0 = p32[0];
    u32 w1 = p32[1];
    f32x2 p0 = pair_lut[w0 & 0xFFu];
    f32x2 p1 = pair_lut[(w0 >> 8) & 0xFFu];
    f32x2 p2 = pair_lut[(w0 >> 16) & 0xFFu];
    f32x2 p3 = pair_lut[w0 >> 24];
    f32x2 p4 = pair_lut[w1 & 0xFFu];
    f32x2 p5 = pair_lut[(w1 >> 8) & 0xFFu];
    f32x2 p6 = pair_lut[(w1 >> 16) & 0xFFu];
    f32x2 p7 = pair_lut[w1 >> 24];

    u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16 + blk * 16ull);
    dst4[0] = { pack_2bf16(p0.x * s, p0.y * s), pack_2bf16(p1.x * s, p1.y * s),
                pack_2bf16(p2.x * s, p2.y * s), pack_2bf16(p3.x * s, p3.y * s) };
    dst4[1] = { pack_2bf16(p4.x * s, p4.y * s), pack_2bf16(p5.x * s, p5.y * s),
                pack_2bf16(p6.x * s, p6.y * s), pack_2bf16(p7.x * s, p7.y * s) };
}

// Vectorized F32 <-> BF16 conversions
extern "C" __global__ void f32_to_bf16_vec(const float* __restrict__ src, u16* __restrict__ dst, int n) {
    int i = (int)(bid_x() * 256u + tid_x());
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

extern "C" __global__ void bf16_to_f32_vec(const u16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = (int)(bid_x() * 256u + tid_x());
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

// Batched Hyper-Connections (M tokens):
// a) hc_lowrank_silu_m: grid=(M, 1, 1), block=(256, 1, 1)
extern "C" __global__ void hc_lowrank_silu_m(float* __restrict__ lowrank) {
    u32 m = bid_x();
    u32 i = tid_x();
    if (i < 256u) {
        float x = lowrank[(u64)m * 256ull + i] * 0.25f;
        lowrank[(u64)m * 256ull + i] = x * fast_sigmoid(x);
    }
}

// b) hc_up_mix_m: grid=(8, M, 1), block=(256, 1, 1)
extern "C" __global__ void hc_up_mix_m(
    const float* __restrict__ gate, // [M, 8192]
    const float* __restrict__ xn,   // [M, 8192]
    float* __restrict__ y           // [M, 2048]
) {
    u32 m = bid_y();
    int d = (int)(bid_x() * 256u + tid_x());
    if (d >= 2048) return;
    const float* gm = gate + (u64)m * 8192ull;
    const float* xm = xn   + (u64)m * 8192ull;
    float mix = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = s * 2048 + d;
        mix += fast_sigmoid(gm[idx]) * xm[idx];
    }
    y[(u64)m * 2048ull + d] = 0.25f * mix;
}

// Batched BF16 GEMV for M=4 (reuses weights 4x across M=4 tokens!)
// grid=((N+7)/8, 1, 1), block=(256, 1, 1)
extern "C" __global__ void bf16_gemv_m4(
    const u16* __restrict__ w,       // [N, K] BF16
    const float* __restrict__ x_m4,  // [4, K]
    float* __restrict__ y_m4,        // [4, N]
    int N,
    int K
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u16* wrow = w + (u64)row * (u64)K;
    const float* x0 = x_m4 + 0ull * (u64)K;
    const float* x1 = x_m4 + 1ull * (u64)K;
    const float* x2 = x_m4 + 2ull * (u64)K;
    const float* x3 = x_m4 + 3ull * (u64)K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int n8 = K >> 3;
    const u32x4* w8 = (const u32x4*)wrow;
    const f32x4* x04 = (const f32x4*)x0;
    const f32x4* x14 = (const f32x4*)x1;
    const f32x4* x24 = (const f32x4*)x2;
    const f32x4* x34 = (const f32x4*)x3;
    for (int i = (int)lid; i < n8; i += 32) {
        u32x4 v = w8[i];
        float w0 = bf16_to_f32((u16)(v.x & 0xFFFFu)), w1 = bf16_to_f32((u16)(v.x >> 16));
        float w2 = bf16_to_f32((u16)(v.y & 0xFFFFu)), w3 = bf16_to_f32((u16)(v.y >> 16));
        float w4 = bf16_to_f32((u16)(v.z & 0xFFFFu)), w5 = bf16_to_f32((u16)(v.z >> 16));
        float w6 = bf16_to_f32((u16)(v.w & 0xFFFFu)), w7 = bf16_to_f32((u16)(v.w >> 16));
        f32x4 p0 = x04[i * 2 + 0], q0 = x04[i * 2 + 1];
        a0 += p0.x*w0 + p0.y*w1 + p0.z*w2 + p0.w*w3 + q0.x*w4 + q0.y*w5 + q0.z*w6 + q0.w*w7;
        f32x4 p1 = x14[i * 2 + 0], q1 = x14[i * 2 + 1];
        a1 += p1.x*w0 + p1.y*w1 + p1.z*w2 + p1.w*w3 + q1.x*w4 + q1.y*w5 + q1.z*w6 + q1.w*w7;
        f32x4 p2 = x24[i * 2 + 0], q2 = x24[i * 2 + 1];
        a2 += p2.x*w0 + p2.y*w1 + p2.z*w2 + p2.w*w3 + q2.x*w4 + q2.y*w5 + q2.z*w6 + q2.w*w7;
        f32x4 p3 = x34[i * 2 + 0], q3 = x34[i * 2 + 1];
        a3 += p3.x*w0 + p3.y*w1 + p3.z*w2 + p3.w*w3 + q3.x*w4 + q3.y*w5 + q3.z*w6 + q3.w*w7;
    }
    a0 = wave32_sum(a0); a1 = wave32_sum(a1);
    a2 = wave32_sum(a2); a3 = wave32_sum(a3);
    if (lid == 0u) {
        y_m4[0ull * (u64)N + row] = a0;
        y_m4[1ull * (u64)N + row] = a1;
        y_m4[2ull * (u64)N + row] = a2;
        y_m4[3ull * (u64)N + row] = a3;
    }
}

// Batched topk8_softmax_m: grid=(M, 1, 1), block=(256, 1, 1)
extern "C" __global__ void topk8_softmax_m(
    const float* __restrict__ logits, // [M, 256]
    int* __restrict__ top_ids,        // [M, 8]
    float* __restrict__ top_w         // [M, 8]
) {
    u32 m = bid_x();
    u32 tid = tid_x();
    __shared__ float s_val[256];
    __shared__ float s_w[8];
    __shared__ int s_id[8];

    s_val[tid] = logits[(u64)m * 256ull + tid];
    barrier();

    if (tid == 0u) {
        float mx = -1.0e30f;
        for (int i = 0; i < 256; ++i) if (s_val[i] > mx) mx = s_val[i];
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float e = fast_expf(s_val[i] - mx);
            s_val[i] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < 256; ++i) s_val[i] *= inv;

        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int i = 0; i < 256; ++i) {
                if (s_val[i] > best_v) { best_v = s_val[i]; best_i = i; }
            }
            s_id[k] = best_i;
            s_w[k] = best_v;
            wsum += best_v;
            s_val[best_i] = -2.0f;
        }
        float winv = 1.0f / (wsum + 1e-12f);
        for (int k = 0; k < 8; ++k) {
            top_ids[(u64)m * 8ull + k] = s_id[k];
            top_w[(u64)m * 8ull + k]   = s_w[k] * winv;
        }
    }
}

// Batched MoE Down + Weighted Sum for M tokens (M=1..4..256):
// grid=((H+15)/16, M, 1), block=(256, 1, 1)
extern "C" __global__ void nvfp4_moe_down_wsum_m(
    const u8* __restrict__ d_packed,   // [256, H, I/2]
    const u8* __restrict__ d_scales,   // [256, H, I/16]
    const float* __restrict__ d_ts,    // [256]
    const int* __restrict__ top_ids,   // [M, 8]
    const float* __restrict__ top_w,   // [M, 8]
    const float* __restrict__ inter,   // [M, 8, I]
    float* __restrict__ out,           // [M, H]
    int H,
    int I
) {
    u32 tid = tid_x();
    u32 m = bid_y();
    u32 hwid = tid >> 4;
    u32 hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    init_pair_lut(pair_lut, tid);
    fp8_lut[tid] = fp8_e4m3_init(tid);
    barrier();
    if (row >= H) return;

    const int* mids = top_ids + (u64)m * 8ull;
    const float* mw = top_w   + (u64)m * 8ull;
    const float* mi = inter   + (u64)m * 8ull * (u64)I;

    u64 p_stride = (u64)H * (u64)(I >> 1);
    u64 s_stride = (u64)H * (u64)(I >> 4);
    float total = 0.0f;

    for (int k_idx = 0; k_idx < 8; ++k_idx) {
        int e = mids[k_idx];
        float w_e = mw[k_idx];
        const f32x4* x4 = reinterpret_cast<const f32x4*>(mi + (u64)k_idx * (u64)I);
        const u32* prow = reinterpret_cast<const u32*>(d_packed + (u64)e * p_stride + (u64)row * (u64)(I >> 1));
        const u8*  srow = d_scales + (u64)e * s_stride + (u64)row * (u64)(I >> 4);
        float ts = d_ts[e];

        float acc = 0.0f;
        int nblocks = I >> 4;
        for (int b = (int)hlane; b < nblocks; b += 16) {
            u32 w0 = prow[b * 2 + 0];
            u32 w1 = prow[b * 2 + 1];
            float sc = fp8_lut[srow[b]];
            acc += dot16_lut(w0, w1, &x4[b * 4], pair_lut) * sc;
        }
        // Reduce across 16 lanes
        acc = wave16_sum(acc);
        total += acc * ts * w_e;
    }
    if (hlane == 0u) out[(u64)m * (u64)H + row] = total;
}

// Batched MoE Gate+Up+SiLU for M tokens: grid=(I/8, 8, M), block=(256, 1, 1)
extern "C" __global__ void nvfp4_moe_gate_up_silu_batched(
    const u8* __restrict__ g_packed,
    const u8* __restrict__ g_scales,
    const float* __restrict__ g_ts,
    const u8* __restrict__ u_packed,
    const u8* __restrict__ u_scales,
    const float* __restrict__ u_ts,
    const int* __restrict__ top_ids,   // [M, 8]
    const float* __restrict__ x,       // [M, H]
    float* __restrict__ inter,         // [M, 8, I]
    int I,
    int H
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);
    int slot = (int)bid_y();
    u32 m = bid_z();

    __shared__ f32x2 pair_lut[256];
    init_pair_lut(pair_lut, tid);
    barrier();
    if (row >= I) return;

    int e = top_ids[(u64)m * 8ull + (u64)slot];
    u64 p_stride = (u64)I * (u64)(H >> 1);
    u64 s_stride = (u64)I * (u64)(H >> 4);
    const u32* gp = reinterpret_cast<const u32*>(g_packed + (u64)e * p_stride + (u64)row * (u64)(H >> 1));
    const u8*  gs = g_scales + (u64)e * s_stride + (u64)row * (u64)(H >> 4);
    const u32* up = reinterpret_cast<const u32*>(u_packed + (u64)e * p_stride + (u64)row * (u64)(H >> 1));
    const u8*  us = u_scales + (u64)e * s_stride + (u64)row * (u64)(H >> 4);
    const f32x4* x4 = reinterpret_cast<const f32x4*>(x + (u64)m * (u64)H);

    float ag = 0.0f, au = 0.0f;
    int nblocks = H >> 4;
    for (int b = (int)lid; b < nblocks; b += 32) {
        float scg = fp8_e4m3_init(gs[b]);
        float scu = fp8_e4m3_init(us[b]);
        ag += dot16_lut(gp[b * 2], gp[b * 2 + 1], &x4[b * 4], pair_lut) * scg;
        au += dot16_lut(up[b * 2], up[b * 2 + 1], &x4[b * 4], pair_lut) * scu;
    }
    ag = wave32_sum(ag) * g_ts[e];
    au = wave32_sum(au) * u_ts[e];
    if (lid == 0u) {
        inter[((u64)m * 8ull + (u64)slot) * (u64)I + (u64)row] = fast_silu(ag) * au;
    }
}

// Batched Shared Expert Gate+Up+SiLU for M=4 (4x weight reuse!)
// grid=(I/8, 1, 1), block=(256, 1, 1)
extern "C" __global__ void nvfp4_shared_gate_up_silu_m4(
    const u8* __restrict__ gp, const u8* __restrict__ gs, float gts,
    const u8* __restrict__ up, const u8* __restrict__ us, float uts,
    const float* __restrict__ x_m4,   // [4, H] (H=2048)
    float* __restrict__ out_m4,       // [4, I]
    int I, int H
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    __shared__ f16x2 s_x[4][1024];
    pair_lut[tid] = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    fp8_lut[tid] = fp8_e4m3_init(tid);
    int h2 = H >> 1;
    for (int idx = (int)tid; idx < 4 * h2; idx += 256) {
        int m = idx / h2;
        int j = idx - m * h2;
        const float* xm = x_m4 + (u64)m * (u64)H;
        s_x[m][j] = { (f16)xm[j * 2], (f16)xm[j * 2 + 1] };
    }
    barrier();
    if (row >= I) return;

    const u32* gpr = reinterpret_cast<const u32*>(gp + (u64)row * (u64)(H >> 1));
    const u8*  gsr = gs + (u64)row * (u64)(H >> 4);
    const u32* upr = reinterpret_cast<const u32*>(up + (u64)row * (u64)(H >> 1));
    const u8*  usr = us + (u64)row * (u64)(H >> 4);

    float g0=0,g1=0,g2=0,g3=0, u0=0,u1=0,u2=0,u3=0;
    int nblocks = H >> 4;
    for (int b = (int)lid; b < nblocks; b += 32) {
        u32 gw0 = gpr[b*2], gw1 = gpr[b*2+1]; float scg = fp8_lut[gsr[b]];
        u32 uw0 = upr[b*2], uw1 = upr[b*2+1]; float scu = fp8_lut[usr[b]];
        f16x2 g_w[8] = {
            pair_lut[gw0 & 0xFFu], pair_lut[(gw0 >> 8) & 0xFFu], pair_lut[(gw0 >> 16) & 0xFFu], pair_lut[gw0 >> 24],
            pair_lut[gw1 & 0xFFu], pair_lut[(gw1 >> 8) & 0xFFu], pair_lut[(gw1 >> 16) & 0xFFu], pair_lut[gw1 >> 24],
        };
        f16x2 u_w[8] = {
            pair_lut[uw0 & 0xFFu], pair_lut[(uw0 >> 8) & 0xFFu], pair_lut[(uw0 >> 16) & 0xFFu], pair_lut[uw0 >> 24],
            pair_lut[uw1 & 0xFFu], pair_lut[(uw1 >> 8) & 0xFFu], pair_lut[(uw1 >> 16) & 0xFFu], pair_lut[uw1 >> 24],
        };
        int xb = b * 8;
        float pg0=0, pg1=0, pg2=0, pg3=0, pu0=0, pu1=0, pu2=0, pu3=0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            f16x2 xv0 = s_x[0][xb + j]; f16x2 xv1 = s_x[1][xb + j];
            f16x2 xv2 = s_x[2][xb + j]; f16x2 xv3 = s_x[3][xb + j];
            pg0 = __builtin_amdgcn_fdot2(g_w[j], xv0, pg0, false);
            pg1 = __builtin_amdgcn_fdot2(g_w[j], xv1, pg1, false);
            pg2 = __builtin_amdgcn_fdot2(g_w[j], xv2, pg2, false);
            pg3 = __builtin_amdgcn_fdot2(g_w[j], xv3, pg3, false);
            pu0 = __builtin_amdgcn_fdot2(u_w[j], xv0, pu0, false);
            pu1 = __builtin_amdgcn_fdot2(u_w[j], xv1, pu1, false);
            pu2 = __builtin_amdgcn_fdot2(u_w[j], xv2, pu2, false);
            pu3 = __builtin_amdgcn_fdot2(u_w[j], xv3, pu3, false);
        }
        g0 += pg0 * scg; g1 += pg1 * scg; g2 += pg2 * scg; g3 += pg3 * scg;
        u0 += pu0 * scu; u1 += pu1 * scu; u2 += pu2 * scu; u3 += pu3 * scu;
    }
    g0 = wave32_sum(g0)*gts; g1 = wave32_sum(g1)*gts; g2 = wave32_sum(g2)*gts; g3 = wave32_sum(g3)*gts;
    u0 = wave32_sum(u0)*uts; u1 = wave32_sum(u1)*uts; u2 = wave32_sum(u2)*uts; u3 = wave32_sum(u3)*uts;
    if (lid == 0u) {
        out_m4[0ull*(u64)I + row] = fast_silu(g0)*u0;
        out_m4[1ull*(u64)I + row] = fast_silu(g1)*u1;
        out_m4[2ull*(u64)I + row] = fast_silu(g2)*u2;
        out_m4[3ull*(u64)I + row] = fast_silu(g3)*u3;
    }
}

// Batched Shared Expert Down + Sigmoid Gate + Add for M=4
// grid=(H/16, 1, 1), block=(256, 1, 1)
extern "C" __global__ void nvfp4_shared_down_gate_add_m4(
    const u8* __restrict__ dp, const u8* __restrict__ ds, float dts,
    const float* __restrict__ inter_m4, // [4, I] (I=512)
    const float* __restrict__ x_m4,     // [4, H]
    const float* __restrict__ gate_w,   // [H] F32
    float* __restrict__ out_m4,         // [4, H] inout
    int H, int I
) {
    u32 tid = tid_x();
    u32 hwid = tid >> 4, hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    __shared__ f16x2 s_inter[4][256];
    __shared__ float gw[4][8];
    __shared__ float s_sig[4];

    pair_lut[tid] = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    fp8_lut[tid] = fp8_e4m3_init(tid);

    // Cache inter_m4 [4, 512] -> [4, 256] f16x2 (1024 f16x2 = 4 iterations/thread)
    int i2 = I >> 1;
    for (int idx = (int)tid; idx < 4 * i2; idx += 256) {
        int m = idx / i2;
        int j = idx - m * i2;
        const float* im = inter_m4 + (u64)m * (u64)I;
        s_inter[m][j] = { (f16)im[j * 2], (f16)im[j * 2 + 1] };
    }

    // Compute all 4 sigmoid(dot(gate_w, x_m)) in ONE pass!
    float gd0 = 0.0f, gd1 = 0.0f, gd2 = 0.0f, gd3 = 0.0f;
    for (int k = (int)tid; k < H; k += 256) {
        float w = gate_w[k];
        gd0 += w * x_m4[0ull * (u64)H + k];
        gd1 += w * x_m4[1ull * (u64)H + k];
        gd2 += w * x_m4[2ull * (u64)H + k];
        gd3 += w * x_m4[3ull * (u64)H + k];
    }
    gd0 = wave32_sum(gd0); gd1 = wave32_sum(gd1); gd2 = wave32_sum(gd2); gd3 = wave32_sum(gd3);
    if ((tid & 31u) == 0u) {
        u32 w = tid >> 5;
        gw[0][w] = gd0; gw[1][w] = gd1; gw[2][w] = gd2; gw[3][w] = gd3;
    }
    barrier();
    if (tid < 4u) {
        float tot = gw[tid][0] + gw[tid][1] + gw[tid][2] + gw[tid][3] + gw[tid][4] + gw[tid][5] + gw[tid][6] + gw[tid][7];
        s_sig[tid] = fast_sigmoid(tot);
    }
    barrier();
    if (row >= H) return;

    const u32* dpr = reinterpret_cast<const u32*>(dp + (u64)row * (u64)(I >> 1));
    const u8*  dsr = ds + (u64)row * (u64)(I >> 4);

    float a0=0,a1=0,a2=0,a3=0;
    int nblocks = I >> 4;
    for (int b = (int)hlane; b < nblocks; b += 16) {
        u32 w0 = dpr[b*2], w1 = dpr[b*2+1];
        float sc = fp8_lut[dsr[b]];
        f16x2 dw[8] = {
            pair_lut[w0 & 0xFFu], pair_lut[(w0 >> 8) & 0xFFu], pair_lut[(w0 >> 16) & 0xFFu], pair_lut[w0 >> 24],
            pair_lut[w1 & 0xFFu], pair_lut[(w1 >> 8) & 0xFFu], pair_lut[(w1 >> 16) & 0xFFu], pair_lut[w1 >> 24],
        };
        int ib = b * 8;
        float p0=0, p1=0, p2=0, p3=0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p0 = __builtin_amdgcn_fdot2(dw[j], s_inter[0][ib + j], p0, false);
            p1 = __builtin_amdgcn_fdot2(dw[j], s_inter[1][ib + j], p1, false);
            p2 = __builtin_amdgcn_fdot2(dw[j], s_inter[2][ib + j], p2, false);
            p3 = __builtin_amdgcn_fdot2(dw[j], s_inter[3][ib + j], p3, false);
        }
        a0 += p0 * sc; a1 += p1 * sc; a2 += p2 * sc; a3 += p3 * sc;
    }
    a0 = wave16_sum(a0); a1 = wave16_sum(a1); a2 = wave16_sum(a2); a3 = wave16_sum(a3);
    if (hlane == 0u) {
        out_m4[0ull*(u64)H + row] += a0 * dts * s_sig[0];
        out_m4[1ull*(u64)H + row] += a1 * dts * s_sig[1];
        out_m4[2ull*(u64)H + row] += a2 * dts * s_sig[2];
        out_m4[3ull*(u64)H + row] += a3 * dts * s_sig[3];
    }
}

// Fast Shared Expert Gate+Up+SiLU (F16 input/output, 2 KB LDS, 128 WGs, computes s_sig[4] once in bid_x()==0!)
// grid=(I/4, 1, 1), block=(128, 1, 1)
extern "C" __global__ void nvfp4_shared_gu_silu_f16_m4(
    const u8* __restrict__ gp, const u8* __restrict__ gs, float gts,
    const u8* __restrict__ up, const u8* __restrict__ us, float uts,
    const f16x2* __restrict__ x_f16_m4,   // [4, H/2] f16x2 (pre-converted by hc_up_mix_g4_m4!)
    const float* __restrict__ x_f32_m4,   // [4, H] f32 (only read by bid_x()==0 for s_sig!)
    const float* __restrict__ gate_w,     // [H] f32 (only read by bid_x()==0 for s_sig!)
    f16* __restrict__ out_f16_m4,         // [4, I] f16
    float* __restrict__ sig_out,          // [4] f32
    int I, int H
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 4u + wid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    pair_lut[tid]       = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    pair_lut[tid + 128] = { (f16)e2m1_init((tid + 128) & 0xFu), (f16)e2m1_init(((tid + 128) >> 4) & 0xFu) };
    fp8_lut[tid]        = fp8_e4m3_init(tid);
    fp8_lut[tid + 128]  = fp8_e4m3_init(tid + 128);

    __shared__ float gw[4][4];
    if (bid_x() == 0u) {
        float gd0 = 0.0f, gd1 = 0.0f, gd2 = 0.0f, gd3 = 0.0f;
        for (int k = (int)tid; k < H; k += 128) {
            float w = gate_w[k];
            gd0 += w * x_f32_m4[0ull * (u64)H + k];
            gd1 += w * x_f32_m4[1ull * (u64)H + k];
            gd2 += w * x_f32_m4[2ull * (u64)H + k];
            gd3 += w * x_f32_m4[3ull * (u64)H + k];
        }
        gd0 = wave32_sum(gd0); gd1 = wave32_sum(gd1); gd2 = wave32_sum(gd2); gd3 = wave32_sum(gd3);
        if (lid == 0u) { gw[0][wid] = gd0; gw[1][wid] = gd1; gw[2][wid] = gd2; gw[3][wid] = gd3; }
    }
    barrier();
    if (bid_x() == 0u && tid < 4u) {
        sig_out[tid] = fast_sigmoid(gw[tid][0] + gw[tid][1] + gw[tid][2] + gw[tid][3]);
    }
    if (row >= I) return;

    const u64* gpr = reinterpret_cast<const u64*>(gp + (u64)row * (u64)(H >> 1));
    const u8*  gsr = gs + (u64)row * (u64)(H >> 4);
    const u64* upr = reinterpret_cast<const u64*>(up + (u64)row * (u64)(H >> 1));
    const u8*  usr = us + (u64)row * (u64)(H >> 4);
    int h2 = H >> 1;
    const u32x4* x0v = reinterpret_cast<const u32x4*>(x_f16_m4 + 0ull * (u64)h2);
    const u32x4* x1v = reinterpret_cast<const u32x4*>(x_f16_m4 + 1ull * (u64)h2);
    const u32x4* x2v = reinterpret_cast<const u32x4*>(x_f16_m4 + 2ull * (u64)h2);
    const u32x4* x3v = reinterpret_cast<const u32x4*>(x_f16_m4 + 3ull * (u64)h2);

    float g0=0,g1=0,g2=0,g3=0, u0=0,u1=0,u2=0,u3=0;
    int nblocks = H >> 4;
    for (int b = (int)lid; b < nblocks; b += 32) {
        u64 g64 = gpr[b]; u32 gw0 = (u32)g64, gw1 = (u32)(g64 >> 32); float scg = fp8_lut[gsr[b]];
        u64 u64v = upr[b]; u32 uw0 = (u32)u64v, uw1 = (u32)(u64v >> 32); float scu = fp8_lut[usr[b]];
        f16x2 g_w[8] = {
            pair_lut[gw0 & 0xFFu], pair_lut[(gw0 >> 8) & 0xFFu], pair_lut[(gw0 >> 16) & 0xFFu], pair_lut[gw0 >> 24],
            pair_lut[gw1 & 0xFFu], pair_lut[(gw1 >> 8) & 0xFFu], pair_lut[(gw1 >> 16) & 0xFFu], pair_lut[gw1 >> 24],
        };
        f16x2 u_w[8] = {
            pair_lut[uw0 & 0xFFu], pair_lut[(uw0 >> 8) & 0xFFu], pair_lut[(uw0 >> 16) & 0xFFu], pair_lut[uw0 >> 24],
            pair_lut[uw1 & 0xFFu], pair_lut[(uw1 >> 8) & 0xFFu], pair_lut[(uw1 >> 16) & 0xFFu], pair_lut[uw1 >> 24],
        };
        int xv_b = b * 2;
        u32x4 a0 = x0v[xv_b], a1 = x0v[xv_b + 1];
        u32x4 b0 = x1v[xv_b], b1 = x1v[xv_b + 1];
        u32x4 c0 = x2v[xv_b], c1 = x2v[xv_b + 1];
        u32x4 d0 = x3v[xv_b], d1 = x3v[xv_b + 1];
        u32 xa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        u32 xb_a[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        u32 xc[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        u32 xd[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        float pg0=0, pg1=0, pg2=0, pg3=0, pu0=0, pu1=0, pu2=0, pu3=0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            f16x2 xv0 = __builtin_bit_cast(f16x2, xa[j]); f16x2 xv1 = __builtin_bit_cast(f16x2, xb_a[j]);
            f16x2 xv2 = __builtin_bit_cast(f16x2, xc[j]); f16x2 xv3 = __builtin_bit_cast(f16x2, xd[j]);
            pg0 = __builtin_amdgcn_fdot2(g_w[j], xv0, pg0, false);
            pg1 = __builtin_amdgcn_fdot2(g_w[j], xv1, pg1, false);
            pg2 = __builtin_amdgcn_fdot2(g_w[j], xv2, pg2, false);
            pg3 = __builtin_amdgcn_fdot2(g_w[j], xv3, pg3, false);
            pu0 = __builtin_amdgcn_fdot2(u_w[j], xv0, pu0, false);
            pu1 = __builtin_amdgcn_fdot2(u_w[j], xv1, pu1, false);
            pu2 = __builtin_amdgcn_fdot2(u_w[j], xv2, pu2, false);
            pu3 = __builtin_amdgcn_fdot2(u_w[j], xv3, pu3, false);
        }
        g0 += pg0 * scg; g1 += pg1 * scg; g2 += pg2 * scg; g3 += pg3 * scg;
        u0 += pu0 * scu; u1 += pu1 * scu; u2 += pu2 * scu; u3 += pu3 * scu;
    }
    g0 = wave32_sum(g0)*gts; g1 = wave32_sum(g1)*gts; g2 = wave32_sum(g2)*gts; g3 = wave32_sum(g3)*gts;
    u0 = wave32_sum(u0)*uts; u1 = wave32_sum(u1)*uts; u2 = wave32_sum(u2)*uts; u3 = wave32_sum(u3)*uts;
    if (lid == 0u) {
        out_f16_m4[0ull*(u64)I + row] = (f16)(fast_silu(g0)*u0);
        out_f16_m4[1ull*(u64)I + row] = (f16)(fast_silu(g1)*u1);
        out_f16_m4[2ull*(u64)I + row] = (f16)(fast_silu(g2)*u2);
        out_f16_m4[3ull*(u64)I + row] = (f16)(fast_silu(g3)*u3);
    }
}

// Fast Shared Expert Down + Add (F16 inter cached in 4 KB LDS + 2 KB LUT = 6 KB, 1 barrier!)
// grid=(H/16, 1, 1), block=(256, 1, 1)
extern "C" __global__ void nvfp4_shared_dn_add_f16_m4(
    const u8* __restrict__ dp, const u8* __restrict__ ds, float dts,
    const f16x2* __restrict__ inter_f16_m4, // [4, I/2] f16x2
    const float* __restrict__ sig_in,       // [4] f32
    float* __restrict__ out_m4,             // [4, H] inout
    int H, int I
) {
    u32 tid = tid_x();
    u32 hwid = tid >> 4, hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    __shared__ u32x4 sm_in[4][64]; // 4 * 512 f16 = 4 KB! (I=512 -> 64 u32x4 per m)
    pair_lut[tid] = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    fp8_lut[tid] = fp8_e4m3_init(tid);
    sm_in[tid >> 6][tid & 63u] = reinterpret_cast<const u32x4*>(inter_f16_m4)[tid];
    barrier();
    if (row >= H) return;

    const u64* dpr = reinterpret_cast<const u64*>(dp + (u64)row * (u64)(I >> 1));
    const u8*  dsr = ds + (u64)row * (u64)(I >> 4);

    float a0=0,a1=0,a2=0,a3=0;
    int nblocks = I >> 4;
    for (int b = (int)hlane; b < nblocks; b += 16) {
        u64 d64 = dpr[b]; u32 w0 = (u32)d64, w1 = (u32)(d64 >> 32);
        float sc = fp8_lut[dsr[b]];
        f16x2 dw[8] = {
            pair_lut[w0 & 0xFFu], pair_lut[(w0 >> 8) & 0xFFu], pair_lut[(w0 >> 16) & 0xFFu], pair_lut[w0 >> 24],
            pair_lut[w1 & 0xFFu], pair_lut[(w1 >> 8) & 0xFFu], pair_lut[(w1 >> 16) & 0xFFu], pair_lut[w1 >> 24],
        };
        int ib = b * 2;
        u32x4 v00 = sm_in[0][ib], v01 = sm_in[0][ib + 1];
        u32x4 v10 = sm_in[1][ib], v11 = sm_in[1][ib + 1];
        u32x4 v20 = sm_in[2][ib], v21 = sm_in[2][ib + 1];
        u32x4 v30 = sm_in[3][ib], v31 = sm_in[3][ib + 1];
        float p0=0, p1=0, p2=0, p3=0;
        p0 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v00.x), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v00.y), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v00.z), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v00.w), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v01.x), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v01.y), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v01.z), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v01.w), p0, false);
        p1 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v10.x), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v10.y), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v10.z), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v10.w), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v11.x), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v11.y), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v11.z), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v11.w), p1, false);
        p2 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v20.x), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v20.y), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v20.z), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v20.w), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v21.x), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v21.y), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v21.z), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v21.w), p2, false);
        p3 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v30.x), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v30.y), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v30.z), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v30.w), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v31.x), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v31.y), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v31.z), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v31.w), p3, false);
        a0 += p0 * sc; a1 += p1 * sc; a2 += p2 * sc; a3 += p3 * sc;
    }
    a0 = wave16_sum(a0); a1 = wave16_sum(a1); a2 = wave16_sum(a2); a3 = wave16_sum(a3);
    if (hlane == 0u) {
        out_m4[0ull*(u64)H + row] += a0 * dts * sig_in[0];
        out_m4[1ull*(u64)H + row] += a1 * dts * sig_in[1];
        out_m4[2ull*(u64)H + row] += a2 * dts * sig_in[2];
        out_m4[3ull*(u64)H + row] += a3 * dts * sig_in[3];
    }
}

// Strided GDN kernels that read directly from fused [M, 12352] qkvzab buffer!
// a) gdn_conv_qk_strided_f32: grid=(64, 1, 1), block=(32, 1, 1)
extern "C" __global__ void gdn_conv_qk_strided_f32(
    const float* __restrict__ qkvzab,   // [M, 12352]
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
        const float* qt = qkvzab + (u64)t * 12352ull;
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
            float sc = is_k ? inv : (inv * 0.08838834764831845f);
            float* dst = (is_k ? kn : qn) + ((u64)t * 16ull + (u64)h) * 128ull;
            dst[lane] = yv[0] * sc; dst[lane + 32] = yv[1] * sc;
            dst[lane + 64] = yv[2] * sc; dst[lane + 96] = yv[3] * sc;
        } else {
            float* dst = vv + (u64)t * 4096ull + (u64)(group - 32) * 128ull;
            dst[lane] = yv[0]; dst[lane + 32] = yv[1];
            dst[lane + 64] = yv[2]; dst[lane + 96] = yv[3];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        conv_state[(u64)c[i] * 3 + 0] = s0[i];
        conv_state[(u64)c[i] * 3 + 1] = s1[i];
        conv_state[(u64)c[i] * 3 + 2] = s2[i];
    }
}

// b) gdn_temporal_bf16_strided_f32: grid=(32, 32, 1), block=(128, 1, 1)
extern "C" __global__ void gdn_temporal_bf16_strided_f32(
    const float* __restrict__ qn,       // [M, 16, 128]
    const float* __restrict__ kn,       // [M, 16, 128]
    const float* __restrict__ vv,       // [M, 32, 128]
    const float* __restrict__ qkvzab,   // [M, 12352] (a at +12288, b at +12320)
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
        const float* qt = qkvzab + (u64)t * 12352ull;
        float sp = fast_softplus(qt[12288 + head] + dt_h);
        float eg = fast_expf(-exp_Alog * sp);
        float beta = fast_sigmoid(qt[12320 + head]);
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

// c) gdn_rmsnorm_gated_strided_f32: grid=(32, M, 1), block=(32, 1, 1)
extern "C" __global__ void gdn_rmsnorm_gated_strided_f32(
    const float* __restrict__ core_out, // [M, 32, 128]
    const float* __restrict__ qkvzab,   // [M, 12352] (z at +8192)
    const float* __restrict__ norm_w,   // [128]
    float* __restrict__ gated_out       // [M, 32, 128]
) {
    u32 h = bid_x();
    u32 m = bid_y();
    u32 lane = tid_x();
    const float* cx = core_out + ((u64)m * 32ull + (u64)h) * 128ull;
    const float* cz = qkvzab + (u64)m * 12352ull + 8192ull + (u64)h * 128ull;
    float* co = gated_out + ((u64)m * 32ull + (u64)h) * 128ull;

    float v0 = cx[lane], v1 = cx[lane + 32], v2 = cx[lane + 64], v3 = cx[lane + 96];
    float ss = wave32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float inv = __builtin_amdgcn_rsqf(ss * (1.0f / 128.0f) + 1e-6f);

    co[lane]      = v0 * inv * norm_w[lane]      * fast_sigmoid(cz[lane]);
    co[lane + 32] = v1 * inv * norm_w[lane + 32] * fast_sigmoid(cz[lane + 32]);
    co[lane + 64] = v2 * inv * norm_w[lane + 64] * fast_sigmoid(cz[lane + 64]);
    co[lane + 96] = v3 * inv * norm_w[lane + 96] * fast_sigmoid(cz[lane + 96]);
}

// Batched QSA Q/K RMSNorm + partial RoPE + KV cache write (M tokens):
// grid=(18, M, 1), block=(32, 1, 1)
extern "C" __global__ void qsa_qk_norm_rope_kv_m(
    const float* __restrict__ q_raw,      // [M, 8192]
    const float* __restrict__ k_raw,      // [M, 512]
    const float* __restrict__ v_raw,      // [M, 512]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    const float* __restrict__ rope_cos_t, // [max_seq, 32]
    const float* __restrict__ rope_sin_t, // [max_seq, 32]
    float* __restrict__ q_post,           // [M, 16, 256]
    u16* __restrict__ k_cache,            // [max_seq, 2, 256] BF16
    u16* __restrict__ v_cache,            // [max_seq, 2, 256] BF16
    int start_pos
) {
    u32 b = bid_x();
    u32 m = bid_y();
    u32 lane = tid_x();
    int pos = start_pos + (int)m;
    int is_k = (b >= 16u);
    u32 h = is_k ? (b - 16u) : b;
    const float* src = is_k ? (k_raw + (u64)m * 512ull + (u64)h * 256ull)
                            : (q_raw + (u64)m * 8192ull + (u64)h * 512ull);
    const float* nw  = is_k ? k_norm_w : q_norm_w;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) { v[t] = src[lane + t * 32u]; ss += v[t] * v[t]; }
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
        float* dst = q_post + ((u64)m * 16ull + (u64)h) * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst[lane + t * 32u] = v[t];
    } else {
        u16* kd = k_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        u16* vd = v_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        const float* vs = v_raw + (u64)m * 512ull + (u64)h * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            u32 idx = lane + t * 32u;
            kd[idx] = f32_to_bf16(v[t]);
            vd[idx] = f32_to_bf16(vs[idx]);
        }
    }
}

// Batched QSA Causal Online-Softmax FlashAttention (works for any seq length & any M!):
// grid=(16, M, 1), block=(256, 1, 1) (8 waves cooperate over KV positions)
extern "C" __global__ void qsa_causal_attn_bf16_m(
    const float* __restrict__ q_post,     // [M, 16, 256]
    const float* __restrict__ q_raw,      // [M, 8192] (gate at h*512 + 256)
    const u16* __restrict__ k_cache,      // [max_seq, 2, 256] BF16
    const u16* __restrict__ v_cache,      // [max_seq, 2, 256] BF16
    float* __restrict__ attn_gated,       // [M, 16, 256]
    int start_pos
) {
    u32 h = bid_x();
    u32 m = bid_y();
    u32 tid = tid_x();
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 kv = h >> 3;
    int seq = start_pos + (int)m + 1;

    __shared__ float qsh[256];
    __shared__ float pacc[8][256];
    __shared__ float pmax[8];
    __shared__ float psum[8];

    qsh[tid] = q_post[((u64)m * 16ull + (u64)h) * 256ull + tid];
    barrier();

    float local_m = -1.0e30f;
    float local_l = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};

    for (int i = (int)warp; i < seq; i += 8) {
        const u16* k = k_cache + ((u64)i * 2ull + (u64)kv) * 256ull;
        const u16* v = v_cache + ((u64)i * 2ull + (u64)kv) * 256ull;
        float dot = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) dot += qsh[lane + t * 32u] * bf16_to_f32(k[lane + t * 32u]);
        dot = wave32_sum(dot) * 0.0625f;

        float new_m = (dot > local_m) ? dot : local_m;
        float exp_old = (local_l > 0.0f) ? fast_expf(local_m - new_m) : 0.0f;
        float exp_cur = fast_expf(dot - new_m);
        local_l = local_l * exp_old + exp_cur;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc[t] = acc[t] * exp_old + exp_cur * bf16_to_f32(v[lane + t * 32u]);
        }
        local_m = new_m;
    }

    if (lane == 0u) { pmax[warp] = local_m; psum[warp] = local_l; }
    #pragma unroll
    for (int t = 0; t < 8; ++t) pacc[warp][lane + t * 32u] = acc[t];
    barrier();

    float g_m = -1.0e30f;
    for (int w = 0; w < 8; ++w) if (pmax[w] > g_m) g_m = pmax[w];
    float g_l = 0.0f;
    float g_a = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (psum[w] > 0.0f) {
            float sc = fast_expf(pmax[w] - g_m);
            g_l += psum[w] * sc;
            g_a += pacc[w][tid] * sc;
        }
    }
    float sig = fast_sigmoid(q_raw[(u64)m * 8192ull + (u64)h * 512ull + 256ull + tid]);
    attn_gated[((u64)m * 16ull + (u64)h) * 256ull + tid] = (g_l > 0.0f ? (g_a / g_l) : 0.0f) * sig;
}

// Batched Argmax for M tokens: grid=(M, 1, 1), block=(256, 1, 1)
extern "C" __global__ void argmax_m(const float* __restrict__ logits, int n, int* __restrict__ out_toks) {
    u32 m = bid_x();
    u32 tid = tid_x();
    const float* row = logits + (u64)m * (u64)n;

    float best_v = -1.0e30f;
    int best_i = 0;
    for (int i = (int)tid; i < n; i += 256) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v; si[tid] = best_i;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < (u32)s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        barrier();
    }
    if (tid == 0u) out_toks[m] = si[0];
}


// ============================================================================
// 18. Grouped-Expert MoE Prefill Helpers + Batched Shared Gate Add
// ============================================================================

// Batched shared_gate_add_m: grid=(M, 1, 1), block=(256, 1, 1)
extern "C" __global__ void shared_gate_add_m(
    const float* __restrict__ x,        // [M, H]
    const float* __restrict__ gate_w,   // [H]
    const float* __restrict__ sh_out,   // [M, H]
    float* __restrict__ block_out,      // [M, H] inout
    int H
) {
    u32 m = bid_x();
    u32 tid = tid_x();
    const float* xm = x + (u64)m * (u64)H;
    float gd = 0.0f;
    for (int i = (int)tid; i < H; i += 256) gd += xm[i] * gate_w[i];
    gd = wave32_sum(gd);
    __shared__ float ws[8];
    if ((tid & 31u) == 0u) ws[tid >> 5] = gd;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ws[w];
        ws[0] = fast_sigmoid(tot);
    }
    barrier();
    float sig = ws[0];
    const float* sm = sh_out + (u64)m * (u64)H;
    float* bm = block_out + (u64)m * (u64)H;
    for (int i = (int)tid; i < H; i += 256) bm[i] += sm[i] * sig;
}

// Gather rows from F32 [M, H] -> BF16 [cnt, H] by token index list
// grid=((cnt * H + 255) / 256, 1, 1), block=(256, 1, 1)
extern "C" __global__ void gather_rows_f32_to_bf16(
    const float* __restrict__ src,    // [M, H]
    const int* __restrict__ tok_idx,  // [cnt]
    u16* __restrict__ dst_bf16,       // [cnt, H]
    int cnt,
    int H
) {
    int idx = (int)(bid_x() * 256u + tid_x());
    if (idx >= cnt * H) return;
    int r = idx / H;
    int c = idx - r * H;
    int t = tok_idx[r];
    dst_bf16[idx] = f32_to_bf16(src[(u64)t * (u64)H + (u64)c]);
}

// SiLU(gate_bf16) * up_bf16 -> out_bf16
extern "C" __global__ void silu_mul_bf16(
    const u16* __restrict__ g,
    const u16* __restrict__ u,
    u16* __restrict__ out,
    int n
) {
    int i = (int)(bid_x() * 256u + tid_x());
    if (i < n) {
        float gf = bf16_to_f32(g[i]);
        float uf = bf16_to_f32(u[i]);
        out[i] = f32_to_bf16(fast_silu(gf) * uf);
    }
}

// Scatter weighted-add from BF16 [cnt, H] into F32 [M, H] (no atomic needed per expert since tok_idx are unique per expert!)
// grid=((cnt * H + 255) / 256, 1, 1), block=(256, 1, 1)
extern "C" __global__ void scatter_wadd_bf16_to_f32(
    const u16* __restrict__ src_bf16, // [cnt, H]
    const int* __restrict__ tok_idx,  // [cnt]
    const float* __restrict__ tok_w,  // [cnt]
    float* __restrict__ dst_f32,      // [M, H] inout
    int cnt,
    int H
) {
    int idx = (int)(bid_x() * 256u + tid_x());
    if (idx >= cnt * H) return;
    int r = idx / H;
    int c = idx - r * H;
    int t = tok_idx[r];
    dst_f32[(u64)t * (u64)H + (u64)c] += bf16_to_f32(src_bf16[idx]) * tok_w[r];
}

// Zero F32 buffer: grid=((n+255)/256, 1, 1), block=(256, 1, 1)
extern "C" __global__ void zero_f32(float* __restrict__ dst, int n) {
    int i = (int)(bid_x() * 256u + tid_x());
    if (i < n) dst[i] = 0.0f;
}


// ============================================================================
// 19. Zero-Overhead 2-Launch Grouped-Expert NVFP4 MoE Prefill (Kills 71,680 launches!)
//     a) nvfp4_moe_grouped_gu_silu:   grid=(I/8, 256, 1), block=(256, 1, 1)
//     b) nvfp4_moe_grouped_down_wadd: grid=(H/16, 256, 1), block=(256, 1, 1)
// ============================================================================
extern "C" __global__ void nvfp4_moe_grouped_gu_silu(
    const u8* __restrict__ g_packed,   // [256, I, H/2]
    const u8* __restrict__ g_scales,   // [256, I, H/16]
    const float* __restrict__ g_ts,    // [256]
    const u8* __restrict__ u_packed,   // [256, I, H/2]
    const u8* __restrict__ u_scales,   // [256, I, H/16]
    const float* __restrict__ u_ts,    // [256]
    const int* __restrict__ offsets,   // [257]
    const int* __restrict__ tok_idx,   // [M * 8]
    const float* __restrict__ x,       // [M, H]
    float* __restrict__ inter_grp,     // [M * 8, I]
    int I,
    int H
) {
    u32 e = bid_y();
    int start = offsets[e];
    int end   = offsets[e + 1];
    if (start >= end) return;

    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);

    __shared__ f32x2 pair_lut[256];
    init_pair_lut(pair_lut, tid);
    barrier();
    if (row >= I) return;

    u64 p_stride = (u64)I * (u64)(H >> 1);
    u64 s_stride = (u64)I * (u64)(H >> 4);
    const u32* gp = reinterpret_cast<const u32*>(g_packed + (u64)e * p_stride + (u64)row * (u64)(H >> 1));
    const u8*  gs = g_scales + (u64)e * s_stride + (u64)row * (u64)(H >> 4);
    const u32* up = reinterpret_cast<const u32*>(u_packed + (u64)e * p_stride + (u64)row * (u64)(H >> 1));
    const u8*  us = u_scales + (u64)e * s_stride + (u64)row * (u64)(H >> 4);
    float gts = g_ts[e];
    float uts = u_ts[e];
    int nblocks = H >> 4;

    // Process 4 tokens at a time in registers -> 4x weight reuse per pass!
    int p = start;
    while (p + 4 <= end) {
        const f32x4* x0 = reinterpret_cast<const f32x4*>(x + (u64)tok_idx[p + 0] * (u64)H);
        const f32x4* x1 = reinterpret_cast<const f32x4*>(x + (u64)tok_idx[p + 1] * (u64)H);
        const f32x4* x2 = reinterpret_cast<const f32x4*>(x + (u64)tok_idx[p + 2] * (u64)H);
        const f32x4* x3 = reinterpret_cast<const f32x4*>(x + (u64)tok_idx[p + 3] * (u64)H);
        float g0=0,g1=0,g2=0,g3=0, u0=0,u1=0,u2=0,u3=0;
        for (int b = (int)lid; b < nblocks; b += 32) {
            u32 gw0 = gp[b*2], gw1 = gp[b*2+1]; float scg = fp8_e4m3_init(gs[b]);
            u32 uw0 = up[b*2], uw1 = up[b*2+1]; float scu = fp8_e4m3_init(us[b]);
            g0 += dot16_lut(gw0, gw1, &x0[b*4], pair_lut) * scg;
            g1 += dot16_lut(gw0, gw1, &x1[b*4], pair_lut) * scg;
            g2 += dot16_lut(gw0, gw1, &x2[b*4], pair_lut) * scg;
            g3 += dot16_lut(gw0, gw1, &x3[b*4], pair_lut) * scg;
            u0 += dot16_lut(uw0, uw1, &x0[b*4], pair_lut) * scu;
            u1 += dot16_lut(uw0, uw1, &x1[b*4], pair_lut) * scu;
            u2 += dot16_lut(uw0, uw1, &x2[b*4], pair_lut) * scu;
            u3 += dot16_lut(uw0, uw1, &x3[b*4], pair_lut) * scu;
        }
        g0 = wave32_sum(g0)*gts; g1 = wave32_sum(g1)*gts; g2 = wave32_sum(g2)*gts; g3 = wave32_sum(g3)*gts;
        u0 = wave32_sum(u0)*uts; u1 = wave32_sum(u1)*uts; u2 = wave32_sum(u2)*uts; u3 = wave32_sum(u3)*uts;
        if (lid == 0u) {
            inter_grp[(u64)(p + 0) * (u64)I + row] = fast_silu(g0) * u0;
            inter_grp[(u64)(p + 1) * (u64)I + row] = fast_silu(g1) * u1;
            inter_grp[(u64)(p + 2) * (u64)I + row] = fast_silu(g2) * u2;
            inter_grp[(u64)(p + 3) * (u64)I + row] = fast_silu(g3) * u3;
        }
        p += 4;
    }
    while (p < end) {
        const f32x4* x0 = reinterpret_cast<const f32x4*>(x + (u64)tok_idx[p] * (u64)H);
        float g0 = 0, u0 = 0;
        for (int b = (int)lid; b < nblocks; b += 32) {
            float scg = fp8_e4m3_init(gs[b]);
            float scu = fp8_e4m3_init(us[b]);
            g0 += dot16_lut(gp[b*2], gp[b*2+1], &x0[b*4], pair_lut) * scg;
            u0 += dot16_lut(up[b*2], up[b*2+1], &x0[b*4], pair_lut) * scu;
        }
        g0 = wave32_sum(g0) * gts;
        u0 = wave32_sum(u0) * uts;
        if (lid == 0u) inter_grp[(u64)p * (u64)I + row] = fast_silu(g0) * u0;
        p += 1;
    }
}

extern "C" __global__ void nvfp4_moe_grouped_down_wadd(
    const u8* __restrict__ d_packed,   // [256, H, I/2]
    const u8* __restrict__ d_scales,   // [256, H, I/16]
    const float* __restrict__ d_ts,    // [256]
    const int* __restrict__ offsets,   // [257]
    const int* __restrict__ tok_idx,   // [M * 8]
    const float* __restrict__ tok_w,   // [M * 8]
    const float* __restrict__ inter_grp, // [M * 8, I]
    float* __restrict__ out,           // [M, H] inout (atomicAdd)
    int H,
    int I
) {
    u32 e = bid_y();
    int start = offsets[e];
    int end   = offsets[e + 1];
    if (start >= end) return;

    u32 tid = tid_x();
    u32 hwid = tid >> 4, hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f32x2 pair_lut[256];
    init_pair_lut(pair_lut, tid);
    barrier();
    if (row >= H) return;

    u64 p_stride = (u64)H * (u64)(I >> 1);
    u64 s_stride = (u64)H * (u64)(I >> 4);
    const u32* dp = reinterpret_cast<const u32*>(d_packed + (u64)e * p_stride + (u64)row * (u64)(I >> 1));
    const u8*  ds = d_scales + (u64)e * s_stride + (u64)row * (u64)(I >> 4);
    float dts = d_ts[e];
    int nblocks = I >> 4;

    int p = start;
    while (p + 4 <= end) {
        const f32x4* i0 = reinterpret_cast<const f32x4*>(inter_grp + (u64)(p + 0) * (u64)I);
        const f32x4* i1 = reinterpret_cast<const f32x4*>(inter_grp + (u64)(p + 1) * (u64)I);
        const f32x4* i2 = reinterpret_cast<const f32x4*>(inter_grp + (u64)(p + 2) * (u64)I);
        const f32x4* i3 = reinterpret_cast<const f32x4*>(inter_grp + (u64)(p + 3) * (u64)I);
        float a0=0,a1=0,a2=0,a3=0;
        for (int b = (int)hlane; b < nblocks; b += 16) {
            u32 w0 = dp[b*2], w1 = dp[b*2+1];
            float sc = fp8_e4m3_init(ds[b]);
            a0 += dot16_lut(w0, w1, &i0[b*4], pair_lut) * sc;
            a1 += dot16_lut(w0, w1, &i1[b*4], pair_lut) * sc;
            a2 += dot16_lut(w0, w1, &i2[b*4], pair_lut) * sc;
            a3 += dot16_lut(w0, w1, &i3[b*4], pair_lut) * sc;
        }
        a0 = wave16_sum(a0) * dts; a1 = wave16_sum(a1) * dts;
        a2 = wave16_sum(a2) * dts; a3 = wave16_sum(a3) * dts;
        if (hlane == 0u) {
            __atomic_fetch_add(&out[(u64)tok_idx[p + 0] * (u64)H + row], a0 * tok_w[p + 0], __ATOMIC_RELAXED);
            __atomic_fetch_add(&out[(u64)tok_idx[p + 1] * (u64)H + row], a1 * tok_w[p + 1], __ATOMIC_RELAXED);
            __atomic_fetch_add(&out[(u64)tok_idx[p + 2] * (u64)H + row], a2 * tok_w[p + 2], __ATOMIC_RELAXED);
            __atomic_fetch_add(&out[(u64)tok_idx[p + 3] * (u64)H + row], a3 * tok_w[p + 3], __ATOMIC_RELAXED);
        }
        p += 4;
    }
    while (p < end) {
        const f32x4* i0 = reinterpret_cast<const f32x4*>(inter_grp + (u64)p * (u64)I);
        float a0 = 0;
        for (int b = (int)hlane; b < nblocks; b += 16) {
            float sc = fp8_e4m3_init(ds[b]);
            a0 += dot16_lut(dp[b*2], dp[b*2+1], &i0[b*4], pair_lut) * sc;
        }
        a0 = wave16_sum(a0) * dts;
        if (hlane == 0u) {
            __atomic_fetch_add(&out[(u64)tok_idx[p] * (u64)H + row], a0 * tok_w[p], __ATOMIC_RELAXED);
        }
        p += 1;
    }
}


// ============================================================================
// 20. DFlash2 5-Layer Speculative Draft Kernels (BLOCK=4, H=2048, HEADS=16, KVH=2, HD=128)
// ============================================================================

// df_rmsnorm_f32: grid=(M, 1, 1), block=(256, 1, 1) (standard Qwen3 weight, NOT 1+w!)
extern "C" __global__ void df_rmsnorm_f32(
    const float* __restrict__ x,      // [M, D]
    const float* __restrict__ w,      // [D]
    float* __restrict__ y,            // [M, D]
    int D
) {
    u32 m = bid_x();
    u32 tid = tid_x();
    const float* xm = x + (u64)m * (u64)D;
    float* ym = y + (u64)m * (u64)D;
    float ss = 0.0f;
    for (int i = (int)tid; i < D; i += 256) { float v = xm[i]; ss += v * v; }
    ss = wave32_sum(ss);
    __shared__ float ws[8];
    if ((tid & 31u) == 0u) ws[tid >> 5] = ss;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += ws[k];
        ws[0] = __builtin_amdgcn_rsqf(tot / (float)D + 1e-6f);
    }
    barrier();
    float inv = ws[0];
    for (int i = (int)tid; i < D; i += 256) ym[i] = xm[i] * inv * w[i];
}

// df_add_rmsnorm_f32: r += x; y = rmsnorm(r, w) — grid=(M, 1, 1), block=(256, 1, 1)
extern "C" __global__ void df_add_rmsnorm_f32(
    const float* __restrict__ x,      // [M, D]
    float* __restrict__ r,            // [M, D] inout
    const float* __restrict__ w,      // [D]
    float* __restrict__ y,            // [M, D]
    int D
) {
    u32 m = bid_x();
    u32 tid = tid_x();
    const float* xm = x + (u64)m * (u64)D;
    float* rm = r + (u64)m * (u64)D;
    float* ym = y + (u64)m * (u64)D;
    float ss = 0.0f;
    for (int i = (int)tid; i < D; i += 256) {
        float v = rm[i] + xm[i];
        rm[i] = v;
        ss += v * v;
    }
    ss = wave32_sum(ss);
    __shared__ float ws[8];
    if ((tid & 31u) == 0u) ws[tid >> 5] = ss;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += ws[k];
        ws[0] = __builtin_amdgcn_rsqf(tot / (float)D + 1e-6f);
    }
    barrier();
    float inv = ws[0];
    for (int i = (int)tid; i < D; i += 256) ym[i] = rm[i] * inv * w[i];
}

// df_conv_k: exact match to dflash2_a4.cu conv_k! grid=(BLOCK, 8, 1), block=(256, 1, 1)
extern "C" __global__ void df_conv_k(
    const float* __restrict__ x,      // [BLOCK, 2048]
    const float* __restrict__ raw,    // [BLOCK, 512]
    const u16* __restrict__ base,     // [2, 2, 2048] BF16 (side*2*2048)
    float* __restrict__ y,            // [BLOCK, 2048]
    int side,
    int block_sz
) {
    int t = (int)bid_x();
    int c = (int)(bid_y() * 256u + tid_x());
    if (c >= 2048) return;
    int pos = t % block_sz;
    int g = c >> 4;
    const u16* bside = base + (u64)side * 4096ull;
    float acc = 0.0f;
    for (int tap = 0; tap < 2; ++tap) {
        if (pos < tap) continue;
        float b = bf16_to_f32(bside[(u64)tap * 2048ull + (u64)c]);
        float d = raw[(u64)t * 512ull + (u64)side * 256ull + (u64)tap * 128ull + (u64)g];
        acc += (b + d) * x[(u64)(t - tap) * 2048ull + (u64)c];
    }
    y[(u64)t * 2048ull + (u64)c] = acc;
}

// df_rms_rope_hd128: per-head RMSNorm (HD=128) + full NeoX RoPE (HD=128, theta=10M)
// grid=(M * n_heads, 1, 1), block=(128, 1, 1)
extern "C" __global__ void df_rms_rope_hd128(
    float* __restrict__ x,            // [M, n_heads, 128] inout
    const float* __restrict__ nw,     // [128]
    const float* __restrict__ cos_t,  // [max_seq, 64]
    const float* __restrict__ sin_t,  // [max_seq, 64]
    int n_heads,
    int start_pos
) {
    int idx = (int)bid_x();
    int m = idx / n_heads;
    int pos = start_pos + m;
    u32 d = tid_x();
    float* v = x + (u64)idx * 128ull;

    __shared__ float s[128];
    float val = v[d];
    s[d] = val * val;
    barrier();
    if (d < 64u) s[d] += s[d + 64u]; barrier();
    if (d < 32u) s[d] += s[d + 32u]; barrier();
    if (d < 16u) s[d] += s[d + 16u]; barrier();
    if (d < 8u)  s[d] += s[d + 8u];  barrier();
    if (d < 4u)  s[d] += s[d + 4u];  barrier();
    if (d < 2u)  s[d] += s[d + 2u];  barrier();
    if (d == 0u) s[0] = __builtin_amdgcn_rsqf((s[0] + s[1]) * (1.0f / 128.0f) + 1e-6f);
    barrier();

    float xn = val * s[0] * nw[d];
    s[d] = xn;
    barrier();

    if (d < 64u) {
        float c = cos_t[(u64)pos * 64ull + d];
        float si = sin_t[(u64)pos * 64ull + d];
        float x1 = s[d];
        float x2 = s[d + 64u];
        v[d]      = x1 * c - x2 * si;
        v[d + 64] = x2 * c + x1 * si;
    }
}

// df_attn_gqa_f32: DFlash2 sliding-window (2048) bidirectional-block GQA (16 Q, 2 KV, HD=128)
// grid=(BLOCK, 16, 1), block=(128, 1, 1)
extern "C" __global__ void df_attn_gqa_f32(
    const float* __restrict__ q,      // [BLOCK, 16, 128]
    const float* __restrict__ ck,     // [max_seq, 2, 128]
    const float* __restrict__ cv,     // [max_seq, 2, 128]
    float* __restrict__ out,          // [BLOCK, 16, 128]
    int nctx,
    int block_sz
) {
    int t = (int)bid_x();
    int h = (int)bid_y();
    int d = (int)tid_x();
    int kvh = h >> 3;
    int S = nctx + block_sz;
    int qpos = nctx + t;
    int s0 = (qpos >= 2047) ? (qpos - 2047) : 0;

    const float* qq = q + ((u64)t * 16ull + (u64)h) * 128ull;
    float qv = qq[d];
    float scale = 0.08838834764831845f; // 1/sqrt(128)

    __shared__ float red[128];
    float mx = -1.0e30f;
    float lsum = 0.0f;
    float acc = 0.0f;

    for (int s = s0; s <= qpos && s < S; ++s) {
        const float* kk = ck + ((u64)s * 2ull + (u64)kvh) * 128ull;
        red[d] = qv * kk[d];
        barrier();
        if (d < 64) red[d] += red[d + 64]; barrier();
        if (d < 32) red[d] += red[d + 32]; barrier();
        if (d < 16) red[d] += red[d + 16]; barrier();
        if (d < 8)  red[d] += red[d + 8];  barrier();
        if (d < 4)  red[d] += red[d + 4];  barrier();
        if (d < 2)  red[d] += red[d + 2];  barrier();
        float dot = (red[0] + red[1]) * scale;
        barrier();

        float new_m = (dot > mx) ? dot : mx;
        float e_old = (lsum > 0.0f) ? fast_expf(mx - new_m) : 0.0f;
        float e_cur = fast_expf(dot - new_m);
        lsum = lsum * e_old + e_cur;
        const float* vv = cv + ((u64)s * 2ull + (u64)kvh) * 128ull;
        acc = acc * e_old + e_cur * vv[d];
        mx = new_m;
    }
    out[((u64)t * 16ull + (u64)h) * 128ull + (u64)d] = (lsum > 0.0f) ? (acc / lsum) : 0.0f;
}


// ============================================================================
// 21. Dynamic-Pos Batched QSA Kernels (for 1-Launch HipGraphExec M=4 Verify!)
// ============================================================================
extern "C" __global__ void qsa_qk_norm_rope_kv_m_dyn(
    const float* __restrict__ q_raw,      // [M, 8192]
    const float* __restrict__ k_raw,      // [M, 512]
    const float* __restrict__ v_raw,      // [M, 512]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    const float* __restrict__ rope_cos_t, // [max_seq, 32]
    const float* __restrict__ rope_sin_t, // [max_seq, 32]
    float* __restrict__ q_post,           // [M, 16, 256]
    u16* __restrict__ k_cache,            // [max_seq, 2, 256] BF16
    u16* __restrict__ v_cache,            // [max_seq, 2, 256] BF16
    const int* __restrict__ d_pos         // [1] start_pos
) {
    int start_pos = d_pos[0];
    u32 b = bid_x();
    u32 m = bid_y();
    u32 lane = tid_x();
    int pos = start_pos + (int)m;
    int is_k = (b >= 16u);
    u32 h = is_k ? (b - 16u) : b;
    const float* src = is_k ? (k_raw + (u64)m * 512ull + (u64)h * 256ull)
                            : (q_raw + (u64)m * 8192ull + (u64)h * 512ull);
    const float* nw  = is_k ? k_norm_w : q_norm_w;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) { v[t] = src[lane + t * 32u]; ss += v[t] * v[t]; }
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
        float* dst = q_post + ((u64)m * 16ull + (u64)h) * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst[lane + t * 32u] = v[t];
    } else {
        u16* kd = k_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        u16* vd = v_cache + ((u64)pos * 2ull + (u64)h) * 256ull;
        const float* vs = v_raw + (u64)m * 512ull + (u64)h * 256ull;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            u32 idx = lane + t * 32u;
            kd[idx] = f32_to_bf16(v[t]);
            vd[idx] = f32_to_bf16(vs[idx]);
        }
    }
}

extern "C" __global__ void qsa_causal_attn_bf16_m_dyn(
    const float* __restrict__ q_post,     // [M, 16, 256]
    const float* __restrict__ q_raw,      // [M, 8192]
    const u16* __restrict__ k_cache,      // [max_seq, 2, 256] BF16
    const u16* __restrict__ v_cache,      // [max_seq, 2, 256] BF16
    float* __restrict__ attn_gated,       // [M, 16, 256]
    const int* __restrict__ d_pos         // [1] start_pos
) {
    int start_pos = d_pos[0];
    u32 h = bid_x();
    u32 m = bid_y();
    u32 tid = tid_x();
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 kv = h >> 3;
    int seq = start_pos + (int)m + 1;

    __shared__ float qsh[256];
    __shared__ float pacc[8][256];
    __shared__ float pmax[8];
    __shared__ float psum[8];

    qsh[tid] = q_post[((u64)m * 16ull + (u64)h) * 256ull + tid];
    barrier();

    float local_m = -1.0e30f;
    float local_l = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};

    for (int i = (int)warp; i < seq; i += 8) {
        const u16* k = k_cache + ((u64)i * 2ull + (u64)kv) * 256ull;
        const u16* v = v_cache + ((u64)i * 2ull + (u64)kv) * 256ull;
        float dot = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) dot += qsh[lane + t * 32u] * bf16_to_f32(k[lane + t * 32u]);
        dot = wave32_sum(dot) * 0.0625f;

        float new_m = (dot > local_m) ? dot : local_m;
        float exp_old = (local_l > 0.0f) ? fast_expf(local_m - new_m) : 0.0f;
        float exp_cur = fast_expf(dot - new_m);
        local_l = local_l * exp_old + exp_cur;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc[t] = acc[t] * exp_old + exp_cur * bf16_to_f32(v[lane + t * 32u]);
        }
        local_m = new_m;
    }

    if (lane == 0u) { pmax[warp] = local_m; psum[warp] = local_l; }
    #pragma unroll
    for (int t = 0; t < 8; ++t) pacc[warp][lane + t * 32u] = acc[t];
    barrier();

    float g_m = -1.0e30f;
    for (int w = 0; w < 8; ++w) if (pmax[w] > g_m) g_m = pmax[w];
    float g_l = 0.0f;
    float g_a = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (psum[w] > 0.0f) {
            float sc = fast_expf(pmax[w] - g_m);
            g_l += psum[w] * sc;
            g_a += pacc[w][tid] * sc;
        }
    }
    float sig = fast_sigmoid(q_raw[(u64)m * 8192ull + (u64)h * 512ull + 256ull + tid]);
    attn_gated[((u64)m * 16ull + (u64)h) * 256ull + tid] = (g_l > 0.0f ? (g_a / g_l) : 0.0f) * sig;
}


// ============================================================================
// 22. High-Throughput LDS-Shared NVFP4->WMMA Grouped-Expert MoE Prefill (gfx1151!)
//     - Precomputed 1 KB pair_lut in LDS (eliminates e2m1_init in K-loop!)
//     - Shared x_bf16[32][16] in LDS (loaded ONCE by 128 threads, reused across 128 output rows = 8x less X traffic!)
//     - 4 waves x 2 N-tiles (32 rows/wave) x 2 M-tiles (32 tokens) = 4-8 WMMA ops/wave per K-block!
//     - ZERO atomics!
// ============================================================================
typedef short i16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8  __attribute__((ext_vector_type(8)));

static __device__ inline i16x16 load_nvfp4_blk16_lut(const u32* p32, u8 sc_byte, const f32x2* pair_lut) {
    float sc = fp8_e4m3_init(sc_byte);
    u32 w0 = p32[0];
    u32 w1 = p32[1];
    i16x16 v;
    f32x2 p0 = pair_lut[w0 & 0xFFu];
    f32x2 p1 = pair_lut[(w0 >> 8) & 0xFFu];
    f32x2 p2 = pair_lut[(w0 >> 16) & 0xFFu];
    f32x2 p3 = pair_lut[w0 >> 24];
    f32x2 p4 = pair_lut[w1 & 0xFFu];
    f32x2 p5 = pair_lut[(w1 >> 8) & 0xFFu];
    f32x2 p6 = pair_lut[(w1 >> 16) & 0xFFu];
    f32x2 p7 = pair_lut[w1 >> 24];
    v[0]  = (short)f32_to_bf16(p0.x * sc); v[1]  = (short)f32_to_bf16(p0.y * sc);
    v[2]  = (short)f32_to_bf16(p1.x * sc); v[3]  = (short)f32_to_bf16(p1.y * sc);
    v[4]  = (short)f32_to_bf16(p2.x * sc); v[5]  = (short)f32_to_bf16(p2.y * sc);
    v[6]  = (short)f32_to_bf16(p3.x * sc); v[7]  = (short)f32_to_bf16(p3.y * sc);
    v[8]  = (short)f32_to_bf16(p4.x * sc); v[9]  = (short)f32_to_bf16(p4.y * sc);
    v[10] = (short)f32_to_bf16(p5.x * sc); v[11] = (short)f32_to_bf16(p5.y * sc);
    v[12] = (short)f32_to_bf16(p6.x * sc); v[13] = (short)f32_to_bf16(p6.y * sc);
    v[14] = (short)f32_to_bf16(p7.x * sc); v[15] = (short)f32_to_bf16(p7.y * sc);
    return v;
}

// grid=(I/64, 256, 1), block=(128, 1, 1): 4 waves x 16 rows = 64 rows/WG, x_bf16[32][16] shared in LDS!
extern "C" __global__ void nvfp4_moe_grouped_wmma_gu_silu(
    const u8* __restrict__ g_packed,   // [256, I, H/2]
    const u8* __restrict__ g_scales,   // [256, I, H/16]
    const float* __restrict__ g_ts,    // [256]
    const u8* __restrict__ u_packed,   // [256, I, H/2]
    const u8* __restrict__ u_scales,   // [256, I, H/16]
    const float* __restrict__ u_ts,    // [256]
    const int* __restrict__ offsets,   // [257]
    const int* __restrict__ tok_idx,   // [M * 8]
    const float* __restrict__ x,       // [M, H]
    float* __restrict__ inter_grp,     // [M * 8, I]
    int I,
    int H
) {
    u32 e = bid_y();
    int start = offsets[e];
    int end   = offsets[e + 1];
    if (start >= end) return;

    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    u32 r   = lid & 15u;
    u32 half = lid >> 4;
    int row = (int)(bid_x() * 64u + wid * 16u + r);

    __shared__ f32x2 pair_lut[256];
    __shared__ short sX[32][16];
    __shared__ int sTok[32];
    pair_lut[tid]       = { e2m1_init(tid & 15u), e2m1_init((tid >> 4) & 15u) };
    pair_lut[tid + 128] = { e2m1_init((tid + 128u) & 15u), e2m1_init(((tid + 128u) >> 4) & 15u) };
    barrier();

    u64 p_stride = (u64)I * (u64)(H >> 1);
    u64 s_stride = (u64)I * (u64)(H >> 4);
    const u32* gp = reinterpret_cast<const u32*>(g_packed + (u64)e * p_stride + (u64)row * (u64)(H >> 1));
    const u8*  gs = g_scales + (u64)e * s_stride + (u64)row * (u64)(H >> 4);
    const u32* up = reinterpret_cast<const u32*>(u_packed + (u64)e * p_stride + (u64)row * (u64)(H >> 1));
    const u8*  us = u_scales + (u64)e * s_stride + (u64)row * (u64)(H >> 4);
    float gts = g_ts[e];
    float uts = u_ts[e];
    int nblocks = H >> 4;

    u32 xm_row = tid >> 2;         // 0..31 (token within 32-tile)
    u32 xm_col4 = (tid & 3u) * 4u; // 0, 4, 8, 12

    for (int p = start; p < end; p += 32) {
        int has1 = (end - p > 16);
        if (tid < 32u) {
            sTok[tid] = (p + (int)tid < end) ? tok_idx[p + (int)tid] : tok_idx[start];
        }
        barrier();
        const float* x_load = x + (u64)sTok[xm_row] * (u64)H;

        f32x8 g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
        f32x8 u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};

        for (int b = 0; b < nblocks; ++b) {
            // Cooperative coalesced load: 128 threads load 32x16 = 512 floats (1 f32x4 per thread!)
            f32x4 q = *reinterpret_cast<const f32x4*>(x_load + b * 16 + (int)xm_col4);
            sX[xm_row][xm_col4 + 0] = (short)f32_to_bf16(q.x);
            sX[xm_row][xm_col4 + 1] = (short)f32_to_bf16(q.y);
            sX[xm_row][xm_col4 + 2] = (short)f32_to_bf16(q.z);
            sX[xm_row][xm_col4 + 3] = (short)f32_to_bf16(q.w);
            barrier();

            i16x16 fa0;
#pragma unroll
            for (int j = 0; j < 16; ++j) fa0[j] = sX[r][j];
            i16x16 fg  = load_nvfp4_blk16_lut(&gp[b * 2], gs[b], pair_lut);
            i16x16 fu  = load_nvfp4_blk16_lut(&up[b * 2], us[b], pair_lut);
            g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg, g0);
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fu, u0);
            if (has1) {
                i16x16 fa1;
#pragma unroll
                for (int j = 0; j < 16; ++j) fa1[j] = sX[16u + r][j];
                g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg, g1);
                u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fu, u1);
            }
            barrier();
        }
        if (row < I) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int m0 = p + (int)(half + (u32)j * 2u);
                if (m0 < end) inter_grp[(u64)m0 * (u64)I + (u64)row] = fast_silu(g0[j] * gts) * (u0[j] * uts);
                if (has1) {
                    int m1 = p + 16 + (int)(half + (u32)j * 2u);
                    if (m1 < end) inter_grp[(u64)m1 * (u64)I + (u64)row] = fast_silu(g1[j] * gts) * (u1[j] * uts);
                }
            }
        }
    }
}

// grid=(H/128, 256, 1), block=(128, 1, 1): 4 waves x 32 rows = 128 rows/WG! Cuts inter_grp reads 8x!
extern "C" __global__ void nvfp4_moe_grouped_wmma_down(
    const u8* __restrict__ d_packed,     // [256, H, I/2]
    const u8* __restrict__ d_scales,     // [256, H, I/16]
    const float* __restrict__ d_ts,      // [256]
    const int* __restrict__ offsets,     // [257]
    const float* __restrict__ inter_grp, // [M * 8, I]
    float* __restrict__ out_grp,         // [M * 8, H]
    int H,
    int I
) {
    u32 e = bid_y();
    int start = offsets[e];
    int end   = offsets[e + 1];
    if (start >= end) return;

    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    u32 r   = lid & 15u;
    u32 half = lid >> 4;
    int row0 = (int)(bid_x() * 128u + wid * 32u + r);
    int row1 = row0 + 16;

    __shared__ f32x2 pair_lut[256];
    __shared__ short sX[32][16];
    pair_lut[tid]       = { e2m1_init(tid & 15u), e2m1_init((tid >> 4) & 15u) };
    pair_lut[tid + 128] = { e2m1_init((tid + 128u) & 15u), e2m1_init(((tid + 128u) >> 4) & 15u) };
    barrier();

    u64 p_stride = (u64)H * (u64)(I >> 1);
    u64 s_stride = (u64)H * (u64)(I >> 4);
    const u32* dp0 = reinterpret_cast<const u32*>(d_packed + (u64)e * p_stride + (u64)row0 * (u64)(I >> 1));
    const u8*  ds0 = d_scales + (u64)e * s_stride + (u64)row0 * (u64)(I >> 4);
    const u32* dp1 = reinterpret_cast<const u32*>(d_packed + (u64)e * p_stride + (u64)row1 * (u64)(I >> 1));
    const u8*  ds1 = d_scales + (u64)e * s_stride + (u64)row1 * (u64)(I >> 4);
    float dts = d_ts[e];
    int nblocks = I >> 4;

    u32 xm_row = tid >> 2;
    u32 xm_col4 = (tid & 3u) * 4u;

    for (int p = start; p < end; p += 32) {
        int has1 = (end - p > 16);
        int i_idx = (p + (int)xm_row < end) ? (p + (int)xm_row) : start;
        const float* x_load = inter_grp + (u64)i_idx * (u64)I;

        f32x8 a00 = {0,0,0,0,0,0,0,0}, a01 = {0,0,0,0,0,0,0,0};
        f32x8 a10 = {0,0,0,0,0,0,0,0}, a11 = {0,0,0,0,0,0,0,0};
        for (int b = 0; b < nblocks; ++b) {
            f32x4 q = *reinterpret_cast<const f32x4*>(x_load + b * 16 + (int)xm_col4);
            sX[xm_row][xm_col4 + 0] = (short)f32_to_bf16(q.x);
            sX[xm_row][xm_col4 + 1] = (short)f32_to_bf16(q.y);
            sX[xm_row][xm_col4 + 2] = (short)f32_to_bf16(q.z);
            sX[xm_row][xm_col4 + 3] = (short)f32_to_bf16(q.w);
            barrier();

            i16x16 fa0;
#pragma unroll
            for (int j = 0; j < 16; ++j) fa0[j] = sX[r][j];
            i16x16 fd0 = load_nvfp4_blk16_lut(&dp0[b * 2], ds0[b], pair_lut);
            i16x16 fd1 = load_nvfp4_blk16_lut(&dp1[b * 2], ds1[b], pair_lut);
            a00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fd0, a00);
            a01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fd1, a01);
            if (has1) {
                i16x16 fa1;
#pragma unroll
                for (int j = 0; j < 16; ++j) fa1[j] = sX[16u + r][j];
                a10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fd0, a10);
                a11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fd1, a11);
            }
            barrier();
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m0 = p + (int)(half + (u32)j * 2u);
            if (m0 < end) {
                out_grp[(u64)m0 * (u64)H + (u64)row0] = a00[j] * dts;
                out_grp[(u64)m0 * (u64)H + (u64)row1] = a01[j] * dts;
            }
            if (has1) {
                int m1 = p + 16 + (int)(half + (u32)j * 2u);
                if (m1 < end) {
                    out_grp[(u64)m1 * (u64)H + (u64)row0] = a10[j] * dts;
                    out_grp[(u64)m1 * (u64)H + (u64)row1] = a11[j] * dts;
                }
            }
        }
    }
}

extern "C" __global__ void moe_reduce_top8_f32(
    const float* __restrict__ out_grp,    // [M * 8, H]
    const int* __restrict__ tok_to_grp,   // [M * 8]
    const float* __restrict__ top8_w,     // [M * 8]
    float* __restrict__ block_out,        // [M, H]
    int H
) {
    u32 m = bid_x();
    int d = (int)(bid_y() * 256u + tid_x());
    if (d >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int g = tok_to_grp[(u64)m * 8ull + (u64)k];
        float w = top8_w[(u64)m * 8ull + (u64)k];
        acc += out_grp[(u64)g * (u64)H + (u64)d] * w;
    }
    block_out[(u64)m * (u64)H + (u64)d] = acc;
}


// ============================================================================
// 23. Strided-Batched hipBLASLt MoE Prefill Helpers (Zero Atomics!)
// ============================================================================

// Gather x[M, H] -> A_bmm[256, cap, H] BF16 using bmm_tok_idx[256 * cap] (-1 => zero)
// grid=((256 * cap * H + 255) / 256, 1, 1), block=(256, 1, 1)
extern "C" __global__ void gather_bmm_f32_to_bf16(
    const float* __restrict__ x,          // [M, H]
    const int* __restrict__ bmm_tok_idx,  // [256 * cap] (-1 for padding)
    u16* __restrict__ dst_bf16,           // [256 * cap, H]
    int total_rows,
    int H
) {
    u64 idx = (u64)bid_x() * 256ull + (u64)tid_x();
    u64 tot = (u64)total_rows * (u64)H;
    if (idx >= tot) return;
    int r = (int)(idx / (u64)H);
    int c = (int)(idx - (u64)r * (u64)H);
    int t = bmm_tok_idx[r];
    dst_bf16[idx] = (t >= 0) ? f32_to_bf16(x[(u64)t * (u64)H + (u64)c]) : (u16)0;
}

// Non-atomic Top-8 weighted reduction from O_bmm[256 * cap, H] BF16 -> block_out[M, H] F32
// grid=(M, H/256, 1), block=(256, 1, 1)
extern "C" __global__ void reduce_top8_bmm_bf16(
    const u16* __restrict__ o_bmm,        // [256 * cap, H] BF16
    const int* __restrict__ tok_to_bmm,   // [M * 8] row index in [0..256*cap)
    const float* __restrict__ top8_w,     // [M * 8]
    float* __restrict__ block_out,        // [M, H]
    int H
) {
    u32 m = bid_x();
    int d = (int)(bid_y() * 256u + tid_x());
    if (d >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int r = tok_to_bmm[(u64)m * 8ull + (u64)k];
        if (r >= 0) {
            float w = top8_w[(u64)m * 8ull + (u64)k];
            acc += bf16_to_f32(o_bmm[(u64)r * (u64)H + (u64)d]) * w;
        }
    }
    block_out[(u64)m * (u64)H + (u64)d] = acc;
}


// Vectorized u32x4 NVFP4->BF16 dequantizer for `tile_e` experts with EXACT per-expert ts[e0 + e]!
// grid=((tile_e * N * K + 2047) / 2048, 1, 1), block=(128, 1, 1)
extern "C" __global__ void nvfp4_dequant_experts_bf16(
    const u8* __restrict__ packed,    // [tile_e, N, K/2] (already offset to e0)
    const u8* __restrict__ scales,    // [tile_e, N, K/16] (already offset to e0)
    const float* __restrict__ ts_arr, // [tile_e] (already offset to e0)
    u16* __restrict__ out_bf16,       // [tile_e, N, K]
    int tile_e,
    int N,
    int K
) {
    __shared__ f32x2 pair_lut[256];
    u32 t = tid_x();
    pair_lut[t]       = { e2m1_init(t & 15u), e2m1_init((t >> 4) & 15u) };
    pair_lut[t + 128] = { e2m1_init((t + 128u) & 15u), e2m1_init(((t + 128u) >> 4) & 15u) };
    barrier();

    u64 blk = (u64)bid_x() * 128ull + (u64)t;
    u64 blks_per_e = ((u64)N * (u64)K) >> 4;
    u64 total_blks = (u64)tile_e * blks_per_e;
    if (blk >= total_blks) return;

    int e = (int)(blk / blks_per_e);
    float s = fp8_e4m3_init(scales[blk]) * ts_arr[e];
    const u32* p32 = reinterpret_cast<const u32*>(packed + blk * 8ull);
    u32 w0 = p32[0];
    u32 w1 = p32[1];
    f32x2 p0 = pair_lut[w0 & 0xFFu];
    f32x2 p1 = pair_lut[(w0 >> 8) & 0xFFu];
    f32x2 p2 = pair_lut[(w0 >> 16) & 0xFFu];
    f32x2 p3 = pair_lut[w0 >> 24];
    f32x2 p4 = pair_lut[w1 & 0xFFu];
    f32x2 p5 = pair_lut[(w1 >> 8) & 0xFFu];
    f32x2 p6 = pair_lut[(w1 >> 16) & 0xFFu];
    f32x2 p7 = pair_lut[w1 >> 24];

    u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16 + blk * 16ull);
    dst4[0] = { pack_2bf16(p0.x * s, p0.y * s), pack_2bf16(p1.x * s, p1.y * s),
                pack_2bf16(p2.x * s, p2.y * s), pack_2bf16(p3.x * s, p3.y * s) };
    dst4[1] = { pack_2bf16(p4.x * s, p4.y * s), pack_2bf16(p5.x * s, p5.y * s),
                pack_2bf16(p6.x * s, p6.y * s), pack_2bf16(p7.x * s, p7.y * s) };
}


// ============================================================================
// 24. QSA hipBLASLt WMMA Causal Attention Helpers (10x faster than scalar!)
// ============================================================================

// Pack Q[c, 16, 256] -> q_kv[2, 8, c, 256] BF16, K/V[c, 2, 256] -> kv_pack[2, c, 256] BF16
// grid=((c * 16 * 256 + 255)/256, 1, 1), block=(256, 1, 1)
extern "C" __global__ void qsa_pack_q_bf16(
    const float* __restrict__ q_post,  // [c, 16, 256] F32
    u16* __restrict__ q_kv,            // [2, 8, c, 256] BF16
    int c
) {
    u64 idx = (u64)bid_x() * 256ull + (u64)tid_x();
    u64 tot = (u64)c * 16ull * 256ull;
    if (idx >= tot) return;
    u64 d = idx & 255ull;
    u64 mh = idx >> 8;
    u64 h = mh & 15ull;
    u64 m = mh >> 4;
    u64 kv = h >> 3;
    u64 hl = h & 7ull;
    u64 dst = ((kv * 8ull + hl) * (u64)c + m) * 256ull + d;
    q_kv[dst] = f32_to_bf16(q_post[idx]);
}

extern "C" __global__ void qsa_pack_kv_bf16(
    const u16* __restrict__ k_cache,   // [max_seq, 2, 256] BF16
    const u16* __restrict__ v_cache,   // [max_seq, 2, 256] BF16
    u16* __restrict__ k_pack,          // [2, c, 256] BF16
    u16* __restrict__ v_pack,          // [2, c, 256] BF16
    int c
) {
    u64 idx = (u64)bid_x() * 256ull + (u64)tid_x();
    u64 tot = (u64)c * 2ull * 256ull;
    if (idx >= tot) return;
    u64 d = idx & 255ull;
    u64 mk = idx >> 8;
    u64 kv = mk & 1ull;
    u64 m = mk >> 1;
    u64 dst = (kv * (u64)c + m) * 256ull + d;
    k_pack[dst] = k_cache[idx];
    v_pack[dst] = v_cache[idx];
}

// Causal scale(0.0625) + softmax in-place on S[8 * c, c] BF16!
// grid=(8 * c, 1, 1), block=(256, 1, 1)
extern "C" __global__ void qsa_causal_softmax_bf16(
    u16* __restrict__ scores,          // [8 * c, c] BF16 inout
    int c
) {
    int row = (int)bid_x();
    int m = row % c;
    int valid = m + 1;
    u32 tid = tid_x();
    u16* srow = scores + (u64)row * (u64)c;

    float mx = -1.0e30f;
    for (int j = (int)tid; j < valid; j += 256) {
        float v = bf16_to_f32(srow[j]) * 0.0625f;
        if (v > mx) mx = v;
    }
    mx = wave32_max(mx);
    __shared__ float ws[8];
    if ((tid & 31u) == 0u) ws[tid >> 5] = mx;
    barrier();
    if (tid == 0u) {
        float m_all = ws[0];
        for (int w = 1; w < 8; ++w) if (ws[w] > m_all) m_all = ws[w];
        ws[0] = m_all;
    }
    barrier();
    mx = ws[0];

    float lsum = 0.0f;
    for (int j = (int)tid; j < valid; j += 256) {
        float e = fast_expf(bf16_to_f32(srow[j]) * 0.0625f - mx);
        srow[j] = f32_to_bf16(e);
        lsum += e;
    }
    for (int j = valid + (int)tid; j < c; j += 256) {
        srow[j] = 0;
    }
    lsum = wave32_sum(lsum);
    if ((tid & 31u) == 0u) ws[tid >> 5] = lsum;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ws[w];
        ws[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    barrier();
    float inv = ws[0];
    for (int j = (int)tid; j < valid; j += 256) {
        srow[j] = f32_to_bf16(bf16_to_f32(srow[j]) * inv);
    }
}

// Unpack O[2, 8, c, 256] BF16 * sigmoid(gate[c, 16, 256]) -> attn_gated[c, 16, 256] F32
// grid=((c * 16 * 256 + 255)/256, 1, 1), block=(256, 1, 1)
extern "C" __global__ void qsa_unpack_gate_f32(
    const u16* __restrict__ o_kv,      // [2, 8, c, 256] BF16
    const float* __restrict__ q_raw,   // [c, 8192] (gate at h*512 + 256)
    float* __restrict__ attn_gated,    // [c, 16, 256] F32
    int c
) {
    u64 idx = (u64)bid_x() * 256ull + (u64)tid_x();
    u64 tot = (u64)c * 16ull * 256ull;
    if (idx >= tot) return;
    u64 d = idx & 255ull;
    u64 mh = idx >> 8;
    u64 h = mh & 15ull;
    u64 m = mh >> 4;
    u64 kv = h >> 3;
    u64 hl = h & 7ull;
    u64 src = ((kv * 8ull + hl) * (u64)c + m) * 256ull + d;
    float sig = fast_sigmoid(q_raw[m * 8192ull + h * 512ull + 256ull + d]);
    attn_gated[idx] = bf16_to_f32(o_kv[src]) * sig;
}


// ============================================================================
// 25. High-Speed LDS-Tiled 2-Row/Wave GDN Prefill Kernel
//     grid=(32, 8, 1), block=(256, 1, 1) -> 8 waves x 2 rows = 16 rows/WG!
//     Cooperatively caches 32 steps of k, q, eg, beta in LDS -> 16x less global K/Q traffic
//     + 2 rows per wave reuses k0..k3 & q0..q3 in registers!
// ============================================================================
extern "C" __global__ void gdn_temporal_fast_lds(
    const float* __restrict__ qn,       // [M, 16, 128]
    const float* __restrict__ kn,       // [M, 16, 128]
    const float* __restrict__ vv,       // [M, 32, 128]
    const float* __restrict__ qkvzab,   // [M, 12352]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [32]
    u16* __restrict__ temporal_bf16,    // [32, 128, 128] BF16 inout
    float* __restrict__ core_out,       // [M, 32, 128]
    int M
) {
    int head = (int)bid_x();
    u32 tid = tid_x();
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    int row_base = (int)bid_y() * 32;
    int r0 = row_base + (int)warp * 4;
    int ih = head >> 1;

    __shared__ float sK[16][128];
    __shared__ float sQ[16][128];
    __shared__ float sV[16][32];
    __shared__ float sOut[16][32];
    __shared__ float sEg[16];
    __shared__ float sBeta[16];

    u16* gr0 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 0)) * 128ull;
    u16* gr1 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 1)) * 128ull;
    u16* gr2 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 2)) * 128ull;
    u16* gr3 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 3)) * 128ull;

    float a0 = bf16_to_f32(gr0[lane]), a1 = bf16_to_f32(gr0[lane + 32]), a2 = bf16_to_f32(gr0[lane + 64]), a3 = bf16_to_f32(gr0[lane + 96]);
    float b0 = bf16_to_f32(gr1[lane]), b1 = bf16_to_f32(gr1[lane + 32]), b2 = bf16_to_f32(gr1[lane + 64]), b3 = bf16_to_f32(gr1[lane + 96]);
    float c0 = bf16_to_f32(gr2[lane]), c1 = bf16_to_f32(gr2[lane + 32]), c2 = bf16_to_f32(gr2[lane + 64]), c3 = bf16_to_f32(gr2[lane + 96]);
    float d0 = bf16_to_f32(gr3[lane]), d1 = bf16_to_f32(gr3[lane + 32]), d2 = bf16_to_f32(gr3[lane + 64]), d3 = bf16_to_f32(gr3[lane + 96]);

    float exp_Alog = fast_expf(A_log[head]);
    float dt_h = dt_bias[head];

    for (int t0 = 0; t0 < M; t0 += 16) {
        int lim = (t0 + 16 < M) ? 16 : (M - t0);
        for (int idx = (int)tid; idx < lim * 128; idx += 256) {
            int dt = idx >> 7; int d = idx & 127;
            u64 off = ((u64)(t0 + dt) * 16ull + (u64)ih) * 128ull + (u64)d;
            sK[dt][d] = kn[off]; sQ[dt][d] = qn[off];
        }
        for (int idx = (int)tid; idx < lim * 32; idx += 256) {
            int dt = idx >> 5; int r = idx & 31;
            u64 voff = ((u64)(t0 + dt) * 32ull + (u64)head) * 128ull + (u64)(row_base + r);
            sV[dt][r] = vv[voff];
        }
        if ((int)tid < lim) {
            const float* qt = qkvzab + (u64)(t0 + (int)tid) * 12352ull;
            float sp = fast_softplus(qt[12288 + head] + dt_h);
            sEg[tid] = fast_expf(-exp_Alog * sp);
            sBeta[tid] = fast_sigmoid(qt[12320 + head]);
        }
        barrier();

        int wr = (int)warp * 4;
        for (int dt = 0; dt < lim; ++dt) {
            float eg = sEg[dt], beta = sBeta[dt];
            float k0 = sK[dt][lane], k1 = sK[dt][lane + 32], k2 = sK[dt][lane + 64], k3 = sK[dt][lane + 96];
            float q0 = sQ[dt][lane], q1 = sQ[dt][lane + 32], q2 = sQ[dt][lane + 64], q3 = sQ[dt][lane + 96];

            a0 *= eg; a1 *= eg; a2 *= eg; a3 *= eg;
            b0 *= eg; b1 *= eg; b2 *= eg; b3 *= eg;
            c0 *= eg; c1 *= eg; c2 *= eg; c3 *= eg;
            d0 *= eg; d1 *= eg; d2 *= eg; d3 *= eg;

            float bv0 = (sV[dt][wr + 0] - wave32_sum(a0*k0 + a1*k1 + a2*k2 + a3*k3)) * beta;
            float bv1 = (sV[dt][wr + 1] - wave32_sum(b0*k0 + b1*k1 + b2*k2 + b3*k3)) * beta;
            float bv2 = (sV[dt][wr + 2] - wave32_sum(c0*k0 + c1*k1 + c2*k2 + c3*k3)) * beta;
            float bv3 = (sV[dt][wr + 3] - wave32_sum(d0*k0 + d1*k1 + d2*k2 + d3*k3)) * beta;

            a0 += bv0*k0; a1 += bv0*k1; a2 += bv0*k2; a3 += bv0*k3;
            b0 += bv1*k0; b1 += bv1*k1; b2 += bv1*k2; b3 += bv1*k3;
            c0 += bv2*k0; c1 += bv2*k1; c2 += bv2*k2; c3 += bv2*k3;
            d0 += bv3*k0; d1 += bv3*k1; d2 += bv3*k2; d3 += bv3*k3;

            float od0 = wave32_sum(a0*q0 + a1*q1 + a2*q2 + a3*q3);
            float od1 = wave32_sum(b0*q0 + b1*q1 + b2*q2 + b3*q3);
            float od2 = wave32_sum(c0*q0 + c1*q1 + c2*q2 + c3*q3);
            float od3 = wave32_sum(d0*q0 + d1*q1 + d2*q2 + d3*q3);
            if (lane == 0u) {
                sOut[dt][wr + 0] = od0; sOut[dt][wr + 1] = od1;
                sOut[dt][wr + 2] = od2; sOut[dt][wr + 3] = od3;
            }
        }
        barrier();
        for (int idx = (int)tid; idx < lim * 32; idx += 256) {
            int dt = idx >> 5; int r = idx & 31;
            u64 voff = ((u64)(t0 + dt) * 32ull + (u64)head) * 128ull + (u64)(row_base + r);
            core_out[voff] = sOut[dt][r];
        }
        barrier();
    }

    gr0[lane] = f32_to_bf16(a0); gr0[lane + 32] = f32_to_bf16(a1); gr0[lane + 64] = f32_to_bf16(a2); gr0[lane + 96] = f32_to_bf16(a3);
    gr1[lane] = f32_to_bf16(b0); gr1[lane + 32] = f32_to_bf16(b1); gr1[lane + 64] = f32_to_bf16(b2); gr1[lane + 96] = f32_to_bf16(b3);
    gr2[lane] = f32_to_bf16(c0); gr2[lane + 32] = f32_to_bf16(c1); gr2[lane + 64] = f32_to_bf16(c2); gr2[lane + 96] = f32_to_bf16(c3);
    gr3[lane] = f32_to_bf16(d0); gr3[lane + 32] = f32_to_bf16(d1); gr3[lane + 64] = f32_to_bf16(d2); gr3[lane + 96] = f32_to_bf16(d3);
}


// ============================================================================
// 26. Layer 1 PLE (Per-Layer Embedding) Kernels (exact match to cuda/engine.cu!)
// ============================================================================

// hc_combine_only_f32: h[m, s, i] += block_out[m, i] * 2*sigmoid(0.25*inj[m, s])
// grid=(4 * M, 1, 1), block=(256, 1, 1)
extern "C" __global__ void hc_combine_only_f32(
    float* __restrict__ h,              // [M, 8192] inout
    const float* __restrict__ blk_out,  // [M, 2048]
    const float* __restrict__ prev_inj  // [M, 4]
) {
    u32 m = bid_x() >> 2;
    u32 s = bid_x() & 3u;
    u32 tid = tid_x();
    float scale = 2.0f * fast_sigmoid(prev_inj[(u64)m * 4ull + (u64)s] * 0.25f);
    float* dst = h + (u64)m * 8192ull + (u64)s * 2048ull;
    const float* blk = blk_out + (u64)m * 2048ull;
    for (int i = (int)tid; i < 2048; i += 256) {
        dst[i] += blk[i] * scale;
    }
}

// ple_gate_f32: grid=(4, M, 1), block=(256, 1, 1)
extern "C" __global__ void ple_gate_f32(
    const float* __restrict__ key,    // [M, 8192]
    const float* __restrict__ value,  // [M, 2048]
    const float* __restrict__ h,      // [M, 8192]
    const float* __restrict__ nk,     // [8192]
    const float* __restrict__ nq,     // [8192]
    const float* __restrict__ nc,     // [8192]
    float* __restrict__ gated,        // [M, 8192]
    float* __restrict__ normed        // [M, 8192]
) {
    u32 s = bid_x();
    u32 m = bid_y();
    u32 tid = tid_x();
    const float* ks = key + (u64)m * 8192ull + (u64)s * 2048ull;
    const float* hs = h   + (u64)m * 8192ull + (u64)s * 2048ull;
    const float* val = value + (u64)m * 2048ull;
    float* gd = gated  + (u64)m * 8192ull + (u64)s * 2048ull;
    float* nm = normed + (u64)m * 8192ull + (u64)s * 2048ull;
    const float* nks = nk + (u64)s * 2048ull;
    const float* nqs = nq + (u64)s * 2048ull;
    const float* ncs = nc + (u64)s * 2048ull;

    __shared__ float kn[2048];
    __shared__ float ws[8];

    float ss = 0.0f;
    for (int i = (int)tid; i < 2048; i += 256) ss += ks[i] * ks[i];
    ss = wave32_sum(ss);
    if ((tid & 31u) == 0u) ws[tid >> 5] = ss;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += ws[w];
        ws[0] = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    barrier();
    float k_inv = ws[0];
    for (int i = (int)tid; i < 2048; i += 256) kn[i] = ks[i] * k_inv * (1.0f + nks[i]);
    barrier();

    ss = 0.0f;
    for (int i = (int)tid; i < 2048; i += 256) ss += hs[i] * hs[i];
    ss = wave32_sum(ss);
    if ((tid & 31u) == 0u) ws[tid >> 5] = ss;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += ws[w];
        ws[0] = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    barrier();
    float q_inv = ws[0];

    float dot = 0.0f;
    for (int i = (int)tid; i < 2048; i += 256) {
        float qn = hs[i] * q_inv * (1.0f + nqs[i]);
        dot += kn[i] * qn;
    }
    dot = wave32_sum(dot);
    if ((tid & 31u) == 0u) ws[tid >> 5] = dot;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += ws[w];
        float d = tot * 0.02209708691207961f; // 1 / sqrt(2048)
        float sign = (d >= 0.0f) ? 1.0f : -1.0f;
        float ad = (d >= 0.0f) ? d : -d;
        float mag = __builtin_amdgcn_sqrtf((ad > 1e-6f) ? ad : 1e-6f);
        ws[0] = fast_sigmoid(sign * mag);
    }
    barrier();
    float g = ws[0];

    ss = 0.0f;
    for (int i = (int)tid; i < 2048; i += 256) {
        float gs = g * val[i];
        gd[i] = gs;
        kn[i] = gs;
        ss += gs * gs;
    }
    ss = wave32_sum(ss);
    if ((tid & 31u) == 0u) ws[tid >> 5] = ss;
    barrier();
    if (tid == 0u) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += ws[w];
        ws[0] = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    barrier();
    float c_inv = ws[0];
    for (int i = (int)tid; i < 2048; i += 256) {
        nm[i] = kn[i] * c_inv * (1.0f + ncs[i]);
    }
}

// ple_conv_seq_f32: dilated causal conv1d (state[8192, 9], taps s0, s3, s6, cur, silu)
// grid=(8192/256, 1, 1) = (32, 1, 1), block=(256, 1, 1)
extern "C" __global__ void ple_conv_seq_f32(
    const float* __restrict__ normed, // [M, 8192]
    const float* __restrict__ w,      // [8192, 4]
    float* __restrict__ state,        // [8192, 9] inout
    float* __restrict__ y,            // [M, 8192]
    int M
) {
    int j = (int)(bid_x() * 256u + tid_x());
    if (j >= 8192) return;
    float s0 = state[j * 9 + 0], s1 = state[j * 9 + 1], s2 = state[j * 9 + 2];
    float s3 = state[j * 9 + 3], s4 = state[j * 9 + 4], s5 = state[j * 9 + 5];
    float s6 = state[j * 9 + 6], s7 = state[j * 9 + 7], s8 = state[j * 9 + 8];
    float w0 = w[j * 4 + 0], w1 = w[j * 4 + 1], w2 = w[j * 4 + 2], w3 = w[j * 4 + 3];
    for (int m = 0; m < M; ++m) {
        float cur = normed[(u64)m * 8192ull + (u64)j];
        float acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * cur;
        y[(u64)m * 8192ull + (u64)j] = fast_silu(acc);
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
    }
    state[j * 9 + 0] = s0; state[j * 9 + 1] = s1; state[j * 9 + 2] = s2;
    state[j * 9 + 3] = s3; state[j * 9 + 4] = s4; state[j * 9 + 5] = s5;
    state[j * 9 + 6] = s6; state[j * 9 + 7] = s7; state[j * 9 + 8] = s8;
}

// ple_add_f32: h[j] += gated[j] + conv[j]
extern "C" __global__ void ple_add_f32(
    float* __restrict__ h,
    const float* __restrict__ gated,
    const float* __restrict__ conv,
    int n
) {
    int j = (int)(bid_x() * 256u + tid_x());
    if (j < n) h[j] += gated[j] + conv[j];
}

// scatter_tap_slot_f32: copy block_in[M, 2048] -> ctx[M, 10240] at slot * 2048
// grid=((M * 2048 + 255) / 256, 1, 1), block=(256, 1, 1)
extern "C" __global__ void scatter_tap_slot_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int M,
    int slot
) {
    u64 idx = (u64)bid_x() * 256ull + (u64)tid_x();
    u64 tot = (u64)M * 2048ull;
    if (idx >= tot) return;
    u64 m = idx >> 11;
    u64 d = idx & 2047ull;
    dst[m * 10240ull + (u64)slot * 2048ull + d] = src[idx];
}

extern "C" __global__ void df_topk16_f32(
    const float* __restrict__ logits, int V, int* __restrict__ top_ids, float* __restrict__ top_vals
) {
    int step = (int)bid_x();
    u32 tid = tid_x();
    const float* row = logits + (u64)(step + 1) * (u64)V;
    float v0 = -1e30f, v1 = -1e30f;
    int i0 = 0, i1 = 0;
    for (int j = (int)tid; j < V; j += 256) {
        float x = row[j];
        if (x > v0) { v1 = v0; i1 = i0; v0 = x; i0 = j; }
        else if (x > v1) { v1 = x; i1 = j; }
    }
    __shared__ float sv[512];
    __shared__ int   si[512];
    sv[tid] = v0; si[tid] = i0;
    sv[tid + 256] = v1; si[tid + 256] = i1;
    barrier();
    if (tid == 0u) {
        for (int k = 0; k < 16; ++k) {
            float best = -1e30f; int bi = 0;
            for (int c = 0; c < 512; ++c) { if (sv[c] > best) { best = sv[c]; bi = c; } }
            top_ids[step * 16 + k] = si[bi];
            top_vals[step * 16 + k] = best;
            sv[bi] = -1e30f;
        }
    }
}

extern "C" __global__ void df_walk_selector_k(
    const float* __restrict__ hp, const int* __restrict__ ids, const float* __restrict__ vals,
    const u16* __restrict__ pred, const u16* __restrict__ succ, int anchor_id, int* __restrict__ out_toks, int n_steps
) {
    u32 lane = tid_x();
    int prev_id = anchor_id;
    for (int step = 0; step < n_steps; ++step) {
        const float* hps = hp + (u64)(step + 1) * 256ull;
        const u16* pr = pred + (u64)prev_id * 256ull;
        int best_c = 0; float best_s = -1e30f;
        for (int c = 0; c < 16; ++c) {
            int sid = ids[step * 16 + c];
            const u16* sr = succ + (u64)sid * 256ull;
            float pdot = 0.0f;
            for (int d = (int)lane; d < 256; d += 32) {
                pdot += bf16_to_f32(pr[d]) * hps[d] * bf16_to_f32(sr[d]);
            }
            pdot = wave32_sum(pdot);
            float sc = vals[step * 16 + c] + pdot;
            if (sc > best_s) { best_s = sc; best_c = c; }
        }
        prev_id = ids[step * 16 + best_c];
        if (lane == 0u) out_toks[step] = prev_id;
    }
}

extern "C" __global__ void build_bmm_routing_gpu(
    const int* __restrict__ expert_ids, int* __restrict__ bmm_tok_idx, int* __restrict__ tok_to_grp, int c, int cap
) {
    u32 tid = tid_x();
    __shared__ int counts[256];
    counts[tid] = 0;
    int total_rows = 256 * cap;
    for (int i = (int)tid; i < total_rows; i += 256) bmm_tok_idx[i] = -1;
    barrier();
    int n_tot = c * 8;
    for (int idx = (int)tid; idx < n_tot; idx += 256) {
        int e = expert_ids[idx];
        int row = -1;
        if ((u32)e < 256u) {
            int slot = __atomic_fetch_add(&counts[e], 1, __ATOMIC_RELAXED);
            if (slot < cap) { row = e * cap + slot; bmm_tok_idx[row] = idx >> 3; }
        }
        tok_to_grp[idx] = row;
    }
}


// ============================================================================
// 29. True 1-Pass M=8 Speculative Verify & DFlash2 (BLOCK=8) GEMV Kernels
// ============================================================================
extern "C" __global__ void nvfp4_dense_gemv_m8(
    const u8* __restrict__ packed,
    const u8* __restrict__ scales,
    float ts,
    const float* __restrict__ x_m8,  // [8, K]
    float* __restrict__ y_m8,        // [8, N]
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
    const f32x4* x0 = (const f32x4*)(x_m8 + 0ull * (u64)K);
    const f32x4* x1 = (const f32x4*)(x_m8 + 1ull * (u64)K);
    const f32x4* x2 = (const f32x4*)(x_m8 + 2ull * (u64)K);
    const f32x4* x3 = (const f32x4*)(x_m8 + 3ull * (u64)K);
    const f32x4* x4 = (const f32x4*)(x_m8 + 4ull * (u64)K);
    const f32x4* x5 = (const f32x4*)(x_m8 + 5ull * (u64)K);
    const f32x4* x6 = (const f32x4*)(x_m8 + 6ull * (u64)K);
    const f32x4* x7 = (const f32x4*)(x_m8 + 7ull * (u64)K);
    int n_pairs = K >> 5;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 w = p16[p];
        u16 sc = s2[p];
        float s0 = fp8_lut[sc & 0xFFu], s1 = fp8_lut[sc >> 8];
        int b4 = p << 3;
        a0 += dot16_lut(w.x, w.y, &x0[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x0[b4+4], pair_lut)*s1;
        a1 += dot16_lut(w.x, w.y, &x1[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x1[b4+4], pair_lut)*s1;
        a2 += dot16_lut(w.x, w.y, &x2[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x2[b4+4], pair_lut)*s1;
        a3 += dot16_lut(w.x, w.y, &x3[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x3[b4+4], pair_lut)*s1;
        a4 += dot16_lut(w.x, w.y, &x4[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x4[b4+4], pair_lut)*s1;
        a5 += dot16_lut(w.x, w.y, &x5[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x5[b4+4], pair_lut)*s1;
        a6 += dot16_lut(w.x, w.y, &x6[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x6[b4+4], pair_lut)*s1;
        a7 += dot16_lut(w.x, w.y, &x7[b4], pair_lut)*s0 + dot16_lut(w.z, w.w, &x7[b4+4], pair_lut)*s1;
    }
    a0 = wave32_sum(a0)*ts; a1 = wave32_sum(a1)*ts; a2 = wave32_sum(a2)*ts; a3 = wave32_sum(a3)*ts;
    a4 = wave32_sum(a4)*ts; a5 = wave32_sum(a5)*ts; a6 = wave32_sum(a6)*ts; a7 = wave32_sum(a7)*ts;
    if (lid == 0u) {
        y_m8[0ull*(u64)N + row] = a0; y_m8[1ull*(u64)N + row] = a1;
        y_m8[2ull*(u64)N + row] = a2; y_m8[3ull*(u64)N + row] = a3;
        y_m8[4ull*(u64)N + row] = a4; y_m8[5ull*(u64)N + row] = a5;
        y_m8[6ull*(u64)N + row] = a6; y_m8[7ull*(u64)N + row] = a7;
    }
}

extern "C" __global__ void bf16_gemv_m8(
    const u16* __restrict__ w,       // [N, K] BF16
    const float* __restrict__ x_m8,  // [8, K]
    float* __restrict__ y_m8,        // [8, N]
    int N,
    int K
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u32x4* w8 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x04 = (const f32x4*)(x_m8 + 0ull * (u64)K);
    const f32x4* x14 = (const f32x4*)(x_m8 + 1ull * (u64)K);
    const f32x4* x24 = (const f32x4*)(x_m8 + 2ull * (u64)K);
    const f32x4* x34 = (const f32x4*)(x_m8 + 3ull * (u64)K);
    const f32x4* x44 = (const f32x4*)(x_m8 + 4ull * (u64)K);
    const f32x4* x54 = (const f32x4*)(x_m8 + 5ull * (u64)K);
    const f32x4* x64 = (const f32x4*)(x_m8 + 6ull * (u64)K);
    const f32x4* x74 = (const f32x4*)(x_m8 + 7ull * (u64)K);
    int n8 = K >> 3;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (int i = (int)lid; i < n8; i += 32) {
        u32x4 v = w8[i];
        float w0 = bf16_to_f32((u16)(v.x & 0xFFFFu)), w1 = bf16_to_f32((u16)(v.x >> 16));
        float w2 = bf16_to_f32((u16)(v.y & 0xFFFFu)), w3 = bf16_to_f32((u16)(v.y >> 16));
        float w4 = bf16_to_f32((u16)(v.z & 0xFFFFu)), w5 = bf16_to_f32((u16)(v.z >> 16));
        float w6 = bf16_to_f32((u16)(v.w & 0xFFFFu)), w7 = bf16_to_f32((u16)(v.w >> 16));
        f32x4 p0=x04[i*2], q0=x04[i*2+1]; a0 += p0.x*w0+p0.y*w1+p0.z*w2+p0.w*w3+q0.x*w4+q0.y*w5+q0.z*w6+q0.w*w7;
        f32x4 p1=x14[i*2], q1=x14[i*2+1]; a1 += p1.x*w0+p1.y*w1+p1.z*w2+p1.w*w3+q1.x*w4+q1.y*w5+q1.z*w6+q1.w*w7;
        f32x4 p2=x24[i*2], q2=x24[i*2+1]; a2 += p2.x*w0+p2.y*w1+p2.z*w2+p2.w*w3+q2.x*w4+q2.y*w5+q2.z*w6+q2.w*w7;
        f32x4 p3=x34[i*2], q3=x34[i*2+1]; a3 += p3.x*w0+p3.y*w1+p3.z*w2+p3.w*w3+q3.x*w4+q3.y*w5+q3.z*w6+q3.w*w7;
        f32x4 p4=x44[i*2], q4=x44[i*2+1]; a4 += p4.x*w0+p4.y*w1+p4.z*w2+p4.w*w3+q4.x*w4+q4.y*w5+q4.z*w6+q4.w*w7;
        f32x4 p5=x54[i*2], q5=x54[i*2+1]; a5 += p5.x*w0+p5.y*w1+p5.z*w2+p5.w*w3+q5.x*w4+q5.y*w5+q5.z*w6+q5.w*w7;
        f32x4 p6=x64[i*2], q6=x64[i*2+1]; a6 += p6.x*w0+p6.y*w1+p6.z*w2+p6.w*w3+q6.x*w4+q6.y*w5+q6.z*w6+q6.w*w7;
        f32x4 p7=x74[i*2], q7=x74[i*2+1]; a7 += p7.x*w0+p7.y*w1+p7.z*w2+p7.w*w3+q7.x*w4+q7.y*w5+q7.z*w6+q7.w*w7;
    }
    a0=wave32_sum(a0); a1=wave32_sum(a1); a2=wave32_sum(a2); a3=wave32_sum(a3);
    a4=wave32_sum(a4); a5=wave32_sum(a5); a6=wave32_sum(a6); a7=wave32_sum(a7);
    if (lid == 0u) {
        y_m8[0ull*(u64)N + row] = a0; y_m8[1ull*(u64)N + row] = a1;
        y_m8[2ull*(u64)N + row] = a2; y_m8[3ull*(u64)N + row] = a3;
        y_m8[4ull*(u64)N + row] = a4; y_m8[5ull*(u64)N + row] = a5;
        y_m8[6ull*(u64)N + row] = a6; y_m8[7ull*(u64)N + row] = a7;
    }
}


// ============================================================================
// 30. Zero-Sync GPU MoE Expert Deduplication for M=4 (1.7x-1.8x faster MoE!)
// ============================================================================
// uniq_eids[32]: unique expert IDs (-1 for unused slots)
// uniq_slots[32]: packed 4 bytes: byte t = slot k (0..7) for token t, or 0xFF if token t doesn't use this expert
extern "C" __global__ void moe_build_unique_m4(
    const int* __restrict__ expert_ids, // [4, 8]
    int* __restrict__ uniq_eids,        // [32]
    u32* __restrict__ uniq_slots        // [32]
) {
    if (tid_x() != 0u) return;
    int eids[32];
    for (int i = 0; i < 32; i++) eids[i] = expert_ids[i];
    int u_cnt = 0;
    for (int t = 0; t < 4; t++) {
        for (int k = 0; k < 8; k++) {
            int e = eids[t * 8 + k];
            int found = -1;
            for (int u = 0; u < u_cnt; u++) {
                if (uniq_eids[u] == e) { found = u; break; }
            }
            if (found < 0) {
                found = u_cnt++;
                uniq_eids[found] = e;
                uniq_slots[found] = 0xFFFFFFFFu;
            }
            u32 mask = ~(0xFFu << (t * 8));
            uniq_slots[found] = (uniq_slots[found] & mask) | ((u32)k << (t * 8));
        }
    }
    for (int u = u_cnt; u < 32; u++) {
        uniq_eids[u] = -1;
        uniq_slots[u] = 0xFFFFFFFFu;
    }
}

// Grid: (MOE_INTER / 8 = 64, 32, 1), Block: (256, 1, 1) (8 waves, 1 row/wave)
// Reads each UNIQUE expert's gate & up weights ONCE across all active tokens in M=4!
extern "C" __global__ void moe_gu_silu_dedup_m4(
    const u8* __restrict__ g_packed, const u8* __restrict__ g_scales, const float* __restrict__ g_ts,
    const u8* __restrict__ u_packed, const u8* __restrict__ u_scales, const float* __restrict__ u_ts,
    const int* __restrict__ uniq_eids,
    const u32* __restrict__ uniq_slots,
    const float* __restrict__ x_m4,   // [4, K]
    float* __restrict__ out_m4,       // [4, 8, N]
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = uniq_eids[u];
    if (eid < 0) return;

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u32 slots = uniq_slots[u];
    int s0 = (int)(slots & 0xFFu);
    int s1 = (int)((slots >> 8) & 0xFFu);
    int s2 = (int)((slots >> 16) & 0xFFu);
    int s3 = (int)((slots >> 24) & 0xFFu);

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* gp16 = (const u32x4*)(g_packed + e_row * (u64)(K >> 1));
    const u16*   gs2  = (const u16*)(g_scales + e_row * (u64)(K >> 4));
    const u32x4* up16 = (const u32x4*)(u_packed + e_row * (u64)(K >> 1));
    const u16*   us2  = (const u16*)(u_scales + e_row * (u64)(K >> 4));

    const f32x4* x0 = (const f32x4*)(x_m4 + 0ull * (u64)K);
    const f32x4* x1 = (const f32x4*)(x_m4 + 1ull * (u64)K);
    const f32x4* x2 = (const f32x4*)(x_m4 + 2ull * (u64)K);
    const f32x4* x3 = (const f32x4*)(x_m4 + 3ull * (u64)K);
    int n_pairs = K >> 5;

    float g0=0.f, u0=0.f, g1=0.f, u1=0.f, g2=0.f, u2=0.f, g3=0.f, u3=0.f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 gw = gp16[p]; u16 gsc = gs2[p];
        float gsa = fp8_lut[gsc & 0xFFu], gsb = fp8_lut[gsc >> 8];
        u32x4 uw = up16[p]; u16 usc = us2[p];
        float usa = fp8_lut[usc & 0xFFu], usb = fp8_lut[usc >> 8];
        int b4 = p << 3;
        if (s0 != 255) {
            g0 += dot16_lut(gw.x, gw.y, &x0[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x0[b4+4], pair_lut)*gsb;
            u0 += dot16_lut(uw.x, uw.y, &x0[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x0[b4+4], pair_lut)*usb;
        }
        if (s1 != 255) {
            g1 += dot16_lut(gw.x, gw.y, &x1[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x1[b4+4], pair_lut)*gsb;
            u1 += dot16_lut(uw.x, uw.y, &x1[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x1[b4+4], pair_lut)*usb;
        }
        if (s2 != 255) {
            g2 += dot16_lut(gw.x, gw.y, &x2[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x2[b4+4], pair_lut)*gsb;
            u2 += dot16_lut(uw.x, uw.y, &x2[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x2[b4+4], pair_lut)*usb;
        }
        if (s3 != 255) {
            g3 += dot16_lut(gw.x, gw.y, &x3[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x3[b4+4], pair_lut)*gsb;
            u3 += dot16_lut(uw.x, uw.y, &x3[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x3[b4+4], pair_lut)*usb;
        }
    }
    float gts = g_ts[eid], uts = u_ts[eid];
    if (s0 != 255) {
        g0 = wave32_sum(g0)*gts; u0 = wave32_sum(u0)*uts;
        if (lid == 0u) out_m4[(0*8 + s0)*(u64)N + row] = (g0 / (1.0f + fast_expf(-g0))) * u0;
    }
    if (s1 != 255) {
        g1 = wave32_sum(g1)*gts; u1 = wave32_sum(u1)*uts;
        if (lid == 0u) out_m4[(1*8 + s1)*(u64)N + row] = (g1 / (1.0f + fast_expf(-g1))) * u1;
    }
    if (s2 != 255) {
        g2 = wave32_sum(g2)*gts; u2 = wave32_sum(u2)*uts;
        if (lid == 0u) out_m4[(2*8 + s2)*(u64)N + row] = (g2 / (1.0f + fast_expf(-g2))) * u2;
    }
    if (s3 != 255) {
        g3 = wave32_sum(g3)*gts; u3 = wave32_sum(u3)*uts;
        if (lid == 0u) out_m4[(3*8 + s3)*(u64)N + row] = (g3 / (1.0f + fast_expf(-g3))) * u3;
    }
}

// Grid: (HIDDEN / 8 = 256, 32, 1), Block: (256, 1, 1)
// Reads each UNIQUE expert's down weight ONCE and atomicAdds weighted result into y_m4[4, HIDDEN]!
extern "C" __global__ void moe_dn_wsum_dedup_m4(
    const u8* __restrict__ d_packed, const u8* __restrict__ d_scales, const float* __restrict__ d_ts,
    const int* __restrict__ uniq_eids,
    const u32* __restrict__ uniq_slots,
    const float* __restrict__ top8_w, // [4, 8]
    const float* __restrict__ inter,  // [4, 8, K]
    float* __restrict__ y_m4,         // [4, N] (must be zeroed first!)
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = uniq_eids[u];
    if (eid < 0) return;

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u32 slots = uniq_slots[u];
    int s0 = (int)(slots & 0xFFu);
    int s1 = (int)((slots >> 8) & 0xFFu);
    int s2 = (int)((slots >> 16) & 0xFFu);
    int s3 = (int)((slots >> 24) & 0xFFu);

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* dp16 = (const u32x4*)(d_packed + e_row * (u64)(K >> 1));
    const u16*   ds2  = (const u16*)(d_scales + e_row * (u64)(K >> 4));
    const f32x4* x0 = (s0 != 255) ? (const f32x4*)(inter + (u64)(0*8 + s0) * (u64)K) : nullptr;
    const f32x4* x1 = (s1 != 255) ? (const f32x4*)(inter + (u64)(1*8 + s1) * (u64)K) : nullptr;
    const f32x4* x2 = (s2 != 255) ? (const f32x4*)(inter + (u64)(2*8 + s2) * (u64)K) : nullptr;
    const f32x4* x3 = (s3 != 255) ? (const f32x4*)(inter + (u64)(3*8 + s3) * (u64)K) : nullptr;
    int n_pairs = K >> 5; // 512/32 = 16 -> each lane does at most 1 iteration!

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 dw = dp16[p]; u16 dsc = ds2[p];
        float dsa = fp8_lut[dsc & 0xFFu], dsb = fp8_lut[dsc >> 8];
        int b4 = p << 3;
        if (s0 != 255) a0 += dot16_lut(dw.x, dw.y, &x0[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x0[b4+4], pair_lut)*dsb;
        if (s1 != 255) a1 += dot16_lut(dw.x, dw.y, &x1[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x1[b4+4], pair_lut)*dsb;
        if (s2 != 255) a2 += dot16_lut(dw.x, dw.y, &x2[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x2[b4+4], pair_lut)*dsb;
        if (s3 != 255) a3 += dot16_lut(dw.x, dw.y, &x3[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x3[b4+4], pair_lut)*dsb;
    }
    float dts = d_ts[eid];
    if (s0 != 255) {
        a0 = wave32_sum(a0) * dts * top8_w[0*8 + s0];
        if (lid == 0u) __atomic_fetch_add(&y_m4[0ull*(u64)N + row], a0, __ATOMIC_RELAXED);
    }
    if (s1 != 255) {
        a1 = wave32_sum(a1) * dts * top8_w[1*8 + s1];
        if (lid == 0u) __atomic_fetch_add(&y_m4[1ull*(u64)N + row], a1, __ATOMIC_RELAXED);
    }
    if (s2 != 255) {
        a2 = wave32_sum(a2) * dts * top8_w[2*8 + s2];
        if (lid == 0u) __atomic_fetch_add(&y_m4[2ull*(u64)N + row], a2, __ATOMIC_RELAXED);
    }
    if (s3 != 255) {
        a3 = wave32_sum(a3) * dts * top8_w[3*8 + s3];
        if (lid == 0u) __atomic_fetch_add(&y_m4[3ull*(u64)N + row], a3, __ATOMIC_RELAXED);
    }
}



// Fast Split-K BF16 GEMV M=4 for small N (e.g. hc.inject N=4, K=8192 -> 32 WGs instead of 1 WG!)
// Grid: (N, 8, 1), Block: (256, 1, 1) -> each block handles 1/8 of K, atomicAdds to y_m4[4, N] (must be zeroed!)
extern "C" __global__ void bf16_gemv_m4_splitk(
    const u16* __restrict__ w,
    const float* __restrict__ x_m4,
    float* __restrict__ y_m4,
    int N,
    int K
) {
    int row = (int)bid_x();
    if (row >= N) return;
    int sk = (int)bid_y(); // 0..7
    int n8 = K >> 3;
    int chunk = (n8 + 7) >> 3;
    int i0 = sk * chunk;
    int i1 = i0 + chunk;
    if (i1 > n8) i1 = n8;

    const u32x4* w8 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x04 = (const f32x4*)(x_m4 + 0ull * (u64)K);
    const f32x4* x14 = (const f32x4*)(x_m4 + 1ull * (u64)K);
    const f32x4* x24 = (const f32x4*)(x_m4 + 2ull * (u64)K);
    const f32x4* x34 = (const f32x4*)(x_m4 + 3ull * (u64)K);

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int i = i0 + (int)tid_x(); i < i1; i += 256) {
        u32x4 v = w8[i];
        float w0 = bf16_to_f32((u16)(v.x & 0xFFFFu)), w1 = bf16_to_f32((u16)(v.x >> 16));
        float w2 = bf16_to_f32((u16)(v.y & 0xFFFFu)), w3 = bf16_to_f32((u16)(v.y >> 16));
        float w4 = bf16_to_f32((u16)(v.z & 0xFFFFu)), w5 = bf16_to_f32((u16)(v.z >> 16));
        float w6 = bf16_to_f32((u16)(v.w & 0xFFFFu)), w7 = bf16_to_f32((u16)(v.w >> 16));
        f32x4 p0=x04[i*2], q0=x04[i*2+1]; a0 += p0.x*w0+p0.y*w1+p0.z*w2+p0.w*w3+q0.x*w4+q0.y*w5+q0.z*w6+q0.w*w7;
        f32x4 p1=x14[i*2], q1=x14[i*2+1]; a1 += p1.x*w0+p1.y*w1+p1.z*w2+p1.w*w3+q1.x*w4+q1.y*w5+q1.z*w6+q1.w*w7;
        f32x4 p2=x24[i*2], q2=x24[i*2+1]; a2 += p2.x*w0+p2.y*w1+p2.z*w2+p2.w*w3+q2.x*w4+q2.y*w5+q2.z*w6+q2.w*w7;
        f32x4 p3=x34[i*2], q3=x34[i*2+1]; a3 += p3.x*w0+p3.y*w1+p3.z*w2+p3.w*w3+q3.x*w4+q3.y*w5+q3.z*w6+q3.w*w7;
    }
    __shared__ float s0[8], s1[8], s2[8], s3[8];
    u32 wid = tid_x() >> 5, lid = tid_x() & 31u;
    a0 = wave32_sum(a0); a1 = wave32_sum(a1); a2 = wave32_sum(a2); a3 = wave32_sum(a3);
    if (lid == 0u) { s0[wid]=a0; s1[wid]=a1; s2[wid]=a2; s3[wid]=a3; }
    barrier();
    if (tid_x() == 0u) {
        float t0=0.f, t1=0.f, t2=0.f, t3=0.f;
        for (int j=0; j<8; j++) { t0+=s0[j]; t1+=s1[j]; t2+=s2[j]; t3+=s3[j]; }
        __atomic_fetch_add(&y_m4[0ull*(u64)N + row], t0, __ATOMIC_RELAXED);
        __atomic_fetch_add(&y_m4[1ull*(u64)N + row], t1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&y_m4[2ull*(u64)N + row], t2, __ATOMIC_RELAXED);
        __atomic_fetch_add(&y_m4[3ull*(u64)N + row], t3, __ATOMIC_RELAXED);
    }
}


// ============================================================================
// 31. Zero-Sync, Zero-Atomic GPU MoE Expert Deduplication for M=8
// ============================================================================
// uniq_eids[64]: unique expert IDs (-1 for unused)
// uniq_slots[64]: u64 packed 8 bytes: byte t = slot k (0..7) for token t, or 0xFF if unused
extern "C" __global__ void moe_build_unique_m8(
    const int* __restrict__ expert_ids, // [8, 8]
    int* __restrict__ uniq_eids,        // [64]
    u64* __restrict__ uniq_slots        // [64]
) {
    if (tid_x() != 0u) return;
    int eids[64];
    for (int i = 0; i < 64; i++) eids[i] = expert_ids[i];
    int u_cnt = 0;
    for (int t = 0; t < 8; t++) {
        for (int k = 0; k < 8; k++) {
            int e = eids[t * 8 + k];
            int found = -1;
            for (int u = 0; u < u_cnt; u++) {
                if (uniq_eids[u] == e) { found = u; break; }
            }
            if (found < 0) {
                found = u_cnt++;
                uniq_eids[found] = e;
                uniq_slots[found] = 0xFFFFFFFFFFFFFFFFull;
            }
            u64 mask = ~(0xFFull << (t * 8));
            uniq_slots[found] = (uniq_slots[found] & mask) | ((u64)k << (t * 8));
        }
    }
    for (int u = u_cnt; u < 64; u++) {
        uniq_eids[u] = -1;
        uniq_slots[u] = 0xFFFFFFFFFFFFFFFFull;
    }
}

extern "C" __global__ void moe_gu_silu_dedup_m8(
    const u8* __restrict__ g_packed, const u8* __restrict__ g_scales, const float* __restrict__ g_ts,
    const u8* __restrict__ u_packed, const u8* __restrict__ u_scales, const float* __restrict__ u_ts,
    const int* __restrict__ uniq_eids,
    const u64* __restrict__ uniq_slots,
    const float* __restrict__ x_m8,   // [8, K]
    float* __restrict__ out_m8,       // [8, 8, N]
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = uniq_eids[u];
    if (eid < 0) return;

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u64 slots = uniq_slots[u];
    int sl[8];
    for (int m = 0; m < 8; m++) sl[m] = (int)((slots >> (m * 8)) & 0xFFull);

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* gp16 = (const u32x4*)(g_packed + e_row * (u64)(K >> 1));
    const u16*   gs2  = (const u16*)(g_scales + e_row * (u64)(K >> 4));
    const u32x4* up16 = (const u32x4*)(u_packed + e_row * (u64)(K >> 1));
    const u16*   us2  = (const u16*)(u_scales + e_row * (u64)(K >> 4));
    int n_pairs = K >> 5;

    float ga[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float ua[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 gw = gp16[p]; u16 gsc = gs2[p];
        float gsa = fp8_lut[gsc & 0xFFu], gsb = fp8_lut[gsc >> 8];
        u32x4 uw = up16[p]; u16 usc = us2[p];
        float usa = fp8_lut[usc & 0xFFu], usb = fp8_lut[usc >> 8];
        int b4 = p << 3;
        for (int m = 0; m < 8; m++) {
            if (sl[m] != 255) {
                const f32x4* xm = (const f32x4*)(x_m8 + (u64)m * (u64)K);
                ga[m] += dot16_lut(gw.x, gw.y, &xm[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &xm[b4+4], pair_lut)*gsb;
                ua[m] += dot16_lut(uw.x, uw.y, &xm[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &xm[b4+4], pair_lut)*usb;
            }
        }
    }
    float gts = g_ts[eid], uts = u_ts[eid];
    for (int m = 0; m < 8; m++) {
        if (sl[m] != 255) {
            float gv = wave32_sum(ga[m])*gts;
            float uv = wave32_sum(ua[m])*uts;
            if (lid == 0u) out_m8[(m*8 + sl[m])*(u64)N + row] = (gv / (1.0f + fast_expf(-gv))) * uv;
        }
    }
}


extern "C" __global__ void dequant_fp8_to_bf16(
    const u8* __restrict__ w,
    const float* __restrict__ scales,
    u16* __restrict__ out_bf16,
    int N,
    int K
) {
    __shared__ float fp8_lut[256];
    u32 tid = tid_x();
    fp8_lut[tid] = fp8_e4m3_init(tid);
    barrier();
    u64 idx = (u64)bid_x() * 256ull + (u64)tid;
    u64 tot = (u64)N * (u64)K;
    if (idx >= tot) return;
    int row = (int)(idx / (u64)K);
    float val = fp8_lut[w[idx]] * scales[row];
    out_bf16[idx] = f32_to_bf16(val);
}

static __device__ inline float fp8_e4m3_valu(u32 b) {
    u32 mag = b & 0x7Fu;
    u32 sgn = (b & 0x80u) << 24;
    u32 bits;
    if (mag >= 8u) {
        bits = sgn | ((mag + 0x3C0u) << 20);
    } else {
        float sub = (float)mag * 0.001953125f;
        union { float f; u32 u; } v; v.f = sub;
        bits = sgn | v.u;
    }
    union { u32 u; float f; } o; o.u = bits;
    return o.f;
}

extern "C" __global__ void fp8_gemv_m4(
    const u8* __restrict__ w,
    const float* __restrict__ scales,
    const float* __restrict__ x_m4,
    float* __restrict__ y_m4,
    int N,
    int K
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u32x4* w16 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x04 = (const f32x4*)(x_m4 + 0ull * (u64)K);
    const f32x4* x14 = (const f32x4*)(x_m4 + 1ull * (u64)K);
    const f32x4* x24 = (const f32x4*)(x_m4 + 2ull * (u64)K);
    const f32x4* x34 = (const f32x4*)(x_m4 + 3ull * (u64)K);
    int n16 = K >> 4;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int i = (int)lid; i < n16; i += 32) {
        u32x4 v = w16[i];
        u32 ws[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 u = ws[j];
            float w0 = fp8_e4m3_valu(u & 0xFFu);
            float w1 = fp8_e4m3_valu((u >> 8) & 0xFFu);
            float w2 = fp8_e4m3_valu((u >> 16) & 0xFFu);
            float w3 = fp8_e4m3_valu(u >> 24);
            int idx = i * 4 + j;
            f32x4 p0 = x04[idx]; a0 += p0.x*w0 + p0.y*w1 + p0.z*w2 + p0.w*w3;
            f32x4 p1 = x14[idx]; a1 += p1.x*w0 + p1.y*w1 + p1.z*w2 + p1.w*w3;
            f32x4 p2 = x24[idx]; a2 += p2.x*w0 + p2.y*w1 + p2.z*w2 + p2.w*w3;
            f32x4 p3 = x34[idx]; a3 += p3.x*w0 + p3.y*w1 + p3.z*w2 + p3.w*w3;
        }
    }
    float sc = scales[row];
    a0 = wave32_sum(a0)*sc; a1 = wave32_sum(a1)*sc; a2 = wave32_sum(a2)*sc; a3 = wave32_sum(a3)*sc;
    if (lid == 0u) {
        y_m4[0ull*(u64)N + row] = a0; y_m4[1ull*(u64)N + row] = a1;
        y_m4[2ull*(u64)N + row] = a2; y_m4[3ull*(u64)N + row] = a3;
    }
}


// ============================================================================
// 33. Zero-Atomic MoE Down Deduplication + Fast Small-N BF16 HC Kernels
// ============================================================================
// Grid: (HIDDEN / 8 = 256, 32, 1), Block: (256, 1, 1)
extern "C" __global__ void moe_dn_dedup_noatomic_m4(
    const u8* __restrict__ d_packed, const u8* __restrict__ d_scales, const float* __restrict__ d_ts,
    const int* __restrict__ uniq_eids,
    const u32* __restrict__ uniq_slots,
    const float* __restrict__ top8_w, // [4, 8]
    const float* __restrict__ inter,  // [4, 8, K]
    float* __restrict__ out_slots,    // [4, 8, N] (ws.moe_out_grp!)
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = uniq_eids[u];
    if (eid < 0) return;

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u32 slots = uniq_slots[u];
    int s0 = (int)(slots & 0xFFu);
    int s1 = (int)((slots >> 8) & 0xFFu);
    int s2 = (int)((slots >> 16) & 0xFFu);
    int s3 = (int)((slots >> 24) & 0xFFu);

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* dp16 = (const u32x4*)(d_packed + e_row * (u64)(K >> 1));
    const u16*   ds2  = (const u16*)(d_scales + e_row * (u64)(K >> 4));
    const f32x4* x0 = (s0 != 255) ? (const f32x4*)(inter + (u64)(0*8 + s0) * (u64)K) : nullptr;
    const f32x4* x1 = (s1 != 255) ? (const f32x4*)(inter + (u64)(1*8 + s1) * (u64)K) : nullptr;
    const f32x4* x2 = (s2 != 255) ? (const f32x4*)(inter + (u64)(2*8 + s2) * (u64)K) : nullptr;
    const f32x4* x3 = (s3 != 255) ? (const f32x4*)(inter + (u64)(3*8 + s3) * (u64)K) : nullptr;
    int n_pairs = K >> 5;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 dw = dp16[p]; u16 dsc = ds2[p];
        float dsa = fp8_lut[dsc & 0xFFu], dsb = fp8_lut[dsc >> 8];
        int b4 = p << 3;
        if (s0 != 255) a0 += dot16_lut(dw.x, dw.y, &x0[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x0[b4+4], pair_lut)*dsb;
        if (s1 != 255) a1 += dot16_lut(dw.x, dw.y, &x1[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x1[b4+4], pair_lut)*dsb;
        if (s2 != 255) a2 += dot16_lut(dw.x, dw.y, &x2[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x2[b4+4], pair_lut)*dsb;
        if (s3 != 255) a3 += dot16_lut(dw.x, dw.y, &x3[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x3[b4+4], pair_lut)*dsb;
    }
    float dts = d_ts[eid];
    if (s0 != 255) {
        a0 = wave32_sum(a0) * dts * top8_w[0*8 + s0];
        if (lid == 0u) out_slots[(u64)(0*8 + s0) * (u64)N + row] = a0;
    }
    if (s1 != 255) {
        a1 = wave32_sum(a1) * dts * top8_w[1*8 + s1];
        if (lid == 0u) out_slots[(u64)(1*8 + s1) * (u64)N + row] = a1;
    }
    if (s2 != 255) {
        a2 = wave32_sum(a2) * dts * top8_w[2*8 + s2];
        if (lid == 0u) out_slots[(u64)(2*8 + s2) * (u64)N + row] = a2;
    }
    if (s3 != 255) {
        a3 = wave32_sum(a3) * dts * top8_w[3*8 + s3];
        if (lid == 0u) out_slots[(u64)(3*8 + s3) * (u64)N + row] = a3;
    }
}

// Grid: (HIDDEN / 256 = 8, 4, 1), Block: (256, 1, 1) -> sums 8 slots into y_m4[4, HIDDEN]
extern "C" __global__ void moe_reduce8_m4(
    const float* __restrict__ out_slots, // [4, 8, N]
    float* __restrict__ y_m4,            // [4, N]
    int N
) {
    int col = (int)(bid_x() * 256u + tid_x());
    int tok = (int)bid_y();
    if (col >= N) return;
    u64 base = (u64)(tok * 8) * (u64)N + (u64)col;
    float s = out_slots[base + 0ull*N] + out_slots[base + 1ull*N] + out_slots[base + 2ull*N] + out_slots[base + 3ull*N]
            + out_slots[base + 4ull*N] + out_slots[base + 5ull*N] + out_slots[base + 6ull*N] + out_slots[base + 7ull*N];
    y_m4[(u64)tok * (u64)N + (u64)col] = s;
}

// Zero-atomic 1-WG-per-row BF16 GEMV M=4 (for small N <= 64, e.g. hc.inject N=4, K=8192 -> 4 WGs x 256 threads!)
extern "C" __global__ void bf16_gemv_m4_1row(
    const u16* __restrict__ w,
    const float* __restrict__ x_m4,
    float* __restrict__ y_m4,
    int N,
    int K
) {
    int row = (int)bid_x();
    if (row >= N) return;
    const u32x4* w8 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x04 = (const f32x4*)(x_m4 + 0ull * (u64)K);
    const f32x4* x14 = (const f32x4*)(x_m4 + 1ull * (u64)K);
    const f32x4* x24 = (const f32x4*)(x_m4 + 2ull * (u64)K);
    const f32x4* x34 = (const f32x4*)(x_m4 + 3ull * (u64)K);
    int n8 = K >> 3;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int i = (int)tid_x(); i < n8; i += 256) {
        u32x4 v = w8[i];
        float w0 = bf16_to_f32((u16)(v.x & 0xFFFFu)), w1 = bf16_to_f32((u16)(v.x >> 16));
        float w2 = bf16_to_f32((u16)(v.y & 0xFFFFu)), w3 = bf16_to_f32((u16)(v.y >> 16));
        float w4 = bf16_to_f32((u16)(v.z & 0xFFFFu)), w5 = bf16_to_f32((u16)(v.z >> 16));
        float w6 = bf16_to_f32((u16)(v.w & 0xFFFFu)), w7 = bf16_to_f32((u16)(v.w >> 16));
        f32x4 p0=x04[i*2], q0=x04[i*2+1]; a0 += p0.x*w0+p0.y*w1+p0.z*w2+p0.w*w3+q0.x*w4+q0.y*w5+q0.z*w6+q0.w*w7;
        f32x4 p1=x14[i*2], q1=x14[i*2+1]; a1 += p1.x*w0+p1.y*w1+p1.z*w2+p1.w*w3+q1.x*w4+q1.y*w5+q1.z*w6+q1.w*w7;
        f32x4 p2=x24[i*2], q2=x24[i*2+1]; a2 += p2.x*w0+p2.y*w1+p2.z*w2+p2.w*w3+q2.x*w4+q2.y*w5+q2.z*w6+q2.w*w7;
        f32x4 p3=x34[i*2], q3=x34[i*2+1]; a3 += p3.x*w0+p3.y*w1+p3.z*w2+p3.w*w3+q3.x*w4+q3.y*w5+q3.z*w6+q3.w*w7;
    }
    __shared__ float s0[8], s1[8], s2[8], s3[8];
    u32 wid = tid_x() >> 5, lid = tid_x() & 31u;
    a0 = wave32_sum(a0); a1 = wave32_sum(a1); a2 = wave32_sum(a2); a3 = wave32_sum(a3);
    if (lid == 0u) { s0[wid]=a0; s1[wid]=a1; s2[wid]=a2; s3[wid]=a3; }
    barrier();
    if (tid_x() == 0u) {
        float t0=0.f, t1=0.f, t2=0.f, t3=0.f;
        for (int j=0; j<8; j++) { t0+=s0[j]; t1+=s1[j]; t2+=s2[j]; t3+=s3[j]; }
        y_m4[0ull*(u64)N + row] = t0; y_m4[1ull*(u64)N + row] = t1;
        y_m4[2ull*(u64)N + row] = t2; y_m4[3ull*(u64)N + row] = t3;
    }
}

// 4-wave/WG BF16 GEMV M=4 (for medium N <= 256, e.g. hc.down N=256 -> 64 WGs saturating all 40/64 CUs!)
extern "C" __global__ void bf16_gemv_m4_4w(
    const u16* __restrict__ w,
    const float* __restrict__ x_m4,
    float* __restrict__ y_m4,
    int N,
    int K
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 4u + wid);
    if (row >= N) return;
    const u32x4* w8 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x04 = (const f32x4*)(x_m4 + 0ull * (u64)K);
    const f32x4* x14 = (const f32x4*)(x_m4 + 1ull * (u64)K);
    const f32x4* x24 = (const f32x4*)(x_m4 + 2ull * (u64)K);
    const f32x4* x34 = (const f32x4*)(x_m4 + 3ull * (u64)K);
    int n8 = K >> 3;
    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int i = (int)lid; i < n8; i += 32) {
        u32x4 v = w8[i];
        float w0 = bf16_to_f32((u16)(v.x & 0xFFFFu)), w1 = bf16_to_f32((u16)(v.x >> 16));
        float w2 = bf16_to_f32((u16)(v.y & 0xFFFFu)), w3 = bf16_to_f32((u16)(v.y >> 16));
        float w4 = bf16_to_f32((u16)(v.z & 0xFFFFu)), w5 = bf16_to_f32((u16)(v.z >> 16));
        float w6 = bf16_to_f32((u16)(v.w & 0xFFFFu)), w7 = bf16_to_f32((u16)(v.w >> 16));
        f32x4 p0=x04[i*2], q0=x04[i*2+1]; a0 += p0.x*w0+p0.y*w1+p0.z*w2+p0.w*w3+q0.x*w4+q0.y*w5+q0.z*w6+q0.w*w7;
        f32x4 p1=x14[i*2], q1=x14[i*2+1]; a1 += p1.x*w0+p1.y*w1+p1.z*w2+p1.w*w3+q1.x*w4+q1.y*w5+q1.z*w6+q1.w*w7;
        f32x4 p2=x24[i*2], q2=x24[i*2+1]; a2 += p2.x*w0+p2.y*w1+p2.z*w2+p2.w*w3+q2.x*w4+q2.y*w5+q2.z*w6+q2.w*w7;
        f32x4 p3=x34[i*2], q3=x34[i*2+1]; a3 += p3.x*w0+p3.y*w1+p3.z*w2+p3.w*w3+q3.x*w4+q3.y*w5+q3.z*w6+q3.w*w7;
    }
    a0 = wave32_sum(a0); a1 = wave32_sum(a1); a2 = wave32_sum(a2); a3 = wave32_sum(a3);
    if (lid == 0u) {
        y_m4[0ull*(u64)N + row] = a0; y_m4[1ull*(u64)N + row] = a1;
        y_m4[2ull*(u64)N + row] = a2; y_m4[3ull*(u64)N + row] = a3;
    }
}


// ============================================================================
// 34. Zero-Spill Chunk-4 MoE Deduplication for M=8 (1.8x-2.0x faster M=8 MoE!)
// ============================================================================
// chunk_eids[64]: expert ID for chunk u (-1 if unused)
// chunk_ts[64]:   packed 4 bytes: byte j (0..3) = (tok << 3) | k (0..63), or 0xFF if unused
extern "C" __global__ void moe_build_chunks4_m8(
    const int* __restrict__ expert_ids, // [8, 8]
    int* __restrict__ chunk_eids,       // [64]
    u32* __restrict__ chunk_ts          // [64]
) {
    if (tid_x() != 0u) return;
    int eids[64];
    for (int i = 0; i < 64; i++) eids[i] = expert_ids[i];
    int c_cnt = 0;
    int c_fill[64];
    for (int t = 0; t < 8; t++) {
        for (int k = 0; k < 8; k++) {
            int e = eids[t * 8 + k];
            int found = -1;
            for (int u = 0; u < c_cnt; u++) {
                if (chunk_eids[u] == e && c_fill[u] < 4) { found = u; break; }
            }
            if (found < 0) {
                found = c_cnt++;
                chunk_eids[found] = e;
                chunk_ts[found] = 0xFFFFFFFFu;
                c_fill[found] = 0;
            }
            int j = c_fill[found]++;
            u32 code = (u32)((t << 3) | k);
            u32 mask = ~(0xFFu << (j * 8));
            chunk_ts[found] = (chunk_ts[found] & mask) | (code << (j * 8));
        }
    }
    for (int u = c_cnt; u < 64; u++) {
        chunk_eids[u] = -1;
        chunk_ts[u] = 0xFFFFFFFFu;
    }
}

// Grid: (MOE_INTER / 8 = 64, 64, 1), Block: (256, 1, 1)
// Reads each expert chunk ONCE across up to 4 tokens in registers (ZERO VGPR spill, ZERO atomics!)
extern "C" __global__ void moe_gu_silu_chunks4_m8(
    const u8* __restrict__ g_packed, const u8* __restrict__ g_scales, const float* __restrict__ g_ts,
    const u8* __restrict__ u_packed, const u8* __restrict__ u_scales, const float* __restrict__ u_ts,
    const int* __restrict__ chunk_eids,
    const u32* __restrict__ chunk_ts,
    const float* __restrict__ x_m8,   // [8, K]
    float* __restrict__ out_m8,       // [8, 8, N]
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = chunk_eids[u];
    if (eid < 0) return;

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u32 ts = chunk_ts[u];
    int c0 = (int)(ts & 0xFFu);
    int c1 = (int)((ts >> 8) & 0xFFu);
    int c2 = (int)((ts >> 16) & 0xFFu);
    int c3 = (int)((ts >> 24) & 0xFFu);

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* gp16 = (const u32x4*)(g_packed + e_row * (u64)(K >> 1));
    const u16*   gs2  = (const u16*)(g_scales + e_row * (u64)(K >> 4));
    const u32x4* up16 = (const u32x4*)(u_packed + e_row * (u64)(K >> 1));
    const u16*   us2  = (const u16*)(u_scales + e_row * (u64)(K >> 4));

    const f32x4* x0 = (c0 != 255) ? (const f32x4*)(x_m8 + (u64)(c0 >> 3) * (u64)K) : nullptr;
    const f32x4* x1 = (c1 != 255) ? (const f32x4*)(x_m8 + (u64)(c1 >> 3) * (u64)K) : nullptr;
    const f32x4* x2 = (c2 != 255) ? (const f32x4*)(x_m8 + (u64)(c2 >> 3) * (u64)K) : nullptr;
    const f32x4* x3 = (c3 != 255) ? (const f32x4*)(x_m8 + (u64)(c3 >> 3) * (u64)K) : nullptr;
    int n_pairs = K >> 5;

    float g0=0.f, u0=0.f, g1=0.f, u1=0.f, g2=0.f, u2=0.f, g3=0.f, u3=0.f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 gw = gp16[p]; u16 gsc = gs2[p];
        float gsa = fp8_lut[gsc & 0xFFu], gsb = fp8_lut[gsc >> 8];
        u32x4 uw = up16[p]; u16 usc = us2[p];
        float usa = fp8_lut[usc & 0xFFu], usb = fp8_lut[usc >> 8];
        int b4 = p << 3;
        if (c0 != 255) {
            g0 += dot16_lut(gw.x, gw.y, &x0[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x0[b4+4], pair_lut)*gsb;
            u0 += dot16_lut(uw.x, uw.y, &x0[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x0[b4+4], pair_lut)*usb;
        }
        if (c1 != 255) {
            g1 += dot16_lut(gw.x, gw.y, &x1[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x1[b4+4], pair_lut)*gsb;
            u1 += dot16_lut(uw.x, uw.y, &x1[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x1[b4+4], pair_lut)*usb;
        }
        if (c2 != 255) {
            g2 += dot16_lut(gw.x, gw.y, &x2[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x2[b4+4], pair_lut)*gsb;
            u2 += dot16_lut(uw.x, uw.y, &x2[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x2[b4+4], pair_lut)*usb;
        }
        if (c3 != 255) {
            g3 += dot16_lut(gw.x, gw.y, &x3[b4], pair_lut)*gsa + dot16_lut(gw.z, gw.w, &x3[b4+4], pair_lut)*gsb;
            u3 += dot16_lut(uw.x, uw.y, &x3[b4], pair_lut)*usa + dot16_lut(uw.z, uw.w, &x3[b4+4], pair_lut)*usb;
        }
    }
    float gts = g_ts[eid], uts = u_ts[eid];
    if (c0 != 255) {
        g0 = wave32_sum(g0)*gts; u0 = wave32_sum(u0)*uts;
        if (lid == 0u) out_m8[(u64)c0*(u64)N + row] = (g0 / (1.0f + fast_expf(-g0))) * u0;
    }
    if (c1 != 255) {
        g1 = wave32_sum(g1)*gts; u1 = wave32_sum(u1)*uts;
        if (lid == 0u) out_m8[(u64)c1*(u64)N + row] = (g1 / (1.0f + fast_expf(-g1))) * u1;
    }
    if (c2 != 255) {
        g2 = wave32_sum(g2)*gts; u2 = wave32_sum(u2)*uts;
        if (lid == 0u) out_m8[(u64)c2*(u64)N + row] = (g2 / (1.0f + fast_expf(-g2))) * u2;
    }
    if (c3 != 255) {
        g3 = wave32_sum(g3)*gts; u3 = wave32_sum(u3)*uts;
        if (lid == 0u) out_m8[(u64)c3*(u64)N + row] = (g3 / (1.0f + fast_expf(-g3))) * u3;
    }
}

// Grid: (HIDDEN / 8 = 256, 64, 1), Block: (256, 1, 1) -> ZERO-ATOMIC MoE Down dedup for M=8!
extern "C" __global__ void moe_dn_chunks4_m8(
    const u8* __restrict__ d_packed, const u8* __restrict__ d_scales, const float* __restrict__ d_ts,
    const int* __restrict__ chunk_eids,
    const u32* __restrict__ chunk_ts,
    const float* __restrict__ top8_w, // [8, 8]
    const float* __restrict__ inter,  // [8, 8, K]
    float* __restrict__ out_slots,    // [8, 8, N] (ws.moe_out_grp)
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = chunk_eids[u];
    if (eid < 0) return;

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u32 ts = chunk_ts[u];
    int c0 = (int)(ts & 0xFFu);
    int c1 = (int)((ts >> 8) & 0xFFu);
    int c2 = (int)((ts >> 16) & 0xFFu);
    int c3 = (int)((ts >> 24) & 0xFFu);

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* dp16 = (const u32x4*)(d_packed + e_row * (u64)(K >> 1));
    const u16*   ds2  = (const u16*)(d_scales + e_row * (u64)(K >> 4));
    const f32x4* x0 = (c0 != 255) ? (const f32x4*)(inter + (u64)c0 * (u64)K) : nullptr;
    const f32x4* x1 = (c1 != 255) ? (const f32x4*)(inter + (u64)c1 * (u64)K) : nullptr;
    const f32x4* x2 = (c2 != 255) ? (const f32x4*)(inter + (u64)c2 * (u64)K) : nullptr;
    const f32x4* x3 = (c3 != 255) ? (const f32x4*)(inter + (u64)c3 * (u64)K) : nullptr;
    int n_pairs = K >> 5;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 dw = dp16[p]; u16 dsc = ds2[p];
        float dsa = fp8_lut[dsc & 0xFFu], dsb = fp8_lut[dsc >> 8];
        int b4 = p << 3;
        if (c0 != 255) a0 += dot16_lut(dw.x, dw.y, &x0[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x0[b4+4], pair_lut)*dsb;
        if (c1 != 255) a1 += dot16_lut(dw.x, dw.y, &x1[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x1[b4+4], pair_lut)*dsb;
        if (c2 != 255) a2 += dot16_lut(dw.x, dw.y, &x2[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x2[b4+4], pair_lut)*dsb;
        if (c3 != 255) a3 += dot16_lut(dw.x, dw.y, &x3[b4], pair_lut)*dsa + dot16_lut(dw.z, dw.w, &x3[b4+4], pair_lut)*dsb;
    }
    float dts = d_ts[eid];
    if (c0 != 255) { a0 = wave32_sum(a0) * dts * top8_w[c0]; if (lid == 0u) out_slots[(u64)c0 * (u64)N + row] = a0; }
    if (c1 != 255) { a1 = wave32_sum(a1) * dts * top8_w[c1]; if (lid == 0u) out_slots[(u64)c1 * (u64)N + row] = a1; }
    if (c2 != 255) { a2 = wave32_sum(a2) * dts * top8_w[c2]; if (lid == 0u) out_slots[(u64)c2 * (u64)N + row] = a2; }
    if (c3 != 255) { a3 = wave32_sum(a3) * dts * top8_w[c3]; if (lid == 0u) out_slots[(u64)c3 * (u64)N + row] = a3; }
}

// Grid: (HIDDEN / 256 = 8, 8, 1), Block: (256, 1, 1) -> sums 8 expert slots into y_m8[8, HIDDEN]
extern "C" __global__ void moe_reduce8_m8(
    const float* __restrict__ out_slots, // [8, 8, N]
    float* __restrict__ y_m8,            // [8, N]
    int N
) {
    int col = (int)(bid_x() * 256u + tid_x());
    int tok = (int)bid_y();
    if (col >= N) return;
    u64 base = (u64)(tok * 8) * (u64)N + (u64)col;
    float s = out_slots[base + 0ull*N] + out_slots[base + 1ull*N] + out_slots[base + 2ull*N] + out_slots[base + 3ull*N]
            + out_slots[base + 4ull*N] + out_slots[base + 5ull*N] + out_slots[base + 6ull*N] + out_slots[base + 7ull*N];
    y_m8[(u64)tok * (u64)N + (u64)col] = s;
}

static __device__ inline float e2m1_valu(u32 n) {
    u32 s = (n & 8u) << 28;
    u32 e = (n >> 1) & 3u;
    u32 m = n & 1u;
    u32 bits = (e ? (((e + 126u) << 23) | (m << 22)) : (m ? 0x3F000000u : 0u)) | s;
    union { u32 u; float f; } o; o.u = bits;
    return o.f;
}

static __device__ inline float dot16_nolut(u32 w0, u32 w1, const f32x4* __restrict__ xp) {
    f32x4 a = xp[0], b = xp[1], c = xp[2], d = xp[3];
    float s = 0.f;
    s = __builtin_fmaf(e2m1_valu(w0 & 15u), a.x, s);
    s = __builtin_fmaf(e2m1_valu((w0 >> 4) & 15u), a.y, s);
    s = __builtin_fmaf(e2m1_valu((w0 >> 8) & 15u), a.z, s);
    s = __builtin_fmaf(e2m1_valu((w0 >> 12) & 15u), a.w, s);
    s = __builtin_fmaf(e2m1_valu((w0 >> 16) & 15u), b.x, s);
    s = __builtin_fmaf(e2m1_valu((w0 >> 20) & 15u), b.y, s);
    s = __builtin_fmaf(e2m1_valu((w0 >> 24) & 15u), b.z, s);
    s = __builtin_fmaf(e2m1_valu((w0 >> 28) & 15u), b.w, s);
    s = __builtin_fmaf(e2m1_valu(w1 & 15u), c.x, s);
    s = __builtin_fmaf(e2m1_valu((w1 >> 4) & 15u), c.y, s);
    s = __builtin_fmaf(e2m1_valu((w1 >> 8) & 15u), c.z, s);
    s = __builtin_fmaf(e2m1_valu((w1 >> 12) & 15u), c.w, s);
    s = __builtin_fmaf(e2m1_valu((w1 >> 16) & 15u), d.x, s);
    s = __builtin_fmaf(e2m1_valu((w1 >> 20) & 15u), d.y, s);
    s = __builtin_fmaf(e2m1_valu((w1 >> 24) & 15u), d.z, s);
    s = __builtin_fmaf(e2m1_valu((w1 >> 28) & 15u), d.w, s);
    return s;
}

extern "C" __global__ void moe_gu_silu_dedup_m4_nolut(
    const u8* __restrict__ g_packed, const u8* __restrict__ g_scales, const float* __restrict__ g_ts,
    const u8* __restrict__ u_packed, const u8* __restrict__ u_scales, const float* __restrict__ u_ts,
    const int* __restrict__ uniq_eids,
    const u32* __restrict__ uniq_slots,
    const float* __restrict__ x_m4,
    float* __restrict__ out_m4,
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = uniq_eids[u];
    if (eid < 0) return;

    u32 t = tid_x();
    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u32 slots = uniq_slots[u];
    int active_tok[4], active_sl[4], n_act = 0;
    #pragma unroll
    for (int tok = 0; tok < 4; tok++) {
        int sl = (int)((slots >> (tok * 8)) & 0xFFu);
        if (sl != 255) { active_tok[n_act] = tok; active_sl[n_act] = sl; n_act++; }
    }

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* gp16 = (const u32x4*)(g_packed + e_row * (u64)(K >> 1));
    const u16*   gs2  = (const u16*)(g_scales + e_row * (u64)(K >> 4));
    const u32x4* up16 = (const u32x4*)(u_packed + e_row * (u64)(K >> 1));
    const u16*   us2  = (const u16*)(u_scales + e_row * (u64)(K >> 4));
    int n_pairs = K >> 5;

    float ga[4] = {0.f,0.f,0.f,0.f}, ua[4] = {0.f,0.f,0.f,0.f};
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 gw = gp16[p]; u16 gsc = gs2[p];
        u32x4 uw = up16[p]; u16 usc = us2[p];
        float gsa = fp8_e4m3_valu(gsc & 0xFFu), gsb = fp8_e4m3_valu(gsc >> 8);
        float usa = fp8_e4m3_valu(usc & 0xFFu), usb = fp8_e4m3_valu(usc >> 8);
        int b4 = p << 3;
        for (int a = 0; a < n_act; a++) {
            const f32x4* xp = (const f32x4*)(x_m4 + (u64)active_tok[a] * (u64)K) + b4;
            ga[a] += dot16_nolut(gw.x, gw.y, xp) * gsa + dot16_nolut(gw.z, gw.w, xp + 4) * gsb;
            ua[a] += dot16_nolut(uw.x, uw.y, xp) * usa + dot16_nolut(uw.z, uw.w, xp + 4) * usb;
        }
    }
    float gts = g_ts[eid], uts = u_ts[eid];
    for (int a = 0; a < n_act; a++) {
        float g = wave32_sum(ga[a]) * gts;
        float uv = wave32_sum(ua[a]) * uts;
        if (lid == 0u) {
            int idx = active_tok[a] * 8 + active_sl[a];
            out_m4[(u64)idx * (u64)N + (u64)row] = (g / (1.0f + fast_expf(-g))) * uv;
        }
    }
}

extern "C" __global__ void moe_down_wsum_m_nolut(
    const u8* __restrict__ d_packed, const u8* __restrict__ d_scales, const float* __restrict__ d_ts,
    const int* __restrict__ top8_id, const float* __restrict__ top8_w,
    const float* __restrict__ inter, float* __restrict__ y, int N, int K
) {
    u32 tok = bid_y();
    u32 t = tid_x(); u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;
    int n_pairs = K >> 5;
    float total = 0.f;
    for (int k = 0; k < 8; k++) {
        int eid = top8_id[tok * 8u + (u32)k];
        float w_e = top8_w[tok * 8u + (u32)k] * d_ts[eid];
        u64 e_row = (u64)eid * (u64)N + (u64)row;
        const u32x4* dp16 = (const u32x4*)(d_packed + e_row * (u64)(K >> 1));
        const u16*   ds2  = (const u16*)(d_scales + e_row * (u64)(K >> 4));
        const f32x4* xp0 = (const f32x4*)(inter + (u64)(tok * 8u + (u32)k) * (u64)K);
        float acc = 0.f;
        for (int p = (int)lid; p < n_pairs; p += 32) {
            u32x4 dw = dp16[p]; u16 dsc = ds2[p];
            float dsa = fp8_e4m3_valu(dsc & 0xFFu), dsb = fp8_e4m3_valu(dsc >> 8);
            const f32x4* xp = xp0 + (p << 3);
            acc += dot16_nolut(dw.x, dw.y, xp) * dsa + dot16_nolut(dw.z, dw.w, xp + 4) * dsb;
        }
        total += wave32_sum(acc) * w_e;
    }
    if (lid == 0u) y[(u64)tok * (u64)N + (u64)row] = total;
}

// Half-Wave (16t/row, 16 rows/WG) Zero-Atomic Dedup MoE Down M=4!
// Grid: (HIDDEN / 16 = 128, 32, 1), Block: (256, 1, 1) -> 100% active lanes for K=512!
extern "C" __global__ void moe_dn_dedup_h16_m4(
    const u8* __restrict__ d_packed, const u8* __restrict__ d_scales, const float* __restrict__ d_ts,
    const int* __restrict__ uniq_eids,
    const u32* __restrict__ uniq_slots,
    const float* __restrict__ top8_w,
    const float* __restrict__ inter,
    float* __restrict__ out_slots,
    int N,
    int K
) {
    u32 u = bid_y();
    int eid = uniq_eids[u];
    if (eid < 0) return;

    __shared__ f32x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_lut[t] = { e2m1_init(t & 15u), e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 hwid = t >> 4, hlane = t & 15u;
    int row = (int)(bid_x() * 16u + hwid);
    if (row >= N) return;

    u32 slots = uniq_slots[u];
    int active_idx[4], n_act = 0;
    #pragma unroll
    for (int tok = 0; tok < 4; tok++) {
        int sl = (int)((slots >> (tok * 8)) & 0xFFu);
        if (sl != 255) { active_idx[n_act++] = tok * 8 + sl; }
    }

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* dp16 = (const u32x4*)(d_packed + e_row * (u64)(K >> 1));
    const u16*   ds2  = (const u16*)(d_scales + e_row * (u64)(K >> 4));
    int n_pairs = K >> 5;

    float da[4] = {0.f,0.f,0.f,0.f};
    for (int p = (int)hlane; p < n_pairs; p += 16) {
        u32x4 dw = dp16[p]; u16 dsc = ds2[p];
        float dsa = fp8_lut[dsc & 0xFFu], dsb = fp8_lut[dsc >> 8];
        int b4 = p << 3;
        for (int a = 0; a < n_act; a++) {
            const f32x4* xp = (const f32x4*)(inter + (u64)active_idx[a] * (u64)K) + b4;
            da[a] += dot16_lut(dw.x, dw.y, xp, pair_lut) * dsa + dot16_lut(dw.z, dw.w, xp + 4, pair_lut) * dsb;
        }
    }
    float dts = d_ts[eid];
    for (int a = 0; a < n_act; a++) {
        float v = wave16_sum(da[a]) * dts;
        if (hlane == 0u) {
            int idx = active_idx[a];
            out_slots[(u64)idx * (u64)N + (u64)row] = v * top8_w[idx];
        }
    }
}

// ============================================================================
// 40. Dynamic-Pos DFlash2 Kernels for 1-Shot HipGraph Capture!
// ============================================================================
extern "C" __global__ void df_embed_block_dyn(
    const u16* __restrict__ embed_bf16,
    const int* __restrict__ d_anchor,
    int mask_tok,
    float* __restrict__ d_h,
    float* __restrict__ d_r,
    int block_sz,
    int hidden
) {
    u32 m = bid_x();
    int tok = (m == 0u) ? d_anchor[0] : mask_tok;
    const u16* src = embed_bf16 + (u64)tok * (u64)hidden;
    float* dst_h = d_h + (u64)m * (u64)hidden;
    float* dst_r = d_r + (u64)m * (u64)hidden;
    for (int i = (int)tid_x(); i < hidden; i += 256) {
        float v = bf16_to_f32(src[i]);
        dst_h[i] = v;
        dst_r[i] = v;
    }
}

extern "C" __global__ void df_rms_rope_hd128_dyn(
    float* __restrict__ x,
    const float* __restrict__ nw,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    int n_heads,
    const int* __restrict__ d_nctx
) {
    int start_pos = d_nctx[0];
    int idx = (int)bid_x();
    int m = idx / n_heads;
    int pos = start_pos + m;
    u32 d = tid_x();
    float* v = x + (u64)idx * 128ull;
    __shared__ float s[128];
    float val = v[d];
    float ss = val * val;
    s[d] = ss;
    barrier();
    for (u32 st = 64u; st > 0u; st >>= 1) { if (d < st) s[d] += s[d + st]; barrier(); }
    float inv = (1.0f / __builtin_sqrtf(s[0] / 128.0f + 1e-6f));
    s[d] = val * inv * nw[d];
    barrier();
    if (d < 64u) {
        float c = cos_t[(u64)pos * 64ull + d];
        float sn = sin_t[(u64)pos * 64ull + d];
        float a = s[d], b = s[d + 64u];
        v[d] = a * c - b * sn;
        v[d + 64u] = b * c + a * sn;
    }
}

extern "C" __global__ void df_scatter_kv_dyn(
    const float* __restrict__ src_k, const float* __restrict__ src_v,
    float* __restrict__ cache_k, float* __restrict__ cache_v,
    const int* __restrict__ d_nctx, int block_sz, int kv_dim
) {
    int nctx = d_nctx[0];
    int i = (int)(bid_x() * 256u + tid_x());
    int tot = block_sz * kv_dim;
    if (i < tot) {
        cache_k[(u64)nctx * (u64)kv_dim + (u64)i] = src_k[i];
        cache_v[(u64)nctx * (u64)kv_dim + (u64)i] = src_v[i];
    }
}

extern "C" __global__ void df_attn_gqa_f32_dyn(
    const float* __restrict__ q,
    const float* __restrict__ ck,
    const float* __restrict__ cv,
    float* __restrict__ out,
    const int* __restrict__ d_nctx,
    int block_sz
) {
    int nctx = d_nctx[0];
    int t = (int)bid_x();
    int h = (int)bid_y();
    int d = (int)tid_x();
    int kvh = h >> 3;
    int S = nctx + block_sz;
    int qpos = nctx + t;
    int s0 = (qpos >= 2047) ? (qpos - 2047) : 0;
    const float* qv = q + (u64)(t * 16 + h) * 128ull;
    float qd = qv[d] * 0.08838834764831845f; // 1/sqrt(128)
    __shared__ float s_dot[128];
    float m_max = -1e30f, l_sum = 0.f, acc = 0.f;
    for (int s = s0; s < S; s++) {
        const float* kv = ck + (u64)(s * 2 + kvh) * 128ull;
        const float* vv = cv + (u64)(s * 2 + kvh) * 128ull;
        s_dot[d] = qd * kv[d];
        barrier();
        for (u32 st = 64u; st > 0u; st >>= 1) { if (d < st) s_dot[d] += s_dot[d + st]; barrier(); }
        float sc = s_dot[0];
        float nm = (sc > m_max) ? sc : m_max;
        float alpha = fast_expf(m_max - nm);
        float w = fast_expf(sc - nm);
        acc = acc * alpha + w * vv[d];
        l_sum = l_sum * alpha + w;
        m_max = nm;
        barrier();
    }
    out[(u64)(t * 16 + h) * 128ull + d] = acc / (l_sum + 1e-12f);
}

extern "C" __global__ void df_walk_selector_k_dyn(
    const float* __restrict__ hp, const int* __restrict__ ids, const float* __restrict__ vals,
    const u16* __restrict__ pred, const u16* __restrict__ succ,
    const int* __restrict__ d_anchor, int* __restrict__ out_toks, int n_steps
) {
    u32 lane = tid_x();
    int prev_id = d_anchor[0];
    for (int step = 0; step < n_steps; ++step) {
        const float* hps = hp + (u64)(step + 1) * 256ull;
        const u16* pr = pred + (u64)prev_id * 256ull;
        int best_c = 0; float best_s = -1e30f;
        for (int c = 0; c < 16; ++c) {
            int sid = ids[step * 16 + c];
            const u16* sr = succ + (u64)sid * 256ull;
            float pdot = 0.0f;
            for (int d = (int)lane; d < 256; d += 32) {
                pdot += bf16_to_f32(pr[d]) * hps[d] * bf16_to_f32(sr[d]);
            }
            pdot = wave32_sum(pdot);
            float sc = vals[step * 16 + c] + pdot;
            if (sc > best_s) { best_s = sc; best_c = c; }
        }
        prev_id = ids[step * 16 + best_c];
        if (lane == 0u) out_toks[step] = prev_id;
    }
}

// ============================================================================
// 41. Native RDNA 3.5 (gfx1151) FP16 v_dot2_f32_f16 (fdot2) M=4 Kernel Suite!
// ============================================================================

extern "C" __global__ void f32_to_f16_vec(const float* __restrict__ src, f16* __restrict__ dst, int N) {
    int i = (int)(bid_x() * 256u + tid_x());
    if (i < N) dst[i] = (f16)src[i];
}

static __device__ inline float dot16_fdot2_reg(
    f16x2 d0, f16x2 d1, f16x2 d2, f16x2 d3,
    f16x2 d4, f16x2 d5, f16x2 d6, f16x2 d7,
    const u32x4* __restrict__ xp16
) {
    u32x4 a = xp16[0], b = xp16[1];
    float s = 0.f;
    s = __builtin_amdgcn_fdot2(d0, __builtin_bit_cast(f16x2, a.x), s, false);
    s = __builtin_amdgcn_fdot2(d1, __builtin_bit_cast(f16x2, a.y), s, false);
    s = __builtin_amdgcn_fdot2(d2, __builtin_bit_cast(f16x2, a.z), s, false);
    s = __builtin_amdgcn_fdot2(d3, __builtin_bit_cast(f16x2, a.w), s, false);
    s = __builtin_amdgcn_fdot2(d4, __builtin_bit_cast(f16x2, b.x), s, false);
    s = __builtin_amdgcn_fdot2(d5, __builtin_bit_cast(f16x2, b.y), s, false);
    s = __builtin_amdgcn_fdot2(d6, __builtin_bit_cast(f16x2, b.z), s, false);
    s = __builtin_amdgcn_fdot2(d7, __builtin_bit_cast(f16x2, b.w), s, false);
    return s;
}

extern "C" __global__ void nvfp4_dense_fdot2_m4(
    const u8* __restrict__ packed, const u8* __restrict__ scales, float ts,
    const f16* __restrict__ x_m4_f16, float* __restrict__ y_m4, int N, int K
) {
    __shared__ f16x2 pair_f16[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_f16[t] = { (f16)e2m1_init(t & 15u), (f16)e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u32x4* p16 = (const u32x4*)(packed + (u64)row * (u64)(K >> 1));
    const u16*   s2  = (const u16*)(scales + (u64)row * (u64)(K >> 4));
    const u32x4* x0 = (const u32x4*)(x_m4_f16 + 0ull * (u64)K);
    const u32x4* x1 = (const u32x4*)(x_m4_f16 + 1ull * (u64)K);
    const u32x4* x2 = (const u32x4*)(x_m4_f16 + 2ull * (u64)K);
    const u32x4* x3 = (const u32x4*)(x_m4_f16 + 3ull * (u64)K);
    int n_pairs = K >> 5;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 w = p16[p]; u16 sc = s2[p];
        float s0 = fp8_lut[sc & 0xFFu], s1 = fp8_lut[sc >> 8];
        int b4 = p << 2;
        {
            f16x2 d0=pair_f16[w.x&0xFFu], d1=pair_f16[(w.x>>8)&0xFFu], d2=pair_f16[(w.x>>16)&0xFFu], d3=pair_f16[w.x>>24];
            f16x2 d4=pair_f16[w.y&0xFFu], d5=pair_f16[(w.y>>8)&0xFFu], d6=pair_f16[(w.y>>16)&0xFFu], d7=pair_f16[w.y>>24];
            a0 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x0[b4]), s0, a0);
            a1 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x1[b4]), s0, a1);
            a2 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x2[b4]), s0, a2);
            a3 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x3[b4]), s0, a3);
        }
        {
            f16x2 d0=pair_f16[w.z&0xFFu], d1=pair_f16[(w.z>>8)&0xFFu], d2=pair_f16[(w.z>>16)&0xFFu], d3=pair_f16[w.z>>24];
            f16x2 d4=pair_f16[w.w&0xFFu], d5=pair_f16[(w.w>>8)&0xFFu], d6=pair_f16[(w.w>>16)&0xFFu], d7=pair_f16[w.w>>24];
            a0 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x0[b4+2]), s1, a0);
            a1 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x1[b4+2]), s1, a1);
            a2 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x2[b4+2]), s1, a2);
            a3 = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x3[b4+2]), s1, a3);
        }
    }
    a0 = wave32_sum(a0)*ts; a1 = wave32_sum(a1)*ts; a2 = wave32_sum(a2)*ts; a3 = wave32_sum(a3)*ts;
    if (lid == 0u) {
        y_m4[0ull*(u64)N + row]=a0; y_m4[1ull*(u64)N + row]=a1;
        y_m4[2ull*(u64)N + row]=a2; y_m4[3ull*(u64)N + row]=a3;
    }
}

// MoE Gate+Up+SiLU Dedup M=4 using fdot2 -> writes FP16 inter_f16 directly!
extern "C" __global__ void moe_gu_silu_dedup_fdot2_m4(
    const u8* __restrict__ g_packed, const u8* __restrict__ g_scales, const float* __restrict__ g_ts,
    const u8* __restrict__ u_packed, const u8* __restrict__ u_scales, const float* __restrict__ u_ts,
    const int* __restrict__ uniq_eids,
    const u32* __restrict__ uniq_slots,
    const f16* __restrict__ x_m4_f16,
    f16* __restrict__ out_m4_f16,
    int N, int K
) {
    u32 u = bid_y();
    int eid = uniq_eids[u];
    if (eid < 0) return;

    __shared__ f16x2 pair_f16[256];
    __shared__ float fp8_lut[256];
    u32 t = tid_x();
    pair_f16[t] = { (f16)e2m1_init(t & 15u), (f16)e2m1_init(t >> 4) };
    fp8_lut[t] = fp8_e4m3_init(t);
    barrier();

    u32 wid = t >> 5, lid = t & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    u32 slots = uniq_slots[u];
    int active_tok[4], active_sl[4], n_act = 0;
    #pragma unroll
    for (int tok = 0; tok < 4; tok++) {
        int sl = (int)((slots >> (tok * 8)) & 0xFFu);
        if (sl != 255) { active_tok[n_act] = tok; active_sl[n_act] = sl; n_act++; }
    }

    u64 e_row = (u64)eid * (u64)N + (u64)row;
    const u32x4* gp16 = (const u32x4*)(g_packed + e_row * (u64)(K >> 1));
    const u16*   gs2  = (const u16*)(g_scales + e_row * (u64)(K >> 4));
    const u32x4* up16 = (const u32x4*)(u_packed + e_row * (u64)(K >> 1));
    const u16*   us2  = (const u16*)(u_scales + e_row * (u64)(K >> 4));
    int n_pairs = K >> 5;

    float ga[4] = {0.f,0.f,0.f,0.f}, ua[4] = {0.f,0.f,0.f,0.f};
    for (int p = (int)lid; p < n_pairs; p += 32) {
        u32x4 gw = gp16[p]; u16 gsc = gs2[p];
        u32x4 uw = up16[p]; u16 usc = us2[p];
        float gsa = fp8_lut[gsc & 0xFFu], gsb = fp8_lut[gsc >> 8];
        float usa = fp8_lut[usc & 0xFFu], usb = fp8_lut[usc >> 8];
        int b4 = p << 2;
        {
            f16x2 d0=pair_f16[gw.x&0xFFu], d1=pair_f16[(gw.x>>8)&0xFFu], d2=pair_f16[(gw.x>>16)&0xFFu], d3=pair_f16[gw.x>>24];
            f16x2 d4=pair_f16[gw.y&0xFFu], d5=pair_f16[(gw.y>>8)&0xFFu], d6=pair_f16[(gw.y>>16)&0xFFu], d7=pair_f16[gw.y>>24];
            for (int a = 0; a < n_act; a++) {
                const u32x4* xp = (const u32x4*)(x_m4_f16 + (u64)active_tok[a] * (u64)K) + b4;
                ga[a] = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, xp), gsa, ga[a]);
            }
        }
        {
            f16x2 d0=pair_f16[gw.z&0xFFu], d1=pair_f16[(gw.z>>8)&0xFFu], d2=pair_f16[(gw.z>>16)&0xFFu], d3=pair_f16[gw.z>>24];
            f16x2 d4=pair_f16[gw.w&0xFFu], d5=pair_f16[(gw.w>>8)&0xFFu], d6=pair_f16[(gw.w>>16)&0xFFu], d7=pair_f16[gw.w>>24];
            for (int a = 0; a < n_act; a++) {
                const u32x4* xp = (const u32x4*)(x_m4_f16 + (u64)active_tok[a] * (u64)K) + b4 + 2;
                ga[a] = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, xp), gsb, ga[a]);
            }
        }
        {
            f16x2 d0=pair_f16[uw.x&0xFFu], d1=pair_f16[(uw.x>>8)&0xFFu], d2=pair_f16[(uw.x>>16)&0xFFu], d3=pair_f16[uw.x>>24];
            f16x2 d4=pair_f16[uw.y&0xFFu], d5=pair_f16[(uw.y>>8)&0xFFu], d6=pair_f16[(uw.y>>16)&0xFFu], d7=pair_f16[uw.y>>24];
            for (int a = 0; a < n_act; a++) {
                const u32x4* xp = (const u32x4*)(x_m4_f16 + (u64)active_tok[a] * (u64)K) + b4;
                ua[a] = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, xp), usa, ua[a]);
            }
        }
        {
            f16x2 d0=pair_f16[uw.z&0xFFu], d1=pair_f16[(uw.z>>8)&0xFFu], d2=pair_f16[(uw.z>>16)&0xFFu], d3=pair_f16[uw.z>>24];
            f16x2 d4=pair_f16[uw.w&0xFFu], d5=pair_f16[(uw.w>>8)&0xFFu], d6=pair_f16[(uw.w>>16)&0xFFu], d7=pair_f16[uw.w>>24];
            for (int a = 0; a < n_act; a++) {
                const u32x4* xp = (const u32x4*)(x_m4_f16 + (u64)active_tok[a] * (u64)K) + b4 + 2;
                ua[a] = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, xp), usb, ua[a]);
            }
        }
    }
    float gts = g_ts[eid], uts = u_ts[eid];
    for (int a = 0; a < n_act; a++) {
        float g = wave32_sum(ga[a]) * gts;
        float uv = wave32_sum(ua[a]) * uts;
        if (lid == 0u) {
            int idx = active_tok[a] * 8 + active_sl[a];
            out_m4_f16[(u64)idx * (u64)N + (u64)row] = (f16)((g / (1.0f + fast_expf(-g))) * uv);
        }
    }
}

// Half-Wave (16t/row) MoE Down WSum M=4 using fdot2 on FP16 inter!
extern "C" __global__ void moe_down_wsum_fdot2_m4(
    const u8* __restrict__ d_packed, const u8* __restrict__ d_scales, const float* __restrict__ d_ts,
    const int* __restrict__ top_ids, const float* __restrict__ top_w,
    const f16* __restrict__ inter_f16, float* __restrict__ out, int H, int I
) {
    u32 tid = tid_x();
    u32 m = bid_y();
    u32 hwid = tid >> 4, hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f16x2 pair_f16[256];
    __shared__ float fp8_lut[256];
    pair_f16[tid] = { (f16)e2m1_init(tid & 15u), (f16)e2m1_init(tid >> 4) };
    fp8_lut[tid] = fp8_e4m3_init(tid);
    barrier();
    if (row >= H) return;

    const int* mids = top_ids + (u64)m * 8ull;
    const float* mw = top_w   + (u64)m * 8ull;
    const f16* mi   = inter_f16 + (u64)m * 8ull * (u64)I;
    u64 p_stride = (u64)H * (u64)(I >> 1);
    u64 s_stride = (u64)H * (u64)(I >> 4);
    int n_pairs = I >> 5;
    float total = 0.0f;

    for (int k_idx = 0; k_idx < 8; ++k_idx) {
        int e = mids[k_idx];
        float w_e = mw[k_idx] * d_ts[e];
        const u32x4* x16 = (const u32x4*)(mi + (u64)k_idx * (u64)I);
        const u32x4* p16 = (const u32x4*)(d_packed + (u64)e * p_stride + (u64)row * (u64)(I >> 1));
        const u16*   s2  = (const u16*)(d_scales + (u64)e * s_stride + (u64)row * (u64)(I >> 4));
        float acc = 0.0f;
        for (int p = (int)hlane; p < n_pairs; p += 16) {
            u32x4 w = p16[p]; u16 sc = s2[p];
            float s0 = fp8_lut[sc & 0xFFu], s1 = fp8_lut[sc >> 8];
            int b4 = p << 2;
            {
                f16x2 d0=pair_f16[w.x&0xFFu], d1=pair_f16[(w.x>>8)&0xFFu], d2=pair_f16[(w.x>>16)&0xFFu], d3=pair_f16[w.x>>24];
                f16x2 d4=pair_f16[w.y&0xFFu], d5=pair_f16[(w.y>>8)&0xFFu], d6=pair_f16[(w.y>>16)&0xFFu], d7=pair_f16[w.y>>24];
                acc = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x16[b4]), s0, acc);
            }
            {
                f16x2 d0=pair_f16[w.z&0xFFu], d1=pair_f16[(w.z>>8)&0xFFu], d2=pair_f16[(w.z>>16)&0xFFu], d3=pair_f16[w.z>>24];
                f16x2 d4=pair_f16[w.w&0xFFu], d5=pair_f16[(w.w>>8)&0xFFu], d6=pair_f16[(w.w>>16)&0xFFu], d7=pair_f16[w.w>>24];
                acc = __builtin_fmaf(dot16_fdot2_reg(d0,d1,d2,d3,d4,d5,d6,d7, &x16[b4+2]), s1, acc);
            }
        }
        total += wave16_sum(acc) * w_e;
    }
    if (hlane == 0u) out[(u64)m * (u64)H + (u64)row] = total;
}

// ============================================================================
// 42. Zero-Barrier Fused FP16 Side-Output Kernels for evo (gfx1151) fdot2!
// ============================================================================
extern "C" __global__ void hc_up_mix_m_f16(
    const float* __restrict__ gate,
    const float* __restrict__ xn,
    float* __restrict__ y,
    f16*   __restrict__ y_f16
) {
    u32 m = bid_y();
    int d = (int)(bid_x() * 256u + tid_x());
    if (d >= 2048) return;
    const float* gm = gate + (u64)m * 8192ull;
    const float* xm = xn   + (u64)m * 8192ull;
    float mix = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = s * 2048 + d;
        mix += fast_sigmoid(gm[idx]) * xm[idx];
    }
    float v = 0.25f * mix;
    y[(u64)m * 2048ull + d] = v;
    y_f16[(u64)m * 2048ull + d] = (f16)v;
}

extern "C" __global__ void gdn_rmsnorm_gated_strided_f16(
    const float* __restrict__ core_out,
    const float* __restrict__ qkvzab,
    const float* __restrict__ norm_w,
    f16* __restrict__ gated_out_f16
) {
    u32 h = bid_x();
    u32 m = bid_y();
    u32 lane = tid_x();
    const float* cx = core_out + ((u64)m * 32ull + (u64)h) * 128ull;
    const float* cz = qkvzab + (u64)m * 12352ull + 8192ull + (u64)h * 128ull;
    f16* co = gated_out_f16 + ((u64)m * 32ull + (u64)h) * 128ull;

    float v0 = cx[lane], v1 = cx[lane + 32], v2 = cx[lane + 64], v3 = cx[lane + 96];
    float ss = wave32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float inv = __builtin_amdgcn_rsqf(ss * (1.0f / 128.0f) + 1e-6f);

    co[lane]      = (f16)(v0 * inv * norm_w[lane]      * fast_sigmoid(cz[lane]));
    co[lane + 32] = (f16)(v1 * inv * norm_w[lane + 32] * fast_sigmoid(cz[lane + 32]));
    co[lane + 64] = (f16)(v2 * inv * norm_w[lane + 64] * fast_sigmoid(cz[lane + 64]));
    co[lane + 96] = (f16)(v3 * inv * norm_w[lane + 96] * fast_sigmoid(cz[lane + 96]));
}

// ============================================================================
// 43. Zero-Barrier Fused FP8-HC fdot2 Kernels for evo (gfx1151)!
// ============================================================================
extern "C" __global__ void hc_combine_norm_f16(
    const float* __restrict__ h_prev,
    const float* __restrict__ block_out,
    const float* __restrict__ prev_inj,
    const float* __restrict__ norm_w,
    float* __restrict__ h_out,
    float* __restrict__ xn,
    f16*   __restrict__ xn_f16,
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
    float* hout   = h_out  + (u64)m * 8192ull + (u64)s * 2048ull;
    float* xout   = xn     + (u64)m * 8192ull + (u64)s * 2048ull;
    f16*   xout16 = xn_f16 + (u64)m * 8192ull + (u64)s * 2048ull;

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
        float xv = (hout[i] * inv) * (1.0f + nw[i]);
        xout[i] = xv;
        xout16[i] = (f16)xv;
    }
}

extern "C" __global__ void hc_lowrank_silu_m_f16(float* __restrict__ lowrank, f16* __restrict__ lowrank_f16) {
    u32 m = bid_x();
    u32 i = tid_x();
    if (i < 256u) {
        float x = lowrank[(u64)m * 256ull + i] * 0.25f;
        float v = x * fast_sigmoid(x);
        lowrank[(u64)m * 256ull + i] = v;
        lowrank_f16[(u64)m * 256ull + i] = (f16)v;
    }
}

extern "C" __global__ void fp8_fdot2_m4(
    const u8* __restrict__ w, const float* __restrict__ scales,
    const f16* __restrict__ x_m4_f16, float* __restrict__ y_m4, int N, int K
) {
    __shared__ f16 fp8_f16[256];
    u32 tid = tid_x();
    fp8_f16[tid] = (f16)fp8_e4m3_init(tid);
    barrier();

    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u32x4* w16 = (const u32x4*)(w + (u64)row * (u64)K);
    const u32x4* x0 = (const u32x4*)(x_m4_f16 + 0ull * (u64)K);
    const u32x4* x1 = (const u32x4*)(x_m4_f16 + 1ull * (u64)K);
    const u32x4* x2 = (const u32x4*)(x_m4_f16 + 2ull * (u64)K);
    const u32x4* x3 = (const u32x4*)(x_m4_f16 + 3ull * (u64)K);
    int n16 = K >> 4;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f;
    for (int i = (int)lid; i < n16; i += 32) {
        u32x4 v = w16[i];
        f16x2 d0 = { fp8_f16[v.x&0xFFu], fp8_f16[(v.x>>8)&0xFFu] };
        f16x2 d1 = { fp8_f16[(v.x>>16)&0xFFu], fp8_f16[v.x>>24] };
        f16x2 d2 = { fp8_f16[v.y&0xFFu], fp8_f16[(v.y>>8)&0xFFu] };
        f16x2 d3 = { fp8_f16[(v.y>>16)&0xFFu], fp8_f16[v.y>>24] };
        f16x2 d4 = { fp8_f16[v.z&0xFFu], fp8_f16[(v.z>>8)&0xFFu] };
        f16x2 d5 = { fp8_f16[(v.z>>16)&0xFFu], fp8_f16[v.z>>24] };
        f16x2 d6 = { fp8_f16[v.w&0xFFu], fp8_f16[(v.w>>8)&0xFFu] };
        f16x2 d7 = { fp8_f16[(v.w>>16)&0xFFu], fp8_f16[v.w>>24] };
        int b = i << 1;
        u32x4 p, q;
        p = x0[b]; q = x0[b+1];
        a0 = __builtin_amdgcn_fdot2(d0, __builtin_bit_cast(f16x2, p.x), a0, false);
        a0 = __builtin_amdgcn_fdot2(d1, __builtin_bit_cast(f16x2, p.y), a0, false);
        a0 = __builtin_amdgcn_fdot2(d2, __builtin_bit_cast(f16x2, p.z), a0, false);
        a0 = __builtin_amdgcn_fdot2(d3, __builtin_bit_cast(f16x2, p.w), a0, false);
        a0 = __builtin_amdgcn_fdot2(d4, __builtin_bit_cast(f16x2, q.x), a0, false);
        a0 = __builtin_amdgcn_fdot2(d5, __builtin_bit_cast(f16x2, q.y), a0, false);
        a0 = __builtin_amdgcn_fdot2(d6, __builtin_bit_cast(f16x2, q.z), a0, false);
        a0 = __builtin_amdgcn_fdot2(d7, __builtin_bit_cast(f16x2, q.w), a0, false);

        p = x1[b]; q = x1[b+1];
        a1 = __builtin_amdgcn_fdot2(d0, __builtin_bit_cast(f16x2, p.x), a1, false);
        a1 = __builtin_amdgcn_fdot2(d1, __builtin_bit_cast(f16x2, p.y), a1, false);
        a1 = __builtin_amdgcn_fdot2(d2, __builtin_bit_cast(f16x2, p.z), a1, false);
        a1 = __builtin_amdgcn_fdot2(d3, __builtin_bit_cast(f16x2, p.w), a1, false);
        a1 = __builtin_amdgcn_fdot2(d4, __builtin_bit_cast(f16x2, q.x), a1, false);
        a1 = __builtin_amdgcn_fdot2(d5, __builtin_bit_cast(f16x2, q.y), a1, false);
        a1 = __builtin_amdgcn_fdot2(d6, __builtin_bit_cast(f16x2, q.z), a1, false);
        a1 = __builtin_amdgcn_fdot2(d7, __builtin_bit_cast(f16x2, q.w), a1, false);

        p = x2[b]; q = x2[b+1];
        a2 = __builtin_amdgcn_fdot2(d0, __builtin_bit_cast(f16x2, p.x), a2, false);
        a2 = __builtin_amdgcn_fdot2(d1, __builtin_bit_cast(f16x2, p.y), a2, false);
        a2 = __builtin_amdgcn_fdot2(d2, __builtin_bit_cast(f16x2, p.z), a2, false);
        a2 = __builtin_amdgcn_fdot2(d3, __builtin_bit_cast(f16x2, p.w), a2, false);
        a2 = __builtin_amdgcn_fdot2(d4, __builtin_bit_cast(f16x2, q.x), a2, false);
        a2 = __builtin_amdgcn_fdot2(d5, __builtin_bit_cast(f16x2, q.y), a2, false);
        a2 = __builtin_amdgcn_fdot2(d6, __builtin_bit_cast(f16x2, q.z), a2, false);
        a2 = __builtin_amdgcn_fdot2(d7, __builtin_bit_cast(f16x2, q.w), a2, false);

        p = x3[b]; q = x3[b+1];
        a3 = __builtin_amdgcn_fdot2(d0, __builtin_bit_cast(f16x2, p.x), a3, false);
        a3 = __builtin_amdgcn_fdot2(d1, __builtin_bit_cast(f16x2, p.y), a3, false);
        a3 = __builtin_amdgcn_fdot2(d2, __builtin_bit_cast(f16x2, p.z), a3, false);
        a3 = __builtin_amdgcn_fdot2(d3, __builtin_bit_cast(f16x2, p.w), a3, false);
        a3 = __builtin_amdgcn_fdot2(d4, __builtin_bit_cast(f16x2, q.x), a3, false);
        a3 = __builtin_amdgcn_fdot2(d5, __builtin_bit_cast(f16x2, q.y), a3, false);
        a3 = __builtin_amdgcn_fdot2(d6, __builtin_bit_cast(f16x2, q.z), a3, false);
        a3 = __builtin_amdgcn_fdot2(d7, __builtin_bit_cast(f16x2, q.w), a3, false);
    }
    float sc = scales[row];
    a0=wave32_sum(a0)*sc; a1=wave32_sum(a1)*sc; a2=wave32_sum(a2)*sc; a3=wave32_sum(a3)*sc;
    if (lid == 0u) {
        y_m4[0ull*(u64)N + row]=a0; y_m4[1ull*(u64)N + row]=a1;
        y_m4[2ull*(u64)N + row]=a2; y_m4[3ull*(u64)N + row]=a3;
    }
}


// ============================================================================
// Step 3: gfx1151 RDNA 3.5 Native Wave32 H256 + G4 (4-bit) + G3 (3-bit) Kernels
// ============================================================================
__device__ __attribute__((always_inline)) float g3_shfl_xor(float v, u32 mask) {
    u32 b = __builtin_bit_cast(u32, v);
    u32 src = ((tid_x() & 31u) ^ mask) << 2;
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, b));
}
__device__ __attribute__((always_inline)) float g3_halfwave16_sum(float v) {
    v += g3_shfl_xor(v, 8u); v += g3_shfl_xor(v, 4u); v += g3_shfl_xor(v, 2u); v += g3_shfl_xor(v, 1u);
    return v;
}
__device__ __attribute__((always_inline)) float g3_qwave4_sum(float v) {
    v += g3_shfl_xor(v, 2u); v += g3_shfl_xor(v, 1u);
    return v;
}

// Fused GDN RMSNorm + SiLU-Gate + Register-Only FWHT-256 (0 LDS, 0 barriers!)
// Processes 2 heads (256 elems = 1 FWHT-256 block) per Wave32: grid=(16, M, 1), block=(32, 1, 1)
extern "C" __global__ void gdn_rmsnorm_gated_h256_f16(
    const float* __restrict__ core_out, // [M, 32, 128]
    const float* __restrict__ qkvzab,   // [M, 12352] (z at +8192)
    const float* __restrict__ norm_w,   // [128]
    f16*         __restrict__ out_h256  // [M, 4096] F16 (FWHT-256 ready for G4 out_proj!)
) {
    u32 pair = bid_x(); // 0..15 (heads 2*pair and 2*pair+1)
    u32 m    = bid_y(); // 0..M-1
    u32 lid  = tid_x(); // 0..31
    u32 h    = (pair << 1) | (lid >> 4); // head 0..31
    u32 h_off = (lid & 15u) << 3;        // 0, 8, ..., 120 inside head

    const float* cx = core_out + ((u64)m * 32ull + (u64)h) * 128ull + h_off;
    const float* cz = qkvzab   + (u64)m * 12352ull + 8192ull + (u64)h * 128ull + h_off;
    const float* nw = norm_w   + h_off;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { float x = cx[i]; v[i] = x; ss += x * x; }
    ss = g3_halfwave16_sum(ss);
    float inv = __builtin_amdgcn_rsqf(ss * (1.0f / 128.0f) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = v[i] * inv * nw[i] * fast_sigmoid(cz[i]);
    }
    // Register-only FWHT-256 across all 32 lanes (v[0..7] at lid*8 + 0..7)
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        bool neg = (lid & (u32)step) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = g3_shfl_xor(v[i], (u32)step);
            v[i] = neg ? (o - v[i]) : (v[i] + o);
        }
    }
    f16* dst = out_h256 + (u64)m * 4096ull + (u64)pair * 256ull + (u64)(lid << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = (f16)(v[i] * 0.0625f);
}

// 1. Wave32 Register-Only FWHT-256 (0 LDS, 0 barriers): F32 -> F16
extern "C" __global__ void fwht256_f32_to_f16(
    const float* __restrict__ X,
    f16*         __restrict__ Y,
    int total_blocks
) {
    int blk = (int)bid_x();
    if (blk >= total_blocks) return;
    u32 lid = tid_x() & 31u;
    const float* src = X + (u64)blk * 256ull;
    f16*         dst = Y + (u64)blk * 256ull;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = src[lid * 8u + i];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        bool neg = (lid & (u32)step) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = g3_shfl_xor(v[i], (u32)step);
            v[i] = neg ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[lid * 8u + i] = (f16)(v[i] * 0.0625f);
}

// 2. Wave32 Register-Only FWHT-256: F32 -> BF16 (for hipBLASLt prefill)
extern "C" __global__ void fwht256_f32_to_bf16(
    const float* __restrict__ X,
    u16*         __restrict__ Y,
    int total_blocks
) {
    int blk = (int)bid_x();
    if (blk >= total_blocks) return;
    u32 lid = tid_x() & 31u;
    const float* src = X + (u64)blk * 256ull;
    u16*         dst = Y + (u64)blk * 256ull;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = src[lid * 8u + i];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        bool neg = (lid & (u32)step) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = g3_shfl_xor(v[i], (u32)step);
            v[i] = neg ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[lid * 8u + i] = f32_to_bf16(v[i] * 0.0625f);
}

// 3. Wave32 Register-Only FWHT-256: BF16 in-place (for hipBLASLt MoE prefill)
extern "C" __global__ void fwht256_bf16_inplace(
    u16* __restrict__ X,
    int total_blocks
) {
    int blk = (int)bid_x();
    if (blk >= total_blocks) return;
    u32 lid = tid_x() & 31u;
    u16* p = X + (u64)blk * 256ull;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = bf16_to_f32(p[lid * 8u + i]);
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        bool neg = (lid & (u32)step) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = g3_shfl_xor(v[i], (u32)step);
            v[i] = neg ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[lid * 8u + i] = f32_to_bf16(v[i] * 0.0625f);
}

// 4. G4 (4-bit Wave32 fdot2, group-64 f16 scale, [-8..+7], ZERO LUT, safe for any K%64==0)
template<int M, int R>
__device__ __attribute__((always_inline)) void g4_wave32_fdot2_body(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X,
    float*       __restrict__ Y,
    int N, int K
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    int row_base = (int)(bid_x() * (u32)(8 * R) + wid * (u32)R);

    int ng = K >> 6;
    u64 w_row_stride = (u64)(K >> 5);
    const u32x4* Xv = (const u32x4*)X;
    int k_v4 = K >> 3;

    float acc[R][M];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    __shared__ u32x4 sm_x[M][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;

    for (int base_g = 0; base_g < ng; base_g += 32) {
        if (base_g > 0) barrier();
        int g_load = base_g + (int)g_l;
        if (g_load < ng) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                sm_x[m][q_l][g_l] = Xv[(u64)m * (u64)k_v4 + (u64)g_load * 8ull + (u64)q_l];
            }
        }
        barrier();

        int g = base_g + (int)lid;
        if (g < ng) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < N) {
                    const u32x4* wr = W + (u64)row * w_row_stride;
                    float sc = (float)S[(u64)row * (u64)ng + (u64)g];
                    u32x4 v0 = wr[g * 2 + 0];
                    u32x4 v1 = wr[g * 2 + 1];
                    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    f16x2 wh[32];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        u32 u = words[i];
                        wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
                        wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
                        wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
                        wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
                    }
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        float p = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            u32x4 xv = sm_x[m][q][lid];
                            int j = q * 4;
                            p = __builtin_amdgcn_fdot2(wh[j+0], __builtin_bit_cast(f16x2, xv.x), p, false);
                            p = __builtin_amdgcn_fdot2(wh[j+1], __builtin_bit_cast(f16x2, xv.y), p, false);
                            p = __builtin_amdgcn_fdot2(wh[j+2], __builtin_bit_cast(f16x2, xv.z), p, false);
                            p = __builtin_amdgcn_fdot2(wh[j+3], __builtin_bit_cast(f16x2, xv.w), p, false);
                        }
                        acc[r][m] += p * sc;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = wave32_sum(acc[r][m]);
                if (lid == 0u) Y[(u64)m * (u64)N + (u64)row] = s;
            }
        }
    }
}
extern "C" __global__ void g4_wave32_fdot2_m1(const u32x4* W, const f16* S, const f16x2* X, float* Y, int N, int K) { g4_wave32_fdot2_body<1, 1>(W,S,X,Y,N,K); }
extern "C" __global__ void g4_wave32_fdot2_m4(const u32x4* W, const f16* S, const f16x2* X, float* Y, int N, int K) { g4_wave32_fdot2_body<4, 1>(W,S,X,Y,N,K); }

// 4b. On-GPU G4 -> G3 repacker (for lossless draft-only G3 lm_head, K=2048!)
// 1 thread per (row, g3) where g3 in 0..15 -> 16 rows per 256-thread WG: grid=((N+15)/16, 1, 1), block=(256, 1, 1)
extern "C" __global__ void repack_g4_to_g3(
    const u32x4* __restrict__ W4,   // [N, K/32] u32x4
    const f16*   __restrict__ S4,   // [N, K/64] f16
    u32x4*       __restrict__ W3,   // [N, (K/128)*3] u32x4
    f16*         __restrict__ S3,   // [N, K/128] f16
    int N, int K
) {
    u32 tid = tid_x();
    int ng3 = K >> 7;               // 16 for K=2048
    int row = (int)(bid_x() * 16u + (tid >> 4));
    int g3  = (int)(tid & 15u);
    if (row >= N || g3 >= ng3) return;

    int ng4 = K >> 6;
    const u32x4* wr4 = W4 + (u64)row * (u64)(K >> 5);
    const f16*   sr4 = S4 + (u64)row * (u64)ng4;

    float vals[128];
    float amax = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int g4 = g3 * 2 + h;
        float sc = (float)sr4[g4];
        u32x4 v0 = wr4[g4 * 2 + 0];
        u32x4 v1 = wr4[g4 * 2 + 1];
        u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 u = words[i];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int q4 = (int)((u >> (n * 4)) & 0xFu) - 8;
                float fv = (float)q4 * sc;
                vals[h * 64 + i * 8 + n] = fv;
                float af = fv < 0.0f ? -fv : fv;
                if (af > amax) amax = af;
            }
        }
    }

    float sc3 = amax * (1.0f / 3.5f);
    if (sc3 < 1e-8f) sc3 = 1e-8f;
    f16 sc3_h = (f16)sc3;
    float inv_sc = 1.0f / (float)sc3_h;
    S3[(u64)row * (u64)ng3 + (u64)g3] = sc3_h;

    u32 lo_w[8];
    u32 hi_w[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            u32 lw = 0u;
            u32 hw = 0u;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float x0 = vals[h * 64 + w * 16 + p * 2 + 0] * inv_sc + 4.0f;
                float x1 = vals[h * 64 + w * 16 + p * 2 + 1] * inv_sc + 4.0f;
                int q0 = (int)(x0 < 0.0f ? 0.0f : (x0 > 7.0f ? 7.0f : x0));
                int q1 = (int)(x1 < 0.0f ? 0.0f : (x1 > 7.0f ? 7.0f : x1));
                if (q0 > 7) q0 = 7;
                if (q1 > 7) q1 = 7;
                // Pair-aligned bit-plane layout: even in low 16b, odd in high 16b
                lw |= ((u32)(q0 & 3) << (p * 2)) | ((u32)(q1 & 3) << (16 + p * 2));
                hw |= ((u32)((q0 >> 2) & 1) << p) | ((u32)((q1 >> 2) & 1) << (16 + p));
            }
            lo_w[h * 4 + w] = lw;
            hi_w[h * 2 + (w >> 1)] |= (hw << ((w & 1) * 8));
        }
    }
    // 100%-coalesced row layout: [32 x u32x4 lo] + [32 x u32x2 hi] = 48 u32x4 per row
    u32x4* wr3_row = W3 + (u64)row * 48ull;
    wr3_row[g3 * 2 + 0] = {lo_w[0], lo_w[1], lo_w[2], lo_w[3]};
    wr3_row[g3 * 2 + 1] = {lo_w[4], lo_w[5], lo_w[6], lo_w[7]};
    u64* hr3_row = (u64*)(wr3_row + 32);
    hr3_row[g3 * 2 + 0] = (u64)hi_w[0] | ((u64)hi_w[1] << 32);
    hr3_row[g3 * 2 + 1] = (u64)hi_w[2] | ((u64)hi_w[3] << 32);
}

// 4c. G3 Wave32 fdot2 M=1 with 4 KB transposed LDS & 100%-coalesced pair-aligned bit-planes
// grid = ((N+7)/8, 1, 1), block = (256, 1, 1), K = 2048
extern "C" __global__ void g3_wave32_fdot2_m1(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X,
    float*       __restrict__ Y,
    int N, int K
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);

    __shared__ u32x4 sm_x[8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    sm_x[q_l][g_l] = ((const u32x4*)X)[tid];
    barrier();
    if (row >= N) return;

    u32 g = lid >> 1;
    const u32x4* wr = W + (u64)row * 48ull;
    u32x4 lo = wr[lid];
    u64 hi = ((const u64*)(wr + 32))[lid];
    float sc = (float)S[(u64)row * 16ull + g];

    const f16x2 bias = {(f16)-516.0f, (f16)-516.0f};
    u32 lw[4] = {lo.x, lo.y, lo.z, lo.w};
    u32 hw[2] = {(u32)hi, (u32)(hi >> 32)};

    float acc = 0.0f;
    #pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        u32 gl = lw[w];
        u32 gh = (w & 1) ? (hw[w >> 1] >> 8) : hw[w >> 1];
        u32x4 xv0 = sm_x[w * 2 + 0][lid];
        u32x4 xv1 = sm_x[w * 2 + 1][lid];
        f16x2 x0 = __builtin_bit_cast(f16x2, xv0.x);
        f16x2 x1 = __builtin_bit_cast(f16x2, xv0.y);
        f16x2 x2 = __builtin_bit_cast(f16x2, xv0.z);
        f16x2 x3 = __builtin_bit_cast(f16x2, xv0.w);
        f16x2 x4 = __builtin_bit_cast(f16x2, xv1.x);
        f16x2 x5 = __builtin_bit_cast(f16x2, xv1.y);
        f16x2 x6 = __builtin_bit_cast(f16x2, xv1.z);
        f16x2 x7 = __builtin_bit_cast(f16x2, xv1.w);

        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl << 1)  & 0x00060006u) | ((gh << 3) & 0x00080008u)) + bias, x0, acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 1)  & 0x00060006u) | ((gh << 2) & 0x00080008u)) + bias, x1, acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 3)  & 0x00060006u) | ((gh << 1) & 0x00080008u)) + bias, x2, acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 5)  & 0x00060006u) | ( gh       & 0x00080008u)) + bias, x3, acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 7)  & 0x00060006u) | ((gh >> 1) & 0x00080008u)) + bias, x4, acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 9)  & 0x00060006u) | ((gh >> 2) & 0x00080008u)) + bias, x5, acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 11) & 0x00060006u) | ((gh >> 3) & 0x00080008u)) + bias, x6, acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 13) & 0x00060006u) | ((gh >> 4) & 0x00080008u)) + bias, x7, acc, false);
    }
    float s = wave32_sum(acc * sc);
    if (lid == 0u) Y[(u64)row] = s;
}

// 5. Dequant G4 -> BF16 (for hipBLASLt prefill)
extern "C" __global__ void dequant_g4_to_bf16(
    const u8*  __restrict__ W,
    const f16* __restrict__ S,
    u16*       __restrict__ out,
    int N, int K
) {
    u64 idx = (u64)bid_x() * 256ull + (u64)tid_x();
    u64 total_pairs = ((u64)N * (u64)K) >> 1;
    if (idx >= total_pairs) return;
    u64 k_pair = idx % (u64)(K >> 1);
    u64 row    = idx / (u64)(K >> 1);
    float sc = (float)S[row * (u64)(K >> 6) + (k_pair >> 5)];
    u8 b = W[idx];
    float v0 = ((float)(int)(b & 0x0Fu) - 8.0f) * sc;
    float v1 = ((float)(int)(b >> 4)    - 8.0f) * sc;
    out[idx * 2ull + 0ull] = f32_to_bf16(v0);
    out[idx * 2ull + 1ull] = f32_to_bf16(v1);
}

// 6. Dequant G3 3-bit experts -> BF16 (for hipBLASLt MoE prefill)
extern "C" __global__ void g3_dequant_experts_bf16(
    const u32* __restrict__ W,   // [E, N, ng * 12] u32
    const f16* __restrict__ S,   // [E, N, ng] f16
    u16*       __restrict__ out, // [E, N, K] bf16
    int E, int N, int K
) {
    int ng = K >> 7;
    u64 grp_idx = (u64)bid_x();
    u64 total_grps = (u64)E * (u64)N * (u64)ng;
    if (grp_idx >= total_grps) return;
    u32 j = tid_x(); // 0..127 (1 thread per weight in group of 128!)
    if (j >= 128u) return;
    float sc = (float)S[grp_idx];
    const u32* gptr = W + grp_idx * 12ull;
    u32 lo = (gptr[j >> 4] >> ((j & 15u) * 2u)) & 3u;
    u32 hi = (gptr[8u + (j >> 5)] >> (j & 31u)) & 1u;
    float v = ((float)(int)(lo | (hi << 2)) - 3.5f) * sc;
    out[grp_idx * 128ull + (u64)j] = f32_to_bf16(v);
}

// 7. Zero f32 buffer (HipGraph-safe)
extern "C" __global__ void zero_f32_buf(float* __restrict__ Y, int n) {
    int i = (int)(bid_x() * 256u + tid_x());
    if (i < n) Y[i] = 0.0f;
}

// 8. G3 MoE Gate+Up+SiLU Dedup M=4 (uses ws.uniq_eids[32], ws.uniq_slots[32*4], symmetric [-3.5..3.5]!)
// grid = (512/16 = 32, 32, 1), block = (256, 1, 1)
extern "C" __global__ void moe_gu_silu_g3_dedup_m4(
    const u32x4* __restrict__ Wg,
    const f16*   __restrict__ Sg,
    const u32x4* __restrict__ Wu,
    const f16*   __restrict__ Su,
    const int*   __restrict__ uniq_eids,
    const int*   __restrict__ uniq_slots,
    const f16x2* __restrict__ X_m4_h256,  // [4, 1024] f16x2
    float*       __restrict__ Y_inter,    // [32, 512] f32
    int N_inter, int K
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[4];
    int mask = 0;
    u32 ps_u = ((const u32*)uniq_slots)[u_idx];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        u32 km = (ps_u >> (m * 8)) & 0xFFu;
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid  = tid_x();
    u32 wid  = tid >> 5;
    u32 lid  = tid & 31u;

    __shared__ u32x4 sm_x[4][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    const u32x4* Xv = (const u32x4*)X_m4_h256;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (mask & (1 << m)) {
            sm_x[m][q_l][g_l] = Xv[(u64)m * 256ull + (u64)tid];
        }
    }
    barrier();

    u32 g    = lid >> 1;
    u32 half = lid & 1u;
    const f16x2 bias = {(f16)-516.0f, (f16)-516.0f};
    for (int iter = 0; iter < 1; ++iter) {
        int row = (int)(bid_x() * 8u + wid);
        if (row >= N_inter) continue;

        u64 row_off = ((u64)eid * (u64)N_inter + (u64)row) * 48ull;
        u64 sc_off  = ((u64)eid * (u64)N_inter + (u64)row) * 16ull;

        float scg = (float)Sg[sc_off + g];
        float scu = (float)Su[sc_off + g];

        u32x4 glo = Wg[row_off + g * 3u + half];
        const u32* ghp = (const u32*)(Wg + row_off + g * 3u + 2u) + half * 2u;
        u32x4 ulo = Wu[row_off + g * 3u + half];
        const u32* uhp = (const u32*)(Wu + row_off + g * 3u + 2u) + half * 2u;
        u32 ghw0 = ghp[0], ghw1 = ghp[1];
        u32 uhw0 = uhp[0], uhw1 = uhp[1];

        float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
        float acc_u[4] = {0.f, 0.f, 0.f, 0.f};
        {
            u32 glw[4] = {glo.x, glo.y, glo.z, glo.w};
            u32 ghw[2] = {ghw0, ghw1};
            f16x2 wh[32];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                u32 gl = glw[w];
                u32 gh16 = (ghw[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    u32 g_lo = gl >> (p * 4);
                    u32 g_hi = gh16 >> (p * 2);
                    wh[w * 8 + p] = __builtin_bit_cast(f16x2,
                        0x60016001u | ((g_lo & 3u) << 1) | ((g_hi & 1u) << 3)
                                    | ((g_lo & 12u) << 15) | ((g_hi & 2u) << 18)) + bias;
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (mask & (1 << m)) {
                    float ag = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        u32x4 xv = sm_x[m][q][lid];
                        int j = q * 4;
                        ag = __builtin_amdgcn_fdot2(wh[j+0], __builtin_bit_cast(f16x2, xv.x), ag, false);
                        ag = __builtin_amdgcn_fdot2(wh[j+1], __builtin_bit_cast(f16x2, xv.y), ag, false);
                        ag = __builtin_amdgcn_fdot2(wh[j+2], __builtin_bit_cast(f16x2, xv.z), ag, false);
                        ag = __builtin_amdgcn_fdot2(wh[j+3], __builtin_bit_cast(f16x2, xv.w), ag, false);
                    }
                    acc_g[m] = ag;
                }
            }
        }
        {
            u32 ulw[4] = {ulo.x, ulo.y, ulo.z, ulo.w};
            u32 uhw[2] = {uhw0, uhw1};
            f16x2 wh[32];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                u32 ul = ulw[w];
                u32 uh16 = (uhw[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    u32 u_lo = ul >> (p * 4);
                    u32 u_hi = uh16 >> (p * 2);
                    wh[w * 8 + p] = __builtin_bit_cast(f16x2,
                        0x60016001u | ((u_lo & 3u) << 1) | ((u_hi & 1u) << 3)
                                    | ((u_lo & 12u) << 15) | ((u_hi & 2u) << 18)) + bias;
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (mask & (1 << m)) {
                    float au = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        u32x4 xv = sm_x[m][q][lid];
                        int j = q * 4;
                        au = __builtin_amdgcn_fdot2(wh[j+0], __builtin_bit_cast(f16x2, xv.x), au, false);
                        au = __builtin_amdgcn_fdot2(wh[j+1], __builtin_bit_cast(f16x2, xv.y), au, false);
                        au = __builtin_amdgcn_fdot2(wh[j+2], __builtin_bit_cast(f16x2, xv.z), au, false);
                        au = __builtin_amdgcn_fdot2(wh[j+3], __builtin_bit_cast(f16x2, xv.w), au, false);
                    }
                    acc_u[m] = au;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (mask & (1 << m)) {
                float gv = wave32_sum(acc_g[m] * scg);
                float uv = wave32_sum(acc_u[m] * scu);
                if (lid == 0u) {
                    float sg = gv / (1.0f + __builtin_expf(-gv));
                    Y_inter[(u64)slots[m] * (u64)N_inter + (u64)row] = sg * uv;
                }
            }
        }
    }
}

// 9. G3 MoE Down Dedup M=4 (Quarter-Wave 4t/row, K=512, N=2048, atomicAdd weighted by top8_w!)
// grid = (2048/64 = 32, 32, 1), block = (256, 1, 1)
extern "C" __global__ void moe_dn_g3_dedup_m4(
    const u32x4* __restrict__ Wd,
    const f16*   __restrict__ Sd,
    const int*   __restrict__ uniq_eids,
    const int*   __restrict__ uniq_slots,
    const float* __restrict__ top8_w,          // [32] f32
    const f16x2* __restrict__ X_inter_h256,    // [32, 256] f16x2
    float*       __restrict__ Y_out,           // [4, 2048] f32 (pre-zeroed!)
    int N_hidden, int K_inter
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[4];
    int mask = 0;
    u32 ps_u = ((const u32*)uniq_slots)[u_idx];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        u32 km = (ps_u >> (m * 8)) & 0xFFu;
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 qw  = tid >> 2;
    u32 lid = tid & 3u;
    int row = (int)(bid_x() * 64u + qw);

    __shared__ f16x2 sm_x[4][4][65];
    u32 l_ld = tid >> 6;
    u32 o_ld = tid & 63u;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (mask & (1 << m)) {
            sm_x[m][l_ld][o_ld] = X_inter_h256[(u64)slots[m] * 256ull + (u64)tid];
        }
    }
    barrier();
    if (row >= N_hidden) return;

    u64 sc_off  = ((u64)eid * (u64)N_hidden + (u64)row) * 4ull;
    const f16x2 bias = {(f16)-516.0f, (f16)-516.0f};
    float sc = (float)Sd[sc_off + lid];

    u64 tile_idx = (u64)eid * (u64)(N_hidden >> 6) + (u64)bid_x();
    const u32x4* wt = Wd + tile_idx * 768ull;
    u32x4 lo0 = wt[0u   + tid];
    u32x4 lo1 = wt[256u + tid];
    u32x4 hi  = wt[512u + tid];
    u32 lw_a[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    u32 hw_a[4] = {hi.x, hi.y, hi.z, hi.w};

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        u32 lw = lw_a[w];
        u32 hw16 = (hw_a[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        int o0 = w * 8;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            u32 w_lo = lw >> (p * 4);
            u32 w_hi = hw16 >> (p * 2);
            f16x2 wd = __builtin_bit_cast(f16x2,
                0x60016001u | ((w_lo & 3u) << 1) | ((w_hi & 1u) << 3)
                            | ((w_lo & 12u) << 15) | ((w_hi & 2u) << 18)) + bias;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (mask & (1 << m)) {
                    f16x2 xv = sm_x[m][lid][o0 + p];
                    acc[m] = __builtin_amdgcn_fdot2(wd, xv, acc[m], false);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (mask & (1 << m)) {
            float s = g3_qwave4_sum(acc[m] * sc) * top8_w[slots[m]];
            if (lid == 0u) Y_out[(u64)slots[m] * (u64)N_hidden + (u64)row] = s;
        }
    }
}

// ============================================================================
// 10. G4 (4-bit H256 Wave32 fdot2) MoE Gate+Up+SiLU & Down Dedup M=4
// ============================================================================
static __device__ inline float g4_qwave8_sum(float v) {
    v += g3_shfl_xor(v, 4u);
    v += g3_shfl_xor(v, 2u);
    v += g3_shfl_xor(v, 1u);
    return v;
}

// 1 Wave32 per row (32 lanes = 32 groups of 64 = K=2048, ZERO K-loop!)
// grid = (512/8 = 64, 32, 1), block = (256, 1, 1)
extern "C" __global__ void moe_gu_silu_g4_dedup_m4(
    const u32x4* __restrict__ Wg,          // [E, 512, 64] u32x4
    const f16*   __restrict__ Sg,          // [E, 512, 32] f16
    const u32x4* __restrict__ Wu,          // [E, 512, 64] u32x4
    const f16*   __restrict__ Su,          // [E, 512, 32] f16
    const int*   __restrict__ uniq_eids,
    const int*   __restrict__ uniq_slots,
    const f16x2* __restrict__ X_m4_h256,   // [4, 1024] f16x2
    float*       __restrict__ Y_inter,     // [32, 512] f32
    int N_inter, int K
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[4];
    int mask = 0;
    u32 ps_u = ((const u32*)uniq_slots)[u_idx];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        u32 km = (ps_u >> (m * 8)) & 0xFFu;
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;

    __shared__ u32x4 sm_x[4][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (mask & (1 << m)) {
            sm_x[m][q_l][g_l] = ((const u32x4*)(X_m4_h256 + (u64)m * 1024ull))[tid];
        }
    }
    barrier();

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    for (int iter = 0; iter < 1; ++iter) {
        int row = (int)(bid_x() * 8u + wid);
        if (row >= N_inter) continue;

        u64 row_off = ((u64)eid * (u64)N_inter + (u64)row) * 64ull;
        u64 sc_off  = ((u64)eid * (u64)N_inter + (u64)row) * 32ull;

        float scg = (float)Sg[sc_off + lid];
        float scu = (float)Su[sc_off + lid];

        u32x4 gv0 = Wg[row_off + lid * 2u + 0u];
        u32x4 gv1 = Wg[row_off + lid * 2u + 1u];
        u32x4 uv0 = Wu[row_off + lid * 2u + 0u];
        u32x4 uv1 = Wu[row_off + lid * 2u + 1u];

        float pg[4] = {0.f, 0.f, 0.f, 0.f};
        float pu[4] = {0.f, 0.f, 0.f, 0.f};
        {
            u32 gw[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
            f16x2 wh[32];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                u32 g = gw[i];
                wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (g & 0xFu) | ((g & 0xF0u) << 12)) + bias;
                wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 8) & 0xFu) | ((g & 0xF000u) << 4)) + bias;
                wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 16) & 0xFu) | ((g & 0xF00000u) >> 4)) + bias;
                wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 24) & 0xFu) | ((g & 0xF0000000u) >> 12)) + bias;
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (mask & (1 << m)) {
                    float ag = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        u32x4 xv = sm_x[m][q][lid];
                        ag = __builtin_amdgcn_fdot2(wh[q*4+0], __builtin_bit_cast(f16x2, xv.x), ag, false);
                        ag = __builtin_amdgcn_fdot2(wh[q*4+1], __builtin_bit_cast(f16x2, xv.y), ag, false);
                        ag = __builtin_amdgcn_fdot2(wh[q*4+2], __builtin_bit_cast(f16x2, xv.z), ag, false);
                        ag = __builtin_amdgcn_fdot2(wh[q*4+3], __builtin_bit_cast(f16x2, xv.w), ag, false);
                    }
                    pg[m] = ag;
                }
            }
        }
        {
            u32 uw[8] = {uv0.x, uv0.y, uv0.z, uv0.w, uv1.x, uv1.y, uv1.z, uv1.w};
            f16x2 wh[32];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                u32 u = uw[i];
                wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
                wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
                wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
                wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (mask & (1 << m)) {
                    float au = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        u32x4 xv = sm_x[m][q][lid];
                        au = __builtin_amdgcn_fdot2(wh[q*4+0], __builtin_bit_cast(f16x2, xv.x), au, false);
                        au = __builtin_amdgcn_fdot2(wh[q*4+1], __builtin_bit_cast(f16x2, xv.y), au, false);
                        au = __builtin_amdgcn_fdot2(wh[q*4+2], __builtin_bit_cast(f16x2, xv.z), au, false);
                        au = __builtin_amdgcn_fdot2(wh[q*4+3], __builtin_bit_cast(f16x2, xv.w), au, false);
                    }
                    pu[m] = au;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (mask & (1 << m)) {
                float gv = wave32_sum(pg[m] * scg);
                float uv = wave32_sum(pu[m] * scu);
                if (lid == 0u) {
                    float sg = gv / (1.0f + __builtin_expf(-gv));
                    Y_inter[(u64)slots[m] * (u64)N_inter + (u64)row] = sg * uv;
                }
            }
        }
    }
}

// Quarter-Wave8 per row (8 lanes = 8 groups of 64 = K=512, ZERO K-loop!)
// grid = (2048/32 = 64, 32, 1), block = (256, 1, 1)
extern "C" __global__ void moe_dn_g4_dedup_m4(
    const u32x4* __restrict__ Wd,           // [E, 2048, 16] u32x4
    const f16*   __restrict__ Sd,           // [E, 2048, 8] f16
    const int*   __restrict__ uniq_eids,
    const int*   __restrict__ uniq_slots,
    const float* __restrict__ top8_w,       // [32] f32
    const f16x2* __restrict__ X_inter_h256, // [32, 256] f16x2
    float*       __restrict__ Y_out,        // [4, 2048] f32 (pre-zeroed!)
    int N_hidden, int K_inter
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[4];
    int mask = 0;
    u32 ps_u = ((const u32*)uniq_slots)[u_idx];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        u32 km = (ps_u >> (m * 8)) & 0xFFu;
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 qw  = tid >> 3;
    u32 lid = tid & 7u;
    int row = (int)(bid_x() * 32u + qw);

    __shared__ u32x4 sm_x[4][8][8];
    if (tid < 64u) {
        u32 g_l = tid >> 3;
        u32 q_l = tid & 7u;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (mask & (1 << m)) {
                sm_x[m][q_l][g_l] = ((const u32x4*)(X_inter_h256 + (u64)slots[m] * 256ull))[tid];
            }
        }
    }
    barrier();
    if (row >= N_hidden) return;

    u64 row_off = ((u64)eid * (u64)N_hidden + (u64)row) * 16ull;
    u64 sc_off  = ((u64)eid * (u64)N_hidden + (u64)row) * 8ull;

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    float sc = (float)Sd[sc_off + lid];

    u32x4 v0 = Wd[row_off + lid * 2u + 0u];
    u32x4 v1 = Wd[row_off + lid * 2u + 1u];
    u32 dw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    f16x2 wdh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 d = dw[i];
        wdh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (d & 0xFu) | ((d & 0xF0u) << 12)) + bias;
        wdh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 8) & 0xFu) | ((d & 0xF000u) << 4)) + bias;
        wdh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 16) & 0xFu) | ((d & 0xF00000u) >> 4)) + bias;
        wdh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 24) & 0xFu) | ((d & 0xF0000000u) >> 12)) + bias;
    }
    float pd[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (mask & (1 << m)) {
            float ad = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                ad = __builtin_amdgcn_fdot2(wdh[q*4+0], __builtin_bit_cast(f16x2, xv.x), ad, false);
                ad = __builtin_amdgcn_fdot2(wdh[q*4+1], __builtin_bit_cast(f16x2, xv.y), ad, false);
                ad = __builtin_amdgcn_fdot2(wdh[q*4+2], __builtin_bit_cast(f16x2, xv.z), ad, false);
                ad = __builtin_amdgcn_fdot2(wdh[q*4+3], __builtin_bit_cast(f16x2, xv.w), ad, false);
            }
            pd[m] = ad;
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (mask & (1 << m)) {
            float sv = g4_qwave8_sum(pd[m] * sc) * top8_w[slots[m]];
            if (lid == 0u) Y_out[(u64)slots[m] * (u64)N_hidden + (u64)row] = sv;
        }
    }
}

// 11. Wave32 Register-Only FWHT-256: F16 -> F16 (for launch_mat_fdot2_m4_pre!)
extern "C" __global__ void fwht256_f16_to_f16(
    const f16* __restrict__ X,
    f16*       __restrict__ Y,
    int total_blocks
) {
    int blk = (int)bid_x();
    if (blk >= total_blocks) return;
    u32 lid = tid_x() & 31u;
    const f16* src = X + (u64)blk * 256ull;
    f16*       dst = Y + (u64)blk * 256ull;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (float)src[lid * 8u + i];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        bool neg = (lid & (u32)step) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = g3_shfl_xor(v[i], (u32)step);
            v[i] = neg ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[lid * 8u + i] = (f16)(v[i] * 0.0625f);
}

// ============================================================================
// 12. Dedicated Silicon-Up gfx1151 Fused Hyper-Connection M=4 Kernels
// ============================================================================

// 12a. Fused HC Combine + RMSNorm + FWHT-256 + Inject partial dot!
// grid = (16, 1, 1) [m=0..3, s=0..3], block = (256, 1, 1) [8 Wave32s = 8x256 FWHT blocks]
// Writes: h_out[4,8192], xn[4,8192], xn_h256_f16[4,8192], inj_part[4,4,4] (per m,s,o)
extern "C" __global__ void hc_combine_norm_h256_inj_m4(
    const float* __restrict__ h_prev,       // [4, 8192]
    const float* __restrict__ block_out,    // [4, 2048]
    const float* __restrict__ prev_inj,     // [4, 4] (or null if has_prev==0)
    const float* __restrict__ norm_w,       // [8192]
    const u16*   __restrict__ w_inj_bf16,   // [4, 8192] BF16 (hc.inject)
    float*       __restrict__ h_out,        // [4, 8192]
    float*       __restrict__ xn,           // [4, 8192]
    f16*         __restrict__ xn_h256_f16,  // [4, 8192] F16
    float*       __restrict__ inj_part,     // [4, 4, 4] F32 (m, s, o)
    int has_prev
) {
    u32 m = bid_x() >> 2;
    u32 s = bid_x() & 3u;
    u32 t = tid_x();
    u32 wid = t >> 5;   // 0..7 (which 256-elem FWHT block inside this 2048-elem stream)
    u32 lid = t & 31u;  // 0..31 (8 elems per lane -> 256 elems per Wave32!)

    float scale = 1.0f;
    if (has_prev && prev_inj) {
        float z = prev_inj[(u64)m * 4ull + s] * 0.25f;
        scale = 2.0f * fast_sigmoid(z);
    }

    u64 stream_off = (u64)m * 8192ull + (u64)s * 2048ull;
    const float* src = h_prev    + stream_off;
    const float* blk = block_out + (u64)m * 2048ull;
    const float* nw  = norm_w    + (u64)s * 2048ull;
    float* hout      = h_out     + stream_off;
    float* xout      = xn        + stream_off;
    f16*   xh256     = xn_h256_f16 + stream_off;

    int base_i = (int)(wid * 256u + lid * 8u);
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = base_i + i;
        float h = src[idx] + (has_prev ? (scale * blk[idx]) : 0.0f);
        hout[idx] = h;
        v[i] = h;
        ss += h * h;
    }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lid == 0u) smem[wid] = ss;
    barrier();
    float tot_ss = 0.0f;
    if (t < 8u) tot_ss = smem[t];
    // Simple 8-lane sum via smem broadcast
    if (t == 0u) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc += smem[k];
        smem[0] = 1.0f / __builtin_sqrtf(acc * (1.0f / 2048.0f) + 1e-6f);
    }
    barrier();
    float inv_rms = smem[0];

    // Normalize -> write xn AND accumulate 4 inject dot products in registers (vectorized u32x4 BF16 loads)!
    float inj_acc[4] = {0.f, 0.f, 0.f, 0.f};
    u64 s_col_off = (u64)s * 2048ull + (u64)base_i;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = base_i + i;
        float nv = v[i] * inv_rms * (1.0f + nw[idx]);
        v[i] = nv;
        xout[idx] = nv;
    }
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        u32x4 wv = *reinterpret_cast<const u32x4*>(w_inj_bf16 + (u64)o * 8192ull + s_col_off);
        inj_acc[o] = v[0] * bf16_to_f32((u16)(wv.x)) + v[1] * bf16_to_f32((u16)(wv.x >> 16))
                   + v[2] * bf16_to_f32((u16)(wv.y)) + v[3] * bf16_to_f32((u16)(wv.y >> 16))
                   + v[4] * bf16_to_f32((u16)(wv.z)) + v[5] * bf16_to_f32((u16)(wv.z >> 16))
                   + v[6] * bf16_to_f32((u16)(wv.w)) + v[7] * bf16_to_f32((u16)(wv.w >> 16));
    }

    // Reduce inj_acc[0..3] across 256 threads -> inj_part[m, s, o]
    __shared__ float inj_s[4][8];
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        float ws = wave32_sum(inj_acc[o]);
        if (lid == 0u) inj_s[o][wid] = ws;
    }
    barrier();
    if (t < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += inj_s[t][k];
        inj_part[((u64)m * 4ull + (u64)s) * 4ull + (u64)t] = sum;
    }

    // Register-only Wave32 FWHT-256 directly on v[0..7] -> xn_h256_f16!
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        bool neg = (lid & (u32)step) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = g3_shfl_xor(v[i], (u32)step);
            v[i] = neg ? (o - v[i]) : (v[i] + o);
        }
    }
    typedef f16 f16x8 __attribute__((ext_vector_type(8)));
    f16x8 h8 = {
        (f16)(v[0] * 0.0625f), (f16)(v[1] * 0.0625f), (f16)(v[2] * 0.0625f), (f16)(v[3] * 0.0625f),
        (f16)(v[4] * 0.0625f), (f16)(v[5] * 0.0625f), (f16)(v[6] * 0.0625f), (f16)(v[7] * 0.0625f)
    };
    ((f16x8*)xh256)[base_i >> 3] = h8;
}

// 12b. Dedicated HC Down G4 (N=256, K=8192) -> 4 waves/WG = 64 WGs (saturates all 40 CUs!) + fused SiLU!
// Also finishes reducing inj_part[4,4,4] -> inj[4,4] in block 0 (ZERO extra launch for hc.inject!)
// grid = (64, 1, 1), block = (128, 1, 1)
extern "C" __global__ void hc_down_silu_g4_m4(
    const u32x4* __restrict__ W,          // [256, 256] u32x4 (K=8192 -> 128 groups * 2 u32x4)
    const f16*   __restrict__ S,          // [256, 128] f16
    const f16x2* __restrict__ X_h256,     // [4, 4096] f16x2
    const float* __restrict__ inj_part,   // [4, 4, 4] f32
    float*       __restrict__ lowrank,    // [4, 256] f32 (post-SiLU!)
    float*       __restrict__ inj_out     // [4, 4] f32
) {
    // 2 rows per 128-thread WG -> grid = (128, 1, 1), block = (128, 1, 1): 2x occupancy (-16 VGPRs) + 3.2 waves/40CUs!
    u32 tid = tid_x();
    int row_base = (int)(bid_x() * 2u);
    if (bid_x() == 0u && tid < 16u) {
        u32 m = tid >> 2;
        u32 o = tid & 3u;
        float sv = 0.0f;
        #pragma unroll
        for (u32 st = 0; st < 4u; ++st) sv += inj_part[((u64)m * 4ull + (u64)st) * 4ull + (u64)o];
        inj_out[(u64)m * 4ull + (u64)o] = sv;
    }

    u32 wid = tid >> 5;  // 0..3
    u32 lid = tid & 31u; // 0..31
    int g = (int)tid;    // 0..127 (1:1 thread-to-group!)

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    int xv_off = g * 8;
    const u32x4* x0 = ((const u32x4*)X_h256) + 0ull * 1024ull + xv_off;
    const u32x4* x1 = ((const u32x4*)X_h256) + 1ull * 1024ull + xv_off;
    const u32x4* x2 = ((const u32x4*)X_h256) + 2ull * 1024ull + xv_off;
    const u32x4* x3 = ((const u32x4*)X_h256) + 3ull * 1024ull + xv_off;

    float p[2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) { p[r][0] = 0.f; p[r][1] = 0.f; p[r][2] = 0.f; p[r][3] = 0.f; }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        u32x4 wv0 = W[(u64)(row_base + 0) * 256ull + (u64)(g * 2 + half)];
        u32x4 wv1 = W[(u64)(row_base + 1) * 256ull + (u64)(g * 2 + half)];
        u32 ws[2][4] = {
            {wv0.x, wv0.y, wv0.z, wv0.w},
            {wv1.x, wv1.y, wv1.z, wv1.w}
        };
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = half * 4 + k;
            u32x4 a0 = x0[i]; u32x4 a1 = x1[i]; u32x4 a2 = x2[i]; u32x4 a3 = x3[i];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                u32 u = ws[r][k];
                f16x2 w0 = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
                f16x2 w1 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
                f16x2 w2 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
                f16x2 w3 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
                p[r][0] = __builtin_amdgcn_fdot2(w0, __builtin_bit_cast(f16x2, a0.x), p[r][0], false);
                p[r][0] = __builtin_amdgcn_fdot2(w1, __builtin_bit_cast(f16x2, a0.y), p[r][0], false);
                p[r][0] = __builtin_amdgcn_fdot2(w2, __builtin_bit_cast(f16x2, a0.z), p[r][0], false);
                p[r][0] = __builtin_amdgcn_fdot2(w3, __builtin_bit_cast(f16x2, a0.w), p[r][0], false);
                p[r][1] = __builtin_amdgcn_fdot2(w0, __builtin_bit_cast(f16x2, a1.x), p[r][1], false);
                p[r][1] = __builtin_amdgcn_fdot2(w1, __builtin_bit_cast(f16x2, a1.y), p[r][1], false);
                p[r][1] = __builtin_amdgcn_fdot2(w2, __builtin_bit_cast(f16x2, a1.z), p[r][1], false);
                p[r][1] = __builtin_amdgcn_fdot2(w3, __builtin_bit_cast(f16x2, a1.w), p[r][1], false);
                p[r][2] = __builtin_amdgcn_fdot2(w0, __builtin_bit_cast(f16x2, a2.x), p[r][2], false);
                p[r][2] = __builtin_amdgcn_fdot2(w1, __builtin_bit_cast(f16x2, a2.y), p[r][2], false);
                p[r][2] = __builtin_amdgcn_fdot2(w2, __builtin_bit_cast(f16x2, a2.z), p[r][2], false);
                p[r][2] = __builtin_amdgcn_fdot2(w3, __builtin_bit_cast(f16x2, a2.w), p[r][2], false);
                p[r][3] = __builtin_amdgcn_fdot2(w0, __builtin_bit_cast(f16x2, a3.x), p[r][3], false);
                p[r][3] = __builtin_amdgcn_fdot2(w1, __builtin_bit_cast(f16x2, a3.y), p[r][3], false);
                p[r][3] = __builtin_amdgcn_fdot2(w2, __builtin_bit_cast(f16x2, a3.z), p[r][3], false);
                p[r][3] = __builtin_amdgcn_fdot2(w3, __builtin_bit_cast(f16x2, a3.w), p[r][3], false);
            }
        }
    }

    __shared__ float sm[2][4][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float sc = (float)S[(u64)(row_base + r) * 128ull + (u64)g];
        float s0 = wave32_sum(p[r][0] * sc);
        float s1 = wave32_sum(p[r][1] * sc);
        float s2 = wave32_sum(p[r][2] * sc);
        float s3 = wave32_sum(p[r][3] * sc);
        if (lid == 0u) { sm[r][0][wid] = s0; sm[r][1][wid] = s1; sm[r][2][wid] = s2; sm[r][3][wid] = s3; }
    }
    barrier();
    if (tid < 8u) {
        u32 r = tid >> 2;
        u32 m = tid & 3u;
        float x = (sm[r][m][0] + sm[r][m][1] + sm[r][m][2] + sm[r][m][3]) * 0.25f;
        lowrank[(u64)m * 256ull + (u64)(row_base + (int)r)] = x * fast_sigmoid(x);
    }
}

// 12c. Dedicated Fused HC Up (N=8192, K=256, G4) + Sigmoid + Stream Mix!
// 16 lanes per output dim d (4 streams x 4 groups of 64 = 100% ACTIVE LANES, ZERO hc_gate memory traffic!)
// 2 output dims per Wave32 -> 16 dims per 256-thread WG -> grid = (2048/16 = 128, 1, 1), block = (256, 1, 1)
extern "C" __global__ void hc_up_mix_g4_m4(
    const u32x4* __restrict__ W_up,         // [8192, 8] u32x4 (K=256 -> 4 groups * 2 u32x4)
    const f16*   __restrict__ S_up,         // [8192, 4] f16
    const float* __restrict__ lr_f32,       // [4, 256] f32 (post-SiLU lowrank -> inline FWHT-256 in LDS!)
    const float* __restrict__ xn,           // [4, 8192] f32
    float*       __restrict__ block_in,     // [4, 2048] f32
    f16*         __restrict__ block_in_f16  // [4, 2048] f16
) {
    __shared__ f16x2 sm_lr[4][128];
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    // Waves 0..3 compute register-only FWHT-256 of lr_f32[0..3, 256] into 2 KB LDS
    if (wid < 4u) {
        const float* src = lr_f32 + (u64)wid * 256ull;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src[lid * 8u + i];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
            v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
        #pragma unroll
        for (int step = 1; step <= 16; step <<= 1) {
            bool neg = (lid & (u32)step) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float o = g3_shfl_xor(v[i], (u32)step);
                v[i] = neg ? (o - v[i]) : (v[i] + o);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_lr[wid][lid * 4u + i] = {(f16)(v[i*2] * 0.0625f), (f16)(v[i*2+1] * 0.0625f)};
        }
    }
    barrier();

    u32 d_local = tid >> 4;        // 0..15
    u32 s       = (tid >> 2) & 3u; // 0..3 (stream)
    u32 g       = tid & 3u;        // 0..3 (group of 64 in K=256)
    int d = (int)(bid_x() * 16u + d_local);
    if (d >= 2048) return;

    int row = (int)s * 2048 + d;
    const u32x4* wr = W_up + (u64)row * 8ull;
    float sc = (float)S_up[(u64)row * 4ull + g];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};

    u32x4 v0 = wr[g * 2u + 0u];
    u32x4 v1 = wr[g * 2u + 1u];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    f16x2 wh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = words[i];
        wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
        wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
        wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
        wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
    }

    int x_off = (int)g * 32;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const f16x2* xm = &sm_lr[m][x_off];
        float p = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) p = __builtin_amdgcn_fdot2(wh[j], xm[j], p, false);
        // Sum across 4 groups (lanes g=0..3) -> gate[m, s, d]
        float gate = g3_qwave4_sum(p * sc);
        // Only g==0 contributes stream s's term; g>0 contributes 0
        float contrib = (g == 0u) ? (fast_sigmoid(gate) * xn[(u64)m * 8192ull + (u64)row]) : 0.0f;
        // Reduce across 4 streams (stride 8 and 4 inside the 16-lane group!)
        contrib += g3_shfl_xor(contrib, 8u);
        contrib += g3_shfl_xor(contrib, 4u);
        if (s == 0u && g == 0u) {
            float val = 0.25f * contrib;
            block_in[(u64)m * 2048ull + (u64)d] = val;
            block_in_f16[(u64)m * 2048ull + (u64)d] = (f16)val;
        }
    }
}

// 13. Single-kernel vectorized u32x4 snapshot of all 30 GDN conv + temporal states!
// grid = (30, 64, 1), block = (256, 1, 1) -> copies 33 MB at ~200 GB/s (~0.16 ms vs 3.0 ms 60x hipMemcpyAsync!)
extern "C" __global__ void snap_gdn_all(
    const u64* __restrict__ conv_src,   // [30] device pointers (each 6144 u32x4 = 98304 B)
    const u64* __restrict__ conv_dst,   // [30]
    const u64* __restrict__ temp_src,   // [30] device pointers (each 65536 u32x4 = 1048576 B)
    const u64* __restrict__ temp_dst    // [30]
) {
    u32 g = bid_x();
    u32 idx = bid_y() * 256u + tid_x(); // 0..16383
    u32 stride = 64u * 256u;            // 16384

    // 1. Copy conv (6144 u32x4)
    if (idx < 6144u) {
        const u32x4* cs = (const u32x4*)conv_src[g];
        u32x4*       cd = (u32x4*)conv_dst[g];
        cd[idx] = cs[idx];
    }
    // 2. Copy temporal (65536 u32x4 = 4 * 16384)
    const u32x4* ts = (const u32x4*)temp_src[g];
    u32x4*       td = (u32x4*)temp_dst[g];
    #pragma unroll
    for (u32 k = 0; k < 4u; ++k) {
        u32 p = idx + k * stride;
        td[p] = ts[p];
    }
}

// 14. GPU-side BF16 embed lookup + pos increment + draft history save for single-graph MTP draft!
extern "C" __global__ void mtp_embed_step(
    const u16* __restrict__ embed_bf16,
    const int* __restrict__ d_tok_in,
    float*     __restrict__ d_embed_out,
    int*       __restrict__ d_pos,
    int*       __restrict__ d_out_hist,
    int step_idx
) {
    int tok = d_tok_in[0];
    u32 i = bid_x() * 256u + tid_x();
    if (i < 2048u) {
        u32 bits = ((u32)embed_bf16[(u64)tok * 2048ull + (u64)i]) << 16;
        d_embed_out[i] = __builtin_bit_cast(float, bits);
    }
    if (bid_x() == 0u && tid_x() == 0u && step_idx > 0) {
        d_out_hist[step_idx - 1] = tok;
        d_pos[0] = d_pos[0] + 1;
    }
}

// ============================================================================
// 15. M=8 Wave32 G4 Dense, Fused HC, and G3/G4 Dedup MoE Kernels (for MTP-7!)
// ============================================================================
extern "C" __global__ void g4_wave32_fdot2_m8(const u32x4* W, const f16* S, const f16x2* X, float* Y, int N, int K) {
    g4_wave32_fdot2_body<8, 1>(W, S, X, Y, N, K);
}

extern "C" __global__ void hc_down_silu_g4_m8(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X_h256,     // [8, 4096] f16x2
    const float* __restrict__ inj_part,   // [8, 4, 4] f32
    float*       __restrict__ lowrank,    // [8, 256] f32
    float*       __restrict__ inj_out     // [8, 4] f32
) {
    u32 tid = tid_x();
    int row = (int)bid_x();
    if (row == 0 && tid < 32u) {
        u32 m = tid >> 2;
        u32 o = tid & 3u;
        float sv = 0.0f;
        #pragma unroll
        for (u32 st = 0; st < 4u; ++st) sv += inj_part[((u64)m * 4ull + (u64)st) * 4ull + (u64)o];
        inj_out[(u64)m * 4ull + (u64)o] = sv;
    }

    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    int g = (int)tid;

    const u32x4* wr = W + (u64)row * 256ull;
    float sc = (float)S[(u64)row * 128ull + (u64)g];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};

    u32x4 v0 = wr[g * 2 + 0];
    u32x4 v1 = wr[g * 2 + 1];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    float p[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    int x_off = g * 32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = words[i];
        f16x2 w0 = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
        f16x2 w1 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
        f16x2 w2 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
        f16x2 w3 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
        int j = i * 4;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const f16x2* xm = X_h256 + (u64)m * 4096ull + x_off + j;
            p[m] = __builtin_amdgcn_fdot2(w0, xm[0], p[m], false);
            p[m] = __builtin_amdgcn_fdot2(w1, xm[1], p[m], false);
            p[m] = __builtin_amdgcn_fdot2(w2, xm[2], p[m], false);
            p[m] = __builtin_amdgcn_fdot2(w3, xm[3], p[m], false);
        }
    }

    __shared__ float sm[8][4];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float s = wave32_sum(p[m] * sc);
        if (lid == 0u) sm[m][wid] = s;
    }
    barrier();
    if (tid < 8u) {
        float x = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) * 0.25f;
        lowrank[(u64)tid * 256ull + (u64)row] = x * fast_sigmoid(x);
    }
}

extern "C" __global__ void hc_up_mix_g4_m8(
    const u32x4* __restrict__ W_up,
    const f16*   __restrict__ S_up,
    const float* __restrict__ lr_f32,       // [8, 256] f32
    const float* __restrict__ xn,           // [8, 8192] f32
    float*       __restrict__ block_in,     // [8, 2048] f32
    f16*         __restrict__ block_in_f16  // [8, 2048] f16
) {
    __shared__ f16x2 sm_lr[8][128];
    u32 tid = tid_x();
    u32 wid = tid >> 5;  // 0..7 -> all 8 waves compute FWHT-256 of tokens 0..7!
    u32 lid = tid & 31u;
    {
        const float* src = lr_f32 + (u64)wid * 256ull;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src[lid * 8u + i];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
            v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
        #pragma unroll
        for (int step = 1; step <= 16; step <<= 1) {
            bool neg = (lid & (u32)step) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float o = g3_shfl_xor(v[i], (u32)step);
                v[i] = neg ? (o - v[i]) : (v[i] + o);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_lr[wid][lid * 4u + i] = {(f16)(v[i*2] * 0.0625f), (f16)(v[i*2+1] * 0.0625f)};
        }
    }
    barrier();

    u32 d_local = tid >> 4;
    u32 s       = (tid >> 2) & 3u;
    u32 g       = tid & 3u;
    int d = (int)(bid_x() * 16u + d_local);
    if (d >= 2048) return;

    int row = (int)s * 2048 + d;
    const u32x4* wr = W_up + (u64)row * 8ull;
    float sc = (float)S_up[(u64)row * 4ull + g];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};

    u32x4 v0 = wr[g * 2u + 0u];
    u32x4 v1 = wr[g * 2u + 1u];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    f16x2 wh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = words[i];
        wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
        wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
        wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
        wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
    }

    int x_off = (int)g * 32;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const f16x2* xm = &sm_lr[m][x_off];
        float p = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) p = __builtin_amdgcn_fdot2(wh[j], xm[j], p, false);
        float gate = g3_qwave4_sum(p * sc);
        float contrib = (g == 0u) ? (fast_sigmoid(gate) * xn[(u64)m * 8192ull + (u64)row]) : 0.0f;
        contrib += g3_shfl_xor(contrib, 8u);
        contrib += g3_shfl_xor(contrib, 4u);
        if (s == 0u && g == 0u) {
            float val = 0.25f * contrib;
            block_in[(u64)m * 2048ull + (u64)d] = val;
            block_in_f16[(u64)m * 2048ull + (u64)d] = (f16)val;
        }
    }
}

extern "C" __global__ void moe_gu_silu_g3_dedup_m8(
    const u32x4* __restrict__ Wg,
    const f16*   __restrict__ Sg,
    const u32x4* __restrict__ Wu,
    const f16*   __restrict__ Su,
    const int*   __restrict__ uniq_eids,    // [64]
    const u64*   __restrict__ uniq_slots,   // [64]
    const f16x2* __restrict__ X_m8_h256,    // [8, 1024] f16x2
    float*       __restrict__ Y_inter,      // [64, 512] f32
    int N_inter, int K
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[8];
    int mask = 0;
    u64 ps_u = uniq_slots[u_idx];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        u32 km = (u32)((ps_u >> (m * 8)) & 0xFFull);
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid  = tid_x();
    u32 wid  = tid >> 5;
    u32 lid  = tid & 31u;
    int row  = (int)(bid_x() * 8u + wid);
    if (row >= N_inter) return;

    u32 g    = lid >> 1;
    u32 half = lid & 1u;
    u64 row_off = ((u64)eid * (u64)N_inter + (u64)row) * 48ull;
    u64 sc_off  = ((u64)eid * (u64)N_inter + (u64)row) * 16ull;

    const f16x2 bias = {(f16)-516.0f, (f16)-516.0f};
    float scg = (float)Sg[sc_off + g];
    float scu = (float)Su[sc_off + g];

    u32x4 glo = Wg[row_off + g * 3u + half];
    const u32* ghp = (const u32*)(Wg + row_off + g * 3u + 2u) + half * 2u;
    u32x4 ulo = Wu[row_off + g * 3u + half];
    const u32* uhp = (const u32*)(Wu + row_off + g * 3u + 2u) + half * 2u;

    u32 glw[4] = {glo.x, glo.y, glo.z, glo.w};
    u32 ghw[2] = {ghp[0], ghp[1]};
    u32 ulw[4] = {ulo.x, ulo.y, ulo.z, ulo.w};
    u32 uhw[2] = {uhp[0], uhp[1]};

    f16x2 wgh[32], wuh[32];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        u32 gl = glw[w], ul = ulw[w];
        u32 gh16 = (ghw[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        u32 uh16 = (uhw[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            u32 g_lo = gl >> (p * 4);
            u32 g_hi = gh16 >> (p * 2);
            wgh[w * 8 + p] = __builtin_bit_cast(f16x2,
                0x60016001u | ((g_lo & 3u) << 1) | ((g_hi & 1u) << 3)
                            | ((g_lo & 12u) << 15) | ((g_hi & 2u) << 18)) + bias;
            u32 u_lo = ul >> (p * 4);
            u32 u_hi = uh16 >> (p * 2);
            wuh[w * 8 + p] = __builtin_bit_cast(f16x2,
                0x60016001u | ((u_lo & 3u) << 1) | ((u_hi & 1u) << 3)
                            | ((u_lo & 12u) << 15) | ((u_hi & 2u) << 18)) + bias;
        }
    }

    int x_off = (int)lid * 32;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (mask & (1 << m)) {
            const f16x2* xm = X_m8_h256 + (u64)m * 1024ull + x_off;
            float ag = 0.0f, au = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                f16x2 xv = xm[j];
                ag = __builtin_amdgcn_fdot2(wgh[j], xv, ag, false);
                au = __builtin_amdgcn_fdot2(wuh[j], xv, au, false);
            }
            float gv = wave32_sum(ag * scg);
            float uv = wave32_sum(au * scu);
            if (lid == 0u) {
                float sg = gv / (1.0f + __builtin_expf(-gv));
                Y_inter[(u64)slots[m] * (u64)N_inter + (u64)row] = sg * uv;
            }
        }
    }
}

extern "C" __global__ void moe_gu_silu_g4_dedup_m8(
    const u32x4* __restrict__ Wg,
    const f16*   __restrict__ Sg,
    const u32x4* __restrict__ Wu,
    const f16*   __restrict__ Su,
    const int*   __restrict__ uniq_eids,
    const u64*   __restrict__ uniq_slots,
    const f16x2* __restrict__ X_m8_h256,
    float*       __restrict__ Y_inter,
    int N_inter, int K
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[8];
    int mask = 0;
    u64 ps_u = uniq_slots[u_idx];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        u32 km = (u32)((ps_u >> (m * 8)) & 0xFFull);
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N_inter) return;

    u64 row_off = ((u64)eid * (u64)N_inter + (u64)row) * 64ull;
    u64 sc_off  = ((u64)eid * (u64)N_inter + (u64)row) * 32ull;

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    float scg = (float)Sg[sc_off + lid];
    float scu = (float)Su[sc_off + lid];

    u32x4 gv0 = Wg[row_off + lid * 2u + 0u];
    u32x4 gv1 = Wg[row_off + lid * 2u + 1u];
    u32x4 uv0 = Wu[row_off + lid * 2u + 0u];
    u32x4 uv1 = Wu[row_off + lid * 2u + 1u];
    u32 gw[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
    u32 uw[8] = {uv0.x, uv0.y, uv0.z, uv0.w, uv1.x, uv1.y, uv1.z, uv1.w};

    f16x2 wgh[32], wuh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 g = gw[i];
        wgh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (g & 0xFu) | ((g & 0xF0u) << 12)) + bias;
        wgh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 8) & 0xFu) | ((g & 0xF000u) << 4)) + bias;
        wgh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 16) & 0xFu) | ((g & 0xF00000u) >> 4)) + bias;
        wgh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 24) & 0xFu) | ((g & 0xF0000000u) >> 12)) + bias;
        u32 u = uw[i];
        wuh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
        wuh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
        wuh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
        wuh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
    }

    int x_off = (int)lid * 32;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (mask & (1 << m)) {
            const f16x2* xm = X_m8_h256 + (u64)m * 1024ull + x_off;
            float ag = 0.0f, au = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                f16x2 xv = xm[j];
                ag = __builtin_amdgcn_fdot2(wgh[j], xv, ag, false);
                au = __builtin_amdgcn_fdot2(wuh[j], xv, au, false);
            }
            float gv = wave32_sum(ag * scg);
            float uv = wave32_sum(au * scu);
            if (lid == 0u) {
                float sg = gv / (1.0f + __builtin_expf(-gv));
                Y_inter[(u64)slots[m] * (u64)N_inter + (u64)row] = sg * uv;
            }
        }
    }
}

extern "C" __global__ void moe_dn_g4_dedup_m8(
    const u32x4* __restrict__ Wd,
    const f16*   __restrict__ Sd,
    const int*   __restrict__ uniq_eids,
    const u64*   __restrict__ uniq_slots,
    const float* __restrict__ top8_w,       // [64] f32
    const f16x2* __restrict__ X_inter_h256, // [64, 256] f16x2
    float*       __restrict__ Y_out,        // [64, 2048] f32 (slot_out)
    int N_hidden, int K_inter
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[8];
    int mask = 0;
    u64 ps_u = uniq_slots[u_idx];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        u32 km = (u32)((ps_u >> (m * 8)) & 0xFFull);
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 qw  = tid >> 3;
    u32 lid = tid & 7u;
    int row = (int)(bid_x() * 32u + qw);
    if (row >= N_hidden) return;

    u64 row_off = ((u64)eid * (u64)N_hidden + (u64)row) * 16ull;
    u64 sc_off  = ((u64)eid * (u64)N_hidden + (u64)row) * 8ull;

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    float sc = (float)Sd[sc_off + lid];

    u32x4 v0 = Wd[row_off + lid * 2u + 0u];
    u32x4 v1 = Wd[row_off + lid * 2u + 1u];
    u32 dw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    f16x2 wdh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 d = dw[i];
        wdh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (d & 0xFu) | ((d & 0xF0u) << 12)) + bias;
        wdh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 8) & 0xFu) | ((d & 0xF000u) << 4)) + bias;
        wdh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 16) & 0xFu) | ((d & 0xF00000u) >> 4)) + bias;
        wdh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 24) & 0xFu) | ((d & 0xF0000000u) >> 12)) + bias;
    }

    int x_off = (int)lid * 32;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (mask & (1 << m)) {
            const f16x2* xm = X_inter_h256 + (u64)slots[m] * 256ull + x_off;
            float ad = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) ad = __builtin_amdgcn_fdot2(wdh[j], xm[j], ad, false);
            float sv = g4_qwave8_sum(ad * sc) * top8_w[slots[m]];
            if (lid == 0u) Y_out[(u64)slots[m] * (u64)N_hidden + (u64)row] = sv;
        }
    }
}

// 12a-fp8. Fused HC Combine + RMSNorm + FWHT-256 + FP8 Block-Inject dot!
// grid = (4*M, 1, 1), block = (256, 1, 1)
extern "C" __global__ void hc_combine_norm_h256_inj_fp8_m4(
    const float* __restrict__ h_prev,       // [M, 8192]
    const float* __restrict__ block_out,    // [M, 2048]
    const float* __restrict__ prev_inj,     // [M, 4]
    const float* __restrict__ norm_w,       // [8192]
    const u8*    __restrict__ w_inj_fp8,    // [4, 8192] FP8 E4M3
    const float* __restrict__ s_inj_f32,    // [4] F32 scale
    float*       __restrict__ h_out,        // [M, 8192]
    float*       __restrict__ xn,           // [M, 8192]
    f16*         __restrict__ xn_h256_f16,  // [M, 8192] F16
    float*       __restrict__ inj_part,     // [M, 4, 4] F32 (m, s, o)
    int has_prev
) {
    u32 m = bid_x() >> 2;
    u32 s = bid_x() & 3u;
    u32 t = tid_x();
    u32 wid = t >> 5;
    u32 lid = t & 31u;

    __shared__ float fp8_lut[256];
    fp8_lut[t] = fp8_e4m3_init(t);

    float scale = 1.0f;
    if (has_prev && prev_inj) {
        float z = prev_inj[(u64)m * 4ull + s] * 0.25f;
        scale = 2.0f * fast_sigmoid(z);
    }

    u64 stream_off = (u64)m * 8192ull + (u64)s * 2048ull;
    const float* src = h_prev      + stream_off;
    const float* blk = block_out   + (u64)m * 2048ull;
    const float* nw  = norm_w      + (u64)s * 2048ull;
    float* hout      = h_out       + stream_off;
    float* xout      = xn          + stream_off;
    f16*   xh256     = xn_h256_f16 + stream_off;

    typedef float f32x4 __attribute__((ext_vector_type(4)));
    int base_i = (int)(wid * 256u + lid * 8u);
    int base_v4 = base_i >> 2;
    f32x4 s0 = ((const f32x4*)src)[base_v4 + 0];
    f32x4 s1 = ((const f32x4*)src)[base_v4 + 1];
    if (has_prev) {
        f32x4 b0 = ((const f32x4*)blk)[base_v4 + 0];
        f32x4 b1 = ((const f32x4*)blk)[base_v4 + 1];
        s0 += b0 * scale;
        s1 += b1 * scale;
    }
    ((f32x4*)hout)[base_v4 + 0] = s0;
    ((f32x4*)hout)[base_v4 + 1] = s1;
    float v[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    float ss = s0.x*s0.x + s0.y*s0.y + s0.z*s0.z + s0.w*s0.w
             + s1.x*s1.x + s1.y*s1.y + s1.z*s1.z + s1.w*s1.w;
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lid == 0u) smem[wid] = ss;
    barrier();
    if (t == 0u) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc += smem[k];
        smem[0] = 1.0f / __builtin_sqrtf(acc * (1.0f / 2048.0f) + 1e-6f);
    }
    barrier();
    float inv_rms = smem[0];

    f32x4 nw0 = ((const f32x4*)nw)[base_v4 + 0];
    f32x4 nw1 = ((const f32x4*)nw)[base_v4 + 1];
    f32x4 n0 = {v[0]*inv_rms*(1.0f+nw0.x), v[1]*inv_rms*(1.0f+nw0.y), v[2]*inv_rms*(1.0f+nw0.z), v[3]*inv_rms*(1.0f+nw0.w)};
    f32x4 n1 = {v[4]*inv_rms*(1.0f+nw1.x), v[5]*inv_rms*(1.0f+nw1.y), v[6]*inv_rms*(1.0f+nw1.z), v[7]*inv_rms*(1.0f+nw1.w)};
    ((f32x4*)xout)[base_v4 + 0] = n0;
    ((f32x4*)xout)[base_v4 + 1] = n1;
    v[0]=n0.x; v[1]=n0.y; v[2]=n0.z; v[3]=n0.w;
    v[4]=n1.x; v[5]=n1.y; v[6]=n1.z; v[7]=n1.w;

    float inj_acc[4] = {0.f, 0.f, 0.f, 0.f};
    u64 s_col_u32 = ((u64)s * 2048ull + (u64)base_i) >> 2;
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        const u32* wp = (const u32*)(w_inj_fp8 + (u64)o * 8192ull) + s_col_u32;
        u32 w0 = wp[0];
        u32 w1 = wp[1];
        float a = 0.0f;
        a += v[0] * fp8_lut[w0 & 0xFFu];
        a += v[1] * fp8_lut[(w0 >> 8) & 0xFFu];
        a += v[2] * fp8_lut[(w0 >> 16) & 0xFFu];
        a += v[3] * fp8_lut[(w0 >> 24) & 0xFFu];
        a += v[4] * fp8_lut[w1 & 0xFFu];
        a += v[5] * fp8_lut[(w1 >> 8) & 0xFFu];
        a += v[6] * fp8_lut[(w1 >> 16) & 0xFFu];
        a += v[7] * fp8_lut[(w1 >> 24) & 0xFFu];
        inj_acc[o] = a;
    }

    __shared__ float inj_s[4][8];
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        float ws = wave32_sum(inj_acc[o]);
        if (lid == 0u) inj_s[o][wid] = ws;
    }
    barrier();
    if (t < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += inj_s[t][k];
        inj_part[((u64)m * 4ull + (u64)s) * 4ull + (u64)t] = sum * s_inj_f32[t];
    }

    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        bool neg = (lid & (u32)step) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = g3_shfl_xor(v[i], (u32)step);
            v[i] = neg ? (o - v[i]) : (v[i] + o);
        }
    }
    typedef f16 f16x8 __attribute__((ext_vector_type(8)));
    f16x8 h8 = {
        (f16)(v[0] * 0.0625f), (f16)(v[1] * 0.0625f), (f16)(v[2] * 0.0625f), (f16)(v[3] * 0.0625f),
        (f16)(v[4] * 0.0625f), (f16)(v[5] * 0.0625f), (f16)(v[6] * 0.0625f), (f16)(v[7] * 0.0625f)
    };
    ((f16x8*)xh256)[base_i >> 3] = h8;
}


// ============================================================================
// M=5 Speculative Verification Kernels (draft_4 + verify_m5)
// ============================================================================
extern "C" __global__ void g4_wave32_fdot2_m5(
    const u32x4* __restrict__ W, const f16* __restrict__ S,
    const f16x2* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    g4_wave32_fdot2_body<5, 1>(W, S, X, Y, N, K);
}

extern "C" __global__ void bf16_gemv_m5(
    const u16* __restrict__ w,
    const float* __restrict__ x_m5,
    float* __restrict__ y_m5,
    int N, int K
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);
    if (row >= N) return;

    const u32x4* w8 = (const u32x4*)(w + (u64)row * (u64)K);
    const f32x4* x04 = (const f32x4*)(x_m5 + 0ull * (u64)K);
    const f32x4* x14 = (const f32x4*)(x_m5 + 1ull * (u64)K);
    const f32x4* x24 = (const f32x4*)(x_m5 + 2ull * (u64)K);
    const f32x4* x34 = (const f32x4*)(x_m5 + 3ull * (u64)K);
    const f32x4* x44 = (const f32x4*)(x_m5 + 4ull * (u64)K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    int n8 = K >> 3;
    for (int i = (int)lid; i < n8; i += 32) {
        u32x4 v = w8[i];
        float w0 = bf16_to_f32((u16)(v.x & 0xFFFFu)), w1 = bf16_to_f32((u16)(v.x >> 16));
        float w2 = bf16_to_f32((u16)(v.y & 0xFFFFu)), w3 = bf16_to_f32((u16)(v.y >> 16));
        float w4 = bf16_to_f32((u16)(v.z & 0xFFFFu)), w5 = bf16_to_f32((u16)(v.z >> 16));
        float w6 = bf16_to_f32((u16)(v.w & 0xFFFFu)), w7 = bf16_to_f32((u16)(v.w >> 16));
        f32x4 p0 = x04[i * 2 + 0], q0 = x04[i * 2 + 1];
        a0 += p0.x*w0 + p0.y*w1 + p0.z*w2 + p0.w*w3 + q0.x*w4 + q0.y*w5 + q0.z*w6 + q0.w*w7;
        f32x4 p1 = x14[i * 2 + 0], q1 = x14[i * 2 + 1];
        a1 += p1.x*w0 + p1.y*w1 + p1.z*w2 + p1.w*w3 + q1.x*w4 + q1.y*w5 + q1.z*w6 + q1.w*w7;
        f32x4 p2 = x24[i * 2 + 0], q2 = x24[i * 2 + 1];
        a2 += p2.x*w0 + p2.y*w1 + p2.z*w2 + p2.w*w3 + q2.x*w4 + q2.y*w5 + q2.z*w6 + q2.w*w7;
        f32x4 p3 = x34[i * 2 + 0], q3 = x34[i * 2 + 1];
        a3 += p3.x*w0 + p3.y*w1 + p3.z*w2 + p3.w*w3 + q3.x*w4 + q3.y*w5 + q3.z*w6 + q3.w*w7;
        f32x4 p4 = x44[i * 2 + 0], q4 = x44[i * 2 + 1];
        a4 += p4.x*w0 + p4.y*w1 + p4.z*w2 + p4.w*w3 + q4.x*w4 + q4.y*w5 + q4.z*w6 + q4.w*w7;
    }
    a0 = wave32_sum(a0); a1 = wave32_sum(a1); a2 = wave32_sum(a2); a3 = wave32_sum(a3); a4 = wave32_sum(a4);
    if (lid == 0u) {
        y_m5[0ull * (u64)N + row] = a0;
        y_m5[1ull * (u64)N + row] = a1;
        y_m5[2ull * (u64)N + row] = a2;
        y_m5[3ull * (u64)N + row] = a3;
        y_m5[4ull * (u64)N + row] = a4;
    }
}

extern "C" __global__ void hc_down_silu_g4_m5(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X_h256,
    const float* __restrict__ inj_part,
    float*       __restrict__ lowrank,
    float*       __restrict__ inj_out
) {
    u32 tid = tid_x();
    int row = (int)bid_x();
    if (row == 0 && tid < 20u) {
        u32 m = tid >> 2;
        u32 o = tid & 3u;
        float sv = 0.0f;
        #pragma unroll
        for (u32 st = 0; st < 4u; ++st) sv += inj_part[((u64)m * 4ull + (u64)st) * 4ull + (u64)o];
        inj_out[(u64)m * 4ull + (u64)o] = sv;
    }
    u32 wid = tid >> 5, lid = tid & 31u;
    int g = (int)tid;
    const u32x4* wr = W + (u64)row * 256ull;
    float sc = (float)S[(u64)row * 128ull + (u64)g];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    u32x4 v0 = wr[g * 2 + 0];
    u32x4 v1 = wr[g * 2 + 1];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    float p[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    int xv_off = g * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = words[i];
        f16x2 w0 = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
        f16x2 w1 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
        f16x2 w2 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
        f16x2 w3 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            u32x4 a = ((const u32x4*)X_h256)[(u64)m * 1024ull + xv_off + i];
            p[m] = __builtin_amdgcn_fdot2(w0, __builtin_bit_cast(f16x2, a.x), p[m], false);
            p[m] = __builtin_amdgcn_fdot2(w1, __builtin_bit_cast(f16x2, a.y), p[m], false);
            p[m] = __builtin_amdgcn_fdot2(w2, __builtin_bit_cast(f16x2, a.z), p[m], false);
            p[m] = __builtin_amdgcn_fdot2(w3, __builtin_bit_cast(f16x2, a.w), p[m], false);
        }
    }
    __shared__ float sm[5][4];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        float s = wave32_sum(p[m] * sc);
        if (lid == 0u) sm[m][wid] = s;
    }
    barrier();
    if (tid < 5u) {
        float x = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) * 0.25f;
        lowrank[(u64)tid * 256ull + (u64)row] = x * fast_sigmoid(x);
    }
}

extern "C" __global__ void hc_up_mix_g4_m5(
    const u32x4* __restrict__ W_up,
    const f16*   __restrict__ S_up,
    const float* __restrict__ lr_f32,
    const float* __restrict__ xn,
    float*       __restrict__ block_in,
    f16*         __restrict__ block_in_f16
) {
    __shared__ f16x2 sm_lr[5][128];
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    if (wid < 5u) {
        const float* src = lr_f32 + (u64)wid * 256ull;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src[lid * 8u + i];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
            v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
        #pragma unroll
        for (int step = 1; step <= 16; step <<= 1) {
            bool neg = (lid & (u32)step) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float o = g3_shfl_xor(v[i], (u32)step);
                v[i] = neg ? (o - v[i]) : (v[i] + o);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_lr[wid][lid * 4u + i] = {(f16)(v[i*2] * 0.0625f), (f16)(v[i*2+1] * 0.0625f)};
        }
    }
    barrier();

    u32 d_local = tid >> 4;
    u32 s       = (tid >> 2) & 3u;
    u32 g       = tid & 3u;
    int d = (int)(bid_x() * 16u + d_local);
    if (d >= 2048) return;

    int row = (int)s * 2048 + d;
    const u32x4* wr = W_up + (u64)row * 8ull;
    float sc = (float)S_up[(u64)row * 4ull + g];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    u32x4 v0 = wr[g * 2u + 0u];
    u32x4 v1 = wr[g * 2u + 1u];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    f16x2 wh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = words[i];
        wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
        wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
        wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
        wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
    }
    int lr_off = (int)g * 32;
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) acc = __builtin_amdgcn_fdot2(wh[j], sm_lr[m][lr_off + j], acc, false);
        float sv = acc * sc;
        sv += g3_shfl_xor(sv, 1u);
        sv += g3_shfl_xor(sv, 2u);
        float contrib = 0.0f;
        if (g == 0u) contrib = fast_sigmoid(sv) * xn[(u64)m * 8192ull + (u64)row];
        contrib += g3_shfl_xor(contrib, 4u);
        contrib += g3_shfl_xor(contrib, 8u);
        if (s == 0u && g == 0u) {
            float val = 0.25f * contrib;
            block_in[(u64)m * 2048ull + (u64)d] = val;
            block_in_f16[(u64)m * 2048ull + (u64)d] = (f16)val;
        }
    }
}

extern "C" __global__ void moe_build_unique_m5(
    const int* __restrict__ expert_ids, // [5, 8]
    int* __restrict__ uniq_eids,        // [40]
    u64* __restrict__ uniq_slots        // [40]
) {
    if (tid_x() != 0u) return;
    int eids[40];
    for (int i = 0; i < 40; i++) eids[i] = expert_ids[i];
    int u_cnt = 0;
    for (int t = 0; t < 5; t++) {
        for (int k = 0; k < 8; k++) {
            int e = eids[t * 8 + k];
            int found = -1;
            for (int u = 0; u < u_cnt; u++) {
                if (uniq_eids[u] == e) { found = u; break; }
            }
            if (found < 0) {
                found = u_cnt++;
                uniq_eids[found] = e;
                uniq_slots[found] = 0xFFFFFFFFFFFFFFFFull;
            }
            u64 mask = ~(0xFFull << (t * 8));
            uniq_slots[found] = (uniq_slots[found] & mask) | ((u64)k << (t * 8));
        }
    }
    for (int u = u_cnt; u < 40; u++) {
        uniq_eids[u] = -1;
        uniq_slots[u] = 0xFFFFFFFFFFFFFFFFull;
    }
}

extern "C" __global__ void moe_gu_silu_g3_dedup_m5(
    const u32x4* __restrict__ Wg,
    const f16*   __restrict__ Sg,
    const u32x4* __restrict__ Wu,
    const f16*   __restrict__ Su,
    const int*   __restrict__ uniq_eids,
    const u64*   __restrict__ uniq_slots,
    const f16x2* __restrict__ X_m5_h256,
    float*       __restrict__ Y_inter,
    int N_inter, int K
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[5];
    int mask = 0;
    u64 ps_u = uniq_slots[u_idx];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        u32 km = (u32)((ps_u >> (m * 8)) & 0xFFull);
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);

    __shared__ u32x4 sm_x[5][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            sm_x[m][q_l][g_l] = ((const u32x4*)(X_m5_h256 + (u64)m * 1024ull))[tid];
        }
    }
    barrier();
    if (row >= N_inter) return;

    u32 g    = lid >> 1;
    u32 half = lid & 1u;
    u64 row_off = ((u64)eid * (u64)N_inter + (u64)row) * 48ull;
    u64 sc_off  = ((u64)eid * (u64)N_inter + (u64)row) * 16ull;

    const f16x2 bias = {(f16)-516.0f, (f16)-516.0f};
    float scg = (float)Sg[sc_off + g];
    float scu = (float)Su[sc_off + g];

    u32x4 g_lo = Wg[row_off + g * 3u + half];
    const u32* g_hp = (const u32*)(Wg + row_off + g * 3u + 2u) + half * 2u;
    u32 glw[4] = {g_lo.x, g_lo.y, g_lo.z, g_lo.w};
    u32 ghw[2] = {g_hp[0], g_hp[1]};

    u32x4 u_lo = Wu[row_off + g * 3u + half];
    const u32* u_hp = (const u32*)(Wu + row_off + g * 3u + 2u) + half * 2u;
    u32 ulw[4] = {u_lo.x, u_lo.y, u_lo.z, u_lo.w};
    u32 uhw[2] = {u_hp[0], u_hp[1]};

    f16x2 wgh[32], wuh[32];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        u32 gl = glw[w], gh16 = (ghw[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        u32 ul = ulw[w], uh16 = (uhw[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            u32 g_lo_p = gl >> (p * 4), g_hi_p = gh16 >> (p * 2);
            wgh[w * 8 + p] = __builtin_bit_cast(f16x2,
                0x60016001u | ((g_lo_p & 3u) << 1) | ((g_hi_p & 1u) << 3)
                            | ((g_lo_p & 12u) << 15) | ((g_hi_p & 2u) << 18)) + bias;
            u32 u_lo_p = ul >> (p * 4), u_hi_p = uh16 >> (p * 2);
            wuh[w * 8 + p] = __builtin_bit_cast(f16x2,
                0x60016001u | ((u_lo_p & 3u) << 1) | ((u_hi_p & 1u) << 3)
                            | ((u_lo_p & 12u) << 15) | ((u_hi_p & 2u) << 18)) + bias;
        }
    }

    float pg[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float pu[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float ag = 0.0f, au = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                f16x2 x0 = __builtin_bit_cast(f16x2, xv.x);
                f16x2 x1 = __builtin_bit_cast(f16x2, xv.y);
                f16x2 x2 = __builtin_bit_cast(f16x2, xv.z);
                f16x2 x3 = __builtin_bit_cast(f16x2, xv.w);
                ag = __builtin_amdgcn_fdot2(wgh[q*4+0], x0, ag, false);
                au = __builtin_amdgcn_fdot2(wuh[q*4+0], x0, au, false);
                ag = __builtin_amdgcn_fdot2(wgh[q*4+1], x1, ag, false);
                au = __builtin_amdgcn_fdot2(wuh[q*4+1], x1, au, false);
                ag = __builtin_amdgcn_fdot2(wgh[q*4+2], x2, ag, false);
                au = __builtin_amdgcn_fdot2(wuh[q*4+2], x2, au, false);
                ag = __builtin_amdgcn_fdot2(wgh[q*4+3], x3, ag, false);
                au = __builtin_amdgcn_fdot2(wuh[q*4+3], x3, au, false);
            }
            pg[m] = ag; pu[m] = au;
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float gv = wave32_sum(pg[m] * scg);
            float uv = wave32_sum(pu[m] * scu);
            if (lid == 0u) {
                float sg = gv / (1.0f + __builtin_expf(-gv));
                Y_inter[(u64)slots[m] * (u64)N_inter + (u64)row] = sg * uv;
            }
        }
    }
}

extern "C" __global__ void moe_dn_g3_dedup_m5(
    const u32x4* __restrict__ Wd,
    const f16*   __restrict__ Sd,
    const int*   __restrict__ uniq_eids,
    const u64*   __restrict__ uniq_slots,
    const float* __restrict__ top8_w,
    const f16x2* __restrict__ X_inter_h256,
    float*       __restrict__ Y_out,
    int N_hidden, int K_inter
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[5];
    int mask = 0;
    u64 ps_u = uniq_slots[u_idx];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        u32 km = (u32)((ps_u >> (m * 8)) & 0xFFull);
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 qw  = tid >> 2;
    u32 lid = tid & 3u;
    int row = (int)(bid_x() * 64u + qw);

    __shared__ f16x2 sm_x[5][4][65];
    u32 l_ld = tid >> 6;
    u32 o_ld = tid & 63u;
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            sm_x[m][l_ld][o_ld] = X_inter_h256[(u64)slots[m] * 256ull + (u64)tid];
        }
    }
    barrier();
    if (row >= N_hidden) return;

    u64 sc_off  = ((u64)eid * (u64)N_hidden + (u64)row) * 4ull;
    const f16x2 bias = {(f16)-516.0f, (f16)-516.0f};
    float sc = (float)Sd[sc_off + lid];

    u64 tile_idx = (u64)eid * (u64)(N_hidden >> 6) + (u64)bid_x();
    const u32x4* wt = Wd + tile_idx * 768ull;
    u32x4 lo0 = wt[0u   + tid];
    u32x4 lo1 = wt[256u + tid];
    u32x4 hi  = wt[512u + tid];
    u32 lw_a[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    u32 hw_a[4] = {hi.x, hi.y, hi.z, hi.w};

    float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        u32 lw = lw_a[w];
        u32 hw16 = (hw_a[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        int o0 = w * 8;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            u32 w_lo = lw >> (p * 4);
            u32 w_hi = hw16 >> (p * 2);
            f16x2 wd = __builtin_bit_cast(f16x2,
                0x60016001u | ((w_lo & 3u) << 1) | ((w_hi & 1u) << 3)
                            | ((w_lo & 12u) << 15) | ((w_hi & 2u) << 18)) + bias;
            #pragma unroll
            for (int m = 0; m < 5; ++m) {
                if (mask & (1 << m)) {
                    f16x2 xv = sm_x[m][lid][o0 + p];
                    acc[m] = __builtin_amdgcn_fdot2(wd, xv, acc[m], false);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float s = g3_qwave4_sum(acc[m] * sc) * top8_w[slots[m]];
            if (lid == 0u) Y_out[(u64)slots[m] * (u64)N_hidden + (u64)row] = s;
        }
    }
}

extern "C" __global__ void moe_gu_silu_g4_dedup_m5(
    const u32x4* __restrict__ Wg,
    const f16*   __restrict__ Sg,
    const u32x4* __restrict__ Wu,
    const f16*   __restrict__ Su,
    const int*   __restrict__ uniq_eids,
    const u64*   __restrict__ uniq_slots,
    const f16x2* __restrict__ X_m5_h256,
    float*       __restrict__ Y_inter,
    int N_inter, int K
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[5];
    int mask = 0;
    u64 ps_u = uniq_slots[u_idx];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        u32 km = (u32)((ps_u >> (m * 8)) & 0xFFull);
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);

    __shared__ u32x4 sm_x[5][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            sm_x[m][q_l][g_l] = ((const u32x4*)(X_m5_h256 + (u64)m * 1024ull))[tid];
        }
    }
    barrier();
    if (row >= N_inter) return;

    u64 row_off = ((u64)eid * (u64)N_inter + (u64)row) * 64ull;
    u64 sc_off  = ((u64)eid * (u64)N_inter + (u64)row) * 32ull;

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    float scg = (float)Sg[sc_off + lid];
    float scu = (float)Su[sc_off + lid];

    u32x4 gv0 = Wg[row_off + lid * 2u + 0u];
    u32x4 gv1 = Wg[row_off + lid * 2u + 1u];
    u32 gw[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};

    f16x2 wh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 g = gw[i];
        wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (g & 0xFu) | ((g & 0xF0u) << 12)) + bias;
        wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 8) & 0xFu) | ((g & 0xF000u) << 4)) + bias;
        wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 16) & 0xFu) | ((g & 0xF00000u) >> 4)) + bias;
        wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((g >> 24) & 0xFu) | ((g & 0xF0000000u) >> 12)) + bias;
    }
    float pg[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float ag = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                ag = __builtin_amdgcn_fdot2(wh[q*4+0], __builtin_bit_cast(f16x2, xv.x), ag, false);
                ag = __builtin_amdgcn_fdot2(wh[q*4+1], __builtin_bit_cast(f16x2, xv.y), ag, false);
                ag = __builtin_amdgcn_fdot2(wh[q*4+2], __builtin_bit_cast(f16x2, xv.z), ag, false);
                ag = __builtin_amdgcn_fdot2(wh[q*4+3], __builtin_bit_cast(f16x2, xv.w), ag, false);
            }
            pg[m] = ag;
        }
    }

    u32x4 uv0 = Wu[row_off + lid * 2u + 0u];
    u32x4 uv1 = Wu[row_off + lid * 2u + 1u];
    u32 uw[8] = {uv0.x, uv0.y, uv0.z, uv0.w, uv1.x, uv1.y, uv1.z, uv1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = uw[i];
        wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
        wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
        wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
        wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
    }
    float pu[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float au = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                au = __builtin_amdgcn_fdot2(wh[q*4+0], __builtin_bit_cast(f16x2, xv.x), au, false);
                au = __builtin_amdgcn_fdot2(wh[q*4+1], __builtin_bit_cast(f16x2, xv.y), au, false);
                au = __builtin_amdgcn_fdot2(wh[q*4+2], __builtin_bit_cast(f16x2, xv.z), au, false);
                au = __builtin_amdgcn_fdot2(wh[q*4+3], __builtin_bit_cast(f16x2, xv.w), au, false);
            }
            pu[m] = au;
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float gv = wave32_sum(pg[m] * scg);
            float uv = wave32_sum(pu[m] * scu);
            if (lid == 0u) {
                float sg = gv / (1.0f + __builtin_expf(-gv));
                Y_inter[(u64)slots[m] * (u64)N_inter + (u64)row] = sg * uv;
            }
        }
    }
}

extern "C" __global__ void moe_dn_g4_dedup_m5(
    const u32x4* __restrict__ Wd,
    const f16*   __restrict__ Sd,
    const int*   __restrict__ uniq_eids,
    const u64*   __restrict__ uniq_slots,
    const float* __restrict__ top8_w,
    const f16x2* __restrict__ X_inter_h256,
    float*       __restrict__ Y_out,
    int N_hidden, int K_inter
) {
    u32 u_idx = bid_y();
    int eid = uniq_eids[u_idx];
    if (eid < 0) return;

    int slots[5];
    int mask = 0;
    u64 ps_u = uniq_slots[u_idx];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        u32 km = (u32)((ps_u >> (m * 8)) & 0xFFull);
        if (km < 8u) { slots[m] = m * 8 + (int)km; mask |= (1 << m); }
        else { slots[m] = -1; }
    }
    if (mask == 0) return;

    u32 tid = tid_x();
    u32 qw  = tid >> 3;
    u32 lid = tid & 7u;
    int row = (int)(bid_x() * 32u + qw);

    __shared__ u32x4 sm_x[5][8][8];
    if (tid < 64u) {
        u32 g_l = tid >> 3;
        u32 q_l = tid & 7u;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (mask & (1 << m)) {
                sm_x[m][q_l][g_l] = ((const u32x4*)(X_inter_h256 + (u64)slots[m] * 256ull))[tid];
            }
        }
    }
    barrier();
    if (row >= N_hidden) return;

    u64 row_off = ((u64)eid * (u64)N_hidden + (u64)row) * 16ull;
    u64 sc_off  = ((u64)eid * (u64)N_hidden + (u64)row) * 8ull;

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    float sc = (float)Sd[sc_off + lid];

    u32x4 v0 = Wd[row_off + lid * 2u + 0u];
    u32x4 v1 = Wd[row_off + lid * 2u + 1u];
    u32 dw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    f16x2 wdh[32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 d = dw[i];
        wdh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (d & 0xFu) | ((d & 0xF0u) << 12)) + bias;
        wdh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 8) & 0xFu) | ((d & 0xF000u) << 4)) + bias;
        wdh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 16) & 0xFu) | ((d & 0xF00000u) >> 4)) + bias;
        wdh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((d >> 24) & 0xFu) | ((d & 0xF0000000u) >> 12)) + bias;
    }
    float pd[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float ad = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                ad = __builtin_amdgcn_fdot2(wdh[q*4+0], __builtin_bit_cast(f16x2, xv.x), ad, false);
                ad = __builtin_amdgcn_fdot2(wdh[q*4+1], __builtin_bit_cast(f16x2, xv.y), ad, false);
                ad = __builtin_amdgcn_fdot2(wdh[q*4+2], __builtin_bit_cast(f16x2, xv.z), ad, false);
                ad = __builtin_amdgcn_fdot2(wdh[q*4+3], __builtin_bit_cast(f16x2, xv.w), ad, false);
            }
            pd[m] = ad;
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (mask & (1 << m)) {
            float sv = g4_qwave8_sum(pd[m] * sc) * top8_w[slots[m]];
            if (lid == 0u) Y_out[(u64)slots[m] * (u64)N_hidden + (u64)row] = sv;
        }
    }
}

extern "C" __global__ void nvfp4_shared_gu_silu_f16_m5(
    const u8* __restrict__ gp, const u8* __restrict__ gs, float gts,
    const u8* __restrict__ up, const u8* __restrict__ us, float uts,
    const f16x2* __restrict__ x_f16_m5,
    const float* __restrict__ x_f32_m5,
    const float* __restrict__ gate_w,
    f16* __restrict__ out_f16_m5,
    float* __restrict__ sig_out,
    int I, int H
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 4u + wid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    pair_lut[tid]       = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    pair_lut[tid + 128] = { (f16)e2m1_init((tid + 128) & 0xFu), (f16)e2m1_init(((tid + 128) >> 4) & 0xFu) };
    fp8_lut[tid]        = fp8_e4m3_init(tid);
    fp8_lut[tid + 128]  = fp8_e4m3_init(tid + 128);

    __shared__ float gw[5][4];
    if (bid_x() == 0u) {
        float gd[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = (int)tid; k < H; k += 128) {
            float w = gate_w[k];
            #pragma unroll
            for (int m = 0; m < 5; ++m) gd[m] += w * x_f32_m5[(u64)m * (u64)H + k];
        }
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            float s = wave32_sum(gd[m]);
            if (lid == 0u) gw[m][wid] = s;
        }
    }
    barrier();
    if (bid_x() == 0u && tid < 5u) {
        sig_out[tid] = fast_sigmoid(gw[tid][0] + gw[tid][1] + gw[tid][2] + gw[tid][3]);
    }
    if (row >= I) return;

    const u64* gpr = reinterpret_cast<const u64*>(gp + (u64)row * (u64)(H >> 1));
    const u8*  gsr = gs + (u64)row * (u64)(H >> 4);
    const u64* upr = reinterpret_cast<const u64*>(up + (u64)row * (u64)(H >> 1));
    const u8*  usr = us + (u64)row * (u64)(H >> 4);
    int h2 = H >> 1;

    float ga[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float ua[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    int nblocks = H >> 4;
    for (int b = (int)lid; b < nblocks; b += 32) {
        u64 g64 = gpr[b]; u32 gw0 = (u32)g64, gw1 = (u32)(g64 >> 32); float scg = fp8_lut[gsr[b]];
        u64 u64v = upr[b]; u32 uw0 = (u32)u64v, uw1 = (u32)(u64v >> 32); float scu = fp8_lut[usr[b]];
        f16x2 g_w[8] = {
            pair_lut[gw0 & 0xFFu], pair_lut[(gw0 >> 8) & 0xFFu], pair_lut[(gw0 >> 16) & 0xFFu], pair_lut[gw0 >> 24],
            pair_lut[gw1 & 0xFFu], pair_lut[(gw1 >> 8) & 0xFFu], pair_lut[(gw1 >> 16) & 0xFFu], pair_lut[gw1 >> 24],
        };
        f16x2 u_w[8] = {
            pair_lut[uw0 & 0xFFu], pair_lut[(uw0 >> 8) & 0xFFu], pair_lut[(uw0 >> 16) & 0xFFu], pair_lut[uw0 >> 24],
            pair_lut[uw1 & 0xFFu], pair_lut[(uw1 >> 8) & 0xFFu], pair_lut[(uw1 >> 16) & 0xFFu], pair_lut[uw1 >> 24],
        };
        int xb = b * 8;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            const f16x2* xm = x_f16_m5 + (u64)m * (u64)h2 + xb;
            float pg = 0.0f, pu = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                f16x2 xv = xm[j];
                pg = __builtin_amdgcn_fdot2(g_w[j], xv, pg, false);
                pu = __builtin_amdgcn_fdot2(u_w[j], xv, pu, false);
            }
            ga[m] += pg * scg; ua[m] += pu * scu;
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        float g = wave32_sum(ga[m]) * gts;
        float u = wave32_sum(ua[m]) * uts;
        if (lid == 0u) out_f16_m5[(u64)m * (u64)I + (u64)row] = (f16)((g * fast_sigmoid(g)) * u);
    }
}

extern "C" __global__ void nvfp4_shared_dn_add_f16_m5(
    const u8* __restrict__ dp, const u8* __restrict__ ds, float dts,
    const f16x2* __restrict__ inter_f16_m5,
    const float* __restrict__ sig_in,
    float* __restrict__ out_m5,
    int H, int I
) {
    u32 tid = tid_x();
    u32 hwid = tid >> 4, hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    pair_lut[tid] = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    fp8_lut[tid] = fp8_e4m3_init(tid);
    barrier();
    if (row >= H) return;

    const u64* dpr = reinterpret_cast<const u64*>(dp + (u64)row * (u64)(I >> 1));
    const u8*  dsr = ds + (u64)row * (u64)(I >> 4);
    int i2 = I >> 1;

    float a[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    int nblocks = I >> 4;
    for (int b = (int)hlane; b < nblocks; b += 16) {
        u64 d64 = dpr[b]; u32 w0 = (u32)d64, w1 = (u32)(d64 >> 32);
        float sc = fp8_lut[dsr[b]];
        f16x2 dw[8] = {
            pair_lut[w0 & 0xFFu], pair_lut[(w0 >> 8) & 0xFFu], pair_lut[(w0 >> 16) & 0xFFu], pair_lut[w0 >> 24],
            pair_lut[w1 & 0xFFu], pair_lut[(w1 >> 8) & 0xFFu], pair_lut[(w1 >> 16) & 0xFFu], pair_lut[w1 >> 24],
        };
        int ib = b * 8;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            const f16x2* inm = inter_f16_m5 + (u64)m * (u64)i2 + ib;
            float p = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) p = __builtin_amdgcn_fdot2(dw[j], inm[j], p, false);
            a[m] += p * sc;
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        float s = wave16_sum(a[m]);
        if (hlane == 0u) out_m5[(u64)m * (u64)H + (u64)row] += s * dts * sig_in[m];
    }
}


// ============================================================================
// M=1 Fused MTP Drafter Kernels (HC G4 + Shared Expert G4)
// ============================================================================
extern "C" __global__ void hc_down_silu_g4_m1(
    const u32x4* __restrict__ W,          // [256, 256] u32x4 (K=8192)
    const f16*   __restrict__ S,          // [256, 128] f16
    const f16x2* __restrict__ X_h256,     // [4096] f16x2
    const float* __restrict__ inj_part,   // [4, 4] f32 (or null)
    float*       __restrict__ lowrank,    // [256] f32 (post-SiLU)
    float*       __restrict__ inj_out     // [4] f32 (or null)
) {
    u32 tid = tid_x();
    int row = (int)bid_x();
    if (inj_out && row == 0 && tid < 4u) {
        float sv = 0.0f;
        #pragma unroll
        for (u32 st = 0; st < 4u; ++st) sv += inj_part[(u64)st * 4ull + (u64)tid];
        inj_out[tid] = sv;
    }
    u32 wid = tid >> 5, lid = tid & 31u;
    int g = (int)tid;
    const u32x4* wr = W + (u64)row * 256ull;
    float sc = (float)S[(u64)row * 128ull + (u64)g];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    u32x4 v0 = wr[g * 2 + 0];
    u32x4 v1 = wr[g * 2 + 1];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const u32x4* xv = ((const u32x4*)X_h256) + g * 8;

    float p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = words[i];
        u32x4 a = xv[i];
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias, __builtin_bit_cast(f16x2, a.x), p, false);
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias, __builtin_bit_cast(f16x2, a.y), p, false);
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias, __builtin_bit_cast(f16x2, a.z), p, false);
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias, __builtin_bit_cast(f16x2, a.w), p, false);
    }
    __shared__ float sm[4];
    float s = wave32_sum(p * sc);
    if (lid == 0u) sm[wid] = s;
    barrier();
    if (tid == 0u) {
        float x = (sm[0] + sm[1] + sm[2] + sm[3]) * 0.25f;
        lowrank[row] = x * fast_sigmoid(x);
    }
}

extern "C" __global__ void hc_up_mix_g4_m1(
    const u32x4* __restrict__ W_up,      // [8192, 8] u32x4
    const f16*   __restrict__ S_up,      // [8192, 4] f16
    const float* __restrict__ lr_f32,    // [256] f32
    const float* __restrict__ xn,        // [8192] f32
    float*       __restrict__ block_in   // [2048] f32
) {
    __shared__ f16x2 sm_lr[128];
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    if (wid == 0u) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = lr_f32[lid * 8u + i];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
            v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
        #pragma unroll
        for (int step = 1; step <= 16; step <<= 1) {
            bool neg = (lid & (u32)step) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float o = g3_shfl_xor(v[i], (u32)step);
                v[i] = neg ? (o - v[i]) : (v[i] + o);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_lr[lid * 4u + i] = {(f16)(v[i*2] * 0.0625f), (f16)(v[i*2+1] * 0.0625f)};
        }
    }
    barrier();

    u32 d_local = tid >> 4;
    u32 s       = (tid >> 2) & 3u;
    u32 g       = tid & 3u;
    int d = (int)(bid_x() * 16u + d_local);
    if (d >= 2048) return;

    int row = (int)s * 2048 + d;
    const u32x4* wr = W_up + (u64)row * 8ull;
    float sc = (float)S_up[(u64)row * 4ull + g];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    u32x4 v0 = wr[g * 2u + 0u];
    u32x4 v1 = wr[g * 2u + 1u];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const f16x2* xm = &sm_lr[g * 32u];

    float p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 u = words[i];
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias, xm[i*4+0], p, false);
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias, xm[i*4+1], p, false);
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias, xm[i*4+2], p, false);
        p = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias, xm[i*4+3], p, false);
    }
    float gate = g3_qwave4_sum(p * sc);
    float contrib = (g == 0u) ? (fast_sigmoid(gate) * xn[row]) : 0.0f;
    contrib += g3_shfl_xor(contrib, 8u);
    contrib += g3_shfl_xor(contrib, 4u);
    if (s == 0u && g == 0u) block_in[d] = 0.25f * contrib;
}

// Fused G4 Shared Gate+Up+SiLU + s_sig (M=1, K=2048, I=512): grid=(64,1,1), block=(256,1,1)
extern "C" __global__ void g4_shared_gu_silu_m1(
    const u32x4* __restrict__ Wg, const f16* __restrict__ Sg,
    const u32x4* __restrict__ Wu, const f16* __restrict__ Su,
    const f16x2* __restrict__ X_h256,   // [1024] f16x2
    const float* __restrict__ X_f32,    // [2048] f32 (for s_sig in bid_x==0)
    const float* __restrict__ gate_w,   // [2048] f32
    float*       __restrict__ out_f32,  // [512] f32
    float*       __restrict__ sig_out   // [1] f32
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int row = (int)(bid_x() * 8u + wid);

    __shared__ u32x4 sm_x[8][32];
    u32 g_l = tid >> 3, q_l = tid & 7u;
    sm_x[q_l][g_l] = ((const u32x4*)X_h256)[tid];

    __shared__ float gw[8];
    if (bid_x() == 0u) {
        float acc = 0.0f;
        for (int k = (int)tid; k < 2048; k += 256) acc += gate_w[k] * X_f32[k];
        acc = wave32_sum(acc);
        if (lid == 0u) gw[wid] = acc;
    }
    barrier();
    if (bid_x() == 0u && tid == 0u) {
        float tot = gw[0]+gw[1]+gw[2]+gw[3]+gw[4]+gw[5]+gw[6]+gw[7];
        sig_out[0] = fast_sigmoid(tot);
    }
    if (row >= 512) return;

    u64 row_off = (u64)row * 64ull;
    u64 sc_off  = (u64)row * 32ull;
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    float scg = (float)Sg[sc_off + lid];
    float scu = (float)Su[sc_off + lid];
    u32x4 gv0 = Wg[row_off + lid * 2u + 0u], gv1 = Wg[row_off + lid * 2u + 1u];
    u32x4 uv0 = Wu[row_off + lid * 2u + 0u], uv1 = Wu[row_off + lid * 2u + 1u];
    u32 gw_a[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
    u32 uw_a[8] = {uv0.x, uv0.y, uv0.z, uv0.w, uv1.x, uv1.y, uv1.z, uv1.w};

    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        u32 g = gw_a[q], u = uw_a[q];
        u32x4 xv = sm_x[q][lid];
        f16x2 x0 = __builtin_bit_cast(f16x2, xv.x), x1 = __builtin_bit_cast(f16x2, xv.y);
        f16x2 x2 = __builtin_bit_cast(f16x2, xv.z), x3 = __builtin_bit_cast(f16x2, xv.w);
        ag = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | (g & 0xFu) | ((g & 0xF0u) << 12)) + bias, x0, ag, false);
        au = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias, x0, au, false);
        ag = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((g >> 8) & 0xFu) | ((g & 0xF000u) << 4)) + bias, x1, ag, false);
        au = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias, x1, au, false);
        ag = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((g >> 16) & 0xFu) | ((g & 0xF00000u) >> 4)) + bias, x2, ag, false);
        au = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias, x2, au, false);
        ag = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((g >> 24) & 0xFu) | ((g & 0xF0000000u) >> 12)) + bias, x3, ag, false);
        au = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias, x3, au, false);
    }
    float gv = wave32_sum(ag * scg);
    float uv = wave32_sum(au * scu);
    if (lid == 0u) out_f32[row] = (gv * fast_sigmoid(gv)) * uv;
}

// Fused Inline-FWHT + G4 Shared Down + Gate Add (M=1, K=512, H=2048): grid=(64,1,1), block=(256,1,1)
extern "C" __global__ void g4_shared_dn_add_m1(
    const u32x4* __restrict__ Wd, const f16* __restrict__ Sd,
    const float* __restrict__ inter_f32, // [512] f32
    const float* __restrict__ sig_in,    // [1] f32
    float*       __restrict__ out_f32    // [2048] f32 (inout!)
) {
    __shared__ f16x2 sm_x[8][32]; // [g=0..7][32 f16x2 = 64 elems] = 1 KB!
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    if (wid < 2u) {
        const float* src = inter_f32 + (u64)wid * 256ull;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src[lid * 8u + i];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
            v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
        #pragma unroll
        for (int step = 1; step <= 16; step <<= 1) {
            bool neg = (lid & (u32)step) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float o = g3_shfl_xor(v[i], (u32)step);
                v[i] = neg ? (o - v[i]) : (v[i] + o);
            }
        }
        u32 g_base = wid * 4u + (lid >> 3);
        u32 p_base = (lid & 7u) * 4u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_x[g_base][p_base + i] = {(f16)(v[i*2] * 0.0625f), (f16)(v[i*2+1] * 0.0625f)};
        }
    }
    barrier();

    u32 qw = tid >> 3;
    u32 l8 = tid & 7u;
    int row = (int)(bid_x() * 32u + qw);
    if (row >= 2048) return;

    u64 row_off = (u64)row * 16ull;
    float sc = (float)Sd[(u64)row * 8ull + l8];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    u32x4 v0 = Wd[row_off + l8 * 2u + 0u];
    u32x4 v1 = Wd[row_off + l8 * 2u + 1u];
    u32 dw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const f16x2* xm = &sm_x[l8][0];

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 d = dw[i];
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | (d & 0xFu) | ((d & 0xF0u) << 12)) + bias, xm[i*4+0], acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((d >> 8) & 0xFu) | ((d & 0xF000u) << 4)) + bias, xm[i*4+1], acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((d >> 16) & 0xFu) | ((d & 0xF00000u) >> 4)) + bias, xm[i*4+2], acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((d >> 24) & 0xFu) | ((d & 0xF0000000u) >> 12)) + bias, xm[i*4+3], acc, false);
    }
    float sv = g4_qwave8_sum(acc * sc) * sig_in[0];
    if (l8 == 0u) out_f32[row] += sv;
}

// ============================================================================
// Specialized M=4 GDN Temporal Kernel (5 KB LDS + vectorized u64 BF16 state!)
// grid=(32, 4, 1), block=(256, 1, 1) — same ABI as gdn_temporal_fast_lds
// ============================================================================
extern "C" __global__ void gdn_temporal_fast_lds_m4(
    const float* __restrict__ qn,       // [4, 16, 128]
    const float* __restrict__ kn,       // [4, 16, 128]
    const float* __restrict__ vv,       // [4, 32, 128]
    const float* __restrict__ qkvzab,   // [4, 12352]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [32]
    u16* __restrict__ temporal_bf16,    // [32, 128, 128] BF16 inout
    float* __restrict__ core_out,       // [4, 32, 128]
    int M
) {
    (void)M;
    int head = (int)bid_x();
    u32 tid = tid_x();
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    int row_base = (int)bid_y() * 32;
    int r0 = row_base + (int)warp * 4;
    int ih = head >> 1;

    __shared__ float sK[4][128];
    __shared__ float sQ[4][128];
    __shared__ float sV[4][32];
    __shared__ float sOut[4][32];
    __shared__ float sEg[4];
    __shared__ float sBeta[4];

    u16* gr0 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 0)) * 128ull;
    u16* gr1 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 1)) * 128ull;
    u16* gr2 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 2)) * 128ull;
    u16* gr3 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 3)) * 128ull;

    float a0 = bf16_to_f32(gr0[lane]), a1 = bf16_to_f32(gr0[lane + 32]), a2 = bf16_to_f32(gr0[lane + 64]), a3 = bf16_to_f32(gr0[lane + 96]);
    float b0 = bf16_to_f32(gr1[lane]), b1 = bf16_to_f32(gr1[lane + 32]), b2 = bf16_to_f32(gr1[lane + 64]), b3 = bf16_to_f32(gr1[lane + 96]);
    float c0 = bf16_to_f32(gr2[lane]), c1 = bf16_to_f32(gr2[lane + 32]), c2 = bf16_to_f32(gr2[lane + 64]), c3 = bf16_to_f32(gr2[lane + 96]);
    float d0 = bf16_to_f32(gr3[lane]), d1 = bf16_to_f32(gr3[lane + 32]), d2 = bf16_to_f32(gr3[lane + 64]), d3 = bf16_to_f32(gr3[lane + 96]);

    float exp_Alog = fast_expf(A_log[head]);
    float dt_h = dt_bias[head];

    // Load 4*128 = 512 elements of K and Q (2 iterations of 256 threads)
    #pragma unroll
    for (int idx = (int)tid; idx < 512; idx += 256) {
        int dt = idx >> 7; int d = idx & 127;
        u64 off = ((u64)dt * 16ull + (u64)ih) * 128ull + (u64)d;
        sK[dt][d] = kn[off];
        sQ[dt][d] = qn[off];
    }
    if (tid < 128u) {
        int dt = (int)(tid >> 5); int r = (int)(tid & 31u);
        u64 voff = ((u64)dt * 32ull + (u64)head) * 128ull + (u64)(row_base + r);
        sV[dt][r] = vv[voff];
    }
    if (tid < 4u) {
        const float* qt = qkvzab + (u64)tid * 12352ull;
        float sp = fast_softplus(qt[12288 + head] + dt_h);
        sEg[tid] = fast_expf(-exp_Alog * sp);
        sBeta[tid] = fast_sigmoid(qt[12320 + head]);
    }
    barrier();

    int wr = (int)warp * 4;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        float eg = sEg[dt], beta = sBeta[dt];
        float k0 = sK[dt][lane], k1 = sK[dt][lane + 32], k2 = sK[dt][lane + 64], k3 = sK[dt][lane + 96];
        float q0 = sQ[dt][lane], q1 = sQ[dt][lane + 32], q2 = sQ[dt][lane + 64], q3 = sQ[dt][lane + 96];

        a0 *= eg; a1 *= eg; a2 *= eg; a3 *= eg;
        b0 *= eg; b1 *= eg; b2 *= eg; b3 *= eg;
        c0 *= eg; c1 *= eg; c2 *= eg; c3 *= eg;
        d0 *= eg; d1 *= eg; d2 *= eg; d3 *= eg;

        float bv0 = (sV[dt][wr + 0] - wave32_sum(a0*k0 + a1*k1 + a2*k2 + a3*k3)) * beta;
        float bv1 = (sV[dt][wr + 1] - wave32_sum(b0*k0 + b1*k1 + b2*k2 + b3*k3)) * beta;
        float bv2 = (sV[dt][wr + 2] - wave32_sum(c0*k0 + c1*k1 + c2*k2 + c3*k3)) * beta;
        float bv3 = (sV[dt][wr + 3] - wave32_sum(d0*k0 + d1*k1 + d2*k2 + d3*k3)) * beta;

        a0 += bv0*k0; a1 += bv0*k1; a2 += bv0*k2; a3 += bv0*k3;
        b0 += bv1*k0; b1 += bv1*k1; b2 += bv1*k2; b3 += bv1*k3;
        c0 += bv2*k0; c1 += bv2*k1; c2 += bv2*k2; c3 += bv2*k3;
        d0 += bv3*k0; d1 += bv3*k1; d2 += bv3*k2; d3 += bv3*k3;

        float od0 = wave32_sum(a0*q0 + a1*q1 + a2*q2 + a3*q3);
        float od1 = wave32_sum(b0*q0 + b1*q1 + b2*q2 + b3*q3);
        float od2 = wave32_sum(c0*q0 + c1*q1 + c2*q2 + c3*q3);
        float od3 = wave32_sum(d0*q0 + d1*q1 + d2*q2 + d3*q3);
        if (lane == 0u) {
            sOut[dt][wr + 0] = od0; sOut[dt][wr + 1] = od1;
            sOut[dt][wr + 2] = od2; sOut[dt][wr + 3] = od3;
        }
    }
    barrier();
    if (tid < 128u) {
        int dt = (int)(tid >> 5); int r = (int)(tid & 31u);
        u64 voff = ((u64)dt * 32ull + (u64)head) * 128ull + (u64)(row_base + r);
        core_out[voff] = sOut[dt][r];
    }

    gr0[lane] = f32_to_bf16(a0); gr0[lane + 32] = f32_to_bf16(a1); gr0[lane + 64] = f32_to_bf16(a2); gr0[lane + 96] = f32_to_bf16(a3);
    gr1[lane] = f32_to_bf16(b0); gr1[lane + 32] = f32_to_bf16(b1); gr1[lane + 64] = f32_to_bf16(b2); gr1[lane + 96] = f32_to_bf16(b3);
    gr2[lane] = f32_to_bf16(c0); gr2[lane + 32] = f32_to_bf16(c1); gr2[lane + 64] = f32_to_bf16(c2); gr2[lane + 96] = f32_to_bf16(c3);
    gr3[lane] = f32_to_bf16(d0); gr3[lane + 32] = f32_to_bf16(d1); gr3[lane + 64] = f32_to_bf16(d2); gr3[lane + 96] = f32_to_bf16(d3);
}

// ============================================================================
// Fused MTP Q(8192) + K(512) + V(512) G4 M=1 GEMV (K=2048)
// grid=(1152, 1, 1), block=(256, 1, 1) -> 1 launch instead of 3!
// ============================================================================
extern "C" __global__ void g4_qkv_m1(
    const u32x4* __restrict__ Wq, const f16* __restrict__ Sq,
    const u32x4* __restrict__ Wk, const f16* __restrict__ Sk,
    const u32x4* __restrict__ Wv, const f16* __restrict__ Sv,
    const f16x2* __restrict__ X_h256,   // [1024] f16x2
    float*       __restrict__ Yq,       // [8192]
    float*       __restrict__ Yk,       // [512]
    float*       __restrict__ Yv        // [512]
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5, lid = tid & 31u;
    int g_row = (int)(bid_x() * 8u + wid);

    __shared__ u32x4 sm_x[8][32];
    u32 g_l = tid >> 3, q_l = tid & 7u;
    sm_x[q_l][g_l] = ((const u32x4*)X_h256)[tid];
    barrier();

    const u32x4* W;
    const f16*   S;
    float*       Y;
    int          row;
    if (g_row < 8192) {
        W = Wq; S = Sq; Y = Yq; row = g_row;
    } else if (g_row < 8704) {
        W = Wk; S = Sk; Y = Yk; row = g_row - 8192;
    } else {
        W = Wv; S = Sv; Y = Yv; row = g_row - 8704;
    }

    const u32x4* wr = W + (u64)row * 64ull;
    float sc = (float)S[(u64)row * 32ull + lid];
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    u32x4 v0 = wr[lid * 2u + 0u];
    u32x4 v1 = wr[lid * 2u + 1u];
    u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    float acc = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        u32 u = words[q];
        u32x4 xv = sm_x[q][lid];
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias, __builtin_bit_cast(f16x2, xv.x), acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias, __builtin_bit_cast(f16x2, xv.y), acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias, __builtin_bit_cast(f16x2, xv.z), acc, false);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias, __builtin_bit_cast(f16x2, xv.w), acc, false);
    }
    float res = wave32_sum(acc * sc);
    if (lid == 0u) Y[row] = res;
}

// ============================================================================
// Dual-Stream Concurrent Shared Expert (writes shared_out, merged in moe_reduce8_add_m4)
// ============================================================================
extern "C" __global__ void nvfp4_shared_dn_out_f16_m4(
    const u8* __restrict__ dp, const u8* __restrict__ ds, float dts,
    const f16x2* __restrict__ inter_f16_m4, // [4, I/2] f16x2
    const float* __restrict__ sig_in,       // [4] f32
    float* __restrict__ out_m4,             // [4, H] overwrite
    int H, int I
) {
    u32 tid = tid_x();
    u32 hwid = tid >> 4, hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    __shared__ u32x4 sm_in[4][64];
    pair_lut[tid] = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    fp8_lut[tid] = fp8_e4m3_init(tid);
    sm_in[tid >> 6][tid & 63u] = reinterpret_cast<const u32x4*>(inter_f16_m4)[tid];
    barrier();
    if (row >= H) return;

    const u64* dpr = reinterpret_cast<const u64*>(dp + (u64)row * (u64)(I >> 1));
    const u8*  dsr = ds + (u64)row * (u64)(I >> 4);

    float a0=0,a1=0,a2=0,a3=0;
    int nblocks = I >> 4;
    for (int b = (int)hlane; b < nblocks; b += 16) {
        u64 d64 = dpr[b]; u32 w0 = (u32)d64, w1 = (u32)(d64 >> 32);
        float sc = fp8_lut[dsr[b]];
        f16x2 dw[8] = {
            pair_lut[w0 & 0xFFu], pair_lut[(w0 >> 8) & 0xFFu], pair_lut[(w0 >> 16) & 0xFFu], pair_lut[w0 >> 24],
            pair_lut[w1 & 0xFFu], pair_lut[(w1 >> 8) & 0xFFu], pair_lut[(w1 >> 16) & 0xFFu], pair_lut[w1 >> 24],
        };
        int ib = b * 2;
        u32x4 v00 = sm_in[0][ib], v01 = sm_in[0][ib + 1];
        u32x4 v10 = sm_in[1][ib], v11 = sm_in[1][ib + 1];
        u32x4 v20 = sm_in[2][ib], v21 = sm_in[2][ib + 1];
        u32x4 v30 = sm_in[3][ib], v31 = sm_in[3][ib + 1];
        float p0=0, p1=0, p2=0, p3=0;
        p0 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v00.x), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v00.y), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v00.z), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v00.w), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v01.x), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v01.y), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v01.z), p0, false);
        p0 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v01.w), p0, false);
        p1 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v10.x), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v10.y), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v10.z), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v10.w), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v11.x), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v11.y), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v11.z), p1, false);
        p1 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v11.w), p1, false);
        p2 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v20.x), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v20.y), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v20.z), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v20.w), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v21.x), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v21.y), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v21.z), p2, false);
        p2 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v21.w), p2, false);
        p3 = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, v30.x), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, v30.y), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, v30.z), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, v30.w), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, v31.x), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, v31.y), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, v31.z), p3, false);
        p3 = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, v31.w), p3, false);
        a0 += p0 * sc; a1 += p1 * sc; a2 += p2 * sc; a3 += p3 * sc;
    }
    a0 = wave16_sum(a0); a1 = wave16_sum(a1); a2 = wave16_sum(a2); a3 = wave16_sum(a3);
    if (hlane == 0u) {
        out_m4[0ull*(u64)H + row] = a0 * dts * sig_in[0];
        out_m4[1ull*(u64)H + row] = a1 * dts * sig_in[1];
        out_m4[2ull*(u64)H + row] = a2 * dts * sig_in[2];
        out_m4[3ull*(u64)H + row] = a3 * dts * sig_in[3];
    }
}

extern "C" __global__ void moe_reduce8_add_m4(
    const float* __restrict__ out_slots,   // [4, 8, N]
    const float* __restrict__ shared_out,  // [4, N]
    float* __restrict__ y_m4,              // [4, N]
    int N
) {
    int col = (int)(bid_x() * 256u + tid_x());
    int tok = (int)bid_y();
    if (col >= N) return;
    u64 base = (u64)(tok * 8) * (u64)N + (u64)col;
    float s = out_slots[base + 0ull*N] + out_slots[base + 1ull*N] + out_slots[base + 2ull*N] + out_slots[base + 3ull*N]
            + out_slots[base + 4ull*N] + out_slots[base + 5ull*N] + out_slots[base + 6ull*N] + out_slots[base + 7ull*N];
    u64 idx = (u64)tok * (u64)N + (u64)col;
    y_m4[idx] = s + shared_out[idx];
}

// ============================================================================
// Dedicated M=5 Fast-LDS GDN Temporal (6.4 KB LDS) & Dual-Stream Shared Down
// ============================================================================
extern "C" __global__ void gdn_temporal_fast_lds_m5(
    const float* __restrict__ qn,       // [5, 16, 128]
    const float* __restrict__ kn,       // [5, 16, 128]
    const float* __restrict__ vv,       // [5, 32, 128]
    const float* __restrict__ qkvzab,   // [5, 12352]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [32]
    u16* __restrict__ temporal_bf16,    // [32, 128, 128] BF16 inout
    float* __restrict__ core_out,       // [5, 32, 128]
    int M
) {
    (void)M;
    int head = (int)bid_x();
    u32 tid = tid_x();
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    int row_base = (int)bid_y() * 32;
    int r0 = row_base + (int)warp * 4;
    int ih = head >> 1;

    __shared__ float sK[5][128];
    __shared__ float sQ[5][128];
    __shared__ float sV[5][32];
    __shared__ float sOut[5][32];
    __shared__ float sEg[5];
    __shared__ float sBeta[5];

    u16* gr0 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 0)) * 128ull;
    u16* gr1 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 1)) * 128ull;
    u16* gr2 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 2)) * 128ull;
    u16* gr3 = temporal_bf16 + ((u64)head * 128ull + (u64)(r0 + 3)) * 128ull;

    float a0 = bf16_to_f32(gr0[lane]), a1 = bf16_to_f32(gr0[lane + 32]), a2 = bf16_to_f32(gr0[lane + 64]), a3 = bf16_to_f32(gr0[lane + 96]);
    float b0 = bf16_to_f32(gr1[lane]), b1 = bf16_to_f32(gr1[lane + 32]), b2 = bf16_to_f32(gr1[lane + 64]), b3 = bf16_to_f32(gr1[lane + 96]);
    float c0 = bf16_to_f32(gr2[lane]), c1 = bf16_to_f32(gr2[lane + 32]), c2 = bf16_to_f32(gr2[lane + 64]), c3 = bf16_to_f32(gr2[lane + 96]);
    float d0 = bf16_to_f32(gr3[lane]), d1 = bf16_to_f32(gr3[lane + 32]), d2 = bf16_to_f32(gr3[lane + 64]), d3 = bf16_to_f32(gr3[lane + 96]);

    float exp_Alog = fast_expf(A_log[head]);
    float dt_h = dt_bias[head];

    #pragma unroll
    for (int idx = (int)tid; idx < 640; idx += 256) {
        int dt = idx >> 7; int d = idx & 127;
        u64 off = ((u64)dt * 16ull + (u64)ih) * 128ull + (u64)d;
        sK[dt][d] = kn[off];
        sQ[dt][d] = qn[off];
    }
    if (tid < 160u) {
        int dt = (int)(tid >> 5); int r = (int)(tid & 31u);
        u64 voff = ((u64)dt * 32ull + (u64)head) * 128ull + (u64)(row_base + r);
        sV[dt][r] = vv[voff];
    }
    if (tid < 5u) {
        const float* qt = qkvzab + (u64)tid * 12352ull;
        float sp = fast_softplus(qt[12288 + head] + dt_h);
        sEg[tid] = fast_expf(-exp_Alog * sp);
        sBeta[tid] = fast_sigmoid(qt[12320 + head]);
    }
    barrier();

    int wr = (int)warp * 4;
    #pragma unroll
    for (int dt = 0; dt < 5; ++dt) {
        float eg = sEg[dt], beta = sBeta[dt];
        float k0 = sK[dt][lane], k1 = sK[dt][lane + 32], k2 = sK[dt][lane + 64], k3 = sK[dt][lane + 96];
        float q0 = sQ[dt][lane], q1 = sQ[dt][lane + 32], q2 = sQ[dt][lane + 64], q3 = sQ[dt][lane + 96];

        a0 *= eg; a1 *= eg; a2 *= eg; a3 *= eg;
        b0 *= eg; b1 *= eg; b2 *= eg; b3 *= eg;
        c0 *= eg; c1 *= eg; c2 *= eg; c3 *= eg;
        d0 *= eg; d1 *= eg; d2 *= eg; d3 *= eg;

        float bv0 = (sV[dt][wr + 0] - wave32_sum(a0*k0 + a1*k1 + a2*k2 + a3*k3)) * beta;
        float bv1 = (sV[dt][wr + 1] - wave32_sum(b0*k0 + b1*k1 + b2*k2 + b3*k3)) * beta;
        float bv2 = (sV[dt][wr + 2] - wave32_sum(c0*k0 + c1*k1 + c2*k2 + c3*k3)) * beta;
        float bv3 = (sV[dt][wr + 3] - wave32_sum(d0*k0 + d1*k1 + d2*k2 + d3*k3)) * beta;

        a0 += bv0*k0; a1 += bv0*k1; a2 += bv0*k2; a3 += bv0*k3;
        b0 += bv1*k0; b1 += bv1*k1; b2 += bv1*k2; b3 += bv1*k3;
        c0 += bv2*k0; c1 += bv2*k1; c2 += bv2*k2; c3 += bv2*k3;
        d0 += bv3*k0; d1 += bv3*k1; d2 += bv3*k2; d3 += bv3*k3;

        float od0 = wave32_sum(a0*q0 + a1*q1 + a2*q2 + a3*q3);
        float od1 = wave32_sum(b0*q0 + b1*q1 + b2*q2 + b3*q3);
        float od2 = wave32_sum(c0*q0 + c1*q1 + c2*q2 + c3*q3);
        float od3 = wave32_sum(d0*q0 + d1*q1 + d2*q2 + d3*q3);
        if (lane == 0u) {
            sOut[dt][wr + 0] = od0; sOut[dt][wr + 1] = od1;
            sOut[dt][wr + 2] = od2; sOut[dt][wr + 3] = od3;
        }
    }
    barrier();
    if (tid < 160u) {
        int dt = (int)(tid >> 5); int r = (int)(tid & 31u);
        u64 voff = ((u64)dt * 32ull + (u64)head) * 128ull + (u64)(row_base + r);
        core_out[voff] = sOut[dt][r];
    }

    gr0[lane] = f32_to_bf16(a0); gr0[lane + 32] = f32_to_bf16(a1); gr0[lane + 64] = f32_to_bf16(a2); gr0[lane + 96] = f32_to_bf16(a3);
    gr1[lane] = f32_to_bf16(b0); gr1[lane + 32] = f32_to_bf16(b1); gr1[lane + 64] = f32_to_bf16(b2); gr1[lane + 96] = f32_to_bf16(b3);
    gr2[lane] = f32_to_bf16(c0); gr2[lane + 32] = f32_to_bf16(c1); gr2[lane + 64] = f32_to_bf16(c2); gr2[lane + 96] = f32_to_bf16(c3);
    gr3[lane] = f32_to_bf16(d0); gr3[lane + 32] = f32_to_bf16(d1); gr3[lane + 64] = f32_to_bf16(d2); gr3[lane + 96] = f32_to_bf16(d3);
}

extern "C" __global__ void nvfp4_shared_dn_out_f16_m5(
    const u8* __restrict__ dp, const u8* __restrict__ ds, float dts,
    const f16x2* __restrict__ inter_f16_m5, // [5, I/2] f16x2
    const float* __restrict__ sig_in,       // [5] f32
    float* __restrict__ out_m5,             // [5, H] overwrite
    int H, int I
) {
    u32 tid = tid_x();
    u32 hwid = tid >> 4, hlane = tid & 15u;
    int row = (int)(bid_x() * 16u + hwid);

    __shared__ f16x2 pair_lut[256];
    __shared__ float fp8_lut[256];
    __shared__ u32x4 sm_in[5][64];
    pair_lut[tid] = { (f16)e2m1_init(tid & 0xFu), (f16)e2m1_init((tid >> 4) & 0xFu) };
    fp8_lut[tid] = fp8_e4m3_init(tid);
    const u32x4* iv4 = reinterpret_cast<const u32x4*>(inter_f16_m5);
    sm_in[tid >> 6][tid & 63u] = iv4[tid];
    if (tid < 64u) sm_in[4][tid] = iv4[256u + tid];
    barrier();
    if (row >= H) return;

    const u64* dpr = reinterpret_cast<const u64*>(dp + (u64)row * (u64)(I >> 1));
    const u8*  dsr = ds + (u64)row * (u64)(I >> 4);

    float a0=0,a1=0,a2=0,a3=0,a4=0;
    int nblocks = I >> 4;
    for (int b = (int)hlane; b < nblocks; b += 16) {
        u64 d64 = dpr[b]; u32 w0 = (u32)d64, w1 = (u32)(d64 >> 32);
        float sc = fp8_lut[dsr[b]];
        f16x2 dw[8] = {
            pair_lut[w0 & 0xFFu], pair_lut[(w0 >> 8) & 0xFFu], pair_lut[(w0 >> 16) & 0xFFu], pair_lut[w0 >> 24],
            pair_lut[w1 & 0xFFu], pair_lut[(w1 >> 8) & 0xFFu], pair_lut[(w1 >> 16) & 0xFFu], pair_lut[w1 >> 24],
        };
        int ib = b * 2;
        float p0=0, p1=0, p2=0, p3=0, p4=0;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            u32x4 va = sm_in[m][ib], vb = sm_in[m][ib + 1];
            float pm = 0.0f;
            pm = __builtin_amdgcn_fdot2(dw[0], __builtin_bit_cast(f16x2, va.x), pm, false);
            pm = __builtin_amdgcn_fdot2(dw[1], __builtin_bit_cast(f16x2, va.y), pm, false);
            pm = __builtin_amdgcn_fdot2(dw[2], __builtin_bit_cast(f16x2, va.z), pm, false);
            pm = __builtin_amdgcn_fdot2(dw[3], __builtin_bit_cast(f16x2, va.w), pm, false);
            pm = __builtin_amdgcn_fdot2(dw[4], __builtin_bit_cast(f16x2, vb.x), pm, false);
            pm = __builtin_amdgcn_fdot2(dw[5], __builtin_bit_cast(f16x2, vb.y), pm, false);
            pm = __builtin_amdgcn_fdot2(dw[6], __builtin_bit_cast(f16x2, vb.z), pm, false);
            pm = __builtin_amdgcn_fdot2(dw[7], __builtin_bit_cast(f16x2, vb.w), pm, false);
            if (m == 0) p0 = pm; else if (m == 1) p1 = pm; else if (m == 2) p2 = pm; else if (m == 3) p3 = pm; else p4 = pm;
        }
        a0 += p0 * sc; a1 += p1 * sc; a2 += p2 * sc; a3 += p3 * sc; a4 += p4 * sc;
    }
    a0 = wave16_sum(a0); a1 = wave16_sum(a1); a2 = wave16_sum(a2); a3 = wave16_sum(a3); a4 = wave16_sum(a4);
    if (hlane == 0u) {
        out_m5[0ull*(u64)H + row] = a0 * dts * sig_in[0];
        out_m5[1ull*(u64)H + row] = a1 * dts * sig_in[1];
        out_m5[2ull*(u64)H + row] = a2 * dts * sig_in[2];
        out_m5[3ull*(u64)H + row] = a3 * dts * sig_in[3];
        out_m5[4ull*(u64)H + row] = a4 * dts * sig_in[4];
    }
}

// ============================================================================
// Persistent K=2048 G4 Kernels (160 WGs = 4 WGs/CU, load 16KB sm_x ONCE!)
// ============================================================================
extern "C" __global__ void g4_persistent_k2048_m4(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X, // [4, 1024] f16x2 (K=2048)
    float*       __restrict__ Y, // [4, N]
    int N
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;

    __shared__ u32x4 sm_x[4][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    const u32x4* Xv = (const u32x4*)X;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        sm_x[m][q_l][g_l] = Xv[(u64)m * 256ull + (u64)g_l * 8ull + (u64)q_l];
    }
    barrier();

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    for (int row = (int)(bid_x() * 8u + wid); row < N; row += 1280) {
        const u32x4* wr = W + (u64)row * 64ull;
        float sc = (float)S[(u64)row * 32ull + (u64)lid];
        u32x4 v0 = wr[lid * 2u + 0u];
        u32x4 v1 = wr[lid * 2u + 1u];
        u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        f16x2 wh[32];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 u = words[i];
            wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
            wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
            wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
            wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float p = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                int j = q * 4;
                p = __builtin_amdgcn_fdot2(wh[j+0], __builtin_bit_cast(f16x2, xv.x), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+1], __builtin_bit_cast(f16x2, xv.y), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+2], __builtin_bit_cast(f16x2, xv.z), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+3], __builtin_bit_cast(f16x2, xv.w), p, false);
            }
            float s = wave32_sum(p * sc);
            if (lid == 0u) Y[(u64)m * (u64)N + (u64)row] = s;
        }
    }
}

extern "C" __global__ void g4_qkv_k2048_m4(
    const u32x4* __restrict__ Wq, const f16* __restrict__ Sq,
    const u32x4* __restrict__ Wk, const f16* __restrict__ Sk,
    const u32x4* __restrict__ Wv, const f16* __restrict__ Sv,
    const f16x2* __restrict__ X,  // [4, 1024] f16x2 (K=2048)
    float*       __restrict__ Yq, // [4, 8192]
    float*       __restrict__ Yk, // [4, 512]
    float*       __restrict__ Yv  // [4, 512]
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;

    __shared__ u32x4 sm_x[4][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    const u32x4* Xv = (const u32x4*)X;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        sm_x[m][q_l][g_l] = Xv[(u64)m * 256ull + (u64)g_l * 8ull + (u64)q_l];
    }
    barrier();

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    for (int idx = (int)(bid_x() * 8u + wid); idx < 9216; idx += 1280) {
        const u32x4* W;
        const f16* S;
        float* Y;
        int row, N;
        if (idx < 8192) { W = Wq; S = Sq; Y = Yq; row = idx; N = 8192; }
        else if (idx < 8704) { W = Wk; S = Sk; Y = Yk; row = idx - 8192; N = 512; }
        else { W = Wv; S = Sv; Y = Yv; row = idx - 8704; N = 512; }

        const u32x4* wr = W + (u64)row * 64ull;
        float sc = (float)S[(u64)row * 32ull + (u64)lid];
        u32x4 v0 = wr[lid * 2u + 0u];
        u32x4 v1 = wr[lid * 2u + 1u];
        u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        f16x2 wh[32];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 u = words[i];
            wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
            wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
            wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
            wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float p = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                int j = q * 4;
                p = __builtin_amdgcn_fdot2(wh[j+0], __builtin_bit_cast(f16x2, xv.x), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+1], __builtin_bit_cast(f16x2, xv.y), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+2], __builtin_bit_cast(f16x2, xv.z), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+3], __builtin_bit_cast(f16x2, xv.w), p, false);
            }
            float s = wave32_sum(p * sc);
            if (lid == 0u) Y[(u64)m * (u64)N + (u64)row] = s;
        }
    }
}

extern "C" __global__ void g4_lm_head_argmax_m4(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X,       // [4, 1024] f16x2 (K=2048)
    float*       __restrict__ part_v,  // [4, 160] f32
    int*         __restrict__ part_i,  // [4, 160] i32
    int N
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;

    __shared__ u32x4 sm_x[4][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    const u32x4* Xv = (const u32x4*)X;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        sm_x[m][q_l][g_l] = Xv[(u64)m * 256ull + (u64)g_l * 8ull + (u64)q_l];
    }
    barrier();

    float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int   bi[4] = {0, 0, 0, 0};

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    for (int row = (int)(bid_x() * 8u + wid); row < N; row += 1280) {
        const u32x4* wr = W + (u64)row * 64ull;
        float sc = (float)S[(u64)row * 32ull + (u64)lid];
        u32x4 v0 = wr[lid * 2u + 0u];
        u32x4 v1 = wr[lid * 2u + 1u];
        u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        f16x2 wh[32];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 u = words[i];
            wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
            wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
            wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
            wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float p = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                u32x4 xv = sm_x[m][q][lid];
                int j = q * 4;
                p = __builtin_amdgcn_fdot2(wh[j+0], __builtin_bit_cast(f16x2, xv.x), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+1], __builtin_bit_cast(f16x2, xv.y), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+2], __builtin_bit_cast(f16x2, xv.z), p, false);
                p = __builtin_amdgcn_fdot2(wh[j+3], __builtin_bit_cast(f16x2, xv.w), p, false);
            }
            float s = wave32_sum(p * sc);
            if (lid == 0u && s > bv[m]) { bv[m] = s; bi[m] = row; }
        }
    }

    barrier();
    float* sm_v = reinterpret_cast<float*>(&sm_x[0][0][0]);
    int*   sm_i = reinterpret_cast<int*>(sm_v + 32);
    if (lid == 0u) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) { sm_v[m * 8 + wid] = bv[m]; sm_i[m * 8 + wid] = bi[m]; }
    }
    barrier();
    if (tid < 4u) {
        float best_v = sm_v[tid * 8 + 0];
        int   best_i = sm_i[tid * 8 + 0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float v = sm_v[tid * 8 + w];
            if (v > best_v) { best_v = v; best_i = sm_i[tid * 8 + w]; }
        }
        part_v[(u64)tid * 160ull + (u64)bid_x()] = best_v;
        part_i[(u64)tid * 160ull + (u64)bid_x()] = best_i;
    }
}

extern "C" __global__ void argmax_part160_m4(
    const float* __restrict__ part_v,  // [4, 160]
    const int*   __restrict__ part_i,  // [4, 160]
    int*         __restrict__ out_toks // [4]
) {
    u32 m = bid_x();
    u32 tid = tid_x();
    float v = (tid < 160u) ? part_v[(u64)m * 160ull + (u64)tid] : -1e30f;
    int   i = (tid < 160u) ? part_i[(u64)m * 160ull + (u64)tid] : 0;
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = v; si[tid] = i;
    barrier();
    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride && sv[tid + stride] > sv[tid]) {
            sv[tid] = sv[tid + stride];
            si[tid] = si[tid + stride];
        }
        barrier();
    }
    if (tid == 0u) out_toks[m] = si[0];
}

// ============================================================================
// Persistent K=2048 M=1 Fused LM Head + Argmax for MTP Drafter (160 WGs)
// ============================================================================
extern "C" __global__ void g3_lm_head_argmax_m1(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X,       // [1024] f16x2 (K=2048)
    float*       __restrict__ part_v,  // [160] f32
    int*         __restrict__ part_i,  // [160] i32
    int N
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;

    __shared__ u32x4 sm_x[8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    sm_x[q_l][g_l] = ((const u32x4*)X)[tid];
    barrier();

    float bv = -1e30f;
    int   bi = 0;
    u32 g = lid >> 1;
    const f16x2 bias = {(f16)-516.0f, (f16)-516.0f};

    for (int row = (int)(bid_x() * 8u + wid); row < N; row += 1280) {
        const u32x4* wr = W + (u64)row * 48ull;
        u32x4 lo = wr[lid];
        u64 hi = ((const u64*)(wr + 32))[lid];
        float sc = (float)S[(u64)row * 16ull + g];
        u32 lw[4] = {lo.x, lo.y, lo.z, lo.w};
        u32 hw[2] = {(u32)hi, (u32)(hi >> 32)};
        float acc = 0.0f;
        #pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            u32 gl = lw[w];
            u32 gh = (w & 1) ? (hw[w >> 1] >> 8) : hw[w >> 1];
            u32x4 xv0 = sm_x[w * 2 + 0][lid];
            u32x4 xv1 = sm_x[w * 2 + 1][lid];
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl << 1)  & 0x00060006u) | ((gh << 3) & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv0.x), acc, false);
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 1)  & 0x00060006u) | ((gh << 2) & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv0.y), acc, false);
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 3)  & 0x00060006u) | ((gh << 1) & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv0.z), acc, false);
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 5)  & 0x00060006u) | ( gh       & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv0.w), acc, false);
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 7)  & 0x00060006u) | ((gh >> 1) & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv1.x), acc, false);
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 9)  & 0x00060006u) | ((gh >> 2) & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv1.y), acc, false);
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 11) & 0x00060006u) | ((gh >> 3) & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv1.z), acc, false);
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, 0x60016001u | ((gl >> 13) & 0x00060006u) | ((gh >> 4) & 0x00080008u)) + bias, __builtin_bit_cast(f16x2, xv1.w), acc, false);
        }
        float s = wave32_sum(acc * sc);
        if (lid == 0u && s > bv) { bv = s; bi = row; }
    }

    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    if (lid == 0u) { sm_v[wid] = bv; sm_i[wid] = bi; }
    barrier();
    if (tid == 0u) {
        float best_v = sm_v[0]; int best_i = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > best_v) { best_v = sm_v[w]; best_i = sm_i[w]; }
        }
        part_v[bid_x()] = best_v;
        part_i[bid_x()] = best_i;
    }
}

extern "C" __global__ void g4_lm_head_argmax_m1(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X,       // [1024] f16x2 (K=2048)
    float*       __restrict__ part_v,  // [160] f32
    int*         __restrict__ part_i,  // [160] i32
    int N
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;

    __shared__ u32x4 sm_x[8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    sm_x[q_l][g_l] = ((const u32x4*)X)[tid];
    barrier();

    float bv = -1e30f;
    int   bi = 0;
    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};

    for (int row = (int)(bid_x() * 8u + wid); row < N; row += 1280) {
        const u32x4* wr = W + (u64)row * 64ull;
        float sc = (float)S[(u64)row * 32ull + (u64)lid];
        u32x4 v0 = wr[lid * 2u + 0u];
        u32x4 v1 = wr[lid * 2u + 1u];
        u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 u = words[i];
            u32x4 xv = sm_x[i][lid];
            f16x2 w0 = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
            f16x2 w1 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
            f16x2 w2 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
            f16x2 w3 = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
            p = __builtin_amdgcn_fdot2(w0, __builtin_bit_cast(f16x2, xv.x), p, false);
            p = __builtin_amdgcn_fdot2(w1, __builtin_bit_cast(f16x2, xv.y), p, false);
            p = __builtin_amdgcn_fdot2(w2, __builtin_bit_cast(f16x2, xv.z), p, false);
            p = __builtin_amdgcn_fdot2(w3, __builtin_bit_cast(f16x2, xv.w), p, false);
        }
        float s = wave32_sum(p * sc);
        if (lid == 0u && s > bv) { bv = s; bi = row; }
    }

    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    if (lid == 0u) { sm_v[wid] = bv; sm_i[wid] = bi; }
    barrier();
    if (tid == 0u) {
        float best_v = sm_v[0]; int best_i = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > best_v) { best_v = sm_v[w]; best_i = sm_i[w]; }
        }
        part_v[bid_x()] = best_v;
        part_i[bid_x()] = best_i;
    }
}

extern "C" __global__ void argmax_part160_m1(
    const float* __restrict__ part_v,  // [160]
    const int*   __restrict__ part_i,  // [160]
    int*         __restrict__ out_tok  // [1]
) {
    u32 tid = tid_x();
    float v = (tid < 160u) ? part_v[tid] : -1e30f;
    int   i = (tid < 160u) ? part_i[tid] : 0;
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = v; si[tid] = i;
    barrier();
    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride && sv[tid + stride] > sv[tid]) {
            sv[tid] = sv[tid + stride];
            si[tid] = si[tid + stride];
        }
        barrier();
    }
    if (tid == 0u) out_tok[0] = si[0];
}

// ============================================================================
// On-GPU G4 -> G3 Repacker for MoE Down (K=512, ng3=4, moe_dn_g3_dedup_m4 layout)
// 1 thread per (row, g3) where g3 in 0..3 -> 64 rows per 256-thread WG
// grid = ((N + 63) / 64, 1, 1), block = (256, 1, 1)
// ============================================================================
extern "C" __global__ void repack_g4_to_g3_moe_dn(
    const u32x4* __restrict__ W4,   // [N, 16] u32x4 (K=512 -> 8 groups * 2 u32x4)
    const f16*   __restrict__ S4,   // [N, 8] f16
    u32x4*       __restrict__ W3,   // [N, 12] u32x4 (4 groups * 3 u32x4)
    f16*         __restrict__ S3,   // [N, 4] f16
    int N
) {
    u32 tid = tid_x();
    int row = (int)(bid_x() * 64u + (tid >> 2));
    int g3  = (int)(tid & 3u);
    if (row >= N) return;

    const u32x4* wr4 = W4 + (u64)row * 16ull;
    const f16*   sr4 = S4 + (u64)row * 8ull;

    float vals[128];
    float amax = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int g4 = g3 * 2 + h;
        float sc = (float)sr4[g4];
        u32x4 v0 = wr4[g4 * 2 + 0];
        u32x4 v1 = wr4[g4 * 2 + 1];
        u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 u = words[i];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int q4 = (int)((u >> (n * 4)) & 0xFu) - 8;
                float fv = (float)q4 * sc;
                vals[h * 64 + i * 8 + n] = fv;
                float af = fv < 0.0f ? -fv : fv;
                if (af > amax) amax = af;
            }
        }
    }

    float sc3 = amax * (1.0f / 3.5f);
    if (sc3 < 1e-8f) sc3 = 1e-8f;
    f16 sc3_h = (f16)sc3;
    float inv_sc = 1.0f / (float)sc3_h;
    S3[(u64)row * 4ull + (u64)g3] = sc3_h;

    u32 lw_a[8];
    u32 hw_a[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        u32 lw = 0u;
        u32 hw16 = 0u;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int base = (w * 8 + p) * 2;
            float x0 = vals[base + 0] * inv_sc + 4.0f;
            float x1 = vals[base + 1] * inv_sc + 4.0f;
            int q0 = (int)(x0 < 0.0f ? 0.0f : (x0 > 7.0f ? 7.0f : x0));
            int q1 = (int)(x1 < 0.0f ? 0.0f : (x1 > 7.0f ? 7.0f : x1));
            if (q0 > 7) q0 = 7;
            if (q1 > 7) q1 = 7;
            lw |= ((u32)(q0 & 3) << (p * 4)) | ((u32)(q1 & 3) << (p * 4 + 2));
            hw16 |= ((u32)((q0 >> 2) & 1) << (p * 2)) | ((u32)((q1 >> 2) & 1) << (p * 2 + 1));
        }
        lw_a[w] = lw;
        hw_a[w >> 1] |= (hw16 << ((w & 1) * 16));
    }

    u32x4* dst = W3 + (u64)bid_x() * 768ull;
    dst[0u   + tid] = {lw_a[0], lw_a[1], lw_a[2], lw_a[3]};
    dst[256u + tid] = {lw_a[4], lw_a[5], lw_a[6], lw_a[7]};
    dst[512u + tid] = {hw_a[0], hw_a[1], hw_a[2], hw_a[3]};
}

// ============================================================================
// Persistent K=4096 G4 GEMV M=4 (80 WGs = 2 WGs/CU, 32 KB sm_x loaded ONCE!)
// Targets all 30 GDN out_proj + 10 QSA o_proj (N=2048, K=4096 -> 40 layers!)
// ============================================================================
extern "C" __global__ void g4_persistent_k4096_m4(
    const u32x4* __restrict__ W,
    const f16*   __restrict__ S,
    const f16x2* __restrict__ X, // [4, 2048] f16x2 (K=4096)
    float*       __restrict__ Y, // [4, N]
    int N
) {
    u32 tid = tid_x();
    u32 wid = tid >> 5;
    u32 lid = tid & 31u;

    __shared__ u32x4 sm_x[4][2][8][32];
    u32 g_l = tid >> 3;
    u32 q_l = tid & 7u;
    const u32x4* Xv = (const u32x4*)X;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        sm_x[m][0][q_l][g_l] = Xv[(u64)m * 512ull + (u64)g_l * 8ull + (u64)q_l];
        sm_x[m][1][q_l][g_l] = Xv[(u64)m * 512ull + (u64)(g_l + 32u) * 8ull + (u64)q_l];
    }
    barrier();

    const f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    for (int row = (int)(bid_x() * 8u + wid); row < N; row += 640) {
        const u32x4* wr = W + (u64)row * 128ull;
        const f16*   sr = S + (u64)row * 64ull;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            u32 g = (u32)h * 32u + lid;
            float sc = (float)sr[g];
            u32x4 v0 = wr[g * 2u + 0u];
            u32x4 v1 = wr[g * 2u + 1u];
            u32 words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            f16x2 wh[32];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                u32 u = words[i];
                wh[i*4+0] = __builtin_bit_cast(f16x2, 0x64006400u | (u & 0xFu) | ((u & 0xF0u) << 12)) + bias;
                wh[i*4+1] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) + bias;
                wh[i*4+2] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 16) & 0xFu) | ((u & 0xF00000u) >> 4)) + bias;
                wh[i*4+3] = __builtin_bit_cast(f16x2, 0x64006400u | ((u >> 24) & 0xFu) | ((u & 0xF0000000u) >> 12)) + bias;
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                float p = 0.0f;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    u32x4 xv = sm_x[m][h][q][lid];
                    int j = q * 4;
                    p = __builtin_amdgcn_fdot2(wh[j+0], __builtin_bit_cast(f16x2, xv.x), p, false);
                    p = __builtin_amdgcn_fdot2(wh[j+1], __builtin_bit_cast(f16x2, xv.y), p, false);
                    p = __builtin_amdgcn_fdot2(wh[j+2], __builtin_bit_cast(f16x2, xv.z), p, false);
                    p = __builtin_amdgcn_fdot2(wh[j+3], __builtin_bit_cast(f16x2, xv.w), p, false);
                }
                acc[m] += p * sc;
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float s = wave32_sum(acc[m]);
            if (lid == 0u) Y[(u64)m * (u64)N + (u64)row] = s;
        }
    }
}
