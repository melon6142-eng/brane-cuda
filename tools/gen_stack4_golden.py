#!/usr/bin/env python3
"""Layer 0->1(PLE)->2->3(QSA)->final mixer 3-token golden generator (CPU-only).

Reads the checkpoint directly (no vllm import), replicates the nvidia/model.py
decoder loop: deferred mlp_out + PLE materialization + QSA + final mixer.

Outputs /tmp/qwen4_stack4_golden.bin (JSON header + raw F32/I32 bytes).
"""
import json, struct, sys, math
import torch
import torch.nn.functional as F
from pathlib import Path

MODEL = Path("/home/tt/models/Qwen4-35B-A3B-NVFP4")
TOKENS = [9707, 11, 995]
EOS = 248044
HC = 4
HIDDEN = 2048
H2 = 4 * HIDDEN

_INDEX_CACHE = None
def get_index():
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        _INDEX_CACHE = json.loads((MODEL / "model.safetensors.index.json").read_text())
    return _INDEX_CACHE

def read_tensor(key):
    idx = get_index()
    shard = MODEL / idx["weight_map"][key]
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        spec = h[key]
        dtype = spec["dtype"]
        shape = spec["shape"]
        off0, off1 = spec["data_offsets"]
        f.seek(8 + n + off0)
        raw = f.read(off1 - off0)
    if dtype == "BF16":
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).float()
    elif dtype == "F32":
        t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape).clone()
    elif dtype == "U8":
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).clone()
    elif dtype == "F8_E4M3":
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).clone()
    elif dtype == "I64":
        t = torch.frombuffer(bytearray(raw), dtype=torch.int64).reshape(shape).clone()
    else:
        raise ValueError(f"unsupported dtype {dtype} for {key}")
    return t

def read_f32_scalar(key):
    return float(read_tensor(key).reshape(-1)[0])

def silu(x):
    return x * torch.sigmoid(x)

def grouped_gemma_rmsnorm(h_flat, w_flat, eps):
    out = torch.zeros_like(h_flat)
    for s in range(HC):
        stream = h_flat.view(HC, HIDDEN)[s]
        var = (stream * stream).mean()
        out.view(HC, HIDDEN)[s] = stream * torch.rsqrt(var + eps) * (1.0 + w_flat.view(HC, HIDDEN)[s])
    return out

def hc_combine(residual, block_output, injection, hc=4, hidden=2048):
    out = residual.view(hc, hidden).clone()
    if injection is not None:
        inj = 2.0 * torch.sigmoid(torch.tensor(injection, dtype=torch.float32) / hc)
        for s in range(hc):
            out[s] = out[s] + block_output * inj[s]
    else:
        for s in range(hc):
            out[s] = out[s] + block_output
    return out.reshape(-1)

def hc_gate_mix(xn, gate, hc=4, hidden=2048):
    out = torch.zeros(hidden)
    for s in range(hc):
        out = out + torch.sigmoid(gate.view(hc, -1)[s]) * xn.view(hc, -1)[s]
    out /= hc
    return out

def hc_silu(x, hc=4):
    return silu(x / hc)

def attn_hc_mix(h0, norm, w_down, w_inject, w_up, eps):
    xn = grouped_gemma_rmsnorm(h0, norm, eps)
    down = xn @ w_down.t()
    lowrank = hc_silu(down)
    injection = xn @ w_inject.t()
    gate = lowrank @ w_up.t()
    block_input = hc_gate_mix(xn, gate)
    return block_input, xn, injection

def mlp_hc_combine_and_mix(h_prev, block_output, injection, norm, w_down, w_inject, w_up, eps):
    combined = hc_combine(h_prev, block_output, injection)
    xn = grouped_gemma_rmsnorm(combined, norm, eps)
    down = xn @ w_down.t()
    lowrank = hc_silu(down)
    injection_new = xn @ w_inject.t()
    gate = lowrank @ w_up.t()
    block_input = hc_gate_mix(xn, gate)
    return combined, block_input, injection_new

def final_mixer_combine_and_mix(h_prev, block_output, injection, norm, w_down, w_up, eps):
    combined = hc_combine(h_prev, block_output, injection)
    xn = grouped_gemma_rmsnorm(combined, norm, eps)
    down = xn @ w_down.t()
    lowrank = hc_silu(down)
    gate = lowrank @ w_up.t()
    block_input = hc_gate_mix(xn, gate)
    return combined, block_input

def apply_conv1d(x_in, weight, conv_state, eps=1e-6):
    """causal depthwise conv1d (kernel=4) + SiLU."""
    state0, state1, state2 = conv_state[:, 0], conv_state[:, 1], conv_state[:, 2]
    acc = state0 * weight[:, 0] + state1 * weight[:, 1] + state2 * weight[:, 2]
    acc = acc + x_in * weight[:, 3]
    out = silu(acc)
    new_state = torch.stack([state1, state2, x_in], dim=1)
    return out, new_state

def gdn_step(x, W_qkv, W_z, W_a, W_b, A_log, dt_bias, conv_w, norm_w, out_proj_w,
             conv_state, temporal_state, eps):
    mixed_qkvz = x @ W_qkv.t()
    z_flat = x @ W_z.t()
    a_vec = x @ W_a.t()
    b_vec = x @ W_b.t()
    conv_w_2d = conv_w.view(8192, 4)
    conv_out, new_conv_state = apply_conv1d(mixed_qkvz, conv_w_2d, conv_state)
    q_full = conv_out[0:2048].view(16, 128)
    k_full = conv_out[2048:4096].view(16, 128)
    v_full = conv_out[4096:8192].view(32, 128)
    z_view = z_flat.view(32, 128)
    new_temporal_state = temporal_state.clone()
    core_attn_out = torch.zeros(32, 128)
    scale_qk = 128.0 ** -0.5
    for h in range(32):
        i_h = h // 2
        q = q_full[i_h]; k = k_full[i_h]; v = v_full[h]
        a_val = a_vec[h]; b_val = b_vec[h]
        A_log_val = A_log[h]; dt_bias_val = dt_bias[h]
        x_ = a_val + dt_bias_val
        softplus_x = torch.where(x_ <= 20.0, torch.log1p(torch.exp(x_)), x_)
        g_val = -torch.exp(A_log_val) * softplus_x
        beta_val = torch.sigmoid(b_val)
        q = q / torch.sqrt((q * q).sum() + 1e-6)
        k = k / torch.sqrt((k * k).sum() + 1e-6)
        q = q * scale_qk
        b_h = new_temporal_state[h].clone()
        b_h *= torch.exp(g_val)
        b_v_new = v - (b_h * k[None, :]).sum(dim=1)
        b_v_new = b_v_new * beta_val
        b_h = b_h + b_v_new[:, None] * k[None, :]
        o = (b_h * q[None, :]).sum(dim=1)
        core_attn_out[h] = o
        new_temporal_state[h] = b_h
    core_attn_out = core_attn_out.reshape(-1)
    out = torch.zeros_like(core_attn_out)
    for s in range(32):
        stream = core_attn_out.view(32, 128)[s]
        z_s = z_view.view(32, 128)[s]
        var = (stream * stream).mean()
        normed = stream * torch.rsqrt(var + eps)
        out.view(32, 128)[s] = normed * norm_w * torch.sigmoid(z_s)
    out_proj_out = out @ out_proj_w.t()
    return out_proj_out, new_conv_state, new_temporal_state

def build_cos_sin_cache(max_pos, rotary_dim, theta=10000000.0):
    half = rotary_dim // 2
    t = torch.arange(half, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (t / half))
    pos = torch.arange(max_pos, dtype=torch.float32)
    angles = torch.einsum("p,j->pj", pos, inv_freq)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return torch.cat([cos, sin], dim=-1)

def rope_neox(x, position, cos_sin_cache, rotary_dim=64):
    half = rotary_dim // 2
    cos = cos_sin_cache[position, :half]
    sin = cos_sin_cache[position, half:]
    x_rot1 = x[:half]; x_rot2 = x[half:rotary_dim]
    o1 = x_rot1 * cos - x_rot2 * sin
    o2 = x_rot2 * cos + x_rot1 * sin
    out = x.clone()
    out[:half] = o1
    out[half:rotary_dim] = o2
    return out

def gemma_rmsnorm_head(x, w, eps):
    var = (x * x).mean()
    return x * torch.rsqrt(var + eps) * (1.0 + w)

def qsa_step(x, W, cos_sin_cache, position, kv_cache_k, kv_cache_v):
    q_flat = x @ W["q_proj"].t()
    k_raw = x @ W["k_proj"].t()
    v_raw = x @ W["v_proj"].t()
    q_full = torch.zeros(16, 256)
    gate_full = torch.zeros(16, 256)
    for h in range(16):
        q_full[h] = q_flat[h * 512:h * 512 + 256]
        gate_full[h] = q_flat[h * 512 + 256:h * 512 + 512]
    q_after = torch.zeros_like(q_full)
    for h in range(16):
        q_h = gemma_rmsnorm_head(q_full[h], W["q_norm"], 1e-6)
        q_after[h] = rope_neox(q_h, position, cos_sin_cache, 64)
    k_raw = k_raw.view(2, 256)
    k_after = torch.zeros_like(k_raw)
    for h in range(2):
        k_h = gemma_rmsnorm_head(k_raw[h], W["k_norm"], 1e-6)
        k_after[h] = rope_neox(k_h, position, cos_sin_cache, 64)
    kv_cache_k.append(k_after.clone())
    kv_cache_v.append(v_raw.view(2, 256).clone())
    seq_len = len(kv_cache_k)
    k_all = torch.stack(kv_cache_k, dim=0)
    v_all = torch.stack(kv_cache_v, dim=0)
    attn_out_heads = torch.zeros(16, 256)
    for h in range(16):
        kv_head = h // 8
        k_h_slice = k_all[:, kv_head, :]
        scores = (k_h_slice @ q_after[h]) * (256 ** -0.5)
        attn = torch.softmax(scores, dim=0)
        v_h_slice = v_all[:, kv_head, :]
        attn_out_heads[h] = attn @ v_h_slice
    out_gated = attn_out_heads * torch.sigmoid(gate_full)
    attn_out = out_gated.reshape(-1) @ W["o_proj"].t()
    return attn_out

def apply_ple_conv(x_in, weight, conv_state, state_len=9, dilation=3, kernel_size=4):
    C = x_in.shape[0]
    acc = torch.zeros(C)
    for k in range(kernel_size):
        h = dilation * k
        from_state = h <= state_len - 1
        if from_state:
            tap = conv_state[:, h]
        else:
            tap = x_in
        acc = acc + weight[:, k] * tap
    out = silu(acc)
    new_state = torch.zeros(C, state_len)
    for i in range(state_len - 1):
        new_state[:, i] = conv_state[:, i + 1]
    new_state[:, state_len - 1] = x_in
    return out, new_state

# fp8 / nvfp4 helpers
def fp8_decode_matrix(t):
    vals_i = t.view(torch.uint8).to(torch.int64)
    sign = torch.where((vals_i & 0x80) != 0, -1.0, 1.0)
    exp = (vals_i & 0x78) >> 3
    mant = (vals_i & 0x07).float()
    is_sub = (exp == 0)
    is_nan = (exp == 0x0F) & (mant == 7)
    normal = (1.0 + mant / 8.0) * torch.pow(torch.tensor(2.0), (exp.float() - 7.0))
    sub = (mant / 8.0) * (2.0 ** -6)
    out = torch.where(is_sub, sub, normal)
    out = torch.where(is_nan, torch.full_like(out, float("nan")), out)
    return sign * out

def fp8_e4m3_to_float(b):
    vals_i = b.to(torch.int64)
    sign = torch.where((vals_i & 0x80) != 0, -1.0, 1.0)
    exp = (vals_i & 0x78) >> 3
    mant = (vals_i & 0x07).float()
    is_sub = (exp == 0)
    is_nan = (exp == 0x0F) & (mant == 7)
    normal = (1.0 + mant / 8.0) * torch.pow(torch.tensor(2.0), (exp.float() - 7.0))
    sub = (mant / 8.0) * (2.0 ** -6)
    out = torch.where(is_sub, sub, normal)
    out = torch.where(is_nan, torch.full_like(out, float("nan")), out)
    return sign * out

def e2m1_decode_matrix(w_packed):
    vals = w_packed.view(torch.uint8).to(torch.int64)
    lo, hi = vals & 0x0F, (vals >> 4) & 0x0F
    both = torch.stack([lo, hi], dim=2).flatten(1)
    sign = (both & 0x08) != 0
    mag = (both & 0x07).long()
    tab = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    out = tab[mag] * torch.where(sign, -1.0, 1.0)
    return out

def dequant_nvfp4(w_packed, block_scales, global_scale):
    N, p = w_packed.shape
    K = p * 2
    out = e2m1_decode_matrix(w_packed)
    for b in range(K // 16):
        out[:, b*16:(b+1)*16] *= block_scales[:, b:(b+1)] * global_scale
    return out

def load_expert_weights(e, layer_idx):
    idx = get_index()
    def r(key):
        fname = idx["weight_map"][key]
        shard = MODEL / fname
        with open(shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            spec = h[key]
            dtype = spec["dtype"]
            shape = spec["shape"]
            off0, off1 = spec["data_offsets"]
            f.seek(8 + n + off0)
            raw = f.read(off1 - off0)
        if dtype == "U8":
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).clone()
        elif dtype == "F8_E4M3":
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).clone()
        elif dtype == "F32":
            return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape).clone()
        raise ValueError(dtype)
    base = "model.language_model.layers.%d.mlp.experts.%d." % (layer_idx, e)
    return (
        r(base + "gate_proj.weight"), r(base + "gate_proj.weight_scale"), r(base + "gate_proj.weight_scale_2"),
        r(base + "up_proj.weight"), r(base + "up_proj.weight_scale"), r(base + "up_proj.weight_scale_2"),
        r(base + "down_proj.weight"), r(base + "down_proj.weight_scale"), r(base + "down_proj.weight_scale_2"),
    )

# PLE helpers
def compute_ple_ids(token_id, prev_tokens, multipliers, sizes, offsets, eos):
    """16 ngram ids for the current token. prev_tokens = [ctx0, ctx1] (oldest, current-1)."""
    m0, m1, m2 = int(multipliers[0]), int(multipliers[1]), int(multipliers[2])
    ids = []
    for h in range(16):
        order = h // 8 + 2
        term = token_id * m0
        cand1 = prev_tokens[1] if len(prev_tokens) > 1 else eos
        term = term ^ (cand1 * m1) if order > 1 else term
        crossed = (cand1 == eos)
        cand2 = prev_tokens[0] if len(prev_tokens) > 0 else eos
        if crossed:
            cand2 = eos
        if order > 2:
            term = term ^ (cand2 * m2)
        size = int(sizes[h])
        offset = int(offsets[h])
        rem = term % size
        if rem < 0:
            rem += size
        ids.append(rem + offset)
    return torch.tensor(ids, dtype=torch.int64)

def read_ple_row(shard_idx, row_in_shard):
    idx = get_index()
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight" % shard_idx
    fname = idx["weight_map"][key]
    shard = MODEL / fname
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        spec = h[key]
        off0, off1 = spec["data_offsets"]
        row_off = off0 + row_in_shard * 128
        f.seek(8 + n + row_off)
        raw = f.read(128)
    return raw

def get_ple_embed(ids, multipliers, sizes, offsets, weight_scale, shard_size):
    """Fetch the 16 rows ON-DEMAND and dequantize (no full 20.52GB table)."""
    out = torch.zeros(2048)
    for h in range(16):
        gid = ids[h].item()
        gid_shard = gid // shard_size
        gid_row = gid % shard_size
        raw = read_ple_row(gid_shard, gid_row)
        row = torch.tensor([fp8_e4m3_to_float(torch.tensor(b, dtype=torch.int64)) for b in raw], dtype=torch.float32)
        out[h * 128:(h + 1) * 128] = row * weight_scale
    return out

def ple_forward(hidden_states, ngram_context_prev, multipliers, sizes, offsets,
                conv_state_in, weight_scale, key_proj_w, value_proj_w,
                norm_key_w, norm_query_w, norm_conv_w, conv_weights,
                token_id, eps, shard_size):
    ids = compute_ple_ids(token_id, ngram_context_prev, multipliers, sizes, offsets, EOS)
    ple_embed = get_ple_embed(ids, multipliers, sizes, offsets, weight_scale, shard_size)
    key = ple_embed @ key_proj_w.t()
    value = ple_embed @ value_proj_w.t()
    out_gated = torch.zeros(H2)
    out_normed = torch.zeros(H2)
    for s in range(4):
        k_s = key.view(4, 2048)[s]
        q_s = hidden_states.view(4, 2048)[s]
        nk_s = norm_key_w.view(4, 2048)[s]
        nq_s = norm_query_w.view(4, 2048)[s]
        ncw_s = norm_conv_w.view(4, 2048)[s]
        k_n = k_s * torch.rsqrt((k_s * k_s).mean() + eps) * (1.0 + nk_s)
        q_n = q_s * torch.rsqrt((q_s * q_s).mean() + eps) * (1.0 + nq_s)
        dot = (k_n * q_n).sum()
        d = dot / (2048 ** 0.5)
        sign = 1.0 if d >= 0 else -1.0
        magnitude = math.sqrt(max(abs(d.item() if hasattr(d, 'item') else d), 1e-6))
        g = torch.sigmoid(torch.tensor(sign * magnitude, dtype=torch.float32)).item()
        gated_s = g * value
        out_gated.view(4, 2048)[s] = gated_s
        var = (gated_s * gated_s).mean()
        out_normed.view(4, 2048)[s] = gated_s * torch.rsqrt(var + eps) * (1.0 + ncw_s)
    conv_output, new_conv_state = apply_ple_conv(out_normed, conv_weights.view(H2, 4), conv_state_in)
    ple_out = hidden_states + out_gated + conv_output
    return {
        "ngram_ids": ids,
        "ple_embed": ple_embed,
        "gated": out_gated,
        "conv_input": out_normed,
        "conv_output": conv_output,
        "new_conv_state": new_conv_state,
        "ple_out": ple_out,
    }

def mlp_forward(input_states, gate_w, se_gatew, se_gate, se_up, se_down, layer_idx):
    """router + top8 + shared"""
    router_logits = input_states @ gate_w.t()
    probs = torch.softmax(router_logits, dim=-1)
    top8_probs, top8_ids = torch.topk(probs, 8)
    top8_weights = top8_probs / top8_probs.sum()
    experts_out = torch.zeros_like(input_states)
    for i in range(8):
        e_id = top8_ids[i].item()
        pk_g, sc_g, ts_g, pk_u, sc_u, ts_u, pk_d, sc_d, ts_d = load_expert_weights(e_id, layer_idx)
        gate_scale = fp8_decode_matrix(sc_g)
        up_scale = fp8_decode_matrix(sc_u)
        down_scale = fp8_decode_matrix(sc_d)
        gate_mat = dequant_nvfp4(pk_g, gate_scale, float(ts_g.reshape(-1)[0]))
        up_mat = dequant_nvfp4(pk_u, up_scale, float(ts_u.reshape(-1)[0]))
        down_mat = dequant_nvfp4(pk_d, down_scale, float(ts_d.reshape(-1)[0]))
        g = input_states @ gate_mat.t()
        u = input_states @ up_mat.t()
        mid = silu(g) * u
        out = mid @ down_mat.t()
        experts_out = experts_out + top8_weights[i] * out
    se_g = input_states @ se_gate.t()
    se_u = input_states @ se_up.t()
    se_mid = silu(se_g) * se_u
    se_out = se_mid @ se_down.t()
    se_gate_out = se_gatew @ input_states
    se_sig = torch.sigmoid(se_gate_out.reshape(-1).squeeze())
    shared_out = se_sig * se_out
    return experts_out + shared_out, top8_ids.tolist(), top8_weights.tolist()

def write_golden_bin(path, sections):
    raw = b""
    header = {}
    for key, dtype, tensor in sections:
        t = tensor.detach().cpu().contiguous()
        if dtype == "F32":
            arr = t.float().numpy().astype("float32")
        elif dtype == "I32":
            arr = t.long().numpy().astype("int32")
        else:
            raise ValueError(dtype)
        d = arr.tobytes()
        header[key] = {
            "dtype": dtype,
            "shape": list(t.shape),
            "data_offsets": [len(raw), len(raw) + len(d)],
        }
        raw += d
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(raw)

def main():
    print("Loading embeddings + checkpoint...", file=sys.stderr)
    embed = read_tensor("model.language_model.embed_tokens.weight")

    W = {}
    for i in [0, 1, 2, 3]:
        L = "model.language_model.layers.%d." % i
        W[i] = {
            "attn_norm": read_tensor(L + "attn_hyper_connection.hc_norm.weight"),
            "attn_w_down": read_tensor(L + "attn_hyper_connection.input_mix_weight_down.weight"),
            "attn_w_inject": read_tensor(L + "attn_hyper_connection.block_inject_weight.weight"),
            "attn_w_up": read_tensor(L + "attn_hyper_connection.input_mix_weight_up.weight"),
            "mlp_norm": read_tensor(L + "mlp_hyper_connection.hc_norm.weight"),
            "mlp_w_down": read_tensor(L + "mlp_hyper_connection.input_mix_weight_down.weight"),
            "mlp_w_inject": read_tensor(L + "mlp_hyper_connection.block_inject_weight.weight"),
            "mlp_w_up": read_tensor(L + "mlp_hyper_connection.input_mix_weight_up.weight"),
            "gate_w": read_tensor(L + "mlp.gate.weight"),
            "se_gate": read_tensor(L + "mlp.shared_expert.gate_proj.weight"),
            "se_up": read_tensor(L + "mlp.shared_expert.up_proj.weight"),
            "se_down": read_tensor(L + "mlp.shared_expert.down_proj.weight"),
            "se_gatew": read_tensor(L + "mlp.shared_expert_gate.weight"),
        }
    GDN = {}
    for i in [0, 1, 2]:
        L = "model.language_model.layers.%d.linear_attn." % i
        GDN[i] = {
            "qkv_w": read_tensor(L + "in_proj_qkv.weight"),
            "z_w": read_tensor(L + "in_proj_z.weight"),
            "a_w": read_tensor(L + "in_proj_a.weight"),
            "b_w": read_tensor(L + "in_proj_b.weight"),
            "A_log": read_tensor(L + "A_log"),
            "dt_bias": read_tensor(L + "dt_bias"),
            "conv1d_w": read_tensor(L + "conv1d.weight"),
            "norm_w": read_tensor(L + "norm.weight"),
            "out_proj_w": read_tensor(L + "out_proj.weight"),
        }
    L3 = "model.language_model.layers.3.self_attn."
    QSA = {
        "q_proj": read_tensor(L3 + "q_proj.weight"),
        "k_proj": read_tensor(L3 + "k_proj.weight"),
        "v_proj": read_tensor(L3 + "v_proj.weight"),
        "q_norm": read_tensor(L3 + "q_norm.weight"),
        "k_norm": read_tensor(L3 + "k_norm.weight"),
        "o_proj": read_tensor(L3 + "o_proj.weight"),
    }
    # PLE
    L1p = "model.language_model.layers.1.ple."
    PLE_norm_key_w = read_tensor(L1p + "norm_key.weight")
    PLE_norm_query_w = read_tensor(L1p + "norm_query.weight")
    PLE_norm_conv_w = read_tensor(L1p + "norm_conv.weight")
    PLE_conv_w = read_tensor(L1p + "conv1d.weight")
    PLE_key_w = read_tensor(L1p + "key_proj.weight")
    PLE_value_w = read_tensor(L1p + "value_proj.weight")
    PLE_multipliers = read_tensor(L1p + "ple_embedding.layer_multipliers")
    PLE_sizes = read_tensor(L1p + "ple_embedding.ngram_heads_vocab_sizes")
    PLE_offsets = read_tensor(L1p + "ple_embedding.ngram_heads_offsets")
    PLE_weight_scale = read_f32_scalar(L1p + "ple_embedding.ngram_embedding.weight_scale")
    raw_sum = int(PLE_sizes.sum().item())
    org_vocab_size = math.ceil(raw_sum / 512) * 512
    shard_size = (org_vocab_size + 128 - 1) // 128

    # final mixer
    final_norm = read_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")
    final_w_down = read_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
    final_w_up = read_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")

    print("  org_vocab_size (padded):", org_vocab_size, "shard_size:", shard_size, file=sys.stderr)
    print("  PLE key shape:", PLE_key_w.shape, "value shape:", PLE_value_w.shape, file=sys.stderr)
    print("  final_norm", final_norm.shape, "final_w_down", final_w_down.shape, "final_w_up", final_w_up.shape, file=sys.stderr)

    # LCG hidden states? No — use real embed
    embed_tokens = {}
    for token in TOKENS:
        embed_tokens[token] = embed[token].float()

    # KV cache / states per GDN layer + PLE state, QSA cache
    conv_states = {i: torch.zeros(8192, 3) for i in [0, 1, 2]}
    temporal_states = {i: torch.zeros(32, 128, 128) for i in [0, 1, 2]}
    ple_conv_state = torch.zeros(8192, 9)
    qsa_kv_k = []
    qsa_kv_v = []

    cos_sin = build_cos_sin_cache(100, 64)

    results = {}

    for step_idx, token in enumerate(TOKENS):
        tag = "t{}".format(step_idx)
        print("--- token", token, "(%d/3)" % (step_idx + 1), file=sys.stderr)
        h = embed_tokens[token].repeat(4).clone()

        # per-layer results
        layer_results = {}

        # --- Layer 0 (GDN) ---
        attn_block_in, attn_xn, attn_injection = attn_hc_mix(
            h, W[0]["attn_norm"], W[0]["attn_w_down"], W[0]["attn_w_inject"], W[0]["attn_w_up"], 1e-6)
        gdn_out, conv_states[0], temporal_states[0] = gdn_step(
            attn_block_in, GDN[0]["qkv_w"], GDN[0]["z_w"], GDN[0]["a_w"], GDN[0]["b_w"],
            GDN[0]["A_log"], GDN[0]["dt_bias"], GDN[0]["conv1d_w"], GDN[0]["norm_w"], GDN[0]["out_proj_w"],
            conv_states[0], temporal_states[0], 1e-6)
        combined_0, mlp_block_in_0, mlp_injection_0 = mlp_hc_combine_and_mix(
            h, gdn_out, attn_injection, W[0]["mlp_norm"], W[0]["mlp_w_down"], W[0]["mlp_w_inject"], W[0]["mlp_w_up"], 1e-6)
        moe_out_0, top8_ids_0, top8_weights_0 = mlp_forward(mlp_block_in_0, W[0]["gate_w"], W[0]["se_gatew"],
                                                             W[0]["se_gate"], W[0]["se_up"], W[0]["se_down"], 0)
        layer_results[0] = {
            "attn_block_in": attn_block_in, "gdn_out": gdn_out, "h_after": combined_0,
            "mlp_block_in": mlp_block_in_0, "mlp_out": moe_out_0, "attn_injection": attn_injection,
            "mlp_injection": mlp_injection_0, "top8_ids": top8_ids_0,
        }
        # h, prev_block_output, prev_injection
        h = combined_0
        prev_block_output = moe_out_0
        prev_injection = mlp_injection_0

        # --- Layer 1 (GDN + PLE) ---
        # ple needs input_ids / query_start_loc / ngram_context
        prev = [EOS, EOS] if step_idx == 0 else ([EOS, TOKENS[0]] if step_idx == 1 else [TOKENS[0], TOKENS[1]])
        # ple materializes pending combine
        h_mat = hc_combine(h, prev_block_output, prev_injection) if prev_block_output is not None else h
        prev_block_output = None
        prev_injection = None
        ple_out_state = ple_forward(h_mat, prev, PLE_multipliers, PLE_sizes, PLE_offsets,
                                    ple_conv_state, PLE_weight_scale, PLE_key_w, PLE_value_w,
                                    PLE_norm_key_w, PLE_norm_query_w, PLE_norm_conv_w, PLE_conv_w,
                                    token, 1e-6, shard_size)
        ple_conv_state = ple_out_state["new_conv_state"]
        h = ple_out_state["ple_out"]
        # attn_hc.mix (no pending combine)
        attn_block_in_1, attn_xn_1, attn_injection_1 = attn_hc_mix(
            h, W[1]["attn_norm"], W[1]["attn_w_down"], W[1]["attn_w_inject"], W[1]["attn_w_up"], 1e-6)
        gdn_out_1, conv_states[1], temporal_states[1] = gdn_step(
            attn_block_in_1, GDN[1]["qkv_w"], GDN[1]["z_w"], GDN[1]["a_w"], GDN[1]["b_w"],
            GDN[1]["A_log"], GDN[1]["dt_bias"], GDN[1]["conv1d_w"], GDN[1]["norm_w"], GDN[1]["out_proj_w"],
            conv_states[1], temporal_states[1], 1e-6)
        combined_1, mlp_block_in_1, mlp_injection_1 = mlp_hc_combine_and_mix(
            h, gdn_out_1, attn_injection_1, W[1]["mlp_norm"], W[1]["mlp_w_down"], W[1]["mlp_w_inject"], W[1]["mlp_w_up"], 1e-6)
        moe_out_1, top8_ids_1, top8_weights_1 = mlp_forward(mlp_block_in_1, W[1]["gate_w"], W[1]["se_gatew"],
                                                              W[1]["se_gate"], W[1]["se_up"], W[1]["se_down"], 1)
        layer_results[1] = {
            "attn_block_in": attn_block_in_1, "gdn_out": gdn_out_1, "h_after": combined_1,
            "mlp_block_in": mlp_block_in_1, "mlp_out": moe_out_1, "attn_injection": attn_injection_1,
            "mlp_injection": mlp_injection_1, "top8_ids": top8_ids_1, "ple_embed": ple_out_state["ple_embed"],
            "ple_gated": ple_out_state["gated"],
            "conv_input": ple_out_state["conv_input"],
            "conv_output": ple_out_state["conv_output"],
            "ple_out": ple_out_state["ple_out"],
            "conv_state": ple_conv_state,
        }
        h = combined_1
        prev_block_output = moe_out_1
        prev_injection = mlp_injection_1

        # --- Layer 2 (GDN) ---
        combined_2, attn_block_in_2, attn_injection_2 = mlp_hc_combine_and_mix(
            h, prev_block_output, prev_injection, W[2]["attn_norm"], W[2]["attn_w_down"], W[2]["attn_w_inject"], W[2]["attn_w_up"], 1e-6)
        gdn_out_2, conv_states[2], temporal_states[2] = gdn_step(
            attn_block_in_2, GDN[2]["qkv_w"], GDN[2]["z_w"], GDN[2]["a_w"], GDN[2]["b_w"],
            GDN[2]["A_log"], GDN[2]["dt_bias"], GDN[2]["conv1d_w"], GDN[2]["norm_w"], GDN[2]["out_proj_w"],
            conv_states[2], temporal_states[2], 1e-6)
        combined_2b, mlp_block_in_2, mlp_injection_2 = mlp_hc_combine_and_mix(
            combined_2, gdn_out_2, attn_injection_2, W[2]["mlp_norm"], W[2]["mlp_w_down"], W[2]["mlp_w_inject"], W[2]["mlp_w_up"], 1e-6)
        moe_out_2, top8_ids_2, top8_weights_2 = mlp_forward(mlp_block_in_2, W[2]["gate_w"], W[2]["se_gatew"],
                                                              W[2]["se_gate"], W[2]["se_up"], W[2]["se_down"], 2)
        layer_results[2] = {
            "attn_block_in": attn_block_in_2, "gdn_out": gdn_out_2, "h_after": combined_2b,
            "mlp_block_in": mlp_block_in_2, "mlp_out": moe_out_2, "attn_injection": attn_injection_2,
            "mlp_injection": mlp_injection_2, "top8_ids": top8_ids_2,
        }
        h = combined_2b
        prev_block_output = moe_out_2
        prev_injection = mlp_injection_2

        # --- Layer 3 (QSA) ---
        combined_3, attn_block_in_3, attn_injection_3 = mlp_hc_combine_and_mix(
            h, prev_block_output, prev_injection, W[3]["attn_norm"], W[3]["attn_w_down"], W[3]["attn_w_inject"], W[3]["attn_w_up"], 1e-6)
        attn_out_3 = qsa_step(attn_block_in_3, QSA, cos_sin, step_idx, qsa_kv_k, qsa_kv_v)
        combined_3b, mlp_block_in_3, mlp_injection_3 = mlp_hc_combine_and_mix(
            combined_3, attn_out_3, attn_injection_3, W[3]["mlp_norm"], W[3]["mlp_w_down"], W[3]["mlp_w_inject"], W[3]["mlp_w_up"], 1e-6)
        moe_out_3, top8_ids_3, top8_weights_3 = mlp_forward(mlp_block_in_3, W[3]["gate_w"], W[3]["se_gatew"],
                                                              W[3]["se_gate"], W[3]["se_up"], W[3]["se_down"], 3)
        layer_results[3] = {
            "attn_block_in": attn_block_in_3, "attn_out": attn_out_3, "h_after": combined_3b,
            "mlp_block_in": mlp_block_in_3, "mlp_out": moe_out_3, "attn_injection": attn_injection_3,
            "mlp_injection": mlp_injection_3, "top8_ids": top8_ids_3,
        }
        h = combined_3b
        # --- final mixer ---
        multi_hidden, sample_hidden_states = final_mixer_combine_and_mix(
            h, moe_out_3, mlp_injection_3, final_norm, final_w_down, final_w_up, 1e-6)

        layer_results["final"] = {
            "multi_hidden": multi_hidden, "sample_hidden_states": sample_hidden_states,
            "mlp_out": moe_out_3, "injection": mlp_injection_3,
        }

        results[tag] = layer_results
        print("  sample_hidden_states max: %.3f" % sample_hidden_states.abs().max(), file=sys.stderr)
        print("  top8 ids L0:", top8_ids_0, "L1:", top8_ids_1, "L2:", top8_ids_2, "L3:", top8_ids_3, file=sys.stderr)

    # write golden
    sections = []
    sections.append(("embed_t0", "F32", embed_tokens[TOKENS[0]]))
    sections.append(("embed_t1", "F32", embed_tokens[TOKENS[1]]))
    sections.append(("embed_t2", "F32", embed_tokens[TOKENS[2]]))
    for tag in ["t0", "t1", "t2"]:
        r = results[tag]
        for i in [0, 1, 2, 3]:
            li = f"layer{i}"
            sections.append((f"{li}_h_after_{tag}", "F32", r[i]["h_after"]))
            if i == 3:
                sections.append((f"{li}_attn_out_{tag}", "F32", r[i]["attn_out"]))
            else:
                sections.append((f"{li}_gdn_out_{tag}", "F32", r[i]["gdn_out"]))
            sections.append((f"{li}_attn_block_in_{tag}", "F32", r[i]["attn_block_in"]))
            sections.append((f"{li}_mlp_block_in_{tag}", "F32", r[i]["mlp_block_in"]))
            sections.append((f"{li}_mlp_out_{tag}", "F32", r[i]["mlp_out"]))
            sections.append((f"{li}_top8_ids_{tag}", "I32", torch.tensor(r[i]["top8_ids"])))
        for j, prefix in [(0, "layer0"), (1, "layer1"), (2, "layer2"), (3, "layer3")]:
            if "mlp_injection" in r[j]:
                sections.append((f"{prefix}_attn_injection_{tag}", "F32", torch.tensor(r[j]["attn_injection"], dtype=torch.float32)))
                sections.append((f"{prefix}_mlp_injection_{tag}", "F32", torch.tensor(r[j]["mlp_injection"], dtype=torch.float32)))
        sections.append((f"layer1_ple_embed_{tag}", "F32", r[1]["ple_embed"]))
        sections.append((f"layer1_ple_gated_{tag}", "F32", r[1]["ple_gated"]))
        sections.append((f"layer1_conv_input_{tag}", "F32", r[1]["conv_input"]))
        sections.append((f"layer1_conv_output_{tag}", "F32", r[1]["conv_output"]))
        sections.append((f"layer1_ple_out_{tag}", "F32", r[1]["ple_out"]))
        sections.append((f"sample_hidden_states_{tag}", "F32", r["final"]["sample_hidden_states"]))
        sections.append((f"multi_hidden_{tag}", "F32", r["final"]["multi_hidden"]))
        sections.append((f"final_injection_{tag}", "F32", torch.tensor(r["final"]["injection"], dtype=torch.float32)))

    golden_path = "/tmp/qwen4_stack4_golden.bin"
    write_golden_bin(golden_path, sections)
    print("golden written:", golden_path, file=sys.stderr)

if __name__ == "__main__":
    main()
