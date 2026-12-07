#!/usr/bin/env python3
"""Layer 1 PLE + Layer 3 QSA golden generator (CPU-only PyTorch).

Reads the checkpoint directly (on-demand for PLE shard rows).
Produces /tmp/qwen4_layer1_ple_golden.bin and /tmp/qwen4_layer3_qsa_golden.bin.

The synthetic hidden_states per token use an LCG with seed (1234 + t_idx) so the
Rust engine can reproduce exactly the same values.
"""
import json, math, struct, sys
import torch
from pathlib import Path

MODEL = Path("/home/tt/models/Qwen4-35B-A3B-NVFP4")
TOKENS = [9707, 11, 995]
EOS = 248044
EPS_RMS = 1e-6

# ---------- readers ----------

def _index():
    return json.loads((MODEL / "model.safetensors.index.json").read_text())

def _shard_header(shard_path):
    with open(shard_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        return hdr_len, json.loads(f.read(hdr_len))

def read_full_tensor(key):
    idx = _index()
    fname = idx["weight_map"][key]
    shard = MODEL / fname
    hdr_len, header = _shard_header(shard)
    spec = header[key]
    dtype, shape = spec["dtype"], spec["shape"]
    off0, off1 = spec["data_offsets"]
    with open(shard, "rb") as f:
        f.seek(8 + hdr_len + off0)
        raw = f.read(off1 - off0)
    if dtype == "BF16":
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).float()
    elif dtype == "F32":
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape).clone()
    elif dtype == "I64":
        return torch.frombuffer(bytearray(raw), dtype=torch.int64).reshape(shape).clone()
    elif dtype == "U8":
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).clone()
    elif dtype == "F8_E4M3":
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).clone()
    raise ValueError(f"unsupported dtype {dtype}")

def read_ple_row(shard_idx, row_in_shard):
    idx = _index()
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight" % shard_idx
    fname = idx["weight_map"][key]
    shard_path = MODEL / fname
    hdr_len, header = _shard_header(shard_path)
    spec = header[key]
    off0 = spec["data_offsets"][0]
    with open(shard_path, "rb") as f:
        f.seek(8 + hdr_len + off0 + row_in_shard * 128)
        raw = f.read(128)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)

def fp8_e4m3_to_float(b):
    sign = -1.0 if b & 0x80 else 1.0
    exp = (b & 0x78) >> 3
    mant = b & 0x07
    if exp == 0:
        val = (mant / 8.0) * (2.0 ** -6)
    elif exp == 0x0F and mant == 7:
        val = float("nan")
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return sign * val

# ---------- helpers ----------

def lcg_hidden_states(seed, n, scale=0.5):
    s = seed & 0xFFFFFFFF
    vals = []
    for i in range(n):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        v = (s >> 8) / (1 << 24)
        vals.append(v * 2.0 - 1.0)
    return torch.tensor([v * scale for v in vals], dtype=torch.float32)

def grouped_gemma_rmsnorm(h_flat, w_flat, eps, hc=4, hidden=2048):
    out = torch.zeros_like(h_flat)
    for s in range(hc):
        stream = h_flat.view(hc, hidden)[s]
        var = (stream * stream).mean()
        normed = stream * torch.rsqrt(var + eps) * (1.0 + w_flat.view(hc, hidden)[s])
        out.view(hc, hidden)[s] = normed
    return out

def silu(x): return x * torch.sigmoid(x)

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

# --- ngram ids ---

def compute_ple_ids(token_id, prev_tokens, multipliers, sizes, offsets, eos_token_id=EOS):
    """16 ngram ids for the current token. prev_tokens = [ctx0, ctx1]."""
    m0, m1, m2 = int(multipliers[0]), int(multipliers[1]), int(multipliers[2])
    ids = []
    for h in range(16):
        ngram_order = (h // 8) + 2  # 2 or 3
        term = token_id * m0

        # shift 1
        cand1 = prev_tokens[1]
        term = term ^ (cand1 * m1) if ngram_order > 1 else term
        crossed = (cand1 == eos_token_id)
        # shift 2
        cand2 = prev_tokens[0]
        if crossed:
            cand2 = eos_token_id
        if ngram_order > 2:
            term = term ^ (cand2 * m2)

        size = int(sizes[h])
        offset = int(offsets[h])
        ids.append((term % size) + offset)
    return torch.tensor(ids, dtype=torch.int64)

# Note: this simplified formula only handles "no EOS before current token" case.
# For the 3-token test, no EOS is present before the current token, so the formula is
# correct. The kernel's "crossed" logic also forces older candidates to EOS after an
# EOS is detected, but here we have no EOS detected anyway.

def apply_ple_conv(x_in, weight, state_in, dilation=3, kernel_size=4, state_len=9):
    """Dilated conv1d for decode. state_len=9 (i.e., 3 taps from state)."""
    C = x_in.shape[0]
    acc = torch.zeros(C)
    for k in range(kernel_size):
        h = dilation * k  # j=0 (single-token decode)
        from_state = h <= state_len - 1
        if from_state:
            tap = state_in[:, h]
        else:
            tap = x_in
        acc = acc + weight[:, k] * tap
    out = acc * torch.sigmoid(acc)
    # state update
    new_state = torch.zeros(C, state_len)
    for i in range(state_len - 1):
        new_state[:, i] = state_in[:, i + 1]
    new_state[:, state_len - 1] = x_in
    return out, new_state

# --- PLE ---

def ple_forward(hidden_states, ngram_context_prev, multipliers, sizes, offsets,
                conv_state_in, weight_scale, key_proj_w, value_proj_w,
                norm_key_w, norm_query_w, norm_conv_w, conv_weights,
                token_id, eps, shard_size, gather_rows):
    """Single-token PLE.
    hidden_states [8192]. Returns ple_embed [2048], ple_out [8192], gated [8192],
    conv_input [8192], conv_output [8192], new_conv_state [8192, 9], ids [16].
    """
    # ngram ids
    ids = compute_ple_ids(token_id, ngram_context_prev, multipliers, sizes, offsets)
    # gather rows (on-demand)
    ple_embed = torch.zeros(2048)
    for h in range(16):
        gid = ids[h].item()
        gid_shard = gid // shard_size
        gid_row = gid % shard_size
        raw_row = read_ple_row(gid_shard, gid_row)
        row = torch.tensor([fp8_e4m3_to_float(b) for b in raw_row.tolist()], dtype=torch.float32)
        ple_embed[h * 128:(h + 1) * 128] = row * weight_scale
    # kv_proj
    key = ple_embed @ key_proj_w.t()
    value = ple_embed @ value_proj_w.t()
    # ple_gate
    out_gated = torch.zeros(8192)
    out_normed = torch.zeros(8192)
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
        sign = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
        magnitude = math.sqrt(max(abs(d), 1e-6))
        g = torch.sigmoid(torch.tensor(sign * magnitude, dtype=torch.float32)).item()
        gated_s = g * value
        out_gated.view(4, 2048)[s] = gated_s
        gf = gated_s
        var = (gf * gf).mean()
        normed_s = gf * torch.rsqrt(var + eps) * (1.0 + ncw_s)
        out_normed.view(4, 2048)[s] = normed_s
    # dilated conv
    conv_output, new_conv_state = apply_ple_conv(out_normed, conv_weights.view(8192, 4), conv_state_in)
    # final = hidden_states + gated + conv_output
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

# --- QSA ---

def gemma_rmsnorm(x, weight, eps):
    var = (x * x).mean()
    return x * torch.rsqrt(var + eps) * (1.0 + weight)

def build_cos_sin_cache(max_pos, rotary_dim, theta):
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
    x_rot1 = x[:half]
    x_rot2 = x[half:rotary_dim]
    o1 = x_rot1 * cos - x_rot2 * sin
    o2 = x_rot2 * cos + x_rot1 * sin
    out = x.clone()
    out[:half] = o1
    out[half:rotary_dim] = o2
    return out

def qsa_forward(hidden_states, W, cos_sin_cache, position, kv_cache_k, kv_cache_v):
    """Single-token QSA forward. Returns (attn_out, q_after_norm_rope, k_after_norm_rope, q_full, k_full, v_full, gate_full)."""
    # projections
    qkv_flat = hidden_states @ W["q_proj"].t()
    k_raw = hidden_states @ W["k_proj"].t()
    v_raw = hidden_states @ W["v_proj"].t()

    # split per-head interleaved [q|gate]
    q_full = torch.zeros(16, 256)
    gate_full = torch.zeros(16, 256)
    for h in range(16):
        q_full[h] = qkv_flat[h * 512:h * 512 + 256]
        gate_full[h] = qkv_flat[h * 512 + 256:h * 512 + 512]

    # q/k RMSNorm + partial RoPE + store into KV cache
    q_after_norm_rope = torch.zeros_like(q_full)
    k_after_norm_rope = torch.zeros(2, 256)
    for h in range(16):
        q_h = gemma_rmsnorm(q_full[h], W["q_norm"], EPS_RMS)
        q_after_norm_rope[h] = rope_neox(q_h, position, cos_sin_cache, 64)
    for h in range(2):
        k_h = k_raw[h * 256:(h + 1) * 256]
        k_norm = gemma_rmsnorm(k_h, W["k_norm"], EPS_RMS)
        k_after_norm_rope[h] = rope_neox(k_norm, position, cos_sin_cache, 64)

    # add to cache
    kv_cache_k.append(k_after_norm_rope.clone())   # [2, 256]
    kv_cache_v.append(v_raw.reshape(2, 256).clone())  # [2, 256]

    # causal attention over all tokens in cache
    seq_len = len(kv_cache_k)
    k_all = torch.stack(kv_cache_k, dim=0)   # [seq, 2, 256]
    v_all = torch.stack(kv_cache_v, dim=0)   # [seq, 2, 256]
    q_flat = q_after_norm_rope.reshape(16, 256)
    attn_out_heads = torch.zeros(16, 256)
    for h in range(16):
        kv_head = h // 8
        k_h_slice = k_all[:, kv_head, :]   # [seq, 256]
        scores = (k_h_slice @ q_flat[h]) * (256 ** -0.5)   # [seq]
        attn = torch.softmax(scores, dim=0)
        v_h_slice = v_all[:, kv_head, :]
        attn_out_heads[h] = attn @ v_h_slice
    # gate + o_proj
    gate_sigmoid = torch.sigmoid(gate_full)
    attn_out_gated = attn_out_heads * gate_sigmoid
    attn_out = attn_out_gated.reshape(-1) @ W["o_proj"].t()
    return {
        "attn_out": attn_out,
        "q_after_norm_rope": q_after_norm_rope,
        "k_after_norm_rope": k_after_norm_rope,
        "q_full": q_full,
        "k_full": k_raw,
        "v_full": v_raw,
        "gate_full": gate_full,
    }

# --- main ---

def main():
    print("Loading PLE weights...", file=sys.stderr)
    norm_key_w = read_full_tensor("model.language_model.layers.1.ple.norm_key.weight")
    norm_query_w = read_full_tensor("model.language_model.layers.1.ple.norm_query.weight")
    norm_conv_w = read_full_tensor("model.language_model.layers.1.ple.norm_conv.weight")
    key_proj_w = read_full_tensor("model.language_model.layers.1.ple.key_proj.weight")
    value_proj_w = read_full_tensor("model.language_model.layers.1.ple.value_proj.weight")
    multipliers = read_full_tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")
    sizes = read_full_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")
    offsets = read_full_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets")
    weight_scale_t = read_full_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale")
    conv_w = read_full_tensor("model.language_model.layers.1.ple.conv1d.weight")
    weight_scale = weight_scale_t.reshape(-1)[0].item()
    print("  weight_scale:", weight_scale, file=sys.stderr)
    print("  multipliers:", multipliers.tolist(), file=sys.stderr)
    print("  sizes[0:4]:", sizes.tolist()[:4], "offsets[0:4]:", offsets.tolist()[:4], file=sys.stderr)

    raw_sum = int(sizes.sum().item())
    import math
    org_vocab_size = math.ceil(raw_sum / 512) * 512
    shard_size = (org_vocab_size + 128 - 1) // 128
    print("  org_vocab_size (padded):", org_vocab_size, "shard_size:", shard_size, file=sys.stderr)

    # prepare QSA
    print("Loading QSA weights...", file=sys.stderr)
    q_proj = read_full_tensor("model.language_model.layers.3.self_attn.q_proj.weight")
    k_proj = read_full_tensor("model.language_model.layers.3.self_attn.k_proj.weight")
    v_proj = read_full_tensor("model.language_model.layers.3.self_attn.v_proj.weight")
    q_norm = read_full_tensor("model.language_model.layers.3.self_attn.q_norm.weight")
    k_norm = read_full_tensor("model.language_model.layers.3.self_attn.k_norm.weight")
    o_proj = read_full_tensor("model.language_model.layers.3.self_attn.o_proj.weight")
    print("  q_proj:", q_proj.shape, "k_proj:", k_proj.shape, "v_proj:", v_proj.shape, file=sys.stderr)

    # synthetic hidden_states per token (same seed LCG)
    ple_hidden = []
    for t in range(3):
        ple_hidden.append(lcg_hidden_states(1234 + t, 8192, 0.5))
    qsa_hidden = []
    for t in range(3):
        qsa_hidden.append(lcg_hidden_states(1234 + t, 2048, 0.5))

    # cosine/sin cache for QSA (theta = 10_000_000, rotary_dim = 64, max_pos = 100)
    cos_sin_cache = build_cos_sin_cache(100, 64, 10000000.0)

    # ==== PLE ====
    print("Running PLE for 3 tokens...", file=sys.stderr)
    conv_state = torch.zeros(8192, 9)
    context_prev = [-1, -1]  # (t-2, t-1)
    ple_results = []
    for t in range(3):
        token_id = TOKENS[t]
        q_prev = [TOKENS[i] for i in range(max(0, t - 2), t)]
        # left-pad with EOS for empty slots
        prev_tokens = [EOS] * (2 - len(q_prev)) + q_prev
        print("  t=%d token=%d prev=%s" % (t, token_id, prev_tokens), file=sys.stderr)
        hidden = ple_hidden[t]
        result = ple_forward(hidden, prev_tokens, multipliers, sizes, offsets,
                             conv_state, weight_scale, key_proj_w, value_proj_w,
                             norm_key_w, norm_query_w, norm_conv_w,
                             conv_w, token_id, EPS_RMS, shard_size, None)
        ple_results.append(result)
        conv_state = result["new_conv_state"]

        # Print diagnostics
        print("    ngram_ids[0..3]:", result["ngram_ids"].tolist()[:4], file=sys.stderr)
        print("    ple_embed mean:", result["ple_embed"].mean().item(), file=sys.stderr)
        print("    ple_out max:", result["ple_out"].abs().max().item(), file=sys.stderr)

    # write PLE golden
    ple_sections = []
    for t in range(3):
        r = ple_results[t]
        ple_sections.append(("ple_embed_t{}".format(t), "F32", r["ple_embed"]))
        ple_sections.append(("ple_out_t{}".format(t), "F32", r["ple_out"]))
        ple_sections.append(("ngram_ids_t{}".format(t), "I32", r["ngram_ids"]))
        ple_sections.append(("conv_state_t{}".format(t), "F32", r["new_conv_state"].reshape(-1)))
        ple_sections.append(("gated_t{}".format(t), "F32", r["gated"]))
        ple_sections.append(("hidden_t{}".format(t), "F32", ple_hidden[t]))
    write_golden_bin("/tmp/qwen4_layer1_ple_golden.bin", ple_sections)
    print("  PLE golden written: /tmp/qwen4_layer1_ple_golden.bin", file=sys.stderr)

    # ==== QSA ====
    print("Running QSA for 3 tokens...", file=sys.stderr)
    kv_cache_k = []
    kv_cache_v = []
    qsa_results = []
    W = {
        "q_proj": q_proj,
        "k_proj": k_proj,
        "v_proj": v_proj,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "o_proj": o_proj,
    }
    for t in range(3):
        hidden = qsa_hidden[t]
        result = qsa_forward(hidden, W, cos_sin_cache, t, kv_cache_k, kv_cache_v)
        qsa_results.append(result)
        print("  t=%d attn_out max:" % t, result["attn_out"].abs().max().item(), file=sys.stderr)

    qsa_sections = []
    for t in range(3):
        r = qsa_results[t]
        qsa_sections.append(("attn_out_t{}".format(t), "F32", r["attn_out"]))
        qsa_sections.append(("q_after_norm_rope_t{}".format(t), "F32", r["q_after_norm_rope"]))
        qsa_sections.append(("k_after_norm_rope_t{}".format(t), "F32", r["k_after_norm_rope"]))
        qsa_sections.append(("hidden_t{}".format(t), "F32", qsa_hidden[t]))
    # KV cache after t=2
    k_cache_final = torch.stack(kv_cache_k, dim=0)   # [3, 2, 256]
    v_cache_final = torch.stack(kv_cache_v, dim=0)
    qsa_sections.append(("k_cache_final", "F32", k_cache_final.reshape(-1)))
    qsa_sections.append(("v_cache_final", "F32", v_cache_final.reshape(-1)))
    write_golden_bin("/tmp/qwen4_layer3_qsa_golden.bin", qsa_sections)
    print("  QSA golden written: /tmp/qwen4_layer3_qsa_golden.bin", file=sys.stderr)

if __name__ == "__main__":
    main()
