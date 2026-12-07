#!/usr/bin/env python3
"""Layer 0 full golden generator for 2-token sequential decode.

CPU-only PyTorch (no vllm import). Reads the checkpoint directly.
Writes /tmp/qwen4_layer0_full_golden.bin (magic u64 header_len + JSON + raw F32/I32 bytes).
"""
import json, struct, sys
import torch
import torch.nn.functional as F
from pathlib import Path

MODEL = Path("/home/tt/models/Qwen4-35B-A3B-NVFP4")
TOKENS = [9707, 11]

def read_tensor(key):
    idx = json.loads((MODEL / "model.safetensors.index.json").read_text())
    fname = idx["weight_map"][key]
    shard = MODEL / fname
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        spec = header[key]
        dtype, shape = spec["dtype"], spec["shape"]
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
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    return t

def i32_of(dtype_bytes):
    return struct.unpack("<i", dtype_bytes[:4])[0]

def read_f32_scalar(key):
    t = read_tensor(key)
    return float(t.reshape(-1)[0])

def fp8_decode(t):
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

def e2m1_decode_matrix(w_packed):
    """[N, K/2] uint8 -> [N, K] float32, no scaling."""
    N, p = w_packed.shape
    K = p * 2
    vals = w_packed.view(torch.uint8).to(torch.int64)
    lo = (vals & 0x0F)
    hi = (vals >> 4) & 0x0F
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
    # scale per 16-block
    for b in range(K // 16):
        out[:, b*16:(b+1)*16] *= block_scales[:, b:(b+1)] * global_scale
    return out

def grouped_gemma_rmsnorm(h_flat, w_flat, eps, hc=4, hidden=2048):
    out = torch.zeros_like(h_flat)
    for s in range(hc):
        stream = h_flat.view(hc, hidden)[s]
        out.view(hc, hidden)[s] = stream * torch.rsqrt(stream.pow(2).mean() + eps) * (1.0 + w_flat.view(hc, hidden)[s])
    return out

def silu(x): return x * torch.sigmoid(x)

def apply_conv1d(x_in, weight, bias, conv_state, seqlen=1):
    """Causal depthwise conv1d (kernel=4) + SiLU.
    x_in: [dim]; weight: [dim, 4]; conv_state: [dim, 3]; returns out [dim] and new state [dim, 3]
    """
    state = conv_state
    col0, col1, col2 = state[:, 0], state[:, 1], state[:, 2]
    acc = bias.clone() if bias is not None else torch.zeros_like(x_in)
    acc = acc + col0 * weight[:, 0] + col1 * weight[:, 1] + col2 * weight[:, 2]
    acc = acc + x_in * weight[:, 3]
    out = silu(acc)
    new_state = torch.stack([x_in, state[:, 0], state[:, 1]], dim=1)
    return out, new_state

def load_layer0_weights():
    embed = read_tensor("model.language_model.embed_tokens.weight")
    norm = read_tensor("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
    w_down = read_tensor("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
    w_inject = read_tensor("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight")
    w_up = read_tensor("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight")
    # GDN
    qkv_w = read_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
    z_w = read_tensor("model.language_model.layers.0.linear_attn.in_proj_z.weight")
    a_w = read_tensor("model.language_model.layers.0.linear_attn.in_proj_a.weight")
    b_w = read_tensor("model.language_model.layers.0.linear_attn.in_proj_b.weight")
    A_log = read_tensor("model.language_model.layers.0.linear_attn.A_log")
    dt_bias = read_tensor("model.language_model.layers.0.linear_attn.dt_bias")
    conv1d_w = read_tensor("model.language_model.layers.0.linear_attn.conv1d.weight")
    norm_w = read_tensor("model.language_model.layers.0.linear_attn.norm.weight")
    out_proj_w = read_tensor("model.language_model.layers.0.linear_attn.out_proj.weight")
    # mlp_hc
    norm_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight")
    w_down_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight")
    w_inject_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight")
    w_up_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight")
    # MoE
    gate_w = read_tensor("model.language_model.layers.0.mlp.gate.weight")
    se_gate = read_tensor("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight")
    se_up = read_tensor("model.language_model.layers.0.mlp.shared_expert.up_proj.weight")
    se_down = read_tensor("model.language_model.layers.0.mlp.shared_expert.down_proj.weight")
    se_gatew = read_tensor("model.language_model.layers.0.mlp.shared_expert_gate.weight")
    return {
        "embed": embed, "norm": norm, "w_down": w_down, "w_inject": w_inject, "w_up": w_up,
        "qkv_w": qkv_w, "z_w": z_w, "a_w": a_w, "b_w": b_w, "A_log": A_log, "dt_bias": dt_bias,
        "conv1d_w": conv1d_w, "norm_w": norm_w, "out_proj_w": out_proj_w,
        "norm_m": norm_m, "w_down_m": w_down_m, "w_inject_m": w_inject_m, "w_up_m": w_up_m,
        "gate_w": gate_w, "se_gate": se_gate, "se_up": se_up, "se_down": se_down, "se_gatew": se_gatew,
    }

def attn_hc_mix(h0, norm, w_down, w_inject, w_up, eps, hc=4, hidden=2048):
    xn = grouped_gemma_rmsnorm(h0, norm, eps, hc, hidden)
    down = xn @ w_down.t()
    lowrank = silu(down / 4.0)
    injection = xn @ w_inject.t()
    gate = lowrank @ w_up.t()
    block_input = (torch.sigmoid(gate.view(4, -1)) * xn.view(4, -1)).mean(dim=0)
    return block_input, xn, injection

def mlp_hc_combine_and_mix(h_out, attn_out, inj_logits, norm_m, w_down_m, w_inject_m, w_up_m, eps, hc=4, hidden=2048):
    inj_gate = 2.0 * torch.sigmoid(inj_logits / 4.0)
    combined = h_out.view(4, hidden).clone()
    for s in range(4):
        combined[s] = combined[s] + attn_out * inj_gate[s]
    combined = combined.view(-1)
    xn = grouped_gemma_rmsnorm(combined, norm_m, eps, hc, hidden)
    down = xn @ w_down_m.t()
    lowrank = silu(down / 4.0)
    injection_m = xn @ w_inject_m.t()
    gate = lowrank @ w_up_m.t()
    block_input = (torch.sigmoid(gate.view(4, -1)) * xn.view(4, -1)).mean(dim=0)
    return combined, block_input, injection_m

def gdn_step(x, W_qkv, W_z, W_a, W_b, A_log, dt_bias, conv_w, norm_w, out_proj_w,
             conv_state, temporal_state, eps):
    """Single-token GDN.
    Returns (attn_out [2048], new_conv_state [8192, 3], new_temporal_state [32, 128, 128])
    """
    # 1. projections
    mixed_qkvz = x @ W_qkv.t()     # [8192] = [q, k, v]
    z_flat = x @ W_z.t()           # [4096]
    a_vec = x @ W_a.t()            # [32]
    b_vec = x @ W_b.t()            # [32]
    # 2. conv1d (causal depthwise, kernel=4, silu)
    conv_w_2d = conv_w.view(8192, 4)
    conv_out, new_conv_state = apply_conv1d(mixed_qkvz, conv_w_2d, None, conv_state)
    # 3. split q [16, 128], k [16, 128], v [32, 128]
    q_full = conv_out[0:2048].view(16, 128)
    k_full = conv_out[2048:4096].view(16, 128)
    v_full = conv_out[4096:8192].view(32, 128)
    z_view = z_flat.view(32, 128)
    new_temporal_state = temporal_state.clone()
    core_attn_out = torch.zeros(32, 128)
    scale_qk = 128.0 ** -0.5
    for h in range(32):
        i_h = h // 2
        q = q_full[i_h]
        k = k_full[i_h]
        v = v_full[h]
        a_val = a_vec[h]
        b_val = b_vec[h]
        A_log_val = A_log[h]
        dt_bias_val = dt_bias[h]
        x_ = a_val + dt_bias_val
        softplus_x = torch.where(x_ <= 20.0, torch.log1p(torch.exp(x_)), x_)
        g_val = -torch.exp(A_log_val) * softplus_x
        beta_val = torch.sigmoid(b_val)
        # L2 norm q, k
        q = q / torch.sqrt((q * q).sum() + 1e-6)
        k = k / torch.sqrt((k * k).sum() + 1e-6)
        q = q * scale_qk
        # state update
        b_h = new_temporal_state[h].clone()  # [128, 128]
        b_h *= torch.exp(g_val)
        b_v_new = v - (b_h * k[None, :]).sum(dim=1)
        b_v_new = b_v_new * beta_val
        b_h = b_h + b_v_new[:, None] * k[None, :]
        o = (b_h * q[None, :]).sum(dim=1)  # [V=128]
        core_attn_out[h] = o
        new_temporal_state[h] = b_h
    # 4. RMSNormGated (per 128-block, sigmoid gating, affine norm.weight)
    core_attn_out = core_attn_out.reshape(-1)  # [4096]
    out = torch.zeros_like(core_attn_out)
    for s in range(32):
        stream = core_attn_out.view(32, 128)[s]
        z_s = z_view.view(32, 128)[s]
        var = (stream * stream).mean()
        normed = stream * torch.rsqrt(var + eps)
        out.view(32, 128)[s] = normed * norm_w * torch.sigmoid(z_s)
    # 5. out_proj
    out_proj_out = out @ out_proj_w.t()
    return out_proj_out, new_conv_state, new_temporal_state

def load_expert_weights(index_path, e):
    idx = json.loads((Path(index_path) / "model.safetensors.index.json").read_text())
    def r(key):
        fname = idx["weight_map"][key]
        shard = Path(index_path) / fname
        with open(shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            spec = header[key]
            dtype, shape = spec["dtype"], spec["shape"]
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
    base = "model.language_model.layers.0.mlp.experts.{}.".format(e)
    return (
        r(base + "gate_proj.weight"), r(base + "gate_proj.weight_scale"), r(base + "gate_proj.weight_scale_2"),
        r(base + "up_proj.weight"), r(base + "up_proj.weight_scale"), r(base + "up_proj.weight_scale_2"),
        r(base + "down_proj.weight"), r(base + "down_proj.weight_scale"), r(base + "down_proj.weight_scale_2"),
    )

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
    print("Loading checkpoint...", file=sys.stderr)
    W = load_layer0_weights()
    embed = W["embed"]

    embed_t0 = embed[TOKENS[0]].float()
    embed_t1 = embed[TOKENS[1]].float()

    # initial states
    conv_state0 = torch.zeros(8192, 3)
    temporal_state0 = torch.zeros(32, 128, 128)

    results = {}

    for step_idx, (token_id, embed_t) in enumerate([(TOKENS[0], embed_t0), (TOKENS[1], embed_t1)]):
        tag = "t{}".format(step_idx)
        print("--- token", token_id, "(%d/2)" % (step_idx + 1), file=sys.stderr)
        h0 = embed_t.repeat(4)

        # attn_hc mix
        attn_block_in, attn_xn, attn_injection = attn_hc_mix(
            h0, W["norm"], W["w_down"], W["w_inject"], W["w_up"], 1e-6
        )

        # GDN
        gdn_out, conv_state_out, temporal_state_out = gdn_step(
            attn_block_in,
            W["qkv_w"], W["z_w"], W["a_w"], W["b_w"], W["A_log"], W["dt_bias"],
            W["conv1d_w"], W["norm_w"], W["out_proj_w"],
            conv_state0 if step_idx == 0 else conv_state_out_prev,
            temporal_state0 if step_idx == 0 else temporal_state_out_prev,
            1e-6,
        )
        conv_state_out_prev = conv_state_out
        temporal_state_out_prev = temporal_state_out

        # mlp_hc
        combined, mlp_block_in, mlp_injection = mlp_hc_combine_and_mix(
            h0, gdn_out, attn_injection, W["norm_m"], W["w_down_m"], W["w_inject_m"], W["w_up_m"], 1e-6
        )
        h_after_mlp_hc = combined

        # MoE (router + experts + shared)
        gate_w = W["gate_w"]
        router_logits = mlp_block_in @ gate_w.t()
        probs = torch.softmax(router_logits, dim=-1)
        top8_probs, top8_ids = torch.topk(probs, 8)
        top8_weights = top8_probs / top8_probs.sum()

        experts_out = torch.zeros_like(mlp_block_in)
        for i, e_id in enumerate(top8_ids.tolist()):
            pk_g, sc_g, ts_g, pk_u, sc_u, ts_u, pk_d, sc_d, ts_d = load_expert_weights(MODEL, e_id)
            gate_scale = fp8_decode(sc_g)
            up_scale = fp8_decode(sc_u)
            down_scale = fp8_decode(sc_d)
            gate_mat = dequant_nvfp4(pk_g, gate_scale, float(ts_g.reshape(-1)[0]))
            up_mat = dequant_nvfp4(pk_u, up_scale, float(ts_u.reshape(-1)[0]))
            down_mat = dequant_nvfp4(pk_d, down_scale, float(ts_d.reshape(-1)[0]))
            g = mlp_block_in @ gate_mat.t()
            u = mlp_block_in @ up_mat.t()
            mid = silu(g) * u
            out = mid @ down_mat.t()
            experts_out += top8_weights[i] * out

        se_g = mlp_block_in @ W["se_gate"].t()
        se_u = mlp_block_in @ W["se_up"].t()
        se_mid = silu(se_g) * se_u
        se_out = se_mid @ W["se_down"].t()
        se_gate_out = W["se_gatew"] @ mlp_block_in
        se_sig = torch.sigmoid(se_gate_out.squeeze())
        shared_out = se_sig * se_out

        moe_out = experts_out + shared_out

        results[tag] = {
            "attn_block_in": attn_block_in,
            "gdn_out": gdn_out,
            "conv_state": conv_state_out,
            "temporal_state": temporal_state_out,
            "moe_out": moe_out,
            "top8_ids": top8_ids,
            "top8_weights": top8_weights,
            "h_after_mlp_hc": h_after_mlp_hc,
            "mlp_block_in": mlp_block_in,
            "attn_injection": attn_injection,
            "mlp_injection": mlp_injection,
        }
        print("  router ids:", top8_ids.tolist(), file=sys.stderr)
        print("  gdn_out max: %.3f" % gdn_out.abs().max(), file=sys.stderr)
        print("  moe_out  max: %.3f" % moe_out.abs().max(), file=sys.stderr)

    # write golden
    sections = []
    sections.append(("x_embed_t0", "F32", embed_t0))
    sections.append(("x_embed_t1", "F32", embed_t1))
    for tag in ["t0", "t1"]:
        r = results[tag]
        sections.append(("attn_block_in_" + tag, "F32", r["attn_block_in"]))
        sections.append(("gdn_out_" + tag, "F32", r["gdn_out"]))
        sections.append(("conv_state_" + tag, "F32", r["conv_state"].reshape(-1)))
        sections.append(("temporal_state_" + tag, "F32", r["temporal_state"].reshape(-1)))
        sections.append(("moe_out_" + tag, "F32", r["moe_out"]))
        sections.append(("top8_ids_" + tag, "I32", r["top8_ids"]))
        sections.append(("top8_weights_" + tag, "F32", r["top8_weights"]))
        sections.append(("h_after_mlp_hc_" + tag, "F32", r["h_after_mlp_hc"]))
        sections.append(("mlp_block_in_" + tag, "F32", r["mlp_block_in"]))
        sections.append(("attn_injection_" + tag, "F32", r["attn_injection"]))
        sections.append(("mlp_injection_" + tag, "F32", r["mlp_injection"]))

    golden_path = "/tmp/qwen4_layer0_full_golden.bin"
    write_golden_bin(golden_path, sections)
    print("golden written:", golden_path, file=sys.stderr)

if __name__ == "__main__":
    main()
