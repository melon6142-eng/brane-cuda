#!/usr/bin/env python3
"""Layer 0 golden generator for qwen4-rs parity checks.

CPU-only PyTorch (no vllm import). Reads checkpoint directly,
computes Layer 0 HC + MoE in float32, writes a golden binary.

Binary format:  u64 LE header_len | JSON header | raw f32 bytes
JSON header:    {key: {"dtype": "F32"|"I32", "shape": [...], "data_offsets": [start, end]}}
"""
import json, struct, sys
import torch
import torch.nn.functional as F
from pathlib import Path

MODEL = Path("/home/tt/models/Qwen4-35B-A3B-NVFP4")
TOKEN_ID = 9707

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

def fp8_decode(t):
    """torch.uint8 -> float32 (e4m3fn semantics, torch float8_e4m3fn compatible)."""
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

def dequant_nvfp4(w_packed, block_scales, global_tensor):
    """w_packed: [N, K/2] uint8; block_scales: [N, K/16] float32 (fp8-decoded);
    global_tensor: float. Returns [N, K] float32. weight-only formula:
    out = e2m1 * fp8_block_scale * global_scale."""
    N, p = w_packed.shape
    K = p * 2
    vals = w_packed.view(torch.uint8).to(torch.int64)
    lo = (vals & 0x0F)
    hi = (vals >> 4) & 0x0F
    both = torch.stack([lo, hi], dim=2).flatten(1)  # [N, K]
    sign = (both & 0x08) != 0
    mag = (both & 0x07).long()
    tab = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    vals_f = tab[mag] * (-1.0 if False else 1.0)
    vals_f = torch.where(sign, -vals_f, vals_f)
    # scale per block
    for b in range(K // 16):
        vals_f[:, b * 16:(b + 1) * 16] *= block_scales[:, b:(b + 1)] * global_tensor
    return vals_f

def grouped_gemma_rmsnorm(h_flat, w_flat, eps, hc=4):
    H = h_flat.shape[-1] // hc
    out = torch.zeros_like(h_flat)
    for s in range(hc):
        stream = h_flat.view(hc, H)[s]
        var = (stream * stream).mean()
        normed = stream * torch.rsqrt(var + eps) * (1.0 + w_flat.view(hc, H)[s])
        out.view(hc, H)[s] = normed
    return out

def silu(x): return x * torch.sigmoid(x)

def main():
    print("Reading checkpoint...", file=sys.stderr)
    embed = read_tensor("model.language_model.embed_tokens.weight")
    x_embed = embed[TOKEN_ID].float()
    print("x_embed: mean=%.4f max=%.4f" % (x_embed.mean(), x_embed.abs().max()), file=sys.stderr)

    h0 = x_embed.repeat(4)  # [8192]

    # ---- Layer 0 attn_hyper_connection ----
    norm = read_tensor("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
    w_down = read_tensor("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
    w_inject = read_tensor("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight")
    w_up = read_tensor("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight")

    # attn_hc (mix path)
    xn = grouped_gemma_rmsnorm(h0, norm, 1e-6, 4)
    attn_down = xn @ w_down.t()
    attn_lowrank = silu(attn_down / 4.0)
    attn_injection = xn @ w_inject.t()
    attn_gate = attn_lowrank @ w_up.t()
    attn_block_in = (torch.sigmoid(attn_gate.view(4, -1)) * xn.view(4, -1)).mean(dim=0)

    # ---- MoE ----
    gate_w = read_tensor("model.language_model.layers.0.mlp.gate.weight")
    moe_in = attn_block_in.clone()
    router_logits = moe_in @ gate_w.t()
    probs = torch.softmax(router_logits, dim=-1)
    top8_probs, top8_ids = torch.topk(probs, 8)
    top8_ids = top8_ids.to(torch.int64)
    top8_weights = top8_probs / top8_probs.sum()

    print("router top8 ids:", top8_ids.tolist(), file=sys.stderr)
    print("router top8 weights:", [round(x, 6) for x in top8_weights.tolist()], file=sys.stderr)

    experts_out = torch.zeros_like(moe_in)
    for i, e in enumerate(top8_ids.tolist()):
        # load gate/up/down
        gate_w_pk = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.gate_proj.weight")
        gate_sc_raw = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.gate_proj.weight_scale")
        gate_ts = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.gate_proj.weight_scale_2").item()
        up_w_pk = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight")
        up_sc_raw = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight_scale")
        up_ts = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight_scale_2").item()
        down_w_pk = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight")
        down_sc_raw = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight_scale")
        down_ts = read_tensor(f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight_scale_2").item()

        gate_sc = fp8_decode(gate_sc_raw)
        up_sc = fp8_decode(up_sc_raw)
        down_sc = fp8_decode(down_sc_raw)

        gate_mat = dequant_nvfp4(gate_w_pk, gate_sc, gate_ts)
        up_mat = dequant_nvfp4(up_w_pk, up_sc, up_ts)
        down_mat = dequant_nvfp4(down_w_pk, down_sc, down_ts)

        gates = moe_in @ gate_mat.t()
        ups = moe_in @ up_mat.t()
        mid = silu(gates) * ups
        out = mid @ down_mat.t()
        experts_out += top8_weights[i] * out
        print("  expert", e, "out max=%.3f" % out.abs().max().item(), file=sys.stderr)

    # ---- shared_expert ----
    se_gate = read_tensor("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight")
    se_up = read_tensor("model.language_model.layers.0.mlp.shared_expert.up_proj.weight")
    se_down = read_tensor("model.language_model.layers.0.mlp.shared_expert.down_proj.weight")
    se_gate_w = read_tensor("model.language_model.layers.0.mlp.shared_expert_gate.weight")
    se_gate_out = se_gate_w @ moe_in.unsqueeze(0).t().squeeze(-1)
    se_sig = torch.sigmoid(se_gate_out.squeeze())
    se_g = moe_in @ se_gate.t()
    se_u = moe_in @ se_up.t()
    se_mid = silu(se_g) * se_u
    se_out = se_mid @ se_down.t()
    shared_out = se_sig * se_out

    moe_total_out = experts_out + shared_out

    # ---- mlp_hc ----
    norm_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight")
    w_down_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight")
    w_inject_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight")
    w_up_m = read_tensor("model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight")

    # synthetic test attention output
    attn_out = torch.randn(2048, generator=torch.Generator().manual_seed(1234)) * 0.5

    # combine_and_mix: h = h + block_out * 2*sigmoid(inj/4)
    inj_gate = 2.0 * torch.sigmoid(attn_injection / 4.0)
    combined = h0.view(4, 2048).clone()
    for s in range(4):
        combined[s] = combined[s] + attn_out * inj_gate[s]
    combined = combined.view(-1)
    # mlp_hc norm & mix
    xn_m = grouped_gemma_rmsnorm(combined, norm_m, 1e-6, 4)
    down_m = xn_m @ w_down_m.t()
    lowrank_m = silu(down_m / 4.0)
    injection_m = xn_m @ w_inject_m.t()
    gate_m = lowrank_m @ w_up_m.t()
    mlp_block_in = (torch.sigmoid(gate_m.view(4, -1)) * xn_m.view(4, -1)).mean(dim=0)

    # ---- write golden ----
    def write_golden(path, sections):
        raw = b""
        header = {}
        for key, dtype, tensor in sections:
            t = tensor.detach().cpu().contiguous()
            if dtype == "F32":
                arr = t.float().numpy().astype("float32")
            else:  # I32
                arr = t.long().numpy().astype("int32")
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

    golden = "/tmp/qwen4_layer0_golden.bin"
    write_golden(golden, [
        ("x_embed", "F32", x_embed),
        ("h0_attn", "F32", h0),
        ("attn_hc_block_in", "F32", attn_block_in),
        ("attn_hc_h_out", "F32", h0),
        ("attn_hc_inject", "F32", attn_injection),
        ("moe_in", "F32", moe_in),
        ("router_top8_ids", "I32", top8_ids),
        ("router_top8_weights", "F32", top8_weights),
        ("experts_out", "F32", experts_out),
        ("shared_out", "F32", shared_out),
        ("moe_total_out", "F32", moe_total_out),
        ("mlp_hc_block_in", "F32", mlp_block_in),
        ("mlp_hc_h_out", "F32", combined),
        ("mlp_hc_inject", "F32", injection_m),
        ("attn_out_test", "F32", attn_out),
    ])
    print("golden written:", golden, file=sys.stderr)

    print("attn_hc_block_in: mean=%.4f max=%.4f" % (attn_block_in.mean(), attn_block_in.abs().max()), file=sys.stderr)
    print("attn_hc_inject:", attn_injection.tolist(), file=sys.stderr)
    print("experts_out: mean=%.4f max=%.4f" % (experts_out.mean(), experts_out.abs().max()), file=sys.stderr)
    print("shared_out: mean=%.4f max=%.4f" % (shared_out.mean(), shared_out.abs().max()), file=sys.stderr)
    print("moe_total_out: mean=%.4f max=%.4f" % (moe_total_out.mean(), moe_total_out.abs().max()), file=sys.stderr)
    print("mlp_hc_block_in: mean=%.4f max=%.4f" % (mlp_block_in.mean(), mlp_block_in.abs().max()), file=sys.stderr)
    print("mlp_hc_inject:", injection_m.tolist(), file=sys.stderr)

if __name__ == "__main__":
    main()
