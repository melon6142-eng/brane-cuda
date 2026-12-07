#!/usr/bin/env python3
"""Qwen4 tokenizer bridge.

Usage:
  python qwen4_tok.py encode "<text>"
  python qwen4_tok.py decode "<comma,separated,ids>"

Reads /home/tt/models/Qwen4-35B-A3B-NVFP4 via AutoTokenizer.from_pretrained(trust_remote_code=True).
"""
import sys

def load_tokenizer():
    from transformers import AutoTokenizer
    model_dir = "/home/tt/models/Qwen4-35B-A3B-NVFP4"
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    return tok

def main():
    if len(sys.argv) < 3:
        print("usage: qwen4_tok.py <encode|decode> <text-or-ids>", file=sys.stderr)
        sys.exit(2)
    mode = sys.argv[1]
    arg = sys.argv[2]

    tok = load_tokenizer()

    if mode == "encode":
        ids = tok.encode(arg)
        print(",".join(str(i) for i in ids))
    elif mode == "decode":
        ids = [int(x.strip()) for x in arg.split(",") if x.strip()]
        text = tok.decode(ids)
        print(text)
    else:
        print(f"unknown mode: {mode}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
