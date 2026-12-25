#!/usr/bin/env python3
"""Analyze debug layer dumps: per-layer residual drift and activation outliers.

Text decoder (DEXTER_DEBUG_LAYERS + DEXTER_DEBUG_ACT_LAYER, 24 layers):
  python3 scripts/audit_layers.py --fp16-x fp16_x.bin --cand-x cand_x.bin \
      --layers 24 --seq 1117 --dim 1024 [--fp16-act fp16_act.csv]
ViT (DEXTER_DEBUG_BLOCKS, 12 blocks, run test_vision --frame-only):
  python3 scripts/audit_layers.py --fp16-x vit_fp16_x.bin --cand-x vit_cand_x.bin \
      --layers 12 --seq 1920 --dim 768 [--fp16-act vit_fp16_act.csv]
Reads raw fp16 [layer, seq, dim] residual-stream dumps written by the engines'
optional debug modes.
"""
import argparse
import struct
import sys


def read_f16(path, layers, seq, dim):
    raw = open(path, "rb").read()
    expect = layers * seq * dim * 2
    if len(raw) != expect:
        raise ValueError(f"{path}: {len(raw)} bytes != expected {expect}")
    return raw


def diff_stats(a_raw, b_raw, off, n):
    # a_raw/b_raw are fp16 little-endian; compare per layer
    try:
        import numpy as np
        a = np.frombuffer(a_raw, dtype="<f2", count=n, offset=off).astype(np.float64)
        b = np.frombuffer(b_raw, dtype="<f2", count=n, offset=off).astype(np.float64)
        d = a - b
        aa = float(np.dot(a, a)); bb = float(np.dot(b, b)); dab = float(np.dot(a, b))
        cos = dab / ((aa ** 0.5) * (bb ** 0.5)) if aa > 0 and bb > 0 else 1.0
        return float(np.max(np.abs(d))), float(np.mean(np.abs(d))), cos
    except ImportError:
        pass
    a = struct.unpack_from(f"<{n}e", a_raw, off)
    b = struct.unpack_from(f"<{n}e", b_raw, off)
    sa = 0.0; dab = 0.0; aa = 0.0; bb = 0.0; mx = 0.0
    for x, y in zip(a, b):
        d = x - y
        ad = abs(d)
        if ad > mx: mx = ad
        sa += ad
        dab += x * y
        aa += x * x; bb += y * y
    cos = dab / ((aa ** 0.5) * (bb ** 0.5)) if aa > 0 and bb > 0 else 1.0
    return mx, sa / n, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp16-x", required=True)
    ap.add_argument("--cand-x", required=True)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--seq", type=int, default=1117)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--fp16-act", default=None)
    ap.add_argument("--cand-act", default=None)
    args = ap.parse_args()
    a = read_f16(args.fp16_x, args.layers, args.seq, args.dim)
    b = read_f16(args.cand_x, args.layers, args.seq, args.dim)
    n = args.seq * args.dim
    print(f"{'layer':>5} {'meanAbs':>9} {'maxAbs':>9} {'cosine':>11}")
    prev_mean = 0.0
    total_mean = 0.0
    for l in range(args.layers):
        mx, mean, cos = diff_stats(a, b, l * n * 2, n)
        total_mean = mean
        print(f"{l:5d} {mean:9.5f} {mx:9.4f} {cos:11.8f}  d={mean - prev_mean:+.5f}")
        prev_mean = mean
    print(f"final hidden meanAbs={total_mean:.5f}")
    if args.fp16_act:
        import csv
        for name, path in (("fp16", args.fp16_act), ("cand", args.cand_act)):
            if not path:
                continue
            rows = list(csv.DictReader(open(path)))
            print(f"\nactivation outlier ratios ({name}):")
            by_slot = {}
            for r in rows:
                by_slot.setdefault(r["slot"], []).append(r)
            for slot, rs in by_slot.items():
                mr = [float(x["max_ratio"]) for x in rs]
                mr95 = max(float(x["p95_ratio"]) for x in rs)
                mean = sum(float(x["mean_ratio"]) for x in rs) / len(rs)
                print(f"  {slot:10s} max_ratio: mean={mean:6.2f} peak={max(mr):6.2f} max_p95={mr95:6.2f}")


if __name__ == "__main__":
    main()
