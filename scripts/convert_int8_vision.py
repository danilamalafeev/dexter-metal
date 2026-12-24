#!/usr/bin/env python3
"""Convert Dexter-1-0.8B vision tower FP16 weights to per-output-row INT8 (W8A8).

Stdlib only. Reads weights.bin + manifest.json (produced by convert_dexter.py)
and writes a self-describing sidecar with symmetric int8 weights and f32
per-output-row scales:

  MAGIC "DXT1I8V\\0" | u32 version=1 | u32 ntensors
  per tensor:
    u32 name_len, name bytes
    u32 ndim, u64 dims[ndim]          (weight shape [N, K])
    u64 data_offset, u64 data_nbytes  (int8 [N, K] row-major, relative to data_start)
    u64 scale_offset, u64 scale_nbytes (f32 [N] per output row, relative to data_start)
  pad to 64 bytes -> data_start
  data section: 64-byte aligned int8 blobs and 64-byte aligned f32 scale blobs.

Quantization policy per output channel (row of weight [N, K]):
  scale = max|row| / 127 (stored f32)
  q = clamp(round_nearest_even(w / scale), -127, 127)  (0 row -> scale 0, q 0)

Only the vision tower linear weights are quantized:
  patch_embed.proj (1536->768)
  12 x blocks.{i}.attn.qkv (768->2304), attn.proj (768->768),
        mlp.linear_fc1 (768->3072), mlp.linear_fc2 (3072->768)
  merger.linear_fc1 (3072->3072), merger.linear_fc2 (3072->1024)
Biases, LayerNorm weights, pos_embed and all non-vision tensors are untouched
and continue to be read from weights.bin.
"""
import argparse
import json
import os
import struct
import sys
import time

MAGIC = b"DXT1I8V\x00"
VERSION = 1

VISION_BASE = "model.vlm_with_expert.vlm.model.visual."


def vision_int8_names():
    names = [VISION_BASE + "patch_embed.proj.weight"]
    for i in range(12):
        p = VISION_BASE + f"blocks.{i}."
        names += [
            p + "attn.qkv.weight",
            p + "attn.proj.weight",
            p + "mlp.linear_fc1.weight",
            p + "mlp.linear_fc2.weight",
        ]
    names += [
        VISION_BASE + "merger.linear_fc1.weight",
        VISION_BASE + "merger.linear_fc2.weight",
    ]
    return names


def f32(v: float) -> float:
    """Round a Python float to IEEE float32."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def quantize_row(vals, k: int):
    """Symmetric per-row int8 quantization. Returns (bytes[N, K] packed later, scale_f32)."""
    mx = max(vals)
    mn = min(vals)
    max_abs = mx if mx > -mn else -mn
    scale = f32(max_abs / 127.0) if max_abs > 0.0 else 0.0
    if scale > 0.0:
        inv = 1.0 / scale
        q = [
            -127 if (v := round(x * inv)) < -127 else (127 if v > 127 else v)
            for x in vals
        ]
    else:
        q = [0] * k
    return bytes((v & 0xFF) for v in q), scale


def quantize_tensor(raw: bytes, n: int, k: int):
    """Quantize [N, K] fp16 bytes -> (int8 bytes [N, K], scales f32 list [N])."""
    fmt = f"<{k}e"
    row_bytes = k * 2
    q_out = bytearray(n * k)
    scales = []
    # Slice-unpack per row in C; Python loop only for the quantization math.
    for r in range(n):
        vals = struct.unpack_from(fmt, raw, r * row_bytes)
        qb, s = quantize_row(vals, k)
        q_out[r * k : (r + 1) * k] = qb
        scales.append(s)
    return bytes(q_out), scales


def align64(x: int) -> int:
    return (x + 63) & ~63


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b")
    ap.add_argument("--weights", default=None, help="weights.bin (default <model-dir>/weights.bin)")
    ap.add_argument("--manifest", default=None, help="manifest.json (default <model-dir>/manifest.json)")
    ap.add_argument("--out", default="/tmp/dexter-i8-vision/weights_i8_vision.bin")
    args = ap.parse_args()

    weights_path = args.weights or os.path.join(args.model_dir, "weights.bin")
    manifest_path = args.manifest or os.path.join(args.model_dir, "manifest.json")
    out_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    data_start = int(manifest["data_start"])
    by_name = {t["name"]: t for t in manifest["tensors"]}

    wanted = vision_int8_names()
    missing = [n for n in wanted if n not in by_name]
    if missing:
        print(f"ERROR: missing tensors in manifest: {missing[:4]}", file=sys.stderr)
        return 1

    t0 = time.time()
    entries = []  # dicts: name, shape, qbytes, scales, scale_bytes
    with open(weights_path, "rb") as wf:
        for idx, name in enumerate(wanted):
            t = by_name[name]
            if t["dtype"] != "f16":
                print(f"ERROR: expected f16 for {name}, got {t['dtype']}", file=sys.stderr)
                return 1
            shape = [int(d) for d in t["shape"]]
            if len(shape) != 2:
                print(f"ERROR: expected 2D weight for {name}, got {shape}", file=sys.stderr)
                return 1
            n, k = shape
            expect = n * k * 2
            if int(t["nbytes"]) != expect:
                print(f"ERROR: size mismatch for {name}: {t['nbytes']} != {expect}", file=sys.stderr)
                return 1
            wf.seek(data_start + int(t["offset"]))
            raw = wf.read(expect)
            if len(raw) != expect:
                print(f"ERROR: truncated read for {name}", file=sys.stderr)
                return 1
            qbytes, scales = quantize_tensor(raw, n, k)
            scale_bytes = struct.pack(f"<{n}f", *scales)
            entries.append(
                {
                    "name": name,
                    "shape": shape,
                    "qbytes": qbytes,
                    "scale_bytes": scale_bytes,
                    "max_scale": max(scales),
                    "zero_rows": sum(1 for s in scales if s == 0.0),
                }
            )
            if (idx + 1) % 8 == 0 or idx + 1 == len(wanted):
                print(
                    f"  quantized {idx + 1}/{len(wanted)} {name.split('visual.')[-1]} "
                    f"[{n},{k}] ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    # Build header with offsets relative to data_start, then append aligned blobs.
    header = bytearray()
    header += MAGIC
    header += struct.pack("<II", VERSION, len(entries))
    rel = 0
    offsets = []
    for e in entries:
        rel = align64(rel)
        q_off = rel
        rel += len(e["qbytes"])
        rel = align64(rel)
        s_off = rel
        rel += len(e["scale_bytes"])
        offsets.append((q_off, s_off))

    for e, (q_off, s_off) in zip(entries, offsets):
        nb = e["name"].encode("utf-8")
        header += struct.pack("<I", len(nb)) + nb
        header += struct.pack("<I", len(e["shape"]))
        for d in e["shape"]:
            header += struct.pack("<Q", d)
        header += struct.pack("<QQQQ", q_off, len(e["qbytes"]), s_off, len(e["scale_bytes"]))

    data_start_out = align64(len(header))
    total_data = align64(rel)
    with open(out_path, "wb") as out:
        out.write(header)
        out.write(b"\x00" * (data_start_out - len(header)))
        cur = data_start_out
        for e, (q_off, s_off) in zip(entries, offsets):
            q_abs = data_start_out + q_off
            s_abs = data_start_out + s_off
            if q_abs > cur:
                out.write(b"\x00" * (q_abs - cur))
                cur = q_abs
            out.write(e["qbytes"])
            cur += len(e["qbytes"])
            if s_abs > cur:
                out.write(b"\x00" * (s_abs - cur))
                cur = s_abs
            out.write(e["scale_bytes"])
            cur += len(e["scale_bytes"])

    total_q = sum(len(e["qbytes"]) for e in entries)
    total_s = sum(len(e["scale_bytes"]) for e in entries)
    print(
        f"wrote {out_path}: {len(entries)} tensors, int8={total_q} B, scales={total_s} B, "
        f"file={data_start_out + total_data} B, data_start={data_start_out}, "
        f"time={time.time() - t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
