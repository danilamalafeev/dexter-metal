#!/usr/bin/env python3
"""Convert Dexter-1-0.8B vision tower FP16 weights to per-output-row INT8 (W8A8).

Stdlib only. Reads weights.bin + manifest.json (produced by convert_dexter.py)
and writes a self-describing sidecar with symmetric int8 weights and f32
per-output-row scales:

  MAGIC "DXT1I8V\\0" | u32 version=2 | u32 ntensors | u32 fwht_block | u32 reserved
  (version=1 is the legacy unrotated format without the fwht_block field)
  per tensor:
    u32 name_len, name bytes
    u32 ndim, u64 dims[ndim]          (weight shape [N, K])
    u64 data_offset, u64 data_nbytes  (int8 [N, K] row-major, relative to data_start)
    u64 scale_offset, u64 scale_nbytes (f32 [N] per output row, relative to data_start)
  pad to 64 bytes -> data_start
  data section: 64-byte aligned int8 blobs and 64-byte aligned f32 scale blobs.

Quantization policy per output channel (row of weight [N, K]):
  scale = max|w_rot row| / 127 (stored f32)
  q = clamp(round_nearest_even(w_rot / scale), -127, 127)  (0 row -> scale 0, q 0)

With --fwht-block 256 (default; 0 disables), w_rot = blockdiag(H_B) w is the
orthonormal block FWHT along K (H_B symmetric, H_B^T H_B = I); the runtime
applies the same FWHT to activation blocks before per-row int8 quantization.
--fwht-block 0 keeps the legacy unrotated per-row quantization.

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


def quantize_row(vals, k: int, fwht_block: int = 0):
    """Symmetric per-row int8 quantization. Returns (bytes[N, K] packed later, scale_f32)."""
    if fwht_block:
        import math
        row = list(vals)
        B = fwht_block
        if k % B != 0:
            raise ValueError(f"K={k} not divisible by fwht block {B}")
        for base in range(0, k, B):
            h = 1
            while h < B:
                for j0 in range(0, B, 2 * h):
                    for jj in range(h):
                        u = row[base + j0 + jj]
                        v = row[base + j0 + jj + h]
                        row[base + j0 + jj] = u + v
                        row[base + j0 + jj + h] = u - v
                h *= 2
            invb = 1.0 / math.sqrt(B)
            for jj in range(B):
                row[base + jj] *= invb
        vals = row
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


def quantize_tensor(raw: bytes, n: int, k: int, fwht_block: int = 0):
    """Quantize [N, K] fp16 bytes -> (int8 bytes [N, K], scales f32 list [N])."""
    try:
        import numpy as np

        w = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(n, k).copy()
        if fwht_block:
            if k % fwht_block != 0:
                raise ValueError(f"K={k} not divisible by fwht block {fwht_block}")
            B = fwht_block
            a = w.reshape(n, k // B, B)
            h = 1
            while h < B:
                a = a.reshape(n, k // B, B // (2 * h), 2, h)
                x = a[..., 0, :].copy()
                y = a[..., 1, :].copy()
                a[..., 0, :] = x + y
                a[..., 1, :] = x - y
                h *= 2
            w = a.reshape(n, k) * np.float32(1.0 / np.sqrt(B))
        amax = np.abs(w).max(axis=1) if k > 0 else np.zeros(n, dtype=np.float32)
        scale = (amax / np.float32(127.0)).astype(np.float32)
        inv = np.where(scale > 0, np.float32(1.0) / scale, np.float32(0.0)).astype(np.float32)
        q = np.rint(w * inv[:, None]).clip(-127.0, 127.0).astype(np.int8)
        return q.tobytes(), scale.astype(np.float32).tolist()
    except ImportError:
        pass
    fmt = f"<{k}e"
    row_bytes = k * 2
    q_out = bytearray(n * k)
    scales = []
    # Slice-unpack per row in C; Python loop only for the quantization math.
    for r in range(n):
        vals = struct.unpack_from(fmt, raw, r * row_bytes)
        qb, s = quantize_row(vals, k, fwht_block)
        q_out[r * k : (r + 1) * k] = qb
        scales.append(s)
    return bytes(q_out), scales


def align64(x: int) -> int:
    return (x + 63) & ~63


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("DEXTER_MODEL_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "dexter-1-0.8b")))
    ap.add_argument("--weights", default=None, help="weights.bin (default <model-dir>/weights.bin)")
    ap.add_argument("--manifest", default=None, help="manifest.json (default <model-dir>/manifest.json)")
    ap.add_argument("--out", default=os.environ.get("DEXTER_I8_VISION_OUT", "/tmp/dexter-i8-vision/weights_i8_vision.bin"))
    ap.add_argument(
        "--fwht-block",
        type=int,
        default=256,
        choices=[0, 256],
        help="block-wise offline FWHT rotation on K (0=legacy, default 256; runtime supports B=256)",
    )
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
            qbytes, scales = quantize_tensor(raw, n, k, args.fwht_block)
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
    header += struct.pack("<IIII", 2, len(entries), int(args.fwht_block), 0)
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
