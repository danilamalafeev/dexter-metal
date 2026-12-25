#!/usr/bin/env python3
"""Convert the Dexter Qwen3.5-0.8B language-backbone linears to W8A8 INT8.

Reads the compact fp16 weights.bin + manifest.json produced by convert_dexter.py
and writes a single mmap-ready sidecar with per-output-channel symmetric int8
weights (W8A8) for the big language-backbone linear layers:

  GDN (18 layers): in_proj_qkv (6144x1024), in_proj_z (2048x1024),
                   out_proj (1024x2048)
  FullAttn (6 layers): q_proj (4096x1024), k_proj/v_proj (512x1024),
                       o_proj (1024x2048)
  MLP (24 layers): gate_proj/up_proj (3584x1024), down_proj (1024x3584)

Tiny in_proj_a / in_proj_b (16x1024) are left to the fp16 path.

Quantization: per-output-channel symmetric
  scale_w[n] = max_k |w_rot[n,k]| / 127      (stored as float32)
  q[n,k]     = clamp(rint(w_rot[n,k] / scale_w[n]), -127, 127)   (int8, RNE)

Optional offline block-wise FWHT rotation (--fwht-block 128|256, default 256):
  w_rot = blockdiag(H_B) w, where H_B is the orthonormal Walsh-Hadamard
  matrix (H_B^T H_B = I, symmetric) applied along K within each block of B
  elements. The runtime applies the same FWHT to each activation token block
  before per-token symmetric int8 quantization, so x_rot . w_rot = x . w while
  spreading channel outliers over the whole block (K is divisible by 256 for
  every backbone linear). --fwht-block 0 keeps the unrotated per-row scheme.

Sidecar format (little-endian, all offsets from start of file, 64-byte aligned
data section; layout mirrors weights.bin so it can be mmap'd):
  magic      8 bytes  "DXI8LANG"
  u32        version = 1
  u32        n_tensors
  u32        quant_mode = 1 (unrotated), 3 (FWHT B=256)
  u32        reserved = 0
  per tensor:
    u32      name_len
    bytes    name (utf-8)
    u32      ndim
    u64[ndim] shape (row-major [N, K] for 2D linears)
    u64      data_offset   (int8 weights, row-major [N,K], N*K bytes)
    u64      data_nbytes
    u64      scale_offset  (float32 scales, [N], 4*N bytes)
    u64      scale_nbytes
    u32      scale_dtype = 0 (float32)
    u32      reserved = 0
  <zero pad to 64-byte boundary>
  tensor int8 data + fp32 scale blocks at the recorded offsets

Stdlib only: uses numpy when importable for speed (like convert_dexter.py),
with a pure-stdlib struct/array fallback if numpy is absent.
"""
import argparse
import json
import os
import struct
import sys

MAGIC = b"DXI8LANG"
VERSION = 1
QUANT_MODE = 1

WEIGHTS_MAGIC = b"DXT1WGT\x00"
LAYER_PREFIX = "model.vlm_with_expert.vlm.model.language_model.layers."

# suffix -> short op name used by --skip patterns / runtime DEXTER_LANG_INT8_SKIP
BIG_SUFFIXES = {
    "linear_attn.in_proj_qkv.weight": "in_proj_qkv",
    "linear_attn.in_proj_z.weight": "in_proj_z",
    "linear_attn.out_proj.weight": "out_proj",
    "self_attn.q_proj.weight": "q_proj",
    "self_attn.k_proj.weight": "k_proj",
    "self_attn.v_proj.weight": "v_proj",
    "self_attn.o_proj.weight": "o_proj",
    "mlp.gate_proj.weight": "gate_proj",
    "mlp.up_proj.weight": "up_proj",
    "mlp.down_proj.weight": "down_proj",
}
OP_NAMES = sorted(set(BIG_SUFFIXES.values()))
GDN_OPS = {"in_proj_qkv", "in_proj_z", "out_proj"}
ATTN_OPS = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP_OPS = {"gate_proj", "up_proj", "down_proj"}


def is_full_attention(layer: int) -> bool:
    return (layer % 4) == 3


def parse_layer_linear(name: str):
    """Return (layer, op) for a big backbone linear name, else None."""
    if not name.startswith(LAYER_PREFIX):
        return None
    rest = name[len(LAYER_PREFIX) :]
    dot = rest.find(".")
    if dot < 0:
        return None
    lstr, suffix = rest[:dot], rest[dot + 1 :]
    try:
        layer = int(lstr)
    except ValueError:
        return None
    op = BIG_SUFFIXES.get(suffix)
    if op is None:
        return None
    return layer, op


def parse_skip_patterns(spec: str):
    pats = []
    for raw in (spec or "").split(","):
        t = raw.strip().lower()
        if t and t not in ("none", "0"):
            pats.append(t)
    return pats


def should_skip(layer: int, op: str, patterns) -> bool:
    """Match --skip patterns; same semantics as runtime DEXTER_LANG_INT8_SKIP.

    Tokens: all | <op> | layerN | layerN.<op> | gdn | linear_attn |
            full_attn | attn | mlp
    """
    full = is_full_attention(layer)
    for p in patterns:
        if p == "all":
            return True
        if p in OP_NAMES:
            if p == op:
                return True
            continue
        if p in ("gdn", "linear_attn"):
            if (not full) and op in GDN_OPS:
                return True
            continue
        if p in ("full_attn", "attn"):
            if full and op in ATTN_OPS:
                return True
            continue
        if p == "mlp":
            if op in MLP_OPS:
                return True
            continue
        if p.startswith("layer"):
            body = p[5:]
            if "." in body:
                lnum_s, lop = body.split(".", 1)
            else:
                lnum_s, lop = body, None
            try:
                lnum = int(lnum_s)
            except ValueError:
                continue
            if lnum != layer:
                continue
            if lop is None or lop == op:
                return True
    return False


def read_weights_header(path: str):
    """Parse weights.bin header; returns (data_start, {name: entry})."""
    with open(path, "rb") as f:
        base_probe = f.read(8)
        if base_probe != WEIGHTS_MAGIC:
            raise ValueError(f"bad weights magic in {path}")
        version, n = struct.unpack("<II", f.read(8))
        if version != 1:
            raise ValueError(f"unsupported weights version {version}")
        entries = {}
        # read sequentially; track pos for header length
        pos = 16
        for _ in range(n):
            (name_len,) = struct.unpack("<I", f.read(4))
            pos += 4
            name = f.read(name_len).decode("utf-8")
            pos += name_len
            (ndim,) = struct.unpack("<I", f.read(4))
            pos += 4
            if ndim > 8:
                raise ValueError("bad ndim")
            shape = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
            pos += 8 * ndim
            dtype, off, nbytes = struct.unpack("<IQQ", f.read(20))
            pos += 20
            entries[name] = {
                "shape": shape,
                "dtype": int(dtype),
                "offset": int(off),
                "nbytes": int(nbytes),
            }
    data_start = (pos + 63) // 64 * 64
    return data_start, entries


def cross_check_manifest(manifest_path: str, entries, data_start: int):
    if not manifest_path or not os.path.isfile(manifest_path):
        return
    try:
        m = json.load(open(manifest_path))
    except Exception as e:
        print(f"warning: cannot parse manifest {manifest_path}: {e}", file=sys.stderr)
        return
    if int(m.get("data_start", data_start)) != data_start:
        print(
            f"warning: manifest data_start={m.get('data_start')} != header {data_start}",
            file=sys.stderr,
        )
    mt = {t["name"]: t for t in m.get("tensors", [])}
    if len(mt) != len(entries):
        print(
            f"warning: manifest tensor count {len(mt)} != weights.bin {len(entries)}",
            file=sys.stderr,
        )
    checked = 0
    for name, e in entries.items():
        t = mt.get(name)
        if t is None:
            continue
        checked += 1
        if (
            list(t.get("shape", [])) != e["shape"]
            or int(t.get("offset", -1)) != e["offset"]
            or int(t.get("nbytes", -1)) != e["nbytes"]
        ):
            raise ValueError(f"manifest mismatch for {name}: manifest={t} header={e}")
    if checked == 0 and mt:
        raise ValueError("manifest and weights.bin share no tensor names")


def fwht_inplace_rows_numpy(w, block: int):
    """Block-wise orthonormal FWHT along the last axis (in place on float32 array)."""
    import numpy as np

    if block <= 0:
        return w
    n, k = w.shape
    if k % block != 0:
        raise ValueError(f"K={k} not divisible by fwht block {block}")
    a = w.reshape(n, k // block, block)
    h = 1
    while h < block:
        a = a.reshape(n, k // block, block // (2 * h), 2, h)
        x = a[..., 0, :].copy()
        y = a[..., 1, :].copy()
        a[..., 0, :] = x + y
        a[..., 1, :] = x - y
        h *= 2
    return a.reshape(n, k) * np.float32(1.0 / np.sqrt(block))


def quantize_fp16_rows_numpy(raw: bytes, n: int, k: int, fwht_block: int = 0):
    import numpy as np

    w = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(n, k).copy()
    if fwht_block:
        w = fwht_inplace_rows_numpy(w, fwht_block)
    amax = np.abs(w).max(axis=1) if k > 0 else np.zeros(n, dtype=np.float32)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    inv = np.where(scale > 0, np.float32(1.0) / scale, np.float32(0.0)).astype(np.float32)
    q = np.rint(w * inv[:, None]).clip(-127.0, 127.0).astype(np.int8)
    return q.tobytes(), scale.astype("<f4").tobytes()


def quantize_fp16_rows_stdlib(raw: bytes, n: int, k: int, fwht_block: int = 0):
    """Pure-stdlib fallback (slow): struct/array based per-row quantize."""
    import math
    from array import array

    if fwht_block and k % fwht_block != 0:
        raise ValueError(f"K={k} not divisible by fwht block {fwht_block}")
    out_q = bytearray(n * k)
    out_s = bytearray(n * 4)
    half = array("e")
    half.frombytes(raw)
    if sys.byteorder != "little":
        half.byteswap()
    inv_sqrt_b = 1.0 / math.sqrt(fwht_block) if fwht_block else 1.0
    for i in range(n):
        row = [float(v) for v in half[i * k : (i + 1) * k]]
        if fwht_block:
            B = fwht_block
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
                for jj in range(B):
                    row[base + jj] *= inv_sqrt_b
        amax = 0.0
        for v in row:
            a = abs(v)
            if a > amax:
                amax = a
        scale = amax / 127.0
        # round scale to float32 value used for both sides
        (scale32,) = struct.unpack("<f", struct.pack("<f", scale))
        inv = (1.0 / scale32) if scale32 > 0.0 else 0.0
        struct.pack_into("<f", out_s, i * 4, scale32)
        base = i * k
        for j, v in enumerate(row):
            r = v * inv
            # round-to-nearest-even (Python max/round semantics near .5)
            q = int(round(r))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            out_q[base + j] = q & 0xFF
    return bytes(out_q), bytes(out_s)


def fwht_quant_mode(fwht_block: int) -> int:
    if fwht_block == 0:
        return 1
    if fwht_block == 256:
        return 3
    raise ValueError(f"unsupported fwht block {fwht_block} (use 0 or 256)")


def convert(weights_path, manifest_path, out_path, skip_patterns, fwht_block=256):
    data_start, entries = read_weights_header(weights_path)
    cross_check_manifest(manifest_path, entries, data_start)
    quant_mode = fwht_quant_mode(fwht_block)

    try:
        import numpy as np  # noqa: F401

        use_numpy = True
    except ImportError:
        use_numpy = False
        print("note: numpy not available; using slow stdlib quantizer", file=sys.stderr)

    selected = []
    for name in sorted(entries):
        parsed = parse_layer_linear(name)
        if parsed is None:
            continue
        layer, op = parsed
        if should_skip(layer, op, skip_patterns):
            continue
        e = entries[name]
        if len(e["shape"]) != 2:
            raise ValueError(f"unexpected shape for {name}: {e['shape']}")
        if e["dtype"] != 1:
            raise ValueError(f"expected fp16 tensor for {name}")
        n, k = int(e["shape"][0]), int(e["shape"][1])
        if e["nbytes"] != n * k * 2:
            raise ValueError(f"size mismatch for {name}")
        selected.append((name, layer, op, n, k, e))

    if not selected:
        raise ValueError("no language backbone linears selected for quantization")

    out_entries = []
    blobs = []  # (offset placeholder handled later, bytes)
    # Build header first to know its length; entries store offsets assigned
    # after header size is known.
    names_enc = [name.encode("utf-8") for name, *_ in selected]
    header_len = 24
    for ne in names_enc:
        header_len += 4 + len(ne) + 4 + 8 * 2 + 8 * 4 + 4 + 4
    cursor = (header_len + 63) // 64 * 64

    with open(weights_path, "rb") as f:
        for idx, (name, layer, op, n, k, e) in enumerate(selected):
            f.seek(data_start + e["offset"])
            raw = f.read(n * k * 2)
            if len(raw) != n * k * 2:
                raise ValueError(f"truncated weights for {name}")
            if use_numpy:
                qbytes, sbytes = quantize_fp16_rows_numpy(raw, n, k, fwht_block)
            else:
                qbytes, sbytes = quantize_fp16_rows_stdlib(raw, n, k, fwht_block)
            data_off = cursor
            cursor = (cursor + len(qbytes) + 63) // 64 * 64
            scale_off = cursor
            cursor = (cursor + len(sbytes) + 63) // 64 * 64
            out_entries.append(
                {
                    "name": name,
                    "shape": [n, k],
                    "data_offset": data_off,
                    "data_nbytes": len(qbytes),
                    "scale_offset": scale_off,
                    "scale_nbytes": len(sbytes),
                    "qbytes": qbytes,
                    "sbytes": sbytes,
                }
            )
            print(
                f"[{idx + 1}/{len(selected)}] quantized {name} [{n},{k}] "
                f"int8={len(qbytes)} scales={len(sbytes)}",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    hdr = bytearray()
    hdr += MAGIC
    hdr += struct.pack("<IIII", VERSION, len(out_entries), quant_mode, 0)
    for ent, ne in zip(out_entries, names_enc):
        hdr += struct.pack("<I", len(ne)) + ne
        hdr += struct.pack("<I", len(ent["shape"]))
        for d in ent["shape"]:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack(
            "<QQQQII",
            ent["data_offset"],
            ent["data_nbytes"],
            ent["scale_offset"],
            ent["scale_nbytes"],
            0,  # scale_dtype = float32
            0,
        )
    assert len(hdr) <= out_entries[0]["data_offset"]
    hdr += b"\x00" * (out_entries[0]["data_offset"] - len(hdr))

    # Write in offset order (data then scales, both already in increasing order).
    total_bytes = max(e["scale_offset"] + e["scale_nbytes"] for e in out_entries)
    with open(out_path, "wb") as out:
        out.write(hdr)
        written = len(hdr)
        for ent in out_entries:
            for off, payload in (
                (ent["data_offset"], ent["qbytes"]),
                (ent["scale_offset"], ent["sbytes"]),
            ):
                if off < written:
                    raise RuntimeError("internal offset ordering error")
                if off > written:
                    out.write(b"\x00" * (off - written))
                out.write(payload)
                written = off + len(payload)
        if written < total_bytes:
            out.write(b"\x00" * (total_bytes - written))

    total_q = sum(e["data_nbytes"] for e in out_entries)
    total_s = sum(e["scale_nbytes"] for e in out_entries)
    print(
        f"wrote {out_path}: {len(out_entries)} tensors, int8={total_q} bytes, "
        f"scales={total_s} bytes, file={os.path.getsize(out_path)} bytes"
    )


def main():
    ap = argparse.ArgumentParser(description="Quantize Dexter language backbone linears to W8A8 int8 sidecar")
    default_model = os.environ.get("DEXTER_MODEL_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "dexter-1-0.8b"))
    ap.add_argument("--weights", default=os.path.join(default_model, "weights.bin"))
    ap.add_argument("--manifest", default=None, help="manifest.json (default: alongside --weights)")
    ap.add_argument("--out", default=os.environ.get("DEXTER_I8_LANG_OUT", "/tmp/dexter-i8-lang/weights_i8_lang.bin"))
    ap.add_argument(
        "--skip",
        default="",
        help="comma-separated patterns to omit (all, <op>, layerN, layerN.<op>, gdn, attn, mlp; default none)",
    )
    ap.add_argument(
        "--fwht-block",
        type=int,
        default=256,
        choices=[0, 256],
        help="block-wise offline FWHT rotation on K (0=off, default 256; runtime supports B=256)",
    )
    args = ap.parse_args()
    manifest = args.manifest or os.path.join(os.path.dirname(args.weights), "manifest.json")
    tmp_out = args.out + ".tmp"
    convert(args.weights, manifest, tmp_out, parse_skip_patterns(args.skip), args.fwht_block)
    os.replace(tmp_out, args.out)


if __name__ == "__main__":
    sys.exit(main())
