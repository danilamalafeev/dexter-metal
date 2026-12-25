#!/usr/bin/env python3
"""Convert Dexter-1-0.8B (safetensors FP32) into a compact mmap-ready binary.

Zero third-party dependencies: parses the safetensors header itself and uses
numpy only for dtype conversion (falls back to struct if numpy is absent).

Outputs (OUT_DIR):
  weights.bin     mmap-ready weights (fp16 backbone + fp32 sensitive/heads)
  manifest.json   tensor table (name, shape, dtype, offset, nbytes)
  tokenizer.bin   compact BPE tokenizer (vocab + merges as id pairs)
  model_settings.json, config.json copies
"""
import argparse
import json
import os
import struct
import sys

MAGIC_W = b"DXT1WGT\x00"
MAGIC_T = b"DXT1TOK\x00"
VERSION = 1

FP32_SUFFIXES_MLX = (
    "A_log",
    "dt_bias",
    "layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "language.norm.weight",
    "linear_attn.norm.weight",
)
HEAD_PREFIXES = (
    "model.pointer_head.",
    "model.task_status_head.",
    "model.step_expert.",
    "model.head_tokens.",
)
EXCLUDE_PREFIXES = ("model.vlm_with_expert.vlm.lm_head.",)


def mlx_mapped_name(key: str) -> str:
    """Mirror dexter_mlx.backbone.map_checkpoint_key for suffix checks."""
    vlm = "model.vlm_with_expert.vlm.model."
    if key.startswith(vlm + "language_model."):
        return "language." + key[len(vlm + "language_model.") :]
    if key.startswith(vlm + "visual."):
        return "visual." + key[len(vlm + "visual.") :]
    return key


def is_fp32(key: str) -> bool:
    if key.startswith(HEAD_PREFIXES):
        return True
    name = mlx_mapped_name(key)
    return name.endswith(FP32_SUFFIXES_MLX)


def read_safetensors(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        for key in sorted(k for k in hdr if k != "__metadata__"):
            meta = hdr[key]
            yield key, meta["dtype"], meta["shape"], base + meta["data_offsets"][0], meta["data_offsets"][1] - meta["data_offsets"][0]


def f32_to_f16(src: bytes) -> bytes:
    try:
        import numpy as np

        a = np.frombuffer(src, dtype=np.float32)
        return a.astype(np.float16).tobytes()
    except ImportError:
        out = bytearray(len(src) // 2)
        n = len(src) // 4
        for i in range(n):
            (v,) = struct.unpack_from("<f", src, i * 4)
            struct.pack_into("<e", out, i * 2, v)
        return bytes(out)


def squeeze_shape(shape, keep_ones=False):
    if not keep_ones:
        shape = [d for d in shape if d != 1]
    return shape


def convert_weights(src_safetensors: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    entries = []
    blobs = []
    data_offset = 0
    with open(src_safetensors, "rb") as f:
        for key, dtype, shape, off, size in read_safetensors(src_safetensors):
            if any(key.startswith(p) for p in EXCLUDE_PREFIXES):
                continue
            f.seek(off)
            raw = f.read(size)
            assert dtype == "F32", (key, dtype)
            new_shape = list(shape)
            # patch_embed: [768,3,2,16,16] -> [768,1536]
            if key == "model.vlm_with_expert.vlm.model.visual.patch_embed.proj.weight":
                new_shape = [shape[0], int(size // 4 // shape[0])]
            # conv1d: [6144,1,4] -> [6144,4]
            if key.endswith("linear_attn.conv1d.weight"):
                new_shape = [shape[0], shape[2]]
                assert shape[1] == 1
            fp32 = is_fp32(key)
            out_dtype = "f32" if fp32 else "f16"
            out_raw = raw if fp32 else f32_to_f16(raw)
            expect = 1
            for d in new_shape:
                expect *= d
            eb = 4 if fp32 else 2
            assert len(out_raw) == expect * eb, (key, len(out_raw), expect * eb)
            pad = (-data_offset) % 64
            if pad:
                blobs.append(b"\x00" * pad)
                data_offset += pad
            entries.append(
                {
                    "name": key,
                    "shape": new_shape,
                    "dtype": out_dtype,
                    "offset": data_offset,
                    "nbytes": len(out_raw),
                }
            )
            blobs.append(out_raw)
            data_offset += len(out_raw)

    header = bytearray()
    header += MAGIC_W
    header += struct.pack("<II", VERSION, len(entries))
    for e in entries:
        nb = e["name"].encode()
        dt = 0 if e["dtype"] == "f32" else 1
        header += struct.pack("<I", len(nb)) + nb
        header += struct.pack("<I", len(e["shape"]))
        for d in e["shape"]:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", dt, e["offset"])
        header += struct.pack("<Q", e["nbytes"])
    data_start = (len(header) + 63) // 64 * 64
    header += b"\x00" * (data_start - len(header))
    with open(os.path.join(out_dir, "weights.bin"), "wb") as out:
        out.write(header)
        for b in blobs:
            out.write(b)
    with open(os.path.join(out_dir, "manifest.json"), "w") as out:
        json.dump({"version": VERSION, "data_start": data_start, "tensors": entries}, out, indent=0)
    print(f"wrote weights.bin: {len(entries)} tensors, {data_start + data_offset} bytes ({data_start=} data={data_offset})")


def byte_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def convert_tokenizer(processor_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    tj = json.load(open(os.path.join(processor_dir, "tokenizer.json")))
    vocab = tj["model"]["vocab"]
    n_vocab = max(vocab.values()) + 1
    id_to_tok = [None] * n_vocab
    for tok, tid in vocab.items():
        id_to_tok[tid] = tok
    assert all(t is not None for t in id_to_tok)
    merges = tj["model"]["merges"]
    merge_pairs = []
    for m in merges:
        if isinstance(m, str):
            a, b = m.split(" ")
        else:
            a, b = m
        merge_pairs.append((vocab[a], vocab[b]))
    buf = bytearray()
    buf += MAGIC_T + struct.pack("<II", VERSION, n_vocab)
    for tok in id_to_tok:
        b = tok.encode("utf-8")
        buf += struct.pack("<I", len(b)) + b
    added = tj.get("added_tokens", [])
    buf += struct.pack("<I", len(added))
    for a in added:
        b = a["content"].encode("utf-8")
        buf += struct.pack("<II", a["id"], len(b)) + b
    buf += struct.pack("<I", len(merge_pairs))
    for a, b in merge_pairs:
        buf += struct.pack("<ii", a, b)
    with open(os.path.join(out_dir, "tokenizer.bin"), "wb") as out:
        out.write(buf)
    print(f"wrote tokenizer.bin: vocab={n_vocab} merges={len(merge_pairs)} added={len(added)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("DEXTER_MODEL_RAW", "/tmp/dexter-model"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tokenizer-only", action="store_true")
    args = ap.parse_args()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = args.out_dir or os.path.join(here, "models", "dexter-1-0.8b")
    convert_tokenizer(os.path.join(args.model_dir, "processor"), out_dir)
    if not args.tokenizer_only:
        convert_weights(os.path.join(args.model_dir, "pretrained_model", "model.safetensors"), out_dir)
        import shutil

        for f in ("model_settings.json", "config.json"):
            src = os.path.join(args.model_dir, f)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(out_dir, f))


if __name__ == "__main__":
    main()
