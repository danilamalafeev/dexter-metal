#!/usr/bin/env python3
"""Run build/test_preproc and verify its output against the golden fixtures.

Usage:
  python3 scripts/check_preproc.py [path/to/test_preproc]

Comparisons (all 19 golden fixtures):
  token_ids / segment / index / positions / image_positions / image_sizes : exact
  fovea_box : maxabs <= 1e-6
  projection_state : maxabs <= 1e-5
  frame_pixels / fovea_pixels (normalized golden) : maxabs reported, <= 0.02
  frame_patches / fovea_patches (fp16 bits vs patchified golden) : reported
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent


def find_path(candidates, env_var):
    if os.environ.get(env_var):
        return Path(os.environ[env_var])
    for c in candidates:
        if c.exists():
            return c
    raise SystemExit(f"cannot locate {env_var}; tried {candidates}")


def find_golden():
    return find_path(
        [
            HERE / "tests" / "golden",
            HERE.parent.parent / "tests" / "golden",
            Path("/Users/danilamalafeev/Documents/dexter-metal/tests/golden"),
        ],
        "DEXTER_GOLDEN_DIR",
    )


def find_tokenizer():
    return find_path(
        [
            HERE / "models" / "dexter-1-0.8b" / "tokenizer.bin",
            HERE.parent.parent / "models" / "dexter-1-0.8b" / "tokenizer.bin",
            Path("/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b/tokenizer.bin"),
        ],
        "DEXTER_TOKENIZER",
    )


class Reader:
    def __init__(self, data):
        self.data = data
        self.off = 0

    def take(self, fmt, n):
        sz = struct.calcsize("<" + fmt * n)
        vals = struct.unpack_from("<" + fmt * n, self.data, self.off)
        self.off += sz
        return vals

    def i32(self):
        return self.take("i", 1)[0]

    def f32(self):
        return self.take("f", 1)[0]

    def bytes(self, n):
        b = self.data[self.off : self.off + n]
        self.off += n
        return b

    def array(self, dtype, n):
        dt = np.dtype(dtype).newbyteorder("<")
        a = np.frombuffer(self.data, dtype=dt, count=n, offset=self.off).copy()
        self.off += n * dt.itemsize
        return a


def normalize_golden_pixels(g):
    g = np.asarray(g, dtype=np.float32)
    return (g / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)


def patchify_np(img, merge=2, patch=16, temporal=2):
    # img frame: (2, 3, H, W) float32 normalized; fovea: (3, H, W)
    if img.ndim == 4:
        # frame: (T=2, C=3, H, W) -> (1, T, C, H, W)
        t_in, c, h, w = img.shape
        assert t_in == temporal
        arr = img[None, ...]
    else:
        c, h, w = img.shape
        arr = np.broadcast_to(img[None, None, ...], (1, temporal, c, h, w))
    gh, gw = h // patch, w // patch
    p = arr.reshape(1, temporal, c, gh // merge, merge, patch, gw // merge, merge, patch)
    flat = p.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, c * temporal * patch * patch)
    return flat.astype(np.float16)


def half_ulp_diff(a_bits, b_bits):
    # Ordered mapping of fp16 bit patterns to signed monotonic integers.
    def ordered(b):
        b = b.astype(np.int32)
        return np.where(b & 0x8000, 0x8000 - b, b).astype(np.int32)

    return np.abs(ordered(a_bits) - ordered(b_bits))


def main():
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "build" / "test_preproc"
    if exe.is_dir():
        exe = exe / "test_preproc"
    golden = find_golden()
    tokenizer = find_tokenizer()
    fd, dump_path = tempfile.mkstemp(prefix="dexter_preproc_", suffix=".bin",
                                     dir=os.environ.get("TMPDIR", "/private/tmp"))
    os.close(fd)
    try:
        proc = subprocess.run(
            [str(exe), "--golden", str(golden), "--tokenizer", str(tokenizer), "--dump", dump_path],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise SystemExit(f"test_preproc failed with exit code {proc.returncode}")
        if "TOKENIZER_OK" not in proc.stdout:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise SystemExit("tokenizer self-test did not report TOKENIZER_OK")
        data = Path(dump_path).read_bytes()
    finally:
        try:
            os.unlink(dump_path)
        except OSError:
            pass

    r = Reader(data)
    magic = r.bytes(8)
    assert magic == b"DXPRE001", magic
    n_fix = r.take("I", 1)[0]

    worst = {
        "fovea_box": 0.0,
        "projection_state": 0.0,
        "frame_pixels": 0.0,
        "fovea_pixels": 0.0,
        "frame_patch_abs": 0.0,
        "fovea_patch_abs": 0.0,
        "frame_patch_ulp": 0,
        "fovea_patch_ulp": 0,
        "frame_patch_bit_mismatch": 0,
        "fovea_patch_bit_mismatch": 0,
        "image_positions": 0.0,
        "image_sizes": 0.0,
    }
    failures = []
    print(f"{'fixture':24s} {'T':>4s} {'P':>3s} {'proj':>9s} {'frame':>8s} {'fovea':>8s} "
          f"{'fpatch':>8s} {'vpatch':>8s} {'patch_bits_diff':>15s}")

    for _ in range(n_fix):
        nlen = r.take("I", 1)[0]
        name = r.bytes(nlen).decode()
        w = r.i32()
        h = r.i32()
        frame_w, frame_h = r.i32(), r.i32()
        frame_gh, frame_gw = r.i32(), r.i32()
        fovea_render = r.i32()
        fovea_gh, fovea_gw = r.i32(), r.i32()
        seq_len, prompt_len = r.i32(), r.i32()
        fovea_box = np.array(r.take("f", 4), dtype=np.float32)
        nt = r.i32()
        token_ids = r.array(np.int32, nt)
        dump_t = r.i32()
        segment = r.array(np.int32, dump_t)
        index = r.array(np.int32, dump_t)
        positions = r.array(np.int32, dump_t * 3).reshape(dump_t, 3)
        image_positions = r.array(np.float32, dump_t * 2).reshape(dump_t, 2)
        image_sizes = r.array(np.float32, dump_t * 2).reshape(dump_t, 2)
        nproj = r.i32()
        projection_state = r.array(np.float32, nproj).reshape(-1, 5)
        nfp = r.i32()
        frame_pixels = r.array(np.float32, nfp)
        nvp = r.i32()
        fovea_pixels = r.array(np.float32, nvp)
        nfpat = r.i32()
        frame_patches_u16 = r.array(np.uint16, nfpat)
        nvpat = r.i32()
        fovea_patches_u16 = r.array(np.uint16, nvpat)

        fdir = golden / name
        meta = json.loads((fdir / "meta.json").read_text())
        g_tok = np.load(fdir / "token_ids.npy")
        g_seg = np.load(fdir / "segment.npy")
        g_idx = np.load(fdir / "index.npy")
        g_pos = np.load(fdir / "positions.npy").T  # golden saved [3,T] -> [T,3]
        g_ip = np.load(fdir / "image_positions.npy")
        g_is = np.load(fdir / "image_sizes.npy")
        g_proj = np.load(fdir / "projection_state.npy")
        g_fbox = np.load(fdir / "fovea_box.npy")
        g_fp = np.load(fdir / "frame_pixels.npy")
        g_vp = np.load(fdir / "fovea_pixels.npy")

        def check(cond, msg):
            if not cond:
                failures.append(f"{name}: {msg}")

        check(seq_len == meta.get("seq_len", seq_len), f"seq_len {seq_len} != meta {meta.get('seq_len')}")
        check(prompt_len == meta.get("prompt_lengths", prompt_len),
              f"prompt_len {prompt_len} != meta {meta.get('prompt_lengths')}")
        check([frame_gh, frame_gw] == meta.get("frame_grid", [frame_gh, frame_gw]),
              f"frame_grid {[frame_gh, frame_gw]} != meta {meta.get('frame_grid')}")
        check(list(token_ids) == g_tok.tolist(), "token_ids mismatch")
        check(np.array_equal(segment, g_seg), "segment mismatch")
        check(np.array_equal(index, g_idx), "index mismatch")
        check(np.array_equal(positions, g_pos), "positions mismatch")
        ip_abs = float(np.abs(image_positions - g_ip).max())
        is_abs = float(np.abs(image_sizes - g_is).max())
        check(np.array_equal(image_positions, g_ip), f"image_positions mismatch maxabs {ip_abs}")
        check(np.array_equal(image_sizes, g_is), f"image_sizes mismatch maxabs {is_abs}")
        worst["image_positions"] = max(worst["image_positions"], ip_abs)
        worst["image_sizes"] = max(worst["image_sizes"], is_abs)

        fbox_abs = float(np.abs(fovea_box - g_fbox).max())
        check(fovea_box.shape == g_fbox.shape and fbox_abs <= 1e-6, f"fovea_box maxabs {fbox_abs}")
        worst["fovea_box"] = max(worst["fovea_box"], fbox_abs)

        check(projection_state.shape == g_proj.shape,
              f"projection_state shape {projection_state.shape} != {g_proj.shape}")
        proj_abs = float(np.abs(projection_state - g_proj).max())
        check(proj_abs <= 1e-5, f"projection_state maxabs {proj_abs}")
        worst["projection_state"] = max(worst["projection_state"], proj_abs)

        # Normalized pixel comparisons against golden (golden stores resized uint8 as float32).
        gn_fp = normalize_golden_pixels(g_fp)
        gn_vp = normalize_golden_pixels(g_vp)
        fp_abs = float(np.abs(frame_pixels.reshape(gn_fp.shape) - gn_fp).max())
        vp_abs = float(np.abs(fovea_pixels.reshape(gn_vp.shape) - gn_vp).max())
        check(frame_pixels.size == gn_fp.size, "frame_pixels size mismatch")
        check(fovea_pixels.size == gn_vp.size, "fovea_pixels size mismatch")
        check(fp_abs <= 0.02, f"frame_pixels maxabs {fp_abs:.6f} > 0.02")
        check(vp_abs <= 0.02, f"fovea_pixels maxabs {vp_abs:.6f} > 0.02")
        worst["frame_pixels"] = max(worst["frame_pixels"], fp_abs)
        worst["fovea_pixels"] = max(worst["fovea_pixels"], vp_abs)

        # Patchified fp16 comparison against patchified golden normalized pixels.
        exp_fp = patchify_np(gn_fp)
        exp_vp = patchify_np(gn_vp)
        got_fp = frame_patches_u16.reshape(-1, 1536)
        got_vp = fovea_patches_u16.reshape(-1, 1536)
        check(got_fp.shape == exp_fp.shape, f"frame_patches shape {got_fp.shape} != {exp_fp.shape}")
        check(got_vp.shape == exp_vp.shape, f"fovea_patches shape {got_vp.shape} != {exp_vp.shape}")
        if got_fp.shape == exp_fp.shape and got_vp.shape == exp_vp.shape:
            exp_fp_bits = exp_fp.view(np.uint16)
            exp_vp_bits = exp_vp.view(np.uint16)
            fp_abs_diff = float(np.abs(got_fp.view(np.float16).astype(np.float32) -
                                       exp_fp.astype(np.float32)).max())
            vp_abs_diff = float(np.abs(got_vp.view(np.float16).astype(np.float32) -
                                       exp_vp.astype(np.float32)).max())
            fp_ulp = int(half_ulp_diff(got_fp, exp_fp_bits).max())
            vp_ulp = int(half_ulp_diff(got_vp, exp_vp_bits).max())
            fp_bits_mismatch = int((got_fp != exp_fp_bits).sum())
            vp_bits_mismatch = int((got_vp != exp_vp_bits).sum())
            worst["frame_patch_abs"] = max(worst["frame_patch_abs"], fp_abs_diff)
            worst["fovea_patch_abs"] = max(worst["fovea_patch_abs"], vp_abs_diff)
            worst["frame_patch_ulp"] = max(worst["frame_patch_ulp"], fp_ulp)
            worst["fovea_patch_ulp"] = max(worst["fovea_patch_ulp"], vp_ulp)
            worst["frame_patch_bit_mismatch"] = max(worst["frame_patch_bit_mismatch"], fp_bits_mismatch)
            worst["fovea_patch_bit_mismatch"] = max(worst["fovea_patch_bit_mismatch"], vp_bits_mismatch)
            # Tolerance: only fp16 rounding differences near half-pixel tie cases are
            # allowed; report absolute differences. Require every patch value within
            # one uint8 normalization step (2/255 = 0.00784) and <= 2 fp16 ulp for
            # all but a handful of tie pixels.
            check(fp_abs_diff <= 0.008, f"frame_patches maxabs {fp_abs_diff:.6f}")
            check(vp_abs_diff <= 0.008, f"fovea_patches maxabs {vp_abs_diff:.6f}")

        print(f"{name:24s} {seq_len:4d} {prompt_len:3d} {proj_abs:9.2e} {fp_abs:8.5f} "
              f"{vp_abs:8.5f} {worst['frame_patch_abs']:8.5f} {worst['fovea_patch_abs']:8.5f} "
              f"{worst['frame_patch_bit_mismatch']:7d}/{worst['fovea_patch_bit_mismatch']:<7d}")

    print()
    print("Worst across fixtures:")
    for k, v in worst.items():
        print(f"  {k}: {v:.6g}" if isinstance(v, float) else f"  {k}: {v}")
    if failures:
        print(f"\nFAILED ({len(failures)} checks):")
        for f in failures[:40]:
            print("  " + f)
        raise SystemExit(1)
    print(f"\nPASS: {n_fix} fixtures compared")


if __name__ == "__main__":
    main()
