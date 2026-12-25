#!/usr/bin/env python3
"""One-command preparation of SteelmanLabs/Dexter-1-0.8B for dexter-metal.

Downloads the official Hugging Face files (stdlib urllib, resumed/skipped if
already present), converts the FP32 safetensors into mmap weights + compact
tokenizer, and generates the FWHT-rotated W8A8 sidecars used by the default
hybrid engine.  Existing outputs are kept unless --force is given.

  python3 scripts/prepare_model.py                 # downloads -> models/dexter-1-0.8b
  python3 scripts/prepare_model.py --raw-dir /tmp/dexter-model
"""
import argparse
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = "SteelmanLabs/Dexter-1-0.8B"
BASE = f"https://huggingface.co/{REPO}/resolve/main/"
FILES = [
    "config.json",
    "model_settings.json",
    "pretrained_model/config.json",
    "pretrained_model/model.safetensors",
    "pretrained_model/policy_preprocessor_step_5_normalizer_processor.safetensors",
    "processor/chat_template.jinja",
    "processor/config.json",
    "processor/merges.txt",
    "processor/preprocessor_config.json",
    "processor/tokenizer.json",
    "processor/tokenizer_config.json",
    "processor/video_preprocessor_config.json",
    "processor/vocab.json",
]
OUTPUTS = ["weights.bin", "manifest.json", "tokenizer.bin", "weights_i8_lang.bin", "weights_i8_vision.bin"]


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dexter-metal/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done % (64 << 20) < (1 << 20):
                print(f"  {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    tmp.replace(dest)


def main():
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=None, help="raw Hugging Face snapshot dir (default /tmp/dexter-model or models/.../raw)")
    ap.add_argument("--out-dir", default=str(here / "models" / "dexter-1-0.8b"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    raw_env = os.environ.get("DEXTER_MODEL_RAW", "/tmp/dexter-model")
    raw = Path(args.raw_dir) if args.raw_dir else (Path(raw_env) if Path(raw_env, "pretrained_model", "model.safetensors").is_file() else out / "raw")

    if not args.force and all((out / f).is_file() for f in OUTPUTS):
        print(f"already prepared: {out} (use --force to rebuild)")
        return 0

    missing = [f for f in FILES if not (raw / f).is_file()]
    if missing:
        print(f"downloading {REPO} into {raw} ({len(missing)} files missing) ...", flush=True)
        for f in missing:
            download(BASE + f, raw / f)
    else:
        print(f"using existing raw files in {raw}")

    print("converting weights/tokenizer ...", flush=True)
    subprocess.check_call([sys.executable, str(here / "scripts" / "convert_dexter.py"), "--model-dir", str(raw), "--out-dir", str(out)])
    print("converting FWHT W8A8 language sidecar ...", flush=True)
    subprocess.check_call([
        sys.executable, str(here / "scripts" / "convert_int8_lang.py"),
        "--weights", str(out / "weights.bin"), "--manifest", str(out / "manifest.json"),
        "--out", str(out / "weights_i8_lang.bin"),
    ])
    print("converting FWHT W8A8 vision sidecar ...", flush=True)
    subprocess.check_call([
        sys.executable, str(here / "scripts" / "convert_int8_vision.py"),
        "--model-dir", str(out), "--out", str(out / "weights_i8_vision.bin"),
    ])
    print(f"model ready in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
