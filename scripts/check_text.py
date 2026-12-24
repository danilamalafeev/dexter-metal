#!/usr/bin/env python3
"""Validate Track 3 TextEngine (backbone + heads + decode) against golden fixtures.

Runs build/test_text once over all fixtures under scripts/gpu_lock.py, checks
parity thresholds and prints a summary + timing. Stdlib only.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = (ROOT / ".." / "..").resolve()


def parse_results(stdout: str):
    results = []
    bench = None
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            parts = line.split()
            rec = {"id": parts[1]}
            for p in parts[2:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    try:
                        rec[k] = float(v)
                    except ValueError:
                        rec[k] = v
            results.append(rec)
        elif line.startswith("BENCH "):
            parts = line.split()
            rec = {"id": parts[1]}
            for p in parts[2:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    rec[k] = v
            bench = rec
    return results, bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(MAIN / "models" / "dexter-1-0.8b" / "weights.bin"))
    ap.add_argument("--golden", default=str(MAIN / "tests" / "golden"))
    ap.add_argument("--binary", default=str(ROOT / "build" / "test_text"))
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--validate", action="store_true",
                    help="set MTL_SHADER_VALIDATION=1 for the test run")
    args = ap.parse_args()

    if not args.skip_build:
        subprocess.run([str(ROOT / "scripts" / "build_track3.sh")], check=True, cwd=ROOT)

    golden = Path(args.golden)
    fixtures = sorted(str(p) for p in golden.iterdir() if p.is_dir() and (p / "meta.json").is_file())
    if not fixtures:
        print(f"no golden fixtures in {golden}", file=sys.stderr)
        return 2
    cmd = [str(Path(args.binary)), str(args.weights), *fixtures]
    if not args.no_bench:
        cmd.append("--bench")
    env = dict(os.environ)
    if args.validate:
        env["MTL_SHADER_VALIDATION"] = "1"
    else:
        env.pop("MTL_SHADER_VALIDATION", None)
    lock = str(ROOT / "scripts" / "gpu_lock.py")
    proc = subprocess.run(
        [sys.executable, lock, "--", *cmd],
        capture_output=True, text=True, env=env, cwd=ROOT,
    )
    sys.stdout.write(proc.stdout)
    if proc.stderr.strip():
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print(f"test_text exited rc={proc.returncode}", file=sys.stderr)
        return 1

    results, bench = parse_results(proc.stdout)
    if len(results) != len(fixtures):
        print(f"expected {len(fixtures)} results, got {len(results)}", file=sys.stderr)
        return 1

    thresholds = {
        "bb_mean": ("<", 0.01),
        "bb_cos": (">", 0.9995),
        "bb_max": ("<", 0.25),
        "emb_max": ("<", 1e-3),
        "hd_ptr": ("<", 1e-3),
        "hd_sp": ("<", 1e-3),
        "hd_sl": ("<", 1e-2),
        "hd_gl": ("<", 1e-2),
        "hd_act": ("<", 1e-3),
        "full_ptr": ("<", 1e-2),
        "full_sp": ("<", 1e-2),
        "full_sl": ("<", 2e-2),
        "full_gl": ("<", 2e-2),
        "full_act": ("<", 1e-2),
    }
    failures = []
    print("\n| fixture | seq | bb_max | bb_mean | bb_cos | emb_max | hd_ptr | full_ptr | full_sp | full_gest |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(f"| {r['id']} | {int(r['seq'])} | {r['bb_max']:.4g} | {r['bb_mean']:.4g} | "
              f"{r['bb_cos']:.8f} | {r['emb_max']:.3g} | {r['hd_ptr']:.3g} | {r['full_ptr']:.3g} | "
              f"{r['full_sp']:.3g} | {int(r['full_gest'])} |")
        for k, (op, th) in thresholds.items():
            v = r.get(k)
            if v is None:
                failures.append(f"{r['id']}: missing {k}")
                continue
            ok = (v < th) if op == "<" else (v > th)
            if not ok:
                failures.append(f"{r['id']}: {k}={v} fails {op}{th}")
        if int(r.get("hd_gest_ok", 0)) != 1:
            failures.append(f"{r['id']}: heads-golden gesture mismatch")
        if int(r.get("full_gest_ok", 0)) != 1:
            failures.append(f"{r['id']}: full gesture mismatch")

    def agg(key, fn=min):
        return fn(r[key] for r in results)

    print(f"\nFixtures: {len(results)}  "
          f"bb_mean max={agg('bb_mean', max):.5g}  bb_max max={agg('bb_max', max):.5g}  "
          f"bb_cos min={agg('bb_cos'):.8f}")
    print(f"Heads(golden hidden): ptr max={agg('hd_ptr', max):.3g}  sp max={agg('hd_sp', max):.3g}  "
          f"sl max={agg('hd_sl', max):.3g}  gl max={agg('hd_gl', max):.3g}  "
          f"actions max={agg('hd_act', max):.3g}  gesture exact={all(int(r['hd_gest_ok']) for r in results)}")
    print(f"Full run(): ptr max={agg('full_ptr', max):.3g}  sp max={agg('full_sp', max):.3g}  "
          f"sl max={agg('full_sl', max):.3g}  gl max={agg('full_gl', max):.3g}  "
          f"actions max={agg('full_act', max):.3g}  gesture exact={all(int(r['full_gest_ok']) for r in results)}")
    print(f"Embeds max diff over fixtures={agg('emb_max', max):.3g}")
    if bench:
        print(f"Timing (1366x768, {bench['id']}): language p50={bench['lang_p50']} ms "
              f"p95={bench['lang_p95']} ms | heads p50={bench['heads_p50']} ms "
              f"p95={bench['heads_p95']} ms")
        print(f"  language runs: {bench.get('lang_runs')}")
    if failures:
        print(f"\nFAIL ({len(failures)}):")
        for f in failures:
            print("  " + f)
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
