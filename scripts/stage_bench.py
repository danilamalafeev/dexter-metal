#!/usr/bin/env python3
"""Per-stage latency profiler for a dexter-metal build directory.

Runs the build's test/parity binaries for N iterations and extracts
prep / vision / backbone / heads timings (p50/p95/min/max/mean) for a given
build dir + environment (e.g. DEXTER_LANG_INT8=1).

Sources:
  * build/dexter_parity --golden <fixture> --model-dir <model>
      -> JSON line with timings.{prep_ms,vision_frame_ms,vision_fovea_ms,
         backbone_ms,heads_ms,total_ms}. Repeated --iters times.
  * build/test_vision <fixture> --weights <weights.bin> --bench-iters N
      -> BENCH line frame_mean/med/min, fovea_mean/med/min, total_mean/min
         (also per-fixture comparison line with one timing each).
  * build/test_text <weights.bin> <fixture> --bench
      -> BENCH line lang_p50/p95 heads_p50/p95 lang_runs=... heads_runs=...
         (8 timed runs per invocation; repeated --text-iters times).

All GPU work runs under the exclusive GPU lock (/tmp/m5_gpu.lock) unless
--no-lock is passed (only use --no-lock from a parent that already holds it).

Example:
  python3 scripts/stage_bench.py --build-dir build \
    --golden-dir /Users/danilamalafeev/Documents/dexter-metal/tests/golden \
    --model-dir /Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b \
    --fixture click_save_f002 --iters 5 --env DEXTER_LANG_INT8=1
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))
from gpu_lock import GpuLock  # noqa: E402

MAIN_GOLDEN = Path("/Users/danilamalafeev/Documents/dexter-metal/tests/golden")
MAIN_MODEL = Path("/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b")


def default_golden():
    if (PROJECT / "tests" / "golden").is_dir():
        return PROJECT / "tests" / "golden"
    return MAIN_GOLDEN


def default_model():
    if (PROJECT / "models" / "dexter-1-0.8b").is_dir():
        return PROJECT / "models" / "dexter-1-0.8b"
    return MAIN_MODEL


def parse_env_list(items):
    env = {}
    for kv in items or []:
        if "=" not in kv:
            raise SystemExit(f"bad --env value (expected KEY=VAL): {kv!r}")
        k, v = kv.split("=", 1)
        env[k] = v
    return env


def percentile(sorted_vals, p):
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * p
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def stat(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {
        "n": len(s),
        "p50": round(percentile(s, 0.5), 3),
        "p95": round(percentile(s, 0.95), 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "mean": round(sum(s) / len(s), 3),
    }


def sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def discover_fixtures(golden_dir):
    names = []
    if not golden_dir.is_dir():
        return names
    for p in sorted(golden_dir.iterdir()):
        if p.is_dir() and (p / "meta.json").is_file():
            names.append(p.name)
    return names


def parse_last_json_line(stdout):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except Exception:
                continue
    return None


def run_cmd(cmd, env, cwd, timeout):
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr, round((time.perf_counter() - t0) * 1000.0, 1)
    except subprocess.TimeoutExpired:
        return -9, "", f"timeout after {timeout}s", round((time.perf_counter() - t0) * 1000.0, 1)


VISION_RE = re.compile(
    r"BENCH\s+iters=(\d+)\s+frame_mean=([\d.]+)ms\s+frame_med=([\d.]+)ms\s+frame_min=([\d.]+)ms\s+"
    r"fovea_mean=([\d.]+)ms\s+fovea_med=([\d.]+)ms\s+fovea_min=([\d.]+)ms\s+"
    r"total_mean=([\d.]+)ms\s+total_min=([\d.]+)ms"
)
TEXT_RE = re.compile(
    r"BENCH\s+(\S+)\s+lang_p50=([\d.]+)\s+lang_p95=([\d.]+)\s+heads_p50=([\d.]+)\s+"
    r"heads_p95=([\d.]+)\s+lang_runs=([\d.,]+)\s+heads_runs=([\d.,]+)"
)


def run_parity(parity_bin, fixture_dir, model_dir, iters, env, timeout):
    samples = {k: [] for k in ("prep_ms", "vision_frame_ms", "vision_fovea_ms",
                               "backbone_ms", "heads_ms", "total_ms")}
    runs = []
    errors = []
    for i in range(iters):
        rc, out, err, elapsed = run_cmd(
            [str(parity_bin), "--golden", str(fixture_dir), "--model-dir", str(model_dir)],
            env, str(PROJECT), timeout,
        )
        rec = parse_last_json_line(out)
        ok = rc == 0 and rec is not None and bool(rec.get("ok"))
        if not ok:
            errors.append(f"iter {i}: rc={rc} rec_ok={rec.get('ok') if rec else None} "
                          f"{rec.get('error') if rec else (err.strip()[-300:] or out.strip()[-300:])}")
        timings = (rec or {}).get("timings") or {}
        if timings:
            for k in samples:
                v = timings.get(k)
                if isinstance(v, (int, float)):
                    samples[k].append(float(v))
            if all(isinstance(timings.get(k), (int, float)) for k in ("vision_frame_ms", "vision_fovea_ms")):
                samples.setdefault("vision_ms", []).append(
                    float(timings["vision_frame_ms"]) + float(timings["vision_fovea_ms"])
                )
        runs.append({"iter": i, "rc": rc, "ok": ok, "elapsed_ms": elapsed,
                     "timings": timings, "error": (rec or {}).get("error")})
    return {"ok": len(errors) == 0 and len(samples["total_ms"]) > 0, "runs": runs,
            "errors": errors, "samples": samples}


def run_test_text(test_text_bin, weights_bin, fixture_dir, repeats, env, timeout):
    lang_runs, heads_runs = [], []
    p50s, p95s, hp50s, hp95s = [], [], [], []
    errors = []
    runs = []
    for i in range(repeats):
        rc, out, err, elapsed = run_cmd(
            [str(test_text_bin), str(weights_bin), str(fixture_dir), "--bench"],
            env, str(PROJECT), timeout,
        )
        if rc != 0:
            errors.append(f"run {i}: rc={rc} {err.strip()[-300:] or out.strip()[-300:]}")
        m = TEXT_RE.search(out)
        if m:
            lang_runs.extend(float(x) for x in m.group(6).split(",") if x)
            heads_runs.extend(float(x) for x in m.group(7).split(",") if x)
            p50s.append(float(m.group(2)))
            p95s.append(float(m.group(3)))
            hp50s.append(float(m.group(4)))
            hp95s.append(float(m.group(5)))
        else:
            if rc == 0:
                errors.append(f"run {i}: no BENCH line (fixture may not be 1366x768 *f002*)")
        runs.append({"run": i, "rc": rc, "matched": bool(m), "elapsed_ms": elapsed})
    return {
        "ok": len(errors) == 0 and bool(lang_runs),
        "errors": errors,
        "runs": runs,
        "lang_ms": stat(lang_runs),
        "heads_ms": stat(heads_runs),
        "lang_p50_reported": p50s,
        "lang_p95_reported": p95s,
        "heads_p50_reported": hp50s,
        "heads_p95_reported": hp95s,
    }


def run_test_vision(test_vision_bin, weights_bin, fixture_dir, bench_iters, env, timeout):
    rc, out, err, elapsed = run_cmd(
        [str(test_vision_bin), str(fixture_dir), "--weights", str(weights_bin),
         "--bench-iters", str(bench_iters)],
        env, str(PROJECT), timeout,
    )
    m = VISION_RE.search(out)
    res = {
        "ok": rc == 0 and bool(m),
        "rc": rc,
        "errors": [] if rc == 0 else [f"rc={rc} {err.strip()[-300:] or out.strip()[-300:]}"],
        "elapsed_ms": elapsed,
        "bench": None,
    }
    if m:
        res["bench"] = {
            "iters": int(m.group(1)),
            "frame_mean_ms": float(m.group(2)),
            "frame_med_ms": float(m.group(3)),
            "frame_min_ms": float(m.group(4)),
            "fovea_mean_ms": float(m.group(5)),
            "fovea_med_ms": float(m.group(6)),
            "fovea_min_ms": float(m.group(7)),
            "total_mean_ms": float(m.group(8)),
            "total_min_ms": float(m.group(9)),
        }
    elif rc == 0:
        res["errors"].append("no BENCH line in test_vision output")
    return res


def md_table(rows):
    lines = ["| stage | n | p50 ms | p95 ms | min ms | max ms | mean ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in rows:
        if not s or not s.get("n"):
            continue
        lines.append(f"| {name} | {s['n']} | {s['p50']:.2f} | {s['p95']:.2f} | "
                     f"{s['min']:.2f} | {s['max']:.2f} | {s['mean']:.2f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", default=str(PROJECT / "build"))
    ap.add_argument("--golden-dir", default=str(default_golden()))
    ap.add_argument("--model-dir", default=str(default_model()))
    ap.add_argument("--fixture", default="click_save_f002",
                    help="fixture name under golden dir (default click_save_f002 for 1366x768 bench)")
    ap.add_argument("--iters", type=int, default=5, help="dexter_parity invocations (default 5)")
    ap.add_argument("--text-iters", type=int, default=1,
                    help="test_text --bench invocations, 8 samples each (default 1)")
    ap.add_argument("--vision-iters", type=int, default=10,
                    help="test_vision --bench-iters value (default 10)")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="environment override for the binaries (repeatable)")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()

    build_dir = Path(args.build_dir)
    golden_dir = Path(args.golden_dir)
    model_dir = Path(args.model_dir)
    env_over = parse_env_list(args.env)
    env = os.environ.copy()
    env.update(env_over)

    fixture_dir = golden_dir / args.fixture
    if not (fixture_dir / "meta.json").is_file():
        names = discover_fixtures(golden_dir)
        if not names:
            raise SystemExit(f"no fixtures under {golden_dir}")
        fixture_dir = golden_dir / names[0]

    binaries = {name: build_dir / fname for name, fname in (
        ("parity", "dexter_parity"), ("test_text", "test_text"), ("test_vision", "test_vision"))}

    lock = None
    if not args.no_lock:
        lock = GpuLock()
        lock.__enter__()
    try:
        t_all = time.perf_counter()
        out = {
            "build_dir": str(build_dir),
            "golden_dir": str(golden_dir),
            "model_dir": str(model_dir),
            "fixture": fixture_dir.name,
            "env": env_over,
            "iters": args.iters,
            "text_iters": args.text_iters,
            "vision_iters": args.vision_iters,
            "binaries": {
                n: {"path": str(p), "exists": p.is_file(), "sha256": sha256_file(p) if p.is_file() else None}
                for n, p in binaries.items()
            },
            "errors": [],
        }
        # ---- parity: prep / vision / backbone / heads samples ----
        parity = None
        if not args.skip_parity:
            if binaries["parity"].is_file() and os.access(binaries["parity"], os.X_OK):
                parity = run_parity(binaries["parity"], fixture_dir, model_dir,
                                    args.iters, env, args.timeout)
            else:
                parity = {"ok": False, "errors": [f"missing parity binary: {binaries['parity']}"],
                          "samples": {}, "runs": []}
                out["errors"].append(parity["errors"][0])
            out["parity"] = parity
            if parity.get("errors"):
                out["errors"].extend(f"parity: {e}" for e in parity["errors"])

        stages = {}
        if parity and parity.get("samples"):
            s = parity["samples"]
            stages = {
                "prep": stat(s.get("prep_ms", [])),
                "vision": stat(s.get("vision_ms", [])),
                "vision_frame": stat(s.get("vision_frame_ms", [])),
                "vision_fovea": stat(s.get("vision_fovea_ms", [])),
                "backbone": stat(s.get("backbone_ms", [])),
                "heads": stat(s.get("heads_ms", [])),
                "total": stat(s.get("total_ms", [])),
            }
        out["stages"] = stages

        # ---- test_text bench (8 inner runs per invocation) ----
        if not args.skip_text:
            if binaries["test_text"].is_file() and os.access(binaries["test_text"], os.X_OK):
                weights = model_dir / "weights.bin"
                tt = run_test_text(binaries["test_text"], weights, fixture_dir,
                                   args.text_iters, env, args.timeout)
                out["test_text"] = tt
                if not tt["ok"]:
                    out["errors"].extend(f"test_text: {e}" for e in tt["errors"])
            else:
                out["test_text"] = {"ok": False, "errors": [f"missing test_text binary: {binaries['test_text']}"]}
                out["errors"].append(out["test_text"]["errors"][0])

        # ---- test_vision bench ----
        if not args.skip_vision:
            if binaries["test_vision"].is_file() and os.access(binaries["test_vision"], os.X_OK):
                weights = model_dir / "weights.bin"
                tv = run_test_vision(binaries["test_vision"], weights, fixture_dir,
                                     args.vision_iters, env, args.timeout)
                out["test_vision"] = tv
                if not tv["ok"]:
                    out["errors"].extend(f"test_vision: {e}" for e in tv["errors"])
            else:
                out["test_vision"] = {"ok": False, "errors": [f"missing test_vision binary: {binaries['test_vision']}"]}
                out["errors"].append(out["test_vision"]["errors"][0])

        out["duration_s"] = round(time.perf_counter() - t_all, 2)
        out["ok"] = not out["errors"]

        # ---- console / markdown ----
        print(f"stage_bench build={build_dir} fixture={fixture_dir.name} env={env_over} "
              f"parity_iters={args.iters} duration={out['duration_s']}s")
        if stages:
            print(md_table([
                ("prep (parity)", stages.get("prep")),
                ("vision total (parity)", stages.get("vision")),
                ("  vision frame", stages.get("vision_frame")),
                ("  vision fovea", stages.get("vision_fovea")),
                ("backbone (parity)", stages.get("backbone")),
                ("heads (parity)", stages.get("heads")),
                ("total (parity)", stages.get("total")),
            ]))
        tt = out.get("test_text")
        if tt and tt.get("ok"):
            print(f"test_text bench: lang p50={tt['lang_ms']['p50']:.2f} p95={tt['lang_ms']['p95']:.2f} "
                  f"(n={tt['lang_ms']['n']}) | heads p50={tt['heads_ms']['p50']:.2f} "
                  f"p95={tt['heads_ms']['p95']:.2f} (n={tt['heads_ms']['n']})")
        tv = out.get("test_vision")
        if tv and tv.get("ok") and tv.get("bench"):
            b = tv["bench"]
            print(f"test_vision bench: iters={b['iters']} frame med={b['frame_med_ms']:.2f} "
                  f"min={b['frame_min_ms']:.2f} | fovea med={b['fovea_med_ms']:.2f} "
                  f"min={b['fovea_min_ms']:.2f} | total mean={b['total_mean_ms']:.2f} "
                  f"min={b['total_min_ms']:.2f}")
        if out["errors"]:
            print("ERRORS:")
            for e in out["errors"]:
                print("  -", e)

        md_lines = [f"### stage_bench `{build_dir}` fixture `{fixture_dir.name}`", ""]
        if env_over:
            md_lines.append("env: `" + " ".join(f"{k}={v}" for k, v in env_over.items()) + "`")
            md_lines.append("")
        if stages:
            md_lines.append(md_table([
                ("prep", stages.get("prep")),
                ("vision total", stages.get("vision")),
                ("vision frame", stages.get("vision_frame")),
                ("vision fovea", stages.get("vision_fovea")),
                ("backbone", stages.get("backbone")),
                ("heads", stages.get("heads")),
                ("total", stages.get("total")),
            ]))
        if tt and tt.get("ok"):
            b_lines = [
                "",
                "test_text bench (inner 8 runs/invocation, pooled):",
                "",
                "| stage | n | p50 ms | p95 ms | min ms | max ms |",
                "|---|---:|---:|---:|---:|---:|",
                f"| language | {tt['lang_ms']['n']} | {tt['lang_ms']['p50']:.2f} | {tt['lang_ms']['p95']:.2f} | "
                f"{tt['lang_ms']['min']:.2f} | {tt['lang_ms']['max']:.2f} |",
                f"| heads | {tt['heads_ms']['n']} | {tt['heads_ms']['p50']:.2f} | {tt['heads_ms']['p95']:.2f} | "
                f"{tt['heads_ms']['min']:.2f} | {tt['heads_ms']['max']:.2f} |",
            ]
            md_lines.extend(b_lines)
        if tv and tv.get("ok") and tv.get("bench"):
            b = tv["bench"]
            md_lines.extend([
                "",
                f"test_vision bench ({b['iters']} iters): frame med {b['frame_med_ms']:.2f} ms "
                f"(min {b['frame_min_ms']:.2f}), fovea med {b['fovea_med_ms']:.2f} ms "
                f"(min {b['fovea_min_ms']:.2f}), total mean {b['total_mean_ms']:.2f} ms "
                f"(min {b['total_min_ms']:.2f}).",
            ])
        md = "\n".join(md_lines)
        print()
        print(md)

        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(out, indent=1))
        if args.md_out:
            Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.md_out).write_text(md + "\n")
        return 0 if out["ok"] else 1
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    sys.exit(main())
