#!/usr/bin/env python3
"""Run build/dexter_parity over all golden fixtures and aggregate PASS/FAIL.

Stdlib only. Example:
  python3 scripts/check_parity.py
  python3 scripts/check_parity.py --filter click_save --report-only
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
MAIN_GOLDEN = Path(os.environ.get("DEXTER_GOLDEN_DIR", str(PROJECT / "tests" / "golden")))
MAIN_MODEL = Path(os.environ.get("DEXTER_MODEL_DIR", str(PROJECT / "models" / "dexter-1-0.8b")))


def default_golden():
    if (PROJECT / "tests" / "golden").is_dir():
        return PROJECT / "tests" / "golden"
    return MAIN_GOLDEN


def default_model():
    if (PROJECT / "models" / "dexter-1-0.8b").is_dir():
        return PROJECT / "models" / "dexter-1-0.8b"
    return MAIN_MODEL


def discover_fixtures(golden_dir: Path):
    names = []
    manifest = golden_dir / "manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text())
            for f in data.get("fixtures", []):
                out = f.get("out_dir") or f.get("fire_id")
                if out and (golden_dir / out / "meta.json").is_file() and out not in names:
                    names.append(out)
        except Exception:
            pass
    for p in sorted(golden_dir.iterdir()):
        if p.is_dir() and (p / "meta.json").is_file() and p.name not in names:
            names.append(p.name)
    return names


def fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def parse_json_line(stdout: str):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except Exception:
                continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-dir", default=str(default_golden()))
    ap.add_argument("--model-dir", default=str(default_model()))
    ap.add_argument("--binary", default=str(PROJECT / "build" / "dexter_parity"))
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--summary", default=None, help="summary JSON output (default build/parity_summary.json)")
    ap.add_argument("--filter", default=None, help="only fixtures whose name contains this substring")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--from-golden-vit", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--json-lines", action="store_true", help="print raw parity JSON lines instead of table")
    args = ap.parse_args()

    binary = Path(args.binary)
    golden_dir = Path(args.golden_dir)
    if not binary.is_file() or not (binary.stat().st_mode & 0o111):
        print(f"ERROR: parity binary not built/executable: {binary}", file=sys.stderr)
        return 2
    if not golden_dir.is_dir():
        print(f"ERROR: golden dir not found: {golden_dir}", file=sys.stderr)
        return 2
    names = discover_fixtures(golden_dir)
    if args.filter:
        names = [n for n in names if args.filter in n]
    if not names:
        print(f"ERROR: no fixtures found under {golden_dir}", file=sys.stderr)
        return 2

    dump_dir = Path(args.dump_dir) if args.dump_dir else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)

    results = []
    t_start = time.time()
    for name in names:
        fdir = golden_dir / name
        cmd = [str(binary), "--golden", str(fdir), "--model-dir", args.model_dir]
        if args.report_only:
            cmd.append("--report-only")
        if args.from_golden_vit:
            cmd.append("--from-golden-vit")
        if args.no_vision:
            cmd.append("--no-vision")
        if dump_dir:
            cmd += ["--dump-prefix", str(dump_dir / name)]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            rc = proc.returncode
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            rc = -9
            stdout, stderr = "", f"timeout after {args.timeout}s"
        elapsed_ms = (time.time() - t0) * 1000.0
        rec = parse_json_line(stdout)
        if rec is None:
            rec = {
                "fixture": name,
                "scenario": "",
                "ok": False,
                "error": (stderr.strip().splitlines()[-1] if stderr.strip() else f"rc={rc}, no JSON output"),
                "gates": {},
            }
        rec["_rc"] = rc
        rec["_elapsed_ms"] = round(elapsed_ms, 2)
        if stderr.strip() and rec.get("error") is None:
            rec["_stderr_tail"] = stderr.strip().splitlines()[-1]
        results.append(rec)

        if args.json_lines:
            print(json.dumps(rec))
        else:
            gates = rec.get("gates", {})
            lay = rec.get("layout", {})
            pix = rec.get("pixels", {})
            vis = rec.get("vision", {})
            hid = rec.get("hidden", {})
            heads = rec.get("heads", {})
            status_char = "PASS" if rec.get("ok") else "FAIL"
            line = (
                f"{name:26s} {status_char}  "
                f"lay={fmt(gates.get('layout_exact'))} "
                f"pix={fmt(max(pix.get('frame_maxAbs', 0) or 0, pix.get('fovea_maxAbs', 0) or 0))} "
                f"vit={fmt(vis.get('frame_maxAbs'))} "
                f"hid={fmt(hid.get('maxAbs'))} "
                f"ptrpx={fmt(heads.get('pointer_px_max'))} "
                f"gest={fmt(heads.get('gesture'))}/{fmt(heads.get('golden_gesture'))} "
                f"stat={fmt(heads.get('step_status'))} "
                f"act={fmt(heads.get('actions_maxAbs'))} "
                f"{rec['_elapsed_ms']:.0f}ms"
            )
            if rec.get("error"):
                line += f"  ERROR: {rec['error']}"
            elif rec.get("_stderr_tail"):
                line += f"  [stderr: {rec['_stderr_tail']}]"
            print(line)
        if args.fail_fast and not rec.get("ok"):
            break

    if not args.json_lines:
        print()
    n_total = len(results)
    n_pass = sum(1 for r in results if r.get("ok"))
    n_fail = n_total - n_pass
    summary = {
        "golden_dir": str(golden_dir),
        "binary": str(binary),
        "model_dir": args.model_dir,
        "report_only": args.report_only,
        "from_golden_vit": args.from_golden_vit,
        "no_vision": args.no_vision,
        "total": n_total,
        "passed": n_pass,
        "failed": n_fail,
        "ok": n_fail == 0,
        "wall_s": round(time.time() - t_start, 3),
        "fixtures": results,
    }
    summary_path = Path(args.summary) if args.summary else PROJECT / "build" / "parity_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"SUMMARY: {n_pass}/{n_total} passed ({n_fail} failed) -> {summary_path}")
    if n_fail and not args.report_only:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
