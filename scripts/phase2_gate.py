#!/usr/bin/env python3
"""Phase-2 candidate verification + A/B gate orchestrator for dexter-metal.

Runs all verification phases for a candidate build/server under a single
exclusive GPU lock acquisition (one lock for the whole gate; children are told
not to re-lock):

  (a) 19-fixture full parity     (scripts/check_parity.py -> <workdir>/build/dexter_parity)
  (b) WS trace replay            (scripts/replay_ws_trace.py --server-cmd ...)
  (c) official dexter_client e2e (scripts/run_e2e_client.py --server-cmd ...)
  (d) N-step stability           (scripts/run_500_steps.py --steps N --server-cmd ...)
  (e) shader validation          (MTL_SHADER_VALIDATION=1 rc=0: test_preproc,
                                  test_vision, test_text, dexter_parity, 3-step smoke)
  (f) interleaved A/B benchmark  (scripts/bench_ab.py --ab vs /tmp/dexter_baseline_server)

Prints a consolidated PASS/FAIL table, writes a JSON report and a markdown
summary.

Example (full gate, 500 steps):
  python3 scripts/phase2_gate.py \
    --workdir /Users/danilamalafeev/Documents/dexter-metal/.worktrees/w2_lang_int8 \
    --candidate-cmd "/.../w2_lang_int8/build/dexter-server --host 127.0.0.1 --port {port} --weights-dir /Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b --keep-running" \
    --env DEXTER_LANG_INT8=1 \
    --steps 500 --trials 3 --frames 120

Plumbing check (fast):
  python3 scripts/phase2_gate.py --workdir . --steps 30 --trials 1 --frames 90
"""
import argparse
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
MAIN_GOLDEN = Path("/Users/danilamalafeev/Documents/dexter-metal/tests/golden")
MAIN_MODEL = Path("/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b")
sys.path.insert(0, str(PROJECT / "scripts"))
from gpu_lock import GpuLock  # noqa: E402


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


def last_json_line(stdout):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except Exception:
                continue
    return None


def run_cmd(cmd, env, cwd, timeout, log_path):
    """Run a subprocess, tee output to log file, return dict."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(cmd, env=env, cwd=str(cwd), capture_output=True, text=True,
                              timeout=timeout)
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = ((exc.stderr or "") if isinstance(exc.stderr, str) else "") + f"\nTIMEOUT after {timeout}s"
    elapsed = time.perf_counter() - t0
    try:
        log_path.write_text(f"$ {' '.join(shlex.quote(str(c)) for c in cmd)}\n"
                            f"[rc={rc} elapsed={elapsed:.2f}s]\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n")
    except Exception:
        pass
    return {
        "cmd": [str(c) for c in cmd],
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_s": round(elapsed, 2),
        "stdout": stdout,
        "stderr": stderr,
        "log": str(log_path),
    }


def phase_result(status, ok, details, log=None, extra=None):
    r = {"status": status, "ok": ok, "details": details}
    if log:
        r["log"] = log
    if extra:
        r["extra"] = extra
    return r


def run_parity_phase(args, golden_dir, model_dir, report_dir, base_env, cand_env):
    parity_bin = Path(args.parity_binary) if args.parity_binary else Path(args.workdir) / "build" / "dexter_parity"
    if not parity_bin.is_file() or not os.access(parity_bin, os.X_OK):
        return phase_result("FAIL", False, f"parity binary missing: {parity_bin}",
                            extra={"binary": str(parity_bin)})
    summary_path = report_dir / "parity_summary.json"
    log_path = report_dir / "logs" / "parity.log"
    cmd = [sys.executable, str(PROJECT / "scripts" / "check_parity.py"),
           "--binary", str(parity_bin),
           "--golden-dir", str(golden_dir),
           "--model-dir", str(model_dir),
           "--summary", str(summary_path)]
    env = base_env.copy()
    env.update(cand_env)
    r = run_cmd(cmd, env, PROJECT, args.timeout_parity, log_path)
    summary = None
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text())
        except Exception:
            summary = None
    ok = r["rc"] == 0 and summary is not None and bool(summary.get("ok"))
    total = summary.get("total") if summary else None
    passed = summary.get("passed") if summary else None
    failed = summary.get("failed") if summary else None
    details = f"{passed}/{total} fixtures passed" if summary else f"rc={r['rc']} (no summary)"
    if summary and failed:
        bad = [f.get("fixture") for f in summary.get("fixtures", []) if not f.get("ok")]
        details += f" failed={bad}"
    return phase_result("PASS" if ok else "FAIL", ok, details, log=str(log_path), extra={
        "binary": str(parity_bin), "binary_sha256": sha256_file(parity_bin),
        "total": total, "passed": passed, "failed": failed,
        "wall_s": summary.get("wall_s") if summary else None,
        "summary_path": str(summary_path),
    })


def run_replay_phase(args, golden_dir, report_dir, base_env, cand_env, cand_cmd):
    log_path = report_dir / "logs" / "replay.log"
    server_log = report_dir / "logs" / "replay_server.log"
    cmd = [sys.executable, str(PROJECT / "scripts" / "replay_ws_trace.py"),
           "--golden-dir", str(golden_dir),
           "--server-cmd", cand_cmd,
           "--server-cwd", str(args.workdir),
           "--log", str(server_log),
           "--action-timeout", "120"]
    for k, v in cand_env.items():
        cmd += ["--server-env", f"{k}={v}"]
    env = base_env.copy()
    r = run_cmd(cmd, env, PROJECT, args.timeout_replay, log_path)
    rec = last_json_line(r["stdout"])
    ok = r["rc"] == 0 and rec is not None and bool(rec.get("ok"))
    details = (f"actions={rec.get('actions')} obs_acks={rec.get('obs_acks')} "
               f"max_ptr_px={rec.get('max_pointer_px')} errors={len(rec.get('errors', []))}"
               if rec else f"rc={r['rc']} no JSON result")
    if rec and rec.get("errors"):
        details += f" first_error={rec['errors'][0]}"
    return phase_result("PASS" if ok else "FAIL", ok, details, log=str(log_path),
                        extra={"result": rec, "server_log": str(server_log)})


def run_e2e_phase(args, report_dir, base_env, cand_env, cand_cmd):
    log_path = report_dir / "logs" / "e2e.log"
    server_log = report_dir / "logs" / "e2e_server.log"
    cmd = [sys.executable, str(PROJECT / "scripts" / "run_e2e_client.py"),
           "--server-cmd", cand_cmd,
           "--server-cwd", str(args.workdir),
           "--log", str(server_log)]
    for k, v in cand_env.items():
        cmd += ["--server-env", f"{k}={v}"]
    r = run_cmd(cmd, base_env.copy(), PROJECT, args.timeout_e2e, log_path)
    rec = last_json_line(r["stdout"])
    ok = r["rc"] == 0 and rec is not None and bool(rec.get("ok"))
    if rec:
        details = (f"model={rec.get('model')} protocol={rec.get('protocol_version')} "
                   f"batch={rec.get('batch_status')} frames={rec.get('frames_sent')} "
                   f"errors={len(rec.get('errors', []))}")
        if rec.get("errors"):
            details += f" first_error={rec['errors'][0]}"
    else:
        details = f"rc={r['rc']} no JSON result"
    return phase_result("PASS" if ok else "FAIL", ok, details, log=str(log_path),
                        extra={"result": rec, "server_log": str(server_log)})


def run_steps_phase(args, report_dir, base_env, cand_env, cand_cmd):
    log_path = report_dir / "logs" / "steps.log"
    server_log = report_dir / "logs" / "steps_server.log"
    cmd = [sys.executable, str(PROJECT / "scripts" / "run_500_steps.py"),
           "--server-cmd", cand_cmd,
           "--server-cwd", str(args.workdir),
           "--log", str(server_log),
           "--steps", str(args.steps),
           "--quiet-samples"]
    for k, v in cand_env.items():
        cmd += ["--server-env", f"{k}={v}"]
    r = run_cmd(cmd, base_env.copy(), PROJECT, args.timeout_steps, log_path)
    rec = last_json_line(r["stdout"])
    ok = (r["rc"] == 0 and rec is not None and bool(rec.get("ok"))
          and rec.get("steps") == args.steps)
    if rec:
        rss = rec.get("rss", {})
        lat = rec.get("latency_ms", {})
        sig = rec.get("sigterm", {})
        details = (f"steps={rec.get('steps')}/{args.steps} lat_p50={lat.get('median')}ms "
                   f"lat_p95={lat.get('p95')}ms rss_peak={rss.get('peak_kb')}KB "
                   f"growth={rss.get('growth_pct')}% close={sig.get('close_code')} "
                   f"errors={len(rec.get('errors', []))}")
        if rec.get("errors"):
            details += f" first_error={rec['errors'][0]}"
    else:
        details = f"rc={r['rc']} no JSON result"
    return phase_result("PASS" if ok else "FAIL", ok, details, log=str(log_path),
                        extra={"result": rec, "server_log": str(server_log)})


def run_validation_phase(args, golden_dir, model_dir, fixture_dir, report_dir,
                         base_env, cand_env, cand_cmd):
    """validate_shaders.sh equivalent: MTL_SHADER_VALIDATION=1 rc=0 per check."""
    vlog_dir = report_dir / "validation_logs"
    vlog_dir.mkdir(parents=True, exist_ok=True)
    venv = base_env.copy()
    venv.update(cand_env)
    venv["MTL_SHADER_VALIDATION"] = "1"
    venv.pop("MTL_DEBUG_LAYER", None)
    venv.pop("MTL_DEBUG_LAYER_WAIT_FOR_VALIDATION", None)

    build_dir = Path(args.workdir) / "build"
    model_dir = Path(model_dir)
    checks = []

    def add_check(name, status, detail, log=None):
        checks.append({"name": name, "status": status, "detail": detail, "log": log})

    # 1) test_preproc
    bin_pre = build_dir / "test_preproc"
    if bin_pre.is_file() and os.access(bin_pre, os.X_OK):
        dump = vlog_dir / "preproc_dump.bin"
        r = run_cmd([str(bin_pre), "--golden", str(golden_dir),
                     "--tokenizer", str(model_dir / "tokenizer.bin"), "--dump", str(dump)],
                    venv, args.workdir, args.timeout_validation_each,
                    vlog_dir / "test_preproc.log")
        try:
            dump.unlink()
        except Exception:
            pass
        add_check("test_preproc", "PASS" if r["rc"] == 0 else "FAIL",
                  f"rc={r['rc']} ({r['elapsed_s']}s)", str(vlog_dir / "test_preproc.log"))
    else:
        add_check("test_preproc", "SKIP", f"missing {bin_pre}")

    # 2) test_vision
    bin_vis = build_dir / "test_vision"
    if bin_vis.is_file() and os.access(bin_vis, os.X_OK):
        cmd = [str(bin_vis), str(fixture_dir), "--weights", str(model_dir / "weights.bin"),
               "--bench-iters", "2"]
        r = run_cmd(cmd, venv, args.workdir, args.timeout_validation_each,
                    vlog_dir / "test_vision.log")
        add_check("test_vision", "PASS" if r["rc"] == 0 else "FAIL",
                  f"rc={r['rc']} ({r['elapsed_s']}s)", str(vlog_dir / "test_vision.log"))
    else:
        add_check("test_vision", "SKIP", f"missing {bin_vis}")

    # 3) test_text
    bin_txt = build_dir / "test_text"
    if bin_txt.is_file() and os.access(bin_txt, os.X_OK):
        r = run_cmd([str(bin_txt), str(model_dir / "weights.bin"), str(fixture_dir)],
                    venv, args.workdir, args.timeout_validation_each,
                    vlog_dir / "test_text.log")
        add_check("test_text", "PASS" if r["rc"] == 0 else "FAIL",
                  f"rc={r['rc']} ({r['elapsed_s']}s)", str(vlog_dir / "test_text.log"))
    else:
        add_check("test_text", "SKIP", f"missing {bin_txt}")

    # 4) dexter_parity first fixture
    parity_bin = Path(args.parity_binary) if args.parity_binary else build_dir / "dexter_parity"
    if parity_bin.is_file() and os.access(parity_bin, os.X_OK):
        r = run_cmd([str(parity_bin), "--golden", str(fixture_dir), "--model-dir", str(model_dir)],
                    venv, args.workdir, args.timeout_validation_each,
                    vlog_dir / "dexter_parity_first_fixture.log")
        rec = last_json_line(r["stdout"])
        ok = r["rc"] == 0 and rec is not None and bool(rec.get("ok"))
        add_check("dexter_parity_first_fixture", "PASS" if ok else "FAIL",
                  f"rc={r['rc']} ok={rec.get('ok') if rec else None} ({r['elapsed_s']}s)",
                  str(vlog_dir / "dexter_parity_first_fixture.log"))
    else:
        add_check("dexter_parity_first_fixture", "SKIP", f"missing {parity_bin}")

    # 5) 3-step server smoke under validation
    smoke_log = vlog_dir / "server_smoke_3steps.log"
    smoke_server_log = vlog_dir / "server_smoke_server.log"
    cmd = [sys.executable, str(PROJECT / "scripts" / "run_500_steps.py"),
           "--server-cmd", cand_cmd,
           "--server-cwd", str(args.workdir),
           "--log", str(smoke_server_log),
           "--steps", "3", "--requests-every", "4", "--pacing-ms", "0",
           "--sample-every", "1", "--quiet-samples",
           "--server-env", "MTL_SHADER_VALIDATION=1"]
    for k, v in cand_env.items():
        cmd += ["--server-env", f"{k}={v}"]
    r = run_cmd(cmd, venv, PROJECT, args.timeout_validation_each, smoke_log)
    rec = last_json_line(r["stdout"])
    ok = r["rc"] == 0 and rec is not None and bool(rec.get("ok"))
    add_check("server_smoke_3steps", "PASS" if ok else "FAIL",
              f"rc={r['rc']} ok={rec.get('ok') if rec else None} ({r['elapsed_s']}s)",
              str(smoke_log))

    fails = [c for c in checks if c["status"] == "FAIL"]
    skips = [c for c in checks if c["status"] == "SKIP"]
    ran = [c for c in checks if c["status"] == "PASS"]
    ok = len(fails) == 0 and len(ran) > 0
    details = f"{len(ran)} passed, {len(fails)} failed, {len(skips)} skipped"
    if fails:
        details += " failed=" + ",".join(c["name"] for c in fails)
    return phase_result("PASS" if ok else "FAIL", ok, details, log=str(vlog_dir),
                        extra={"checks": checks})


def run_ab_phase(args, model_dir, report_dir, base_env, cand_env, cand_cmd):
    ab_json = report_dir / "ab.json"
    ab_md = report_dir / "ab.md"
    log_path = report_dir / "logs" / "ab.log"
    baseline_cmd = args.baseline_cmd or (
        f"/tmp/dexter_baseline_server --host 127.0.0.1 --port {{port}} "
        f"--weights-dir {model_dir} --keep-running"
    )
    cmd = [sys.executable, str(PROJECT / "scripts" / "bench_ab.py"), "--ab",
           "--baseline-cmd", baseline_cmd,
           "--candidate-cmd", cand_cmd,
           "--baseline-cwd", str(args.baseline_cwd) if args.baseline_cwd else str(PROJECT),
           "--candidate-cwd", str(args.workdir),
           "--trials", str(args.trials),
           "--frames", str(args.frames),
           "--request-every", str(args.request_every),
           "--log-dir", str(report_dir / "ab_logs"),
           "--json-out", str(ab_json),
           "--md-out", str(ab_md),
           "--no-lock"]
    for k, v in cand_env.items():
        cmd += ["--candidate-env", f"{k}={v}"]
    for k, v in parse_env_list(args.baseline_env).items():
        cmd += ["--baseline-env", f"{k}={v}"]
    env = base_env.copy()
    r = run_cmd(cmd, env, PROJECT, args.timeout_ab, log_path)
    rec = None
    if ab_json.is_file():
        try:
            rec = json.loads(ab_json.read_text())
        except Exception:
            rec = None
    if rec is None:
        return phase_result("FAIL", False, f"rc={r['rc']} no ab.json", log=str(log_path),
                            extra={"stderr_tail": r["stderr"][-1000:]})
    comparison = rec.get("comparison", {})
    speedup = comparison.get("client_p50_speedup")
    ok = bool(rec.get("ok")) and r["rc"] == 0
    if args.min_speedup > 0 and (speedup is None or speedup < args.min_speedup):
        ok = False
    details = (f"client p50 {rec['baseline']['client_latency_ms'].get('p50')} -> "
               f"{rec['candidate']['client_latency_ms'].get('p50')} ms "
               f"(speedup {speedup}x), infer p50 {comparison.get('infer_p50_speedup')}x, "
               f"rss {rec['candidate'].get('peak_rss_mb')}MB")
    if args.min_speedup > 0 and speedup is not None and speedup < args.min_speedup:
        details += f" BELOW min-speedup {args.min_speedup}"
    return phase_result("PASS" if ok else "FAIL", ok, details, log=str(log_path),
                        extra={"result": rec, "ab_md": str(ab_md)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate-cmd", default=None,
                    help="server command template with {port} (default <workdir>/build/dexter-server ...)")
    ap.add_argument("--workdir", default=str(PROJECT), help="candidate worktree/build dir")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="candidate environment override (repeatable)")
    ap.add_argument("--baseline-cmd", default=None,
                    help="baseline server cmd for A/B (default /tmp/dexter_baseline_server ...)")
    ap.add_argument("--baseline-cwd", default=None)
    ap.add_argument("--baseline-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--golden-dir", default=str(default_golden()))
    ap.add_argument("--model-dir", default=str(default_model()))
    ap.add_argument("--parity-binary", default=None, help="override build/dexter_parity path")
    ap.add_argument("--steps", type=int, default=500, help="stability steps (default 500)")
    ap.add_argument("--trials", type=int, default=3, help="A/B trials per arm (default 3)")
    ap.add_argument("--frames", type=int, default=120, help="A/B frames per trial (default 120)")
    ap.add_argument("--request-every", type=int, default=4)
    ap.add_argument("--min-speedup", type=float, default=0.0,
                    help="if >0, require client p50 speedup >= this for PASS (default 0 = not enforced)")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-steps", action="store_true")
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--skip-ab", action="store_true")
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--timeout-parity", type=float, default=900.0)
    ap.add_argument("--timeout-replay", type=float, default=300.0)
    ap.add_argument("--timeout-e2e", type=float, default=300.0)
    ap.add_argument("--timeout-steps", type=float, default=900.0)
    ap.add_argument("--timeout-validation-each", type=float, default=300.0)
    ap.add_argument("--timeout-ab", type=float, default=900.0)
    args = ap.parse_args()

    workdir = Path(args.workdir).resolve()
    if not workdir.is_dir():
        raise SystemExit(f"workdir not found: {workdir}")
    golden_dir = Path(args.golden_dir).resolve()
    model_dir = Path(args.model_dir).resolve()
    cand_env = parse_env_list(args.env)
    base_env = os.environ.copy()
    base_env["DEXTER_GPU_LOCKED"] = "1"

    cand_cmd = args.candidate_cmd or (
        f"{workdir / 'build' / 'dexter-server'} --host 127.0.0.1 --port {{port}} "
        f"--weights-dir {model_dir} --keep-running"
    )
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = Path(args.report_dir) if args.report_dir else workdir / "build" / f"phase2_gate_{stamp}"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_out = Path(args.json_out) if args.json_out else report_dir / "phase2_gate_report.json"
    md_out = Path(args.md_out) if args.md_out else report_dir / "phase2_gate_summary.md"

    fixtures = discover_fixtures(golden_dir)
    if not fixtures:
        raise SystemExit(f"no golden fixtures under {golden_dir}")
    fixture_dir = golden_dir / fixtures[0]

    # Candidate binary hash (first token of command, resolved against workdir if relative).
    try:
        first = shlex.split(cand_cmd.replace("{port}", "1"))[0]
        p = Path(first)
        if not p.is_absolute():
            p = workdir / p
        cand_sha = sha256_file(p) if p.is_file() else None
        cand_bin = str(p)
    except Exception:
        cand_sha, cand_bin = None, None

    lock = None
    lock_t0 = time.perf_counter()
    if not args.no_lock:
        lock = GpuLock()
        lock.__enter__()
    lock_wait_s = round(time.perf_counter() - lock_t0, 2)

    t0 = time.perf_counter()
    phases = {}
    try:
        print(f"[gate] workdir={workdir} env={cand_env} lock_wait={lock_wait_s}s", flush=True)
        print(f"[gate] candidate: {cand_cmd}", flush=True)
        print(f"[gate] report_dir={report_dir}", flush=True)

        if not args.skip_parity:
            print("[gate] (a) full parity ...", flush=True)
            phases["parity"] = run_parity_phase(args, golden_dir, model_dir, report_dir, base_env, cand_env)
            print(f"[gate]   {phases['parity']['status']}: {phases['parity']['details']}", flush=True)
        else:
            phases["parity"] = phase_result("SKIP", True, "skipped by --skip-parity")

        if not args.skip_replay:
            print("[gate] (b) WS trace replay ...", flush=True)
            phases["replay"] = run_replay_phase(args, golden_dir, report_dir, base_env, cand_env, cand_cmd)
            print(f"[gate]   {phases['replay']['status']}: {phases['replay']['details']}", flush=True)
        else:
            phases["replay"] = phase_result("SKIP", True, "skipped by --skip-replay")

        if not args.skip_e2e:
            print("[gate] (c) official dexter_client e2e ...", flush=True)
            phases["e2e"] = run_e2e_phase(args, report_dir, base_env, cand_env, cand_cmd)
            print(f"[gate]   {phases['e2e']['status']}: {phases['e2e']['details']}", flush=True)
        else:
            phases["e2e"] = phase_result("SKIP", True, "skipped by --skip-e2e")

        if not args.skip_steps:
            print(f"[gate] (d) {args.steps}-step stability ...", flush=True)
            phases["steps"] = run_steps_phase(args, report_dir, base_env, cand_env, cand_cmd)
            print(f"[gate]   {phases['steps']['status']}: {phases['steps']['details']}", flush=True)
        else:
            phases["steps"] = phase_result("SKIP", True, "skipped by --skip-steps")

        if not args.skip_validation:
            print("[gate] (e) shader validation equivalents ...", flush=True)
            phases["validation"] = run_validation_phase(
                args, golden_dir, model_dir, fixture_dir, report_dir, base_env, cand_env, cand_cmd)
            print(f"[gate]   {phases['validation']['status']}: {phases['validation']['details']}", flush=True)
        else:
            phases["validation"] = phase_result("SKIP", True, "skipped by --skip-validation")

        if not args.skip_ab:
            print(f"[gate] (f) A/B bench ({args.trials} trials x {args.frames} frames) ...", flush=True)
            phases["ab"] = run_ab_phase(args, model_dir, report_dir, base_env, cand_env, cand_cmd)
            print(f"[gate]   {phases['ab']['status']}: {phases['ab']['details']}", flush=True)
        else:
            phases["ab"] = phase_result("SKIP", True, "skipped by --skip-ab")

        duration_s = round(time.perf_counter() - t0, 2)
        failed = [name for name, p in phases.items() if p["status"] == "FAIL"]
        overall = "PASS" if not failed else "FAIL"

        report = {
            "overall": overall,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "duration_s": duration_s,
            "lock_wait_s": lock_wait_s,
            "locked": not args.no_lock,
            "workdir": str(workdir),
            "candidate_cmd": cand_cmd,
            "candidate_binary": cand_bin,
            "candidate_sha256": cand_sha,
            "candidate_env": cand_env,
            "baseline_cmd": args.baseline_cmd,
            "baseline_env": parse_env_list(args.baseline_env),
            "golden_dir": str(golden_dir),
            "model_dir": str(model_dir),
            "steps": args.steps,
            "trials": args.trials,
            "frames": args.frames,
            "request_every": args.request_every,
            "min_speedup": args.min_speedup,
            "phases": phases,
            "failed_phases": failed,
            "report_dir": str(report_dir),
            "json_report": str(json_out),
            "markdown_summary": str(md_out),
        }
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=1))

        # ---- markdown summary ----
        md = [f"## Phase-2 gate: **{overall}**", "",
              f"- workdir: `{workdir}`",
              f"- candidate: `{cand_cmd}`",
              f"- env: `{cand_env}`",
              f"- binary sha256: `{cand_sha}`",
              f"- duration: {duration_s}s (lock wait {lock_wait_s}s)",
              f"- golden/model: `{golden_dir}` / `{model_dir}`", "",
              "| phase | status | details |",
              "|---|---|---|"]
        for name in ("parity", "replay", "e2e", "steps", "validation", "ab"):
            if name not in phases:
                continue
            p = phases[name]
            md.append(f"| {name} | {p['status']} | {p['details'].replace('|', '/')} |")
        ab_phase = phases.get("ab", {})
        if ab_phase.get("extra", {}).get("result"):
            ab = ab_phase["extra"]["result"]
            base = ab["baseline"]
            cand = ab["candidate"]
            comp = ab["comparison"]
            md += ["", "### A/B benchmark detail", "",
                   "| metric | A baseline | B candidate | speedup |",
                   "|---|---:|---:|---:|",
                   f"| client p50 (ms) | {base['client_latency_ms'].get('p50')} | "
                   f"{cand['client_latency_ms'].get('p50')} | {comp.get('client_p50_speedup')}x |",
                   f"| client p95 (ms) | {base['client_latency_ms'].get('p95')} | "
                   f"{cand['client_latency_ms'].get('p95')} | {comp.get('client_p95_speedup')}x |",
                   f"| infer p50 (ms) | {base['server_inference_ms'].get('p50')} | "
                   f"{cand['server_inference_ms'].get('p50')} | {comp.get('infer_p50_speedup')}x |",
                   f"| infer p95 (ms) | {base['server_inference_ms'].get('p95')} | "
                   f"{cand['server_inference_ms'].get('p95')} | {comp.get('infer_p95_speedup')}x |",
                   f"| peak RSS (MB) | {base.get('peak_rss_mb')} | {cand.get('peak_rss_mb')} | - |",
                   f"| ready (s) | {base.get('ready_s')} | {cand.get('ready_s')} | - |"]
        md += ["", f"JSON report: `{json_out}`"]
        md_text = "\n".join(md)
        md_out.write_text(md_text + "\n")

        print()
        print(md_text)
        print()
        print(json.dumps({"overall": overall, "failed_phases": failed,
                          "duration_s": duration_s, "json_report": str(json_out),
                          "markdown_summary": str(md_out)}))
        return 0 if overall == "PASS" else 1
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    sys.exit(main())
