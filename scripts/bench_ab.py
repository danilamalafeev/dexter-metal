#!/usr/bin/env python3
"""Lock-guarded latency benchmark + interleaved A/B benchmark for dexter-server.

Drives a server with a synthetic 30 Hz thin client using the official protocol
module (vla_protocol), with a single outstanding model request at a time:
an obs is sent with request=True only when the client is not awaiting an
actions reply and at least `--request-every` frames have elapsed since the
last request (matches the real client's request_stride=4 pacing under slow
inference).

Reports client-observed latency (request obs send -> actions received) and
server inference_ms with p50/p95/min/max/mean, peak RSS, startup/ready time,
handshake and warmup time.

Single run:
  python3 scripts/bench_ab.py --label fp16 \
    --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir /abs/models/dexter-1-0.8b --keep-running" \
    --frames 120 --request-every 4
  python3 scripts/bench_ab.py --label official --official --frames 90

Interleaved A/B (3 alternating trials per arm by default):
  python3 scripts/bench_ab.py --ab \
    --baseline-cmd "/tmp/dexter_baseline_server --host 127.0.0.1 --port {port} --weights-dir ... --keep-running" \
    --candidate-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir ... --keep-running" \
    --candidate-env DEXTER_LANG_INT8=1 --trials 3 --frames 120
"""
import argparse
import hashlib
import io
import json
import math
import os
import shlex
import socket
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
REF_DIR = os.environ.get("DEXTER_REF_DIR", "/tmp/dexter-ref")
sys.path.insert(0, REF_DIR + "/src")
sys.path.insert(0, REF_DIR + "/src/interfaces")
sys.path.insert(0, REF_DIR + "/src/client")
sys.path.insert(0, str(PROJECT / "scripts"))
from gpu_lock import GpuLock  # noqa: E402

MAIN_MODEL = Path(os.environ.get("DEXTER_MODEL_DIR", str(PROJECT / "models" / "dexter-1-0.8b")))
LOCAL_MODEL = PROJECT / "models" / "dexter-1-0.8b"


def default_model_dir():
    return LOCAL_MODEL if LOCAL_MODEL.is_dir() else MAIN_MODEL


def baseline_server_cmd():
    return (
        f"/tmp/dexter_baseline_server --host 127.0.0.1 --port {{port}} "
        f"--weights-dir {default_model_dir()} --keep-running"
    )


def default_server_cmd():
    return (
        f"{PROJECT / 'build' / 'dexter-server'} --host 127.0.0.1 --port {{port}} "
        f"--weights-dir {default_model_dir()} --keep-running"
    )


def parse_env_list(items):
    env = {}
    for kv in items or []:
        if "=" not in kv:
            raise SystemExit(f"bad --env value (expected KEY=VAL): {kv!r}")
        k, v = kv.split("=", 1)
        env[k] = v
    return env


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_frame(w, h, idx):
    """Deterministic synthetic desktop JPEG frame (same style as run_500_steps)."""
    import numpy as np
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (w, h), (240, 242, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 40], fill=(40, 44, 60))
    d.rectangle([int(w * 0.1), int(h * 0.2), int(w * 0.4), int(h * 0.5)], fill=(90, 130, 200))
    d.rectangle([int(w * 0.55), int(h * 0.3), int(w * 0.9), int(h * 0.7)], outline=(120, 120, 120), width=3)
    x = int((0.2 + 0.6 * ((idx % 60) / 60.0)) * w)
    y = int(0.5 * h)
    d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=(250, 30, 30))
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(idx)
    arr = (arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16)).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=50)
    return buf.getvalue()


def rss_kb(pid):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, timeout=3).strip()
        return int(out) if out else 0
    except Exception:
        return 0


class RssSampler(threading.Thread):
    """Sample process RSS in the background to capture the true peak."""

    def __init__(self, pid, interval=0.1):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.peak_kb = 0
        self._stop_evt = threading.Event()
        self._t0 = time.perf_counter()

    def run(self):
        while not self._stop_evt.is_set():
            kb = rss_kb(self.pid)
            if kb > self.peak_kb:
                self.peak_kb = kb
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=1.0)
        kb = rss_kb(self.pid)
        if kb > self.peak_kb:
            self.peak_kb = kb
        return self.peak_kb


def stat(vals):
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {
        "n": len(s),
        "p50": round(statistics.median(s), 2),
        "p95": round(percentile(s, 0.95), 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
        "mean": round(sum(s) / len(s), 2),
    }


def percentile(sorted_vals, p):
    """Linear-interpolated percentile on a sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * p
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def run_client(url, frames, request_every, timeout_s=20.0, poll_s=0.002):
    """30 Hz single-outstanding-request client.

    Returns dict with latency / inference ms lists plus handshake timings.
    """
    import websockets.sync.client
    import msgpack  # noqa: F401
    from vla_protocol import messages as thin
    from vla_protocol import Rect

    lat = []
    infer = []
    n_actions = 0
    errors = []
    n = len(frames)
    req_fids = []
    out = {
        "lat": lat,
        "infer": infer,
        "actions": 0,
        "errors": errors,
        "connect_s": None,
        "warmup_s": None,
        "handshake_s": None,
        "frames_sent": 0,
        "requests_sent": 0,
    }
    t0 = time.perf_counter()
    with websockets.sync.client.connect(url, compression=None, max_size=None, open_timeout=30) as ws:
        ws.send(thin.encode(thin.ConfigMessage("0.1.5", "macos")))
        cfg = thin.decode(ws.recv())
        t_cfg = time.perf_counter()
        out["connect_s"] = round(t_cfg - t0, 3)
        w, h = 1366, 768
        disp = Rect(0, 0, w, h)
        ws.send(thin.encode(thin.ViewMessage(disp, disp)))
        vs = thin.decode(ws.recv())
        cap = vs.capture
        if (cap.w, cap.h) != (w, h):
            errors.append(f"capture {cap.w}x{cap.h} != {w}x{h}")
        t_warm = time.perf_counter()
        ws.send(thin.encode(thin.WarmupMessage(frames[0])))
        while True:
            m = thin.decode(ws.recv(timeout=120.0))
            if isinstance(m, thin.SignalMessage) and m.type is thin.MessageType.WARMUP_DONE:
                break
            errors.append(f"unexpected warmup reply: {m!r}")
            break
        out["warmup_s"] = round(time.perf_counter() - t_warm, 3)
        sid = "s1"
        ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, sid)))
        m = thin.decode(ws.recv(timeout=30.0))
        if not (isinstance(m, thin.SessionMessage) and m.type is thin.MessageType.SESSION_READY):
            errors.append(f"expected session_ready, got {m!r}")
        ws.send(thin.encode(thin.InstructionMessage(sid, "Click the Save button", 0)))
        out["handshake_s"] = round(time.perf_counter() - t0, 3)

        start = time.perf_counter()
        pending = None  # send time of the single outstanding request
        awaiting = False
        last_req_frame = -10**9
        next_frame = 0
        req_frame_id = None
        closed = False
        hard_deadline = time.time() + timeout_s + n / 30.0 + 10.0
        while (next_frame < n or awaiting) and not closed:
            now = time.perf_counter()
            if next_frame < n:
                target = start + next_frame / 30.0
                if now >= target:
                    f = next_frame
                    state = (0.3 + 0.3 * (f / max(1, n - 1)), 0.5, 0.0, 0.0, 0.0)
                    want = (not awaiting) and (f - last_req_frame >= request_every)
                    raw = thin.encode(thin.ObsMessage(sid, frames[f], state, f, f / 30.0, want))
                    t_send = time.perf_counter()
                    ws.send(raw)
                    out["frames_sent"] += 1
                    if want:
                        awaiting = True
                        pending = t_send
                        last_req_frame = f
                        req_frame_id = f
                        req_fids.append(f)
                        out["requests_sent"] += 1
                    next_frame += 1
                    continue
                wait_s = min(poll_s, max(0.0, target - now))
            else:
                wait_s = poll_s
            if time.time() > hard_deadline:
                errors.append("timeout waiting for actions")
                break
            # Drain all currently available messages (bounded wait poll_s).
            idle_deadline = time.perf_counter() + max(wait_s, 0.0002)
            while True:
                tleft = idle_deadline - time.perf_counter()
                try:
                    if tleft > 0:
                        data = ws.recv(timeout=tleft)
                    else:
                        data = ws.recv(timeout=1e-6)
                except TimeoutError:
                    break
                except Exception as exc:  # ConnectionClosed etc.
                    errors.append(f"recv error: {type(exc).__name__}: {exc}")
                    closed = True
                    break
                m = thin.decode(data)
                t_recv = time.perf_counter()
                if isinstance(m, thin.ActionsMessage):
                    n_actions += 1
                    if awaiting and pending is not None:
                        lat.append((t_recv - pending) * 1000.0)
                        pending = None
                        awaiting = False
                        infer.append(float(m.inference_ms))
                        if req_frame_id is not None and m.read_frame_id != req_frame_id:
                            errors.append(
                                f"actions read_frame_id {m.read_frame_id} != request frame {req_frame_id}"
                            )
                        if m.first_frame_id != m.read_frame_id + 2:
                            errors.append(
                                f"actions first_frame_id {m.first_frame_id} != read+2"
                            )
                    else:
                        errors.append("unexpected actions while not awaiting")
                elif isinstance(m, thin.ObsAckMessage):
                    pass
                else:
                    errors.append(f"unexpected s2c message: {type(m).__name__}")
                # Keep draining briefly, but don't delay the next 30 Hz frame.
                idle_deadline = min(idle_deadline, time.perf_counter() + 0.0005)
                if next_frame < n and time.perf_counter() >= start + next_frame / 30.0:
                    break
            if next_frame >= n and not awaiting:
                break
        try:
            ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_END, sid)))
            try:
                ws.recv(timeout=0.2)
            except Exception:
                pass
        except Exception:
            pass
    out["actions"] = n_actions
    if n_actions != len(req_fids) and not errors:
        errors.append(f"actions {n_actions} != requests {len(req_fids)}")
    return out


def run_trial(label, cmd_template, cwd, env_overrides, frames, request_every,
              ready_timeout, log_path, official=False, timeout_s=20.0):
    """Spawn one server, drive the client, return metrics dict."""
    port = free_port()
    env = os.environ.copy()
    t_spawn = time.perf_counter()
    if official:
        cmd = [
            REF_DIR + "/src/server/.venv/bin/python", "-m", "dexter_server.server",
            "serve", "--host", "127.0.0.1", "--port", str(port), "--device", "mlx", "--keep-running",
        ]
        env["PYTHONPATH"] = "/tmp/dexter-ref/src"
        run_cwd = "/tmp/dexter-ref/src/server"
        server_sha = None
    else:
        if isinstance(cmd_template, str):
            args = shlex.split(cmd_template.replace("{port}", str(port)))
        else:
            args = [str(a).replace("{port}", str(port)) for a in cmd_template]
        cmd = args
        run_cwd = cwd or str(PROJECT)
        server_sha = sha256_file(args[0]) if args and os.path.isfile(args[0]) else None
    if env_overrides:
        env.update({str(k): str(v) for k, v in env_overrides.items()})

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=run_cwd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    sampler = None
    peak_kb = 0
    errors = []
    try:
        url = f"ws://127.0.0.1:{port}/ws"
        ready = False
        while time.perf_counter() - t_spawn < ready_timeout:
            if proc.poll() is not None:
                logf.flush()
                raise RuntimeError("server exited early:\n" + log_path.read_text(errors="replace")[-2000:])
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        if not ready:
            raise RuntimeError(f"server not ready within {ready_timeout}s")
        ready_s = time.perf_counter() - t_spawn
        sampler = RssSampler(proc.pid)
        sampler.start()
        frames = [make_frame(1366, 768, i) for i in range(frames)]
        t_client0 = time.perf_counter()
        cl = run_client(url, frames, request_every, timeout_s=timeout_s)
        client_total_s = time.perf_counter() - t_client0
        errors.extend(cl["errors"])
        peak_kb = sampler.stop()
        sampler = None
        try:
            proc.terminate()
            proc.wait(5)
        except Exception:
            proc.kill()
        try:
            proc.wait(2)
        except Exception:
            pass
        result = {
            "label": label,
            "frames_sent": cl["frames_sent"],
            "frames_planned": len(frames),
            "request_every": request_every,
            "actions": cl["actions"],
            "requests": cl["requests_sent"],
            "client_latency_ms": stat(cl["lat"]),
            "server_inference_ms": stat(cl["infer"]),
            "client_p95_samples_ms": [round(x, 2) for x in cl["lat"]],
            "inference_samples_ms": [round(x, 2) for x in cl["infer"]],
            "peak_rss_mb": round(peak_kb / 1024.0, 1),
            "ready_s": round(ready_s, 3),
            "connect_s": cl["connect_s"],
            "warmup_s": cl["warmup_s"],
            "handshake_s": cl["handshake_s"],
            "client_total_s": round(client_total_s, 3),
            "server_sha256": server_sha,
            "server_cmd": " ".join(shlex.quote(a) for a in cmd),
            "env": dict(env_overrides or {}),
            "log": str(log_path),
            "errors": errors,
        }
        return result
    finally:
        if sampler is not None:
            try:
                sampler.stop()
            except Exception:
                pass
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(2)
            except Exception:
                pass
        logf.close()


def aggregate_arm(runs, frames, request_every):
    """Aggregate repeated trial runs for one arm (pooled latency + per-trial)."""
    all_lat = []
    all_inf = []
    for r in runs:
        all_lat.extend(r.get("client_p95_samples_ms", []))
        all_inf.extend(r.get("inference_samples_ms", []))
    p50s = [r["client_latency_ms"].get("p50") for r in runs if r["client_latency_ms"].get("n")]
    p95s = [r["client_latency_ms"].get("p95") for r in runs if r["client_latency_ms"].get("n")]
    ip50s = [r["server_inference_ms"].get("p50") for r in runs if r["server_inference_ms"].get("n")]
    ip95s = [r["server_inference_ms"].get("p95") for r in runs if r["server_inference_ms"].get("n")]
    out = {
        "trials": len(runs),
        "actions": sum(r.get("actions", 0) for r in runs),
        "client_latency_ms": stat(all_lat),
        "server_inference_ms": stat(all_inf),
        "trial_client_p50_ms": p50s,
        "trial_client_p95_ms": p95s,
        "trial_infer_p50_ms": ip50s,
        "trial_infer_p95_ms": ip95s,
        "trial_median_client_p50_ms": round(statistics.median(p50s), 2) if p50s else None,
        "trial_median_infer_p50_ms": round(statistics.median(ip50s), 2) if ip50s else None,
        "peak_rss_mb": max((r.get("peak_rss_mb", 0) for r in runs), default=0),
        "ready_s": round(statistics.median([r["ready_s"] for r in runs]), 3) if runs else None,
        "warmup_s": round(statistics.median([r["warmup_s"] for r in runs if r.get("warmup_s") is not None]), 3)
        if any(r.get("warmup_s") is not None for r in runs) else None,
        "handshake_s": round(statistics.median([r["handshake_s"] for r in runs if r.get("handshake_s") is not None]), 3)
        if any(r.get("handshake_s") is not None for r in runs) else None,
        "runs": runs,
        "errors": [e for r in runs for e in r.get("errors", [])],
        "server_sha256": runs[0].get("server_sha256") if runs else None,
    }
    return out


def fmt_ms(v):
    return f"{v:.1f}" if isinstance(v, (int, float)) else "-"


def ab_markdown(base, cand, frames, request_every, trials):
    def ratio(b, c):
        if isinstance(b, (int, float)) and isinstance(c, (int, float)) and c > 0 and b > 0:
            return f"{b / c:.3f}x"
        return "-"

    bl = base["client_latency_ms"]
    cl = cand["client_latency_ms"]
    bi = base["server_inference_ms"]
    ci = cand["server_inference_ms"]
    lines = [
        f"### dexter-server A/B ({trials} alternating trials/arm, {frames} frames, request_every={request_every})",
        "",
        "| metric | A baseline | B candidate | B vs A |",
        "|---|---:|---:|---:|",
        f"| client latency p50 (ms) | {fmt_ms(bl.get('p50'))} | {fmt_ms(cl.get('p50'))} | {ratio(bl.get('p50'), cl.get('p50'))} |",
        f"| client latency p95 (ms) | {fmt_ms(bl.get('p95'))} | {fmt_ms(cl.get('p95'))} | {ratio(bl.get('p95'), cl.get('p95'))} |",
        f"| client latency min (ms) | {fmt_ms(bl.get('min'))} | {fmt_ms(cl.get('min'))} | {ratio(bl.get('min'), cl.get('min'))} |",
        f"| client latency max (ms) | {fmt_ms(bl.get('max'))} | {fmt_ms(cl.get('max'))} | {ratio(bl.get('max'), cl.get('max'))} |",
        f"| server inference p50 (ms) | {fmt_ms(bi.get('p50'))} | {fmt_ms(ci.get('p50'))} | {ratio(bi.get('p50'), ci.get('p50'))} |",
        f"| server inference p95 (ms) | {fmt_ms(bi.get('p95'))} | {fmt_ms(ci.get('p95'))} | {ratio(bi.get('p95'), ci.get('p95'))} |",
        f"| server inference min (ms) | {fmt_ms(bi.get('min'))} | {fmt_ms(ci.get('min'))} | {ratio(bi.get('min'), ci.get('min'))} |",
        f"| trial median client p50 (ms) | {base.get('trial_median_client_p50_ms')} | {cand.get('trial_median_client_p50_ms')} | {ratio(base.get('trial_median_client_p50_ms'), cand.get('trial_median_client_p50_ms'))} |",
        f"| peak RSS (MB) | {base.get('peak_rss_mb')} | {cand.get('peak_rss_mb')} | - |",
        f"| ready time (s) | {base.get('ready_s')} | {cand.get('ready_s')} | - |",
        f"| warmup (s) | {base.get('warmup_s')} | {cand.get('warmup_s')} | - |",
        f"| actions | {base.get('actions')} | {cand.get('actions')} | - |",
        f"| errors | {len(base.get('errors', []))} | {len(cand.get('errors', []))} | - |",
    ]
    return "\n".join(lines)


def print_single_markdown(r):
    lines = [
        f"### {r['label']} ({r.get('frames_sent', r.get('frames_planned'))} frames, "
        f"request_every={r['request_every']})",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| client latency p50/p95 (ms) | {fmt_ms(r['client_latency_ms'].get('p50'))} / {fmt_ms(r['client_latency_ms'].get('p95'))} |",
        f"| client latency min/max (ms) | {fmt_ms(r['client_latency_ms'].get('min'))} / {fmt_ms(r['client_latency_ms'].get('max'))} |",
        f"| server inference p50/p95 (ms) | {fmt_ms(r['server_inference_ms'].get('p50'))} / {fmt_ms(r['server_inference_ms'].get('p95'))} |",
        f"| server inference min/max (ms) | {fmt_ms(r['server_inference_ms'].get('min'))} / {fmt_ms(r['server_inference_ms'].get('max'))} |",
        f"| peak RSS (MB) | {r.get('peak_rss_mb')} |",
        f"| ready / handshake / warmup (s) | {r.get('ready_s')} / {r.get('handshake_s')} / {r.get('warmup_s')} |",
        f"| actions / requests | {r.get('actions')} / {r.get('requests')} |",
        f"| errors | {len(r.get('errors', []))} |",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run")
    ap.add_argument("--server-cmd", default=None, help="server command template with {port}")
    ap.add_argument("--server-cwd", default=str(PROJECT))
    ap.add_argument("--server-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--official", action="store_true", help="single run against official MLX server")
    ap.add_argument("--ab", action="store_true", help="interleaved A/B baseline vs candidate")
    ap.add_argument("--baseline-cmd", default=None, help=f"default: {baseline_server_cmd()}")
    ap.add_argument("--baseline-cwd", default=str(PROJECT))
    ap.add_argument("--baseline-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--candidate-cmd", default=None, help=f"default: {default_server_cmd()}")
    ap.add_argument("--candidate-cwd", default=str(PROJECT))
    ap.add_argument("--candidate-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--trials", type=int, default=3, help="trials per arm in --ab mode")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--request-every", type=int, default=4)
    ap.add_argument("--log", default=None, help="server log path (single mode)")
    ap.add_argument("--log-dir", default=None, help="server logs dir (--ab mode)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--ready-timeout", type=float, default=120.0)
    ap.add_argument("--client-timeout", type=float, default=20.0)
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()

    if args.ab and args.official:
        ap.error("--ab and --official are mutually exclusive")
    if args.trials < 1:
        ap.error("--trials must be >= 1")

    lock = None
    if not args.no_lock:
        lock = GpuLock()
        lock.__enter__()
    try:
        if args.ab:
            base_cmd = args.baseline_cmd or baseline_server_cmd()
            cand_cmd = args.candidate_cmd or default_server_cmd()
            base_env = parse_env_list(args.baseline_env)
            cand_env = parse_env_list(args.candidate_env)
            log_dir = Path(args.log_dir) if args.log_dir else PROJECT / "build" / "bench_ab_logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            # Alternating order A,B,A,B,... (equal trials each; interleaves drift/contention).
            order = []
            for i in range(args.trials):
                order.append(("baseline", i))
                order.append(("candidate", i))
            runs = {"baseline": [], "candidate": []}
            for arm, trial_idx in order:
                if arm == "baseline":
                    label = f"baseline_t{trial_idx + 1}"
                    cmd = base_cmd
                    cwd = args.baseline_cwd
                    env = base_env
                else:
                    label = f"candidate_t{trial_idx + 1}"
                    cmd = cand_cmd
                    cwd = args.candidate_cwd
                    env = cand_env
                print(f"[bench_ab] trial {arm} #{trial_idx + 1}/{args.trials} ...", flush=True)
                r = run_trial(
                    label, cmd, cwd, env, args.frames, args.request_every,
                    args.ready_timeout, log_dir / f"{label}.log",
                    timeout_s=args.client_timeout,
                )
                runs[arm].append(r)
                print(
                    f"[bench_ab]   client p50={r['client_latency_ms'].get('p50')} "
                    f"p95={r['client_latency_ms'].get('p95')} "
                    f"infer p50={r['server_inference_ms'].get('p50')} "
                    f"p95={r['server_inference_ms'].get('p95')} "
                    f"rss={r['peak_rss_mb']}MB ready={r['ready_s']}s "
                    f"errors={len(r['errors'])}",
                    flush=True,
                )
            base = aggregate_arm(runs["baseline"], args.frames, args.request_every)
            cand = aggregate_arm(runs["candidate"], args.frames, args.request_every)

            def sp(key_b, key_c, stat_name):
                b = base[key_b].get(stat_name)
                c = cand[key_c].get(stat_name)
                if isinstance(b, (int, float)) and isinstance(c, (int, float)) and c > 0:
                    return round(b / c, 3)
                return None

            comparison = {
                "client_p50_speedup": sp("client_latency_ms", "client_latency_ms", "p50"),
                "client_p95_speedup": sp("client_latency_ms", "client_latency_ms", "p95"),
                "infer_p50_speedup": sp("server_inference_ms", "server_inference_ms", "p50"),
                "infer_p95_speedup": sp("server_inference_ms", "server_inference_ms", "p95"),
                "client_p50_delta_ms": round(
                    cand["client_latency_ms"].get("p50", 0) - base["client_latency_ms"].get("p50", 0), 2
                ) if base["client_latency_ms"].get("n") and cand["client_latency_ms"].get("n") else None,
                "infer_p50_delta_ms": round(
                    cand["server_inference_ms"].get("p50", 0) - base["server_inference_ms"].get("p50", 0), 2
                ) if base["server_inference_ms"].get("n") and cand["server_inference_ms"].get("n") else None,
            }
            out = {
                "mode": "ab",
                "frames": args.frames,
                "request_every": args.request_every,
                "trials": args.trials,
                "baseline_cmd": base_cmd,
                "candidate_cmd": cand_cmd,
                "baseline_env": base_env,
                "candidate_env": cand_env,
                "baseline": base,
                "candidate": cand,
                "comparison": comparison,
                "ok": not base["errors"] and not cand["errors"],
            }
            md = ab_markdown(base, cand, args.frames, args.request_every, args.trials)
            print(json.dumps({k: v for k, v in out.items() if k not in ("baseline", "candidate")}, indent=1))
            print()
            print(md)
            if args.json_out:
                Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.json_out).write_text(json.dumps(out, indent=1))
            if args.md_out:
                Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.md_out).write_text(md + "\n")
            return 0 if out["ok"] else 1

        # single run mode
        env = parse_env_list(args.server_env)
        log_path = Path(args.log) if args.log else PROJECT / "build" / f"bench_{args.label}_server.log"
        cmd = args.server_cmd or default_server_cmd()
        print(f"[bench_ab] single run label={args.label} frames={args.frames} "
              f"official={args.official}", flush=True)
        r = run_trial(
            args.label, cmd, args.server_cwd, env, args.frames, args.request_every,
            args.ready_timeout, log_path, official=args.official,
            timeout_s=args.client_timeout,
        )
        out = {
            "mode": "single",
            "frames": args.frames,
            "request_every": args.request_every,
            "official": args.official,
            **{k: r[k] for k in (
                "label", "actions", "requests", "client_latency_ms", "server_inference_ms",
                "peak_rss_mb", "ready_s", "connect_s", "warmup_s", "handshake_s",
                "client_total_s", "server_sha256", "server_cmd", "env", "log", "errors",
                "client_p95_samples_ms", "inference_samples_ms",
            ) if k in r},
        }
        md = print_single_markdown(r)
        print(json.dumps({k: v for k, v in out.items() if "samples" not in k}, indent=1))
        print()
        print(md)
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(out, indent=1))
        if args.md_out:
            Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.md_out).write_text(md + "\n")
        return 0 if not out["errors"] else 1
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    sys.exit(main())
