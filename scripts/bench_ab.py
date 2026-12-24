#!/usr/bin/env python3
"""Lock-guarded A/B server benchmark for dexter-server (official or dexter-metal).

Spawns a server command on a free port, drives it with a synthetic 30 Hz thin
client using the official protocol module (msgpack/vla_protocol), and reports
client-observed step latency (request obs -> actions) plus server inference_ms
and peak RSS.

Example:
  python3 scripts/bench_ab.py --label fp16 \
    --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running" \
    --frames 120 --request-every 4
  python3 scripts/bench_ab.py --label official --official
"""
import argparse
import io
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/tmp/dexter-ref/src")
sys.path.insert(0, "/tmp/dexter-ref/src/interfaces")
sys.path.insert(0, "/tmp/dexter-ref/src/client")
sys.path.insert(0, str(PROJECT / "scripts"))
from gpu_lock import GpuLock  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_frame(w, h, idx):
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
    from PIL import Image as I

    I.fromarray(arr).save(buf, format="JPEG", quality=50)
    return buf.getvalue()


def rss_kb(pid):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) if out else 0
    except Exception:
        return 0


def run_client(url, frames, request_every, wp, timeout_s=15.0):
    import websockets.sync.client
    import msgpack  # noqa: F401
    from vla_protocol import messages as thin
    from vla_protocol import Rect

    lat = []
    infer = []
    n_actions = 0
    errors = []
    n = len(frames)
    requests = set(range(0, n, request_every))
    with websockets.sync.client.connect(url, compression=None, max_size=None) as ws:
        ws.send(thin.encode(thin.ConfigMessage("0.1.5", "macos")))
        cfg = thin.decode(ws.recv())
        w, h = 1366, 768
        disp = Rect(0, 0, w, h)
        ws.send(thin.encode(thin.ViewMessage(disp, disp)))
        vs = thin.decode(ws.recv())
        cap = vs.capture
        ws.send(thin.encode(thin.WarmupMessage(frames[0])))
        while True:
            m = thin.decode(ws.recv())
            if isinstance(m, thin.SignalMessage) and m.type is thin.MessageType.WARMUP_DONE:
                break
            raise RuntimeError(f"warmup: {m}")
        sid = "s1"
        ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, sid)))
        m = thin.decode(ws.recv())
        assert isinstance(m, thin.SessionMessage) and m.type is thin.MessageType.SESSION_READY
        ws.send(thin.encode(thin.InstructionMessage(sid, "Click the Save button", 0)))
        start = time.perf_counter()
        pending = None  # send time of the single outstanding request (client awaits answer)
        awaiting = False
        last_req_frame = -100000
        next_frame = 0
        frames_sent = 0
        while next_frame < n or awaiting:
            now = time.perf_counter()
            if next_frame < n:
                target = start + next_frame / 30.0
                if now >= target:
                    f = next_frame
                    state = (0.3 + 0.3 * (f / max(1, n - 1)), 0.5, 0.0, 0.0, 0.0)
                    want = (f == 0) or (not awaiting and f - last_req_frame >= request_every)
                    ws.send(thin.encode(thin.ObsMessage(sid, frames[f], state, f, f / 30.0, want)))
                    frames_sent += 1
                    if want:
                        awaiting = True
                        pending = time.perf_counter()
                        last_req_frame = f
                    next_frame += 1
                sleep_for = max(0.0, target - now)
            else:
                sleep_for = 0.005
            end_poll = time.perf_counter() + min(sleep_for, 0.004)
            while True:
                tleft = max(0.0, end_poll - time.perf_counter())
                try:
                    data = ws.recv(timeout=tleft if tleft > 0 else 0.0)
                except Exception:
                    break
                m = thin.decode(data)
                if isinstance(m, thin.ActionsMessage):
                    n_actions += 1
                    if awaiting and pending is not None:
                        lat.append((time.perf_counter() - pending) * 1000)
                        pending = None
                        awaiting = False
                        infer.append(float(m.inference_ms))
                elif isinstance(m, thin.ObsAckMessage):
                    pass
            if next_frame >= n and not awaiting:
                break
            if time.perf_counter() - start > timeout_s + n / 30.0:
                errors.append("timeout waiting for actions")
                break
        try:
            ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_END, sid)))
            for _ in range(5):
                ws.recv(timeout=0.5)
                break
        except Exception:
            pass
    return lat, infer, n_actions, errors


def stat(vals):
    if not vals:
        return {}
    s = sorted(vals)
    return {
        "n": len(s),
        "p50": round(statistics.median(s), 2),
        "p95": round(s[min(len(s) - 1, int(len(s) * 0.95))], 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
        "mean": round(sum(s) / len(s), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--server-cmd", default=None, help="server command template with {port}")
    ap.add_argument("--server-cwd", default=str(PROJECT))
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--request-every", type=int, default=4)
    ap.add_argument("--warmup-frames", type=int, default=1)
    ap.add_argument("--log", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--ready-timeout", type=float, default=120.0)
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()

    lock = None
    if not args.no_lock:
        lock = GpuLock()
        lock.__enter__()
    try:
        if args.official:
            port = free_port()
            cmd = [
                "/tmp/dexter-ref/src/server/.venv/bin/python", "-m", "dexter_server.server",
                "serve", "--host", "127.0.0.1", "--port", str(port), "--device", "mlx", "--keep-running",
            ]
            env = os.environ.copy()
            env["PYTHONPATH"] = "/tmp/dexter-ref/src"
            cwd = "/tmp/dexter-ref/src/server"
        else:
            port = free_port()
            cmd = args.server_cmd.replace("{port}", str(port))
            env = os.environ.copy()
            cwd = args.server_cwd
        log_path = Path(args.log) if args.log else PROJECT / "build" / f"bench_{args.label}_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(log_path, "w")
        proc = subprocess.Popen(cmd, shell=isinstance(cmd, str), env=env, cwd=cwd, stdout=logf, stderr=logf)
        peak_rss = 0
        try:
            url = f"ws://127.0.0.1:{port}/ws"
            t0 = time.time()
            ready = False
            while time.time() - t0 < args.ready_timeout:
                if proc.poll() is not None:
                    raise RuntimeError("server exited early: " + log_path.read_text()[-2000:])
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        ready = True
                        break
                except OSError:
                    time.sleep(0.1)
            if not ready:
                raise RuntimeError("server not ready")
            frames = [make_frame(1366, 768, i) for i in range(args.frames)]
            # warm images prefix: first frames list used by client starts at idx 0; add offsets
            lat, infer, n_actions, errors = run_client(url, frames, args.request_every, None)
            peak_rss = rss_kb(proc.pid)
            try:
                proc.terminate()
                proc.wait(5)
            except Exception:
                proc.kill()
            out = {
                "label": args.label,
                "url": url,
                "frames": args.frames,
                "request_every": args.request_every,
                "actions": n_actions,
                "client_latency_ms": stat(lat),
                "server_inference_ms": stat(infer),
                "peak_rss_mb": round(peak_rss / 1024.0, 1),
                "errors": errors,
            }
            print(json.dumps(out, indent=1))
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(out, indent=1))
        finally:
            if proc.poll() is None:
                proc.kill()
            logf.close()
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    main()
