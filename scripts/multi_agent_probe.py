#!/usr/bin/env python3
"""Concurrency probe: connect N simultaneous thin-client sessions to one dexter-server.

Runs under the caller's /tmp/m5_gpu.lock (this script does not lock by itself).
Spawns `build/dexter-server --keep-running` via harness_util, starts N threads at a
barrier, each doing config/view/warmup/session/instruction + obs streaming with
request every 4 frames. Records accepted sessions, refusal close codes (official
protocol v106 is single-occupant -> code 1008), latency, RSS peak, then verifies a
follow-up sequential session on the same server after the first disconnects.
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, "/tmp/dexter-ref/src")
sys.path.insert(0, "/tmp/dexter-ref/src/interfaces")
from harness_util import spawn_server, stop_server  # noqa: E402


def rss_kb(pid):
    import subprocess
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) if out else 0
    except Exception:
        return 0


def make_frame(idx):
    import io
    import numpy as np
    from PIL import Image, ImageDraw
    w, h = 1366, 768
    img = Image.new("RGB", (w, h), (238, 240, 244))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 44], fill=(38, 42, 58))
    d.rectangle([int(w * .42), int(h * .52), int(w * .58), int(h * .62)], fill=(40, 120, 220))
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(idx)
    arr = (arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16)).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=50)
    return buf.getvalue()


def run_session(url, agent_id, frames, barrier, results, out_lock):
    from vla_protocol import messages as thin
    from vla_protocol import Rect
    import websockets.sync.client
    from websockets.exceptions import ConnectionClosed
    calls = []
    lat = []
    close_info = None
    ok = False
    try:
        with websockets.sync.client.connect(url, compression=None, max_size=None, open_timeout=5) as ws:
            barrier.wait(timeout=10)
            ws.send(thin.encode(thin.ConfigMessage("0.1.5", "macos")))
            try:
                data = ws.recv(timeout=5)
            except ConnectionClosed as e:
                c = e.rcvd
                close_info = {"stage": "config_reply", "code": c.code if c else None,
                              "reason": c.reason if c else str(e)}
                raise
            cfg = thin.decode(data)
            assert isinstance(cfg, thin.ServerConfigMessage), cfg
            disp = Rect(0, 0, 1366, 768)
            ws.send(thin.encode(thin.ViewMessage(disp, disp)))
            vs = thin.decode(ws.recv(timeout=5))
            assert isinstance(vs, thin.ViewSetMessage), vs
            ws.send(thin.encode(thin.WarmupMessage(make_frame(0))))
            while True:
                m = thin.decode(ws.recv(timeout=30))
                if isinstance(m, thin.SignalMessage) and m.type is thin.MessageType.WARMUP_DONE:
                    break
                raise RuntimeError(f"warmup reply {m}")
            sid = f"agent{agent_id}"
            ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, sid)))
            m = thin.decode(ws.recv(timeout=10))
            assert isinstance(m, thin.SessionMessage) and m.type is thin.MessageType.SESSION_READY, m
            ws.send(thin.encode(thin.InstructionMessage(sid, "Click the Save button", 0)))
            start = time.perf_counter()
            pending = {}
            for f in range(frames):
                target = start + f / 30.0
                dt = target - time.perf_counter()
                if dt > 0:
                    time.sleep(dt)
                req = f % 4 == 0
                state = (0.3 + 0.3 * (f / max(1, frames - 1)), 0.5, 0.0, 0.0, 0.0)
                ws.send(thin.encode(thin.ObsMessage(sid, make_frame(f + 1), state, f, f / 30.0, req)))
                if req:
                    pending[f] = time.perf_counter()
                while True:
                    try:
                        data = ws.recv(timeout=0.0)
                    except Exception:
                        break
                    m = thin.decode(data)
                    if isinstance(m, thin.ActionsMessage):
                        calls.append(m)
                        if pending:
                            t0 = min(pending.values())
                            lat.append((time.perf_counter() - t0) * 1000)
                            pending.clear()
            deadline = time.time() + 10
            while pending and time.time() < deadline:
                try:
                    data = ws.recv(timeout=0.5)
                except Exception:
                    continue
                m = thin.decode(data)
                if isinstance(m, thin.ActionsMessage):
                    calls.append(m)
                    lat.append((time.perf_counter() - min(pending.values())) * 1000)
                    pending.clear()
            try:
                ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_END, sid)))
                for _ in range(5):
                    try:
                        m = thin.decode(ws.recv(timeout=0.5))
                        if isinstance(m, thin.SessionMessage) and m.type is thin.MessageType.SESSION_ENDED:
                            break
                    except Exception:
                        break
            except Exception:
                pass
            ok = len(calls) >= frames // 4 and not pending
    except ConnectionClosed as e:
        c = e.rcvd
        if close_info is None:
            close_info = {"stage": "connect", "code": c.code if c else None,
                          "reason": c.reason if c else str(e)}
    except Exception as e:
        close_info = {"stage": "error", "error": f"{type(e).__name__}: {e}"}
    with out_lock:
        results.append({
            "agent": agent_id, "ok": ok, "actions": len(calls),
            "latency_ms": {
                "n": len(lat),
                "min": round(min(lat), 2) if lat else None,
                "p50": round(statistics.median(lat), 2) if lat else None,
                "p95": round(lat[min(len(lat) - 1, int(len(lat) * .95))], 2) if lat else None,
                "max": round(max(lat), 2) if lat else None,
            } if lat else None,
            "close": close_info,
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--server-cmd", default=None)
    ap.add_argument("--log", default=str(REPO / "build" / "multi_agent_probe_server.log"))
    args = ap.parse_args()
    cmd = args.server_cmd or (
        f"./build/dexter-server --host 127.0.0.1 --port {{port}} "
        f"--weights-dir {REPO / 'models' / 'dexter-1-0.8b'} --keep-running"
    )
    srv = spawn_server(cmd, cwd=str(REPO), env={}, log_path=args.log,
                       label="multi-agent-probe", ready_timeout=180)
    peak = 0
    stop_sampling = threading.Event()

    def sample():
        nonlocal peak
        while not stop_sampling.is_set():
            peak = max(peak, rss_kb(srv["proc"].pid))
            time.sleep(0.05)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        url = srv["url"]
        barrier = threading.Barrier(args.agents)
        results = []
        lock = threading.Lock()
        threads = [threading.Thread(target=run_session,
                                    args=(url, i, args.frames, barrier, results, lock))
                   for i in range(args.agents)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        elapsed = time.time() - t0
        # Sequential follow-up session after the accepted one disconnects.
        seq = []
        for i in range(args.agents):
            r = []
            run_session(url, 100 + i, args.frames, threading.Barrier(1), r, threading.Lock())
            seq.append(r[0] if r else None)
            time.sleep(0.1)
        accepted = [r for r in results if r["ok"]]
        total_actions = sum(r["actions"] for r in accepted)
        summary = {
            "ok_all_3_concurrent": len(accepted) == args.agents,
            "concurrent_accepted": len(accepted),
            "concurrent_refused": args.agents - len(accepted),
            "concurrent_elapsed_s": round(elapsed, 2),
            "aggregate_steps_per_s": round(total_actions / elapsed, 2) if elapsed > 0 else None,
            "peak_rss_mb": round(peak / 1024.0, 1),
            "concurrent": results,
            "sequential_followup": seq,
            "server_log": args.log,
        }
        print(json.dumps(summary, indent=1))
        return 0
    finally:
        stop_sampling.set()
        th.join(1)
        stop_server(srv)


if __name__ == "__main__":
    sys.exit(main())
