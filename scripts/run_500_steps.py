#!/usr/bin/env python3
"""Drive 500 continuous steps against dexter-server over the official protocol.

- Spawns dexter-metal server automatically (or --server-cmd / --url / --official).
- Sends obs with request=True every 4 frames (default) -> N model calls, obs paced
  ~5 ms apart when not waiting on the model.
- Samples server RSS/VSZ (ps) and fd count (lsof) every 25 steps; asserts bounded
  RSS growth after warmup and no fd leak.
- Sends SIGTERM while a session is open and asserts the server closes the WS with
  code 4410 and exits cleanly (for spawned servers).

Uses official vla_protocol module (PYTHONPATH /tmp/dexter-ref/src injected).
"""
import argparse
import io
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness_util import spawn_server, stop_server, tail_log  # noqa: E402

REF_SRC = "/tmp/dexter-ref/src"
for _p in (REF_SRC, "/tmp/dexter-ref/src/interfaces"):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def make_frame(w, h, idx, n_variants, quality=50):
    import numpy as np
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (w, h), (240, 242, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 40], fill=(40, 44, 60))
    d.rectangle([int(w * 0.1), int(h * 0.2), int(w * 0.4), int(h * 0.5)], fill=(90, 130, 200))
    d.rectangle([int(w * 0.55), int(h * 0.3), int(w * 0.9), int(h * 0.7)], outline=(120, 120, 120), width=3)
    t = (idx % max(1, n_variants)) / max(1, n_variants)
    x = int((0.2 + 0.6 * t) * w)
    y = int(0.5 * h)
    d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=(250, 30, 30))
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(idx % max(1, n_variants))
    arr = (arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16)).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def proc_stats(pid):
    if not pid:
        return None, None
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=,vsz=", "-p", str(pid)], text=True, timeout=5
        ).strip()
        parts = out.split()
        if len(parts) >= 2:
            return int(parts[0]), int(parts[1])
    except Exception:
        pass
    return None, None


def fd_count(pid):
    if not pid:
        return None
    try:
        out = subprocess.check_output(["lsof", "-p", str(pid), "-Fn"], text=True, timeout=10)
        # -Fn outputs one line per field; fd lines start with 'f'
        return sum(1 for line in out.splitlines() if line.startswith("f"))
    except Exception:
        return None


def spawn_official():
    cmd = [
        "/tmp/dexter-ref/src/server/.venv/bin/python", "-m", "dexter_server.server",
        "serve", "--host", "127.0.0.1", "--port", "{port}", "--device", "mlx",
        "--keep-running",
    ]
    return spawn_server(
        cmd, cwd="/tmp/dexter-ref/src/server", env={"PYTHONPATH": REF_SRC},
        log_path=PROJECT / "build" / "steps_official_server.log",
        label="steps-official", ready_timeout=180.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--official", action="store_true", help="spawn official MLX server")
    ap.add_argument("--fake", action="store_true", help="spawn dexter-server with --fake-model")
    ap.add_argument("--server-cmd", default=None)
    ap.add_argument("--server-cwd", default=str(PROJECT))
    ap.add_argument("--server-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--log", default=None)
    ap.add_argument("--pid", type=int, default=None, help="server pid for RSS/fd monitoring with --url")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--requests-every", type=int, default=4, help="obs frames per model request")
    ap.add_argument("--pacing-ms", type=float, default=5.0)
    ap.add_argument("--sample-every", type=int, default=25)
    ap.add_argument("--max-rss-growth", type=float, default=0.15)
    ap.add_argument("--max-fd-growth", type=int, default=8)
    ap.add_argument("--ready-timeout", type=float, default=180.0)
    ap.add_argument("--action-timeout", type=float, default=120.0)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--quiet-samples", action="store_true")
    args = ap.parse_args()

    import msgpack  # noqa: F401
    from websockets.sync.client import connect as ws_connect
    from websockets.exceptions import ConnectionClosed
    from vla_protocol import messages as thin
    from vla_protocol import Rect

    W, H = 1366, 768
    errors = []
    srv = None
    pid = args.pid
    ws = None
    session_open = False
    sid = "s500"
    samples = []
    latencies = []
    obs_sent = 0
    actions_seen = 0
    protocol_version = None
    model_name = None
    sigterm_info = {"requested": False, "close_code": None, "close_reason": None, "proc_rc": None}

    try:
        if args.url:
            url = args.url
        else:
            if args.official:
                srv = spawn_official()
            elif args.server_cmd:
                env = {}
                for kv in args.server_env:
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        env[k] = v
                srv = spawn_server(
                    args.server_cmd, cwd=args.server_cwd, env=env,
                    log_path=args.log or (PROJECT / "build" / "steps_server.log"),
                    label="steps-server", ready_timeout=args.ready_timeout,
                )
            elif args.fake:
                cmd = [
                    str(PROJECT / "build" / "dexter-server"), "--host", "127.0.0.1",
                    "--port", "{port}", "--keep-running", "--fake-model",
                ]
                srv = spawn_server(cmd, cwd=PROJECT, log_path=PROJECT / "build" / "steps_fake_server.log",
                                   label="steps-fake", ready_timeout=args.ready_timeout)
            else:
                models = PROJECT / "models" / "dexter-1-0.8b"
                if not models.is_dir():
                    models = Path("/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b")
                cmd = [
                    str(PROJECT / "build" / "dexter-server"), "--host", "127.0.0.1",
                    "--port", "{port}", "--weights-dir", str(models),
                    "--keep-running",
                ]
                srv = spawn_server(cmd, cwd=PROJECT,
                                   log_path=args.log or (PROJECT / "build" / "steps_server.log"),
                                   label="steps-server", ready_timeout=args.ready_timeout)
            url = srv["url"]
            pid = srv["proc"].pid

        print(f"[steps] target={url} steps={args.steps} requests_every={args.requests_every} pid={pid}", flush=True)
        frames = [make_frame(W, H, i, 8) for i in range(8)]

        ws = ws_connect(url, compression=None, max_size=64 * 1024 * 1024, open_timeout=30)

        def recv(timeout):
            try:
                data = ws.recv(timeout=timeout)
            except TimeoutError:
                raise TimeoutError("timed out waiting for server message")
            return thin.decode(data)

        def recv_until(pred, timeout, what):
            deadline = time.time() + timeout
            while True:
                left = deadline - time.time()
                if left <= 0:
                    raise TimeoutError(f"no {what} within {timeout}s")
                m = recv(left)
                if pred(m):
                    return m

        ws.send(thin.encode(thin.ConfigMessage("0.1.5", "macos")))
        cfg = recv_until(lambda m: isinstance(m, thin.ServerConfigMessage), 30, "server_config")
        protocol_version = cfg.protocol_version
        model_name = cfg.model
        if protocol_version != 106:
            errors.append(f"server_config protocol_version {protocol_version} != 106")
        if cfg.combine.name.value != "play_steps":
            errors.append(f"combine rule {cfg.combine.name.value} != play_steps")
        if not cfg.image_schedule.image_on_every_capture:
            errors.append("image_on_every_capture false")
        print(f"[steps] server model={model_name} protocol={protocol_version}", flush=True)

        display = Rect(0, 0, W, H)
        ws.send(thin.encode(thin.ViewMessage(display, display)))
        vs = recv_until(lambda m: isinstance(m, (thin.ViewSetMessage, thin.ViewRefusedMessage)), 30, "view reply")
        if not isinstance(vs, thin.ViewSetMessage):
            raise RuntimeError(f"view refused: {vs.reason}")
        if (vs.capture.w, vs.capture.h) != (W, H):
            raise RuntimeError(f"capture {vs.capture} != {W}x{H}")

        ws.send(thin.encode(thin.WarmupMessage(frames[0])))
        recv_until(lambda m: isinstance(m, thin.SignalMessage) and m.type is thin.MessageType.WARMUP_DONE,
                   120, "warmup_done")
        ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, sid)))
        recv_until(lambda m: isinstance(m, thin.SessionMessage) and m.type is thin.MessageType.SESSION_READY
                   and m.session_id == sid, 30, "session_ready")
        session_open = True
        ws.send(thin.encode(thin.InstructionMessage(sid, "Click the Save button", 0)))

        total_obs = args.steps * args.requests_every
        t_start = time.time()
        step_count = 0
        pending_req_fid = None
        pending_req_t = None

        def take_sample(step, force=False):
            rss, vsz = proc_stats(pid)
            fds = fd_count(pid)
            rec = {"step": step, "t_s": round(time.time() - t_start, 3), "rss_kb": rss,
                   "vsz_kb": vsz, "fds": fds, "latency_ms": None}
            samples.append(rec)
            if not args.quiet_samples:
                print(f"[sample] step={step:4d} rss_kb={rss} vsz_kb={vsz} fds={fds} "
                      f"elapsed={rec['t_s']:.1f}s", flush=True)
            return rec

        take_sample(0)
        for frame_id in range(total_obs):
            is_req = (frame_id % args.requests_every) == 0
            state = (0.3 + 0.3 * ((frame_id % 300) / 300.0), 0.5, 0.0, 0.0, 0.0)
            t = frame_id / 30.0
            t_send = time.perf_counter()
            ws.send(thin.encode(thin.ObsMessage(sid, frames[frame_id % len(frames)], state, frame_id, t, is_req)))
            obs_sent += 1
            got_ack = False
            got_action = None
            deadline = time.time() + (args.action_timeout if is_req else 30.0)
            while True:
                if not got_ack or (is_req and got_action is None):
                    left = deadline - time.time()
                    if left <= 0:
                        raise TimeoutError(f"frame {frame_id}: timeout waiting ack/action")
                    m = recv(left)
                    if isinstance(m, thin.ObsAckMessage):
                        if m.session_id != sid or m.frame_id != frame_id:
                            errors.append(f"bad obs_ack {m} for frame {frame_id}")
                        got_ack = True
                    elif isinstance(m, thin.ActionsMessage):
                        got_action = m
                        latencies.append((time.perf_counter() - t_send) * 1000.0)
                        if m.read_frame_id != frame_id:
                            errors.append(f"actions read_frame_id {m.read_frame_id} != request frame {frame_id}")
                        if m.first_frame_id != m.read_frame_id + 2:
                            errors.append(f"actions first_frame_id {m.first_frame_id} != read+2")
                        if m.step_status is None:
                            errors.append("actions step_status None")
                        if not (isinstance(m.inference_ms, (int, float)) and m.inference_ms >= 0):
                            errors.append(f"bad inference_ms {m.inference_ms!r}")
                    else:
                        errors.append(f"unexpected message {type(m).__name__}")
                else:
                    break
            if is_req:
                step_count += 1
                if step_count == 1 or step_count % args.sample_every == 0 or step_count == args.steps:
                    rec = take_sample(step_count)
                    rec["latency_ms"] = round(latencies[-1], 2) if latencies else None
            if args.pacing_ms > 0 and frame_id + 1 < total_obs:
                time.sleep(args.pacing_ms / 1000.0)

        elapsed = time.time() - t_start
        print(f"[steps] completed {step_count} model calls, {obs_sent} obs in {elapsed:.2f}s", flush=True)

        # ---- memory / fd analysis ----
        warmup_step = min(args.steps, max(1, args.sample_every))
        post = [s for s in samples if s["step"] >= warmup_step and s["rss_kb"] is not None]
        rss_summary = {"baseline_step": warmup_step, "growth_pct": None, "monotonic": None}
        fd_summary = {"baseline_step": warmup_step, "growth": None}
        if post and args.steps >= 10:
            baseline_rss = post[0]["rss_kb"]
            final_rss = post[-1]["rss_kb"]
            peak_rss = max(s["rss_kb"] for s in post)
            growth = (peak_rss - baseline_rss) / max(1, baseline_rss)
            final_growth = (final_rss - baseline_rss) / max(1, baseline_rss)
            diffs = [post[i + 1]["rss_kb"] - post[i]["rss_kb"] for i in range(len(post) - 1)]
            monotonic = len(diffs) >= 2 and all(d > 0 for d in diffs)
            rss_summary = {
                "baseline_step": post[0]["step"],
                "baseline_kb": baseline_rss,
                "final_kb": final_rss,
                "peak_kb": peak_rss,
                "final_growth_pct": round(final_growth * 100, 2),
                "growth_pct": round(growth * 100, 2),
                "monotonic": monotonic,
            }
            if growth > args.max_rss_growth:
                errors.append(f"RSS growth {growth * 100:.1f}% > {args.max_rss_growth * 100:.1f}%")
            if monotonic and final_growth > 0.03:
                errors.append(f"RSS monotonically increasing ({final_growth * 100:.1f}%)")
            fd_post = [s for s in samples if s["step"] >= warmup_step and s["fds"] is not None]
            if fd_post:
                fd_base = fd_post[0]["fds"]
                fd_max = max(s["fds"] for s in fd_post)
                fd_summary = {
                    "baseline_step": fd_post[0]["step"],
                    "baseline": fd_base,
                    "final": fd_post[-1]["fds"],
                    "peak": fd_max,
                    "growth": fd_max - fd_base,
                }
                if fd_max - fd_base > args.max_fd_growth:
                    errors.append(f"fd growth {fd_max - fd_base} > {args.max_fd_growth}")
        else:
            if not pid:
                rss_summary["note"] = "no pid supplied for external --url; RSS/fd checks skipped"
            else:
                rss_summary["note"] = "steps < 10; RSS/fd checks skipped"

        # ---- SIGTERM / session teardown ----
        if srv is not None:
            sigterm_info["requested"] = True
            srv["proc"].terminate()
            close_code = None
            close_reason = None
            deadline = time.time() + 15.0
            while time.time() < deadline:
                try:
                    raw = ws.recv(timeout=max(0.1, deadline - time.time()))
                    # ignore any final messages (e.g. obs_ack)
                    _ = raw
                except ConnectionClosed as exc:
                    if exc.rcvd is not None:
                        close_code = exc.rcvd.code
                        close_reason = exc.rcvd.reason
                    break
                except TimeoutError:
                    break
                except Exception as exc:
                    if isinstance(exc, ConnectionClosed):
                        break
                    errors.append(f"recv during SIGTERM: {type(exc).__name__}: {exc}")
                    break
            try:
                rc = srv["proc"].wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                srv["proc"].kill()
                rc = srv["proc"].wait(timeout=5.0)
                errors.append("server did not exit within 15s of SIGTERM")
            sigterm_info.update({"close_code": close_code, "close_reason": close_reason, "proc_rc": rc})
            print(f"[steps] SIGTERM -> close_code={close_code} reason={close_reason!r} proc_rc={rc}", flush=True)
            if close_code is None:
                errors.append("no WebSocket close frame received after SIGTERM")
            elif close_code != 4410:
                errors.append(f"close code {close_code} != 4410")
            if rc != 0:
                errors.append(f"server exit rc={rc} != 0")
            session_open = False
        else:
            # external server: end session gracefully
            try:
                ws.send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_END, sid)))
                recv_until(lambda m: isinstance(m, thin.SessionMessage)
                           and m.type is thin.MessageType.SESSION_ENDED and m.session_id == sid,
                           30, "session_ended")
                session_open = False
            except Exception as exc:
                errors.append(f"session_end failed: {type(exc).__name__}: {exc}")

        lat = sorted(latencies)
        latency_summary = {
            "n": len(lat),
            "min": round(lat[0], 2) if lat else None,
            "median": round(statistics.median(lat), 2) if lat else None,
            "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2) if lat else None,
            "max": round(lat[-1], 2) if lat else None,
        }
        ok = not errors
        summary = {
            "ok": ok,
            "url": url,
            "model": model_name,
            "protocol_version": protocol_version,
            "steps": step_count,
            "obs_sent": obs_sent,
            "requests_every": args.requests_every,
            "elapsed_s": round(elapsed, 3),
            "latency_ms": latency_summary,
            "rss": rss_summary,
            "fd": fd_summary,
            "sigterm": sigterm_info,
            "timeline": samples,
            "max_pointer_px_note": "actions rows are raw from server; not compared to golden in load test",
            "errors": errors,
        }
        print(json.dumps({k: v for k, v in summary.items() if k != "timeline"}))
        if not ok and srv is not None:
            print("[server log tail]\n" + tail_log(srv, 2000), file=sys.stderr)
        if not args.report_only and not ok:
            return 1
        return 0
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}", "errors": errors,
                          "steps": len(latencies)}, default=str))
        if srv is not None:
            print("[server log tail]\n" + tail_log(srv, 2500), file=sys.stderr)
        return 1
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if srv is not None:
            rc = stop_server(srv)
            print(f"[steps] server stopped rc={rc} log={srv['log_path']}")


if __name__ == "__main__":
    sys.exit(main())
