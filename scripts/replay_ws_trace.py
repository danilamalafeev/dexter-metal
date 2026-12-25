#!/usr/bin/env python3
"""Replay the recorded official c2s WebSocket trace against a server and compare outputs.

Trace format (tests/golden/ws_trace.bin):
  u32 count, then count * (u8 dir: 0=c2s, 1=s2c; u64 len; bytes msgpack)

Replay policy: recorded c2s messages are sent in order; for each obs we wait for its
obs_ack and (if request=true) for the actions message before sending further obs, so
the model call always reads the intended frame (no request coalescing). All s2c
messages are compared to the recorded golden s2c replies.

Needs msgpack + websockets (present in system python and the official venv).
"""
import argparse
import json
import os
import struct
import sys
import time
from collections import deque
from pathlib import Path

import msgpack
from websockets.sync.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness_util import spawn_server, stop_server, tail_log  # noqa: E402

MAIN_GOLDEN = Path(os.environ.get("DEXTER_GOLDEN_DIR", str(PROJECT / "tests" / "golden")))


def read_trace(path):
    data = Path(path).read_bytes()
    if len(data) < 4:
        raise ValueError("trace file too short")
    count = struct.unpack_from("<I", data, 0)[0]
    pos = 4
    items = []
    for _ in range(count):
        if pos + 9 > len(data):
            raise ValueError("truncated trace record header")
        direction = data[pos]
        length = struct.unpack_from("<Q", data, pos + 1)[0]
        pos += 9
        raw = data[pos : pos + length]
        if len(raw) != length:
            raise ValueError("truncated trace record body")
        pos += length
        items.append((direction, raw, msgpack.unpackb(raw, raw=False)))
    if pos != len(data):
        raise ValueError(f"trailing bytes in trace: {len(data) - pos}")
    return items


def jd(x):
    return json.dumps(x, default=lambda b: f"<{len(b)} bytes>")


def deep_equal(a, b, tol=1e-6, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return f"{path}: keys differ got={sorted(a.keys())} want={sorted(b.keys())}"
        for k in a:
            err = deep_equal(a[k], b[k], tol, f"{path}.{k}")
            if err:
                return err
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            err = deep_equal(x, y, tol, f"{path}[{i}]")
            if err:
                return err
        return None
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        if abs(float(a) - float(b)) > tol:
            return f"{path}: {a!r} != {b!r}"
        return None
    if a != b:
        return f"{path}: {a!r} != {b!r}"
    return None


def gesture_from_rows(rows, threshold=0.5):
    """Invert spec 1.4 gesture rules from outgoing 4x5 action rows."""
    if not rows or len(rows) < 4:
        return "invalid"
    left = [r[2] > threshold for r in rows]
    right = rows[0][3] > threshold
    scroll = rows[0][4]
    if right:
        return "right_click"
    if scroll > 0.05:
        return "scroll_up"
    if scroll < -0.05:
        return "scroll_down"
    if all(left):
        return "hold"
    if left[0] and left[2] and not left[1] and not left[3]:
        return "double_click"
    if left[0] and not any(left[1:]):
        return "click"
    if not any(left):
        return "up"
    if left[0] and left[1]:
        # possible double_click where row2 is also down in some encodings
        return "hold" if all(left[:3]) else "click"
    return "unknown"


def compare_actions(got, gold, capture_w, capture_h):
    errors = []
    info = {
        "read_frame_id": got.get("read_frame_id"),
        "golden_read_frame_id": gold.get("read_frame_id"),
        "first_frame_id": got.get("first_frame_id"),
        "max_px": 0.0,
        "max_xy_norm": 0.0,
        "max_buttons": 0.0,
        "inference_ms": got.get("inference_ms"),
        "step_status": got.get("step_status"),
        "gesture": None,
        "golden_gesture": None,
    }
    if got.get("session_id") != gold.get("session_id"):
        errors.append(f"session_id {got.get('session_id')!r} != {gold.get('session_id')!r}")
    if got.get("read_frame_id") != gold.get("read_frame_id"):
        errors.append(f"read_frame_id {got.get('read_frame_id')} != {gold.get('read_frame_id')}")
    if got.get("first_frame_id") != gold.get("first_frame_id"):
        errors.append(f"first_frame_id {got.get('first_frame_id')} != {gold.get('first_frame_id')}")
    if got.get("step_status") != gold.get("step_status"):
        errors.append(f"step_status {got.get('step_status')!r} != {gold.get('step_status')!r}")
    ims = got.get("inference_ms")
    if not isinstance(ims, (int, float)) or not (ims >= 0):
        errors.append(f"bad inference_ms {ims!r}")
    grows = got.get("rows")
    arows = gold.get("rows")
    if not isinstance(grows, list):
        errors.append("rows missing/not list")
        return errors, info
    if len(grows) != len(arows):
        errors.append(f"rows len {len(grows)} != {len(arows)}")
        return errors, info
    for r, (gr, ar) in enumerate(zip(grows, arows)):
        if not isinstance(gr, list) or len(gr) != 5:
            errors.append(f"row {r} malformed")
            continue
        for c in range(5):
            gv, av = float(gr[c]), float(ar[c])
            if gv != gv or gv in (float("inf"), float("-inf")):
                errors.append(f"row {r} col {c} non-finite")
                continue
            e = abs(gv - av)
            if c < 2:
                dim = capture_w if c == 0 else capture_h
                info["max_px"] = max(info["max_px"], e * dim)
                info["max_xy_norm"] = max(info["max_xy_norm"], e)
            else:
                info["max_buttons"] = max(info["max_buttons"], e)
                # buttons/scroll are raw 0/1/-1 values -> require exact class match
                if e > 1e-6:
                    errors.append(f"row {r} col {c}: button/scroll {gv!r} != {av!r}")
    info["gesture"] = gesture_from_rows(grows)
    info["golden_gesture"] = gesture_from_rows(arows)
    if info["gesture"] != info["golden_gesture"]:
        errors.append(f"gesture {info['gesture']} != {info['golden_gesture']}")
    if info["max_px"] > 2.0:
        errors.append(f"pointer px error {info['max_px']:.3f} > 2.0 px")
    return errors, info


def replay(url, items, key=None, action_timeout=180.0, verbose=False):
    errors = []
    c2s = [(raw, m) for d, raw, m in items if d == 0]
    s2c = [m for d, raw, m in items if d == 1]
    golden_actions = {}
    for m in s2c:
        if m.get("type") == "actions":
            golden_actions[m.get("read_frame_id")] = m
    golden_acks = deque(m for m in s2c if m.get("type") == "obs_ack")
    golden_other = deque(m for m in s2c if m.get("type") not in ("obs_ack", "actions"))
    capture = next((m.get("capture") for m in s2c if m.get("type") == "view_set"), {"w": 1366, "h": 768})
    cap_w, cap_h = int(capture.get("w", 1366)), int(capture.get("h", 768))

    headers = None if key is None else {"Authorization": f"Bearer {key}"}
    ack_count = 0
    action_infos = []
    seen_actions = set()
    action_latencies = []

    with ws_connect(
        url, compression=None, additional_headers=headers, max_size=64 * 1024 * 1024,
        open_timeout=30,
    ) as ws:
        def recv_one(timeout):
            try:
                raw = ws.recv(timeout=timeout)
            except TimeoutError:
                raise TimeoutError("timed out waiting for server message")
            return msgpack.unpackb(raw, raw=False)

        def check_other(m):
            mtype = m.get("type")
            if not golden_other:
                errors.append(f"unexpected extra s2c message: {mtype}")
                return
            gold = golden_other.popleft()
            if mtype != gold.get("type"):
                errors.append(f"s2c type {mtype!r} != recorded {gold.get('type')!r}")
                return
            if mtype == "warmup_done":
                return
            err = deep_equal(m, gold, tol=1e-9)
            if err:
                # server_config protocol/model etc must match recorded golden
                errors.append(f"{mtype} mismatch: {err}")

        def handle_message(m, expect_ack_fid=None, expect_action_fid=None):
            nonlocal ack_count
            mtype = m.get("type")
            if mtype == "obs_ack":
                ack_count += 1
                if not golden_acks:
                    errors.append("unexpected extra obs_ack")
                    return
                gold = golden_acks.popleft()
                if expect_ack_fid is not None and m.get("frame_id") != expect_ack_fid:
                    errors.append(f"obs_ack frame_id {m.get('frame_id')} != expected {expect_ack_fid}")
                err = deep_equal(m, gold, tol=1e-9)
                if err:
                    errors.append(f"obs_ack mismatch: {err}")
            elif mtype == "actions":
                rfid = m.get("read_frame_id")
                gold = golden_actions.get(rfid)
                if gold is None:
                    errors.append(f"actions for unexpected read_frame_id {rfid}")
                    return
                if rfid in seen_actions:
                    errors.append(f"duplicate actions for read_frame_id {rfid}")
                    return
                seen_actions.add(rfid)
                aerrs, info = compare_actions(m, gold, cap_w, cap_h)
                info["errors"] = aerrs
                action_infos.append(info)
                for e in aerrs:
                    errors.append(f"actions[{rfid}]: {e}")
                if verbose or True:
                    print(
                        f"  actions read_frame_id={rfid} first={info['first_frame_id']} "
                        f"ptr_px={info['max_px']:.4f} step={info['step_status']} "
                        f"gesture={info['gesture']} inf_ms={info['inference_ms']} "
                        f"{'OK' if not aerrs else 'FAIL'}"
                    )
            else:
                check_other(m)

        expected_reply = {
            "config": "server_config",
            "view": "view_set",
            "warmup": "warmup_done",
            "session_begin": "session_ready",
            "session_end": "session_ended",
        }
        for raw, m in c2s:
            mtype = m.get("type")
            ws.send(raw)
            if mtype == "obs":
                fid = m.get("frame_id")
                req = bool(m.get("request"))
                t0 = time.perf_counter()
                got_ack = False
                got_action = False
                deadline = time.time() + action_timeout
                while not (got_ack and (not req or got_action)):
                    if time.time() > deadline:
                        errors.append(f"timeout waiting obs_ack/actions for frame {fid}")
                        break
                    msg = recv_one(max(0.1, deadline - time.time()))
                    if msg.get("type") == "obs_ack":
                        handle_message(msg, expect_ack_fid=fid)
                        got_ack = True
                    elif msg.get("type") == "actions":
                        handle_message(msg)
                        if req:
                            got_action = True
                    else:
                        handle_message(msg)
                if req and got_action:
                    action_latencies.append((time.perf_counter() - t0) * 1000.0)
            elif mtype in expected_reply:
                want = expected_reply[mtype]
                deadline = time.time() + action_timeout
                got = False
                while not got:
                    if time.time() > deadline:
                        errors.append(f"timeout waiting {want} after {mtype}")
                        break
                    msg = recv_one(max(0.1, deadline - time.time()))
                    if msg.get("type") == want:
                        handle_message(msg)
                        got = True
                    else:
                        handle_message(msg)
            else:
                # keepalive etc: no reply expected
                pass
        # drain any trailing messages briefly
        while True:
            try:
                raw = ws.recv(timeout=0.15)
            except Exception:
                break
            handle_message(msgpack.unpackb(raw, raw=False))
        try:
            ws.close()
        except Exception:
            pass

    if golden_acks:
        errors.append(f"{len(golden_acks)} golden obs_ack messages were never seen")
    if golden_other:
        errors.append(f"{len(golden_other)} recorded s2c messages were never seen: "
                      f"{[m.get('type') for m in golden_other]}")
    missing_actions = sorted(set(golden_actions) - seen_actions)
    if missing_actions:
        errors.append(f"missing actions for read_frame_ids {missing_actions}")

    ok = not errors
    summary = {
        "ok": ok,
        "capture": {"w": cap_w, "h": cap_h},
        "obs_acks": ack_count,
        "golden_obs_acks": len([m for m in s2c if m.get("type") == "obs_ack"]),
        "actions": len(action_infos),
        "golden_actions": len(golden_actions),
        "max_pointer_px": max((a["max_px"] for a in action_infos), default=0.0),
        "max_buttons": max((a["max_buttons"] for a in action_infos), default=0.0),
        "latency_ms": {
            "min": round(min(action_latencies), 2) if action_latencies else None,
            "median": round(sorted(action_latencies)[len(action_latencies) // 2], 2) if action_latencies else None,
            "max": round(max(action_latencies), 2) if action_latencies else None,
        },
        "action_details": action_infos,
        "errors": errors,
    }
    return ok, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=None)
    ap.add_argument("--golden-dir", default=str(MAIN_GOLDEN))
    ap.add_argument("--url", default=None)
    ap.add_argument("--server-cmd", default=None)
    ap.add_argument("--server-cwd", default=str(PROJECT))
    ap.add_argument("--server-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--log", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--action-timeout", type=float, default=180.0)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    trace_path = Path(args.trace) if args.trace else Path(args.golden_dir) / "ws_trace.bin"
    if not trace_path.is_file():
        print(f"ERROR: trace not found: {trace_path}", file=sys.stderr)
        return 2
    items = read_trace(trace_path)
    if not args.url and not args.server_cmd:
        print("ERROR: provide --url or --server-cmd", file=sys.stderr)
        return 2

    srv = None
    try:
        if args.server_cmd:
            env = {}
            for kv in args.server_env:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    env[k] = v
            srv = spawn_server(
                args.server_cmd,
                cwd=args.server_cwd,
                env=env,
                log_path=args.log or (PROJECT / "build" / "replay_ws_server.log"),
                label="replay-ws",
                ready_timeout=180.0,
            )
            url = srv["url"]
        else:
            url = args.url
        print(f"[replay] trace={trace_path} ({len(items)} msgs) -> {url}", flush=True)
        ok, summary = replay(url, items, key=args.key, action_timeout=args.action_timeout,
                             verbose=args.verbose)
        print(json.dumps({"ok": summary["ok"], "actions": summary["actions"],
                          "obs_acks": summary["obs_acks"],
                          "max_pointer_px": round(summary["max_pointer_px"], 4),
                          "latency_ms": summary["latency_ms"],
                          "errors": summary["errors"]}))
        if not ok and srv:
            print("[server log tail]\n" + tail_log(srv, 1500), file=sys.stderr)
        if not ok and not args.report_only:
            return 1
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if srv:
            print("[server log tail]\n" + tail_log(srv, 2500), file=sys.stderr)
        return 1
    finally:
        if srv:
            rc = stop_server(srv)
            if args.verbose:
                print(f"[replay] server stopped rc={rc}")


if __name__ == "__main__":
    sys.exit(main())
