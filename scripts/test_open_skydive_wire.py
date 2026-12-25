#!/usr/bin/env python3
"""Real open-skydive <-> dexter-metal wire compatibility test (headless fake adapter).

Run with the open-skydive virtualenv python (editable installs of open_skydive,
dexter_client, vla_protocol from open-skydive/dexter):
  /Users/danilamalafeev/Documents/open-skydive/.venv/bin/python \
      scripts/test_open_skydive_wire.py \
      --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} \
        --weights-dir models/dexter-1-0.8b --keep-running"

Exercises open_skydive.desktop.Desktop (session manager + pointer client) against
the real dexter-metal server: view negotiation, warmup, obs streaming, action
decoding, DEXTER_POINTER_TIMEOUT_S / DEXTER_IDLE_TIMEOUT_S / retries+replays,
discovery, and clean disconnect. No OS permissions / GUI input are used.
"""
import argparse
import io
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

DEXTER_METAL = Path("/Users/danilamalafeev/Documents/dexter-metal")
sys.path.insert(0, str(DEXTER_METAL / "scripts"))
from gpu_lock import GpuLock  # noqa: E402
from harness_util import spawn_server, stop_server, tail_log  # noqa: E402

from dexter_client import (  # noqa: E402
    LinkLoss,
    Phase,
    Rect,
    ScreenPoint,
    ServerAddress,
    WindowInfo,
)
from open_skydive.agent.reply import PointerAction, Submit  # noqa: E402
from open_skydive.desktop import Desktop  # noqa: E402
from open_skydive.dexter_status import check_dexter  # noqa: E402

DISPLAY_W, DISPLAY_H = 1366, 768
DISPLAY = Rect(0, 0, DISPLAY_W, DISPLAY_H)
WINDOW = WindowInfo(1, "FakeApp", "Synthetic Window", Rect(0, 0, DISPLAY_W, DISPLAY_H))


def make_frame(seed: int) -> bytes:
    from PIL import Image, ImageDraw
    import numpy as np

    img = Image.new("RGB", (DISPLAY_W, DISPLAY_H), (238, 240, 244))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, DISPLAY_W, 44], fill=(38, 42, 58))
    d.rectangle([16, 12, 160, 32], fill=(72, 88, 124))
    d.rectangle([DISPLAY_W - 150, 12, DISPLAY_W - 12, 32], fill=(196, 202, 216))
    d.rectangle([0, 44, int(DISPLAY_W * 0.18), DISPLAY_H], fill=(224, 228, 236))
    bx0, by0, bx1, by1 = int(DISPLAY_W * 0.42), int(DISPLAY_H * 0.52), int(DISPLAY_W * 0.58), int(DISPLAY_H * 0.62)
    d.rectangle([bx0, by0, bx1, by1], fill=(40, 120, 220), outline=(20, 70, 150), width=3)
    d.text((bx0 + 18, by0 + 14), "Save", fill=(255, 255, 255))
    p = int(((seed % 4) / 3.0) * DISPLAY_W * 0.35)
    d.rectangle([int(DISPLAY_W * 0.22), int(DISPLAY_H * 0.80), int(DISPLAY_W * 0.22) + max(4, p), int(DISPLAY_H * 0.80) + 14], fill=(60, 160, 90))
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(seed)
    arr = (arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16)).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=50)
    return buf.getvalue()


class FakePermissions:
    def missing(self):
        return []

    def request(self, permission):
        pass


class FakeLock:
    def __init__(self):
        self.held = False

    def acquire(self):
        self.held = True

    def release(self):
        self.held = False


class FakeWatch:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


class FakeFrameSource:
    def __init__(self):
        self.count = 0
        self.started = False
        self.stopped = False
        self.display = None
        self.cache = {}

    def start(self, display):
        self.started = True
        self.display = display

    def newest(self, rect):
        key = (rect.w, rect.h)
        if key not in self.cache:
            self.cache[key] = [make_frame(i) for i in range(4)]
        data = self.cache[key][self.count % 4]
        self.count += 1
        return data

    def check(self):
        pass

    def stop(self):
        self.stopped = True

    def restarts(self):
        return ()


class FakeDesktop:
    def __init__(self):
        self.where = ScreenPoint(0, 0)
        self.events = []
        self.lock = threading.Lock()

    def display_rects(self):
        return (DISPLAY,)

    def list_windows(self):
        return (WINDOW,)

    def position(self):
        return self.where

    def apply(self, command):
        with self.lock:
            self.events.append(("apply", command.position.x, command.position.y, command.left_down, command.right_down, command.scroll_ticks))
            self.where = command.position

    def move(self, to, stopped):
        if not stopped.is_set():
            self.where = to
            self.events.append(("move", to.x, to.y))

    def click(self, at, button, count, stopped):
        self.move(at, stopped)
        for i in range(1, count + 1):
            if stopped.is_set():
                return
            self.events.append(("down", button, i))
            self.events.append(("up", button, i))

    def drag(self, start, end, stopped):
        self.where = start
        self.events.append(("drag", start.x, start.y, end.x, end.y))

    def type_text(self, text, stopped):
        self.events.append(("type", text))

    def press_keys(self, keys, stopped):
        self.events.append(("keys", tuple(keys)))

    def require_keys(self, keys):
        if not keys or not all(keys):
            raise ValueError("bad keys")

    def release_all(self):
        self.events.append(("release_all",))


class FakeAdapter:
    name = "macos"  # dexter_client Platform.MACOS value

    def __init__(self):
        self.desktop_obj = FakeDesktop()
        self.frame_source = FakeFrameSource()
        self.watch = None
        self.lock = FakeLock()
        self.permissions_entered = 0

    def desktop(self):
        return self.desktop_obj

    def capture(self):
        return self.frame_source

    def watch_mouse(self, callback, on_failure):
        self.watch = FakeWatch()
        return self.watch

    def screen_lock(self):
        return self.lock

    @contextmanager
    def permissions(self):
        self.permissions_entered += 1
        yield FakePermissions()


def observe_until(desktop, predicate, timeout_s=10.0):
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        obs = desktop.observe(0.05)
        time.sleep(0.005)
        last = obs
        if predicate(obs):
            return obs
    raise TimeoutError(f"predicate not met; last pointer={last.pointer if last else None} "
                       f"running={last.running if last else None} held={last.held if last else None}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-cmd", default=None)
    ap.add_argument("--url", default=None)
    ap.add_argument("--log", default=str(DEXTER_METAL / "build" / "open_skydive_wire_server.log"))
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()

    lock = None
    if not args.no_lock:
        lock = GpuLock()
        lock.__enter__()
    srv = None
    errors = []
    report = {}
    try:
        if args.url:
            url = args.url
        elif args.server_cmd:
            srv = spawn_server(
                args.server_cmd,
                cwd=str(DEXTER_METAL),
                env={},
                log_path=args.log,
                label="skydive-wire",
                ready_timeout=180.0,
            )
            url = srv["url"]
        else:
            print("ERROR: pass --url or --server-cmd", file=sys.stderr)
            return 2

        # 1) discovery / check_dexter (probe with protocol_version 0 -> 4400 close => found)
        address = ServerAddress(url, None)
        t0 = time.time()
        status = check_dexter(address)
        report["check_dexter"] = {"result": status, "seconds": round(time.time() - t0, 3)}
        if status is not None:
            errors.append(f"check_dexter returned {status!r}")

        # 2) open open-skydive Desktop (real DexterSession/ThinSession/Player)
        adapter = FakeAdapter()
        desktop = Desktop(
            adapter,
            address,
            pointer_timeout_s=2.0,
            idle_timeout_s=0.5,
            pointer_retries=2,
            idle_replays=1,
            wait_still_s=1.0,
            trace_dir=None,
        )
        t_open = time.time()
        desktop.open()
        obs = observe_until(desktop, lambda o: o.pointer == "ready", timeout_s=30.0)
        report["open"] = {
            "seconds": round(time.time() - t_open, 3),
            "pointer": obs.pointer,
            "display": [obs.display.x, obs.display.y, obs.display.w, obs.display.h],
            "frame": [obs.frame.width, obs.frame.height],
            "windows": [w.id for w in obs.windows],
            "pointer_problem": None if obs.pointer_problem is None else obs.pointer_problem.text,
        }

        # 3) pointer click via open-skydive Submit/PointerAction (window-scoped view negotiation)
        action = PointerAction(id="p_click", tool="pointer", instruction="Click the Save button", window=1)
        desktop.apply(Submit(kind="submit", actions=[action]), obs)
        obs = observe_until(desktop, lambda o: not o.running and not o.held, timeout_s=20.0)
        press_events = [e for e in adapter.desktop_obj.events if e[0] == "apply"]
        report["pointer_click"] = {
            "results": list(obs.results),
            "refusals": list(obs.refusals),
            "held": obs.held,
            "apply_events": len(press_events),
            "last_apply": press_events[-1] if press_events else None,
            "frames": adapter.frame_source.count,
        }
        if obs.held is not None:
            errors.append(f"pointer click held: {obs.held}")
        if not any(e[3] or e[4] for e in press_events):
            errors.append("pointer click produced no mouse button down in desktop.apply")

        # 4) pointer no-action path -> exercises DEXTER_IDLE_TIMEOUT_S + idle_replays + timeout/retries
        idle_action = PointerAction(id="p_hover", tool="pointer", instruction="Hover over the Save button", window=1)
        desktop.apply(Submit(kind="submit", actions=[idle_action]), obs)
        try:
            obs2 = observe_until(
            desktop,
            lambda o: o.held is not None or (not o.running and len(o.results) > 0),
            timeout_s=8.0,
        )
        except TimeoutError:
            obs2 = desktop.observe(0.05)
        report["pointer_no_action"] = {
            "results": list(obs2.results),
            "held": obs2.held,
            "pointer": obs2.pointer,
            "frames": adapter.frame_source.count,
        }
        if obs2.held is not None:
            desktop.stop_batch()
            try:
                observe_until(desktop, lambda o: not o.running, timeout_s=3.0)
            except Exception:
                pass

        # 5) clean disconnect (session_end / close)
        desktop.close()
        time.sleep(0.2)
        report["close"] = {
            "lock_released": not adapter.lock.held,
            "watch_stopped": adapter.watch is not None and adapter.watch.stopped,
            "frames": adapter.frame_source.count,
        }
        if adapter.lock.held:
            errors.append("screen lock not released on close")
        if adapter.watch is not None and not adapter.watch.stopped:
            errors.append("mouse watch not stopped on close")

        report["ok"] = not errors
        report["errors"] = errors
        report["url"] = url
        print(json.dumps(report, indent=1))
        return 0 if not errors else 1
    finally:
        if srv:
            rc = stop_server(srv)
            print(f"[wire] server stopped rc={rc} log={srv['log_path']}", file=sys.stderr)
        if lock is not None:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    sys.exit(main())
