#!/usr/bin/env python3
"""Drive the official Python `dexter_client` end-to-end with a fake Adapter.

No real screen/input permissions are needed: a deterministic PIL frame source,
a fake desktop (display + window rect, mouse apply log), fake mouse watch and
permissions satisfy `dexter_client.adapter.Adapter`.

Requires the official packages on sys.path:
  /tmp/dexter-ref/src and /tmp/dexter-ref/src/client
(they are injected automatically below). Works with the official dexter-server
venv python or system python3 if websockets/msgpack/PIL/httpx/numpy exist.

Examples:
  # spawn official MLX server under gpu lock
  python3 /Users/danilamalafeev/Documents/dexter-metal/scripts/gpu_lock.py -- \
      python3 scripts/run_e2e_client.py --official --log build/e2e_official.log
  # spawn dexter-metal server binary
  python3 scripts/run_e2e_client.py \
      --server-cmd "build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running"
  # connect to a running server
  python3 scripts/run_e2e_client.py --url ws://127.0.0.1:8765/ws
"""
import argparse
import io
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness_util import spawn_server, stop_server, tail_log  # noqa: E402

REF = Path("/tmp/dexter-ref")
for p in (str(REF / "src"), str(REF / "src" / "interfaces"), str(REF / "src" / "client")):
    if p not in sys.path:
        sys.path.insert(0, p)


def import_client():
    import dexter_client
    import dexter_client.session as dc_session

    # The source checkout under /tmp/dexter-ref is not pip-installed, so
    # importlib.metadata.version("dexter-client") raises PackageNotFoundError.
    # Patch only the reported package version string for the handshake.
    try:
        dc_session.package_version()
    except Exception:
        dc_session.package_version = lambda: "0.1.5"
    from dexter_client.actions import Pointer
    from dexter_client.address import ServerAddress
    from dexter_client.adapter import Holder
    from dexter_client.events import BatchStatus, StepStatus
    from vla_client.screen import MouseCommand, ScreenPoint, WindowInfo
    from vla_client.session import EndRule, PointerHow, Phase
    from vla_protocol import Platform, Rect

    return {
        "dexter_client": dexter_client,
        "Pointer": Pointer,
        "ServerAddress": ServerAddress,
        "Holder": Holder,
        "BatchStatus": BatchStatus,
        "StepStatus": StepStatus,
        "MouseCommand": MouseCommand,
        "ScreenPoint": ScreenPoint,
        "WindowInfo": WindowInfo,
        "EndRule": EndRule,
        "PointerHow": PointerHow,
        "Phase": Phase,
        "Platform": Platform,
        "Rect": Rect,
    }


# ---------------------------------------------------------------------------
# Fake adapter (deterministic, no OS permissions)
# ---------------------------------------------------------------------------
def make_fake_types(mods):
    Rect = mods["Rect"]
    ScreenPoint = mods["ScreenPoint"]
    MouseCommand = mods["MouseCommand"]
    WindowInfo = mods["WindowInfo"]
    Platform = mods["Platform"]

    DISPLAY_W, DISPLAY_H = 1366, 768
    DISPLAY = Rect(0, 0, DISPLAY_W, DISPLAY_H)
    WINDOW = WindowInfo(1, "FakeApp", "Synthetic Window", Rect(0, 0, DISPLAY_W, DISPLAY_H))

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
        """Deterministic 1366x768 PIL JPEG frames; no screen capture."""

        def __init__(self, quality=50, variants=4):
            self.quality = quality
            self.variants = variants
            self.cache = {}
            self.count = 0
            self.started = False
            self.stopped = False
            self.display = None

        def _build_frames(self, w, h):
            from PIL import Image, ImageDraw

            frames = []
            for idx in range(self.variants):
                img = Image.new("RGB", (w, h), (238, 240, 244))
                d = ImageDraw.Draw(img)
                # top bar + fake app chrome
                d.rectangle([0, 0, w, 44], fill=(38, 42, 58))
                d.rectangle([16, 12, 160, 32], fill=(72, 88, 124))
                d.rectangle([w - 150, 12, w - 12, 32], fill=(196, 202, 216))
                # left sidebar / content cards
                d.rectangle([0, 44, int(w * 0.18), h], fill=(224, 228, 236))
                for i in range(4):
                    x0 = int(w * (0.22 + 0.18 * i))
                    d.rectangle([x0, int(h * 0.18), x0 + int(w * 0.14), int(h * 0.34)],
                                fill=(250, 250, 252), outline=(140, 148, 164), width=2)
                    d.text((x0 + 8, int(h * 0.18) + 8), f"Item {i + 1}", fill=(60, 64, 72))
                # a clear "Save" button in the middle of the content area
                bx0, by0, bx1, by1 = int(w * 0.42), int(h * 0.52), int(w * 0.58), int(h * 0.62)
                d.rectangle([bx0, by0, bx1, by1], fill=(40, 120, 220), outline=(20, 70, 150), width=3)
                d.text((bx0 + 18, by0 + 14), "Save", fill=(255, 255, 255))
                # deterministic animated progress bar (makes consecutive frames differ slightly)
                p = int((idx / max(1, self.variants - 1)) * (w * 0.35))
                d.rectangle([int(w * 0.22), int(h * 0.80), int(w * 0.22) + max(4, p), int(h * 0.80) + 14],
                            fill=(60, 160, 90))
                # deterministic cursor marker
                cx = int(w * (0.25 + 0.1 * idx))
                cy = int(h * 0.45)
                d.rectangle([cx - 3, cy - 3, cx + 3, cy + 3], fill=(240, 40, 40))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=self.quality)
                frames.append(buf.getvalue())
            return frames

        def frames_for(self, w, h):
            key = (w, h)
            if key not in self.cache:
                self.cache[key] = self._build_frames(w, h)
            return self.cache[key]

        def start(self, display):
            self.started = True
            self.display = display

        def newest(self, rect):
            frames = self.frames_for(rect.w, rect.h)
            data = frames[self.count % len(frames)]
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
            self.held_buttons = []
            self.held_keys = []
            self.thread_lock = threading.Lock()

        def display_rects(self):
            return (DISPLAY,)

        def list_windows(self):
            return (WINDOW,)

        def position(self):
            return self.where

        def apply(self, command):
            with self.thread_lock:
                self.events.append(("apply", command))
                self.where = command.position

        def move(self, to, stopped):
            if stopped.is_set():
                return
            self.where = to
            self.events.append(("move", to))

        def click(self, at, button, count, stopped):
            self.move(at, stopped)
            for i in range(1, count + 1):
                if stopped.is_set():
                    return
                self.events.append(("down", button, i))
                self.events.append(("up", button, i))

        def drag(self, start, end, stopped):
            self.where = start
            self.events.append(("drag", start, end))

        def type_text(self, text, stopped):
            self.events.append(("type", text))

        def press_keys(self, keys, stopped):
            self.events.append(("keys", tuple(keys)))

        def require_keys(self, keys):
            if not keys or not all(keys):
                raise ValueError("bad keys")

        def release_all(self):
            self.events.append(("release_all",))
            self.held_buttons.clear()
            self.held_keys.clear()

    class FakeAdapter:
        name = Platform.MACOS

        def __init__(self):
            self._desktop = FakeDesktop()
            self._frames = FakeFrameSource()
            self._watch = None
            self._lock = FakeLock()
            self.permissions_entered = 0
            self.watch_starts = 0

        @property
        def desktop_obj(self):
            return self._desktop

        @property
        def frame_source(self):
            return self._frames

        def desktop(self):
            return self._desktop

        def capture(self):
            return self._frames

        def watch_mouse(self, callback, on_failure):
            self.watch_starts += 1
            self._watch = FakeWatch()
            return self._watch

        def screen_lock(self):
            return self._lock

        @contextmanager
        def permissions(self):
            self.permissions_entered += 1
            try:
                yield FakePermissions()
            finally:
                pass

    return FakeAdapter, DISPLAY, WINDOW


def spawn_official(port=None, log_path=None):
    cmd = [
        "/tmp/dexter-ref/src/server/.venv/bin/python", "-m", "dexter_server.server",
        "serve", "--host", "127.0.0.1", "--port", "{port}", "--device", "mlx",
        "--keep-running",
    ]
    return spawn_server(
        cmd, cwd="/tmp/dexter-ref/src/server", env={"PYTHONPATH": "/tmp/dexter-ref/src"},
        log_path=log_path or (PROJECT / "build" / "e2e_official_server.log"),
        label="e2e-official", ready_timeout=180.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--official", action="store_true", help="spawn the official MLX server")
    ap.add_argument("--server-cmd", default=None)
    ap.add_argument("--server-cwd", default=str(PROJECT))
    ap.add_argument("--server-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--log", default=None)
    ap.add_argument("--instruction", default="Click the Save button")
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--end-rule", choices=["none", "status"], default="none")
    ap.add_argument("--no-needs-input", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    mods = import_client()
    FakeAdapter, DISPLAY, WINDOW = make_fake_types(mods)
    errors = []

    srv = None
    try:
        if args.url:
            url = args.url
        elif args.official:
            srv = spawn_official(log_path=args.log)
            url = srv["url"]
        elif args.server_cmd:
            env = {}
            for kv in args.server_env:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    env[k] = v
            srv = spawn_server(
                args.server_cmd, cwd=args.server_cwd, env=env,
                log_path=args.log or (PROJECT / "build" / "e2e_server.log"),
                label="e2e-server", ready_timeout=180.0,
            )
            url = srv["url"]
        else:
            print("ERROR: provide --url, --official, or --server-cmd", file=sys.stderr)
            return 2

        print(f"[e2e] connecting official dexter_client to {url}", flush=True)
        adapter = FakeAdapter()
        address = mods["ServerAddress"](url, None)
        t0 = time.time()
        session = mods["dexter_client"].connect(adapter, address, ready_within_s=120.0)
        connect_s = time.time() - t0

        state = session.state()
        model = state.model
        if model != "dexter-1-0.8b":
            errors.append(f"model name {model!r} != 'dexter-1-0.8b'")
        if state.phase is not mods["Phase"].READY:
            errors.append(f"session phase {state.phase} != READY")

        protocol_version = None
        server_config = None
        try:
            conn = session.thin.link.connection
            cfg = conn.config
            protocol_version = cfg.protocol_version
            server_config = {
                "protocol_version": cfg.protocol_version,
                "control_hz": cfg.control_hz,
                "image_schedule": {
                    "request_stride": cfg.image_schedule.request_stride,
                    "images_per_request": cfg.image_schedule.images_per_request,
                    "image_stride": cfg.image_schedule.image_stride,
                    "image_on_every_capture": cfg.image_schedule.image_on_every_capture,
                },
                "play": {
                    "button_threshold": cfg.play.button_threshold,
                    "cursor_deadzone": cfg.play.cursor_deadzone,
                    "scroll_threshold": cfg.play.scroll_threshold,
                    "scroll_gain": cfg.play.scroll_gain,
                },
                "combine": cfg.combine.name.value,
                "model": cfg.model,
                "allowed_features": sorted(f.value for f in cfg.allowed_features),
            }
            if protocol_version != 106:
                errors.append(f"protocol_version {protocol_version} != 106")
            if server_config["combine"] != "play_steps":
                errors.append(f"combine {server_config['combine']} != play_steps")
            if not server_config["image_schedule"]["image_on_every_capture"]:
                errors.append("image_on_every_capture is false")
            if server_config["allowed_features"]:
                errors.append(f"unexpected allowed_features {server_config['allowed_features']}")
        except Exception as exc:
            errors.append(f"cannot inspect server_config: {type(exc).__name__}: {exc}")

        displays = session.displays()
        windows = session.windows()
        print(f"[e2e] connected in {time.time() - t0:.2f}s state={state} displays={displays} windows={windows}")

        view = windows[0].id if windows else mods["Rect"](0, 0, 1366, 768)
        end_rule = mods["EndRule"].STATUS if args.end_rule == "status" else None
        action = mods["Pointer"](
            args.instruction,
            view,
            timeout_s=args.timeout,
            end=end_rule,
            needs_input=not args.no_needs_input,
        )
        t_ptr = time.time()
        batch = session.submit([action])
        result = batch.wait()
        ptr_s = time.time() - t_ptr
        print(f"[e2e] batch status={result.status} elapsed={ptr_s:.2f}s results={len(result.results)} "
              f"held={result.held is not None} error={result.error!r}")

        pointer_info = None
        step_status = None
        if result.held is not None:
            errors.append(f"batch held: {type(result.held.error).__name__}: {result.held.error}")
        elif result.error is not None:
            errors.append(f"batch error: {type(result.error).__name__}: {result.error}")
        if result.status is not mods["BatchStatus"].COMPLETE:
            errors.append(f"batch status {result.status} != COMPLETE")
        if not result.results:
            errors.append("no step results")
        else:
            sr = result.results[-1]
            step_status = sr.status.value
            if sr.status is not mods["StepStatus"].DONE:
                errors.append(f"step status {sr.status} != DONE")
            if sr.error is not None:
                errors.append(f"step error: {type(sr.error).__name__}: {sr.error}")
            end = sr.value
            if end is None:
                errors.append("Pointer returned no value")
            else:
                pointer_info = {
                    "how": end.how.value if hasattr(end.how, "value") else str(end.how),
                    "seconds": end.seconds,
                    "tries": end.tries,
                    "acted": end.acted,
                    "presses": [{"x": p.point.x, "y": p.point.y, "button": str(p.button.value if hasattr(p.button, "value") else p.button)}
                                for p in end.presses],
                    "scrolls": [{"x": s.point.x, "y": s.point.y, "ticks": s.ticks} for s in end.scrolls],
                }
                print(f"[e2e] PointerEnd: {json.dumps(pointer_info)}")

        desktop = adapter.desktop_obj
        frames = adapter.frame_source
        frames_sent = frames.count
        desktop_summary = {
            "events": len(desktop.events),
            "apply_events": sum(1 for e in desktop.events if e[0] == "apply"),
            "position": [desktop.where.x, desktop.where.y],
            "press_events": sum(1 for e in desktop.events if e[0] in ("apply",) and (e[1].left_down or e[1].right_down or e[1].scroll_ticks != 0)),
        }
        if pointer_info is not None:
            if (pointer_info["how"] not in ("released", "complete", "timed out")):
                errors.append(f"unexpected pointer outcome {pointer_info['how']}")
            if not pointer_info["acted"] and not args.no_needs_input:
                errors.append("pointer acted=false (no presses or scrolls)")
            if pointer_info["presses"] and desktop_summary["press_events"] == 0:
                errors.append("PointerEnd has presses but desktop saw no apply with button/scroll down")
        if frames_sent < 4:
            errors.append(f"too few synthetic frames captured: {frames_sent}")

        try:
            close_res = session.close()
            close_info = {
                "phase": close_res.state.phase.value,
                "reason": None if close_res.reason is None else f"{type(close_res.reason).__name__}: {close_res.reason}",
                "pointers_played": close_res.pointers_played,
            }
            if close_res.reason is not None:
                errors.append(f"session close reason: {type(close_res.reason).__name__}: {close_res.reason}")
            if close_info["phase"] != "closed":
                errors.append(f"closed session phase {close_info['phase']} != closed")
        except Exception as exc:
            close_info = {"error": f"{type(exc).__name__}: {exc}"}
            errors.append(f"session.close failed: {type(exc).__name__}: {exc}")

        ok = not errors
        summary = {
            "ok": ok,
            "url": url,
            "model": model,
            "protocol_version": protocol_version,
            "server_config": server_config,
            "connect_s": round(connect_s, 3),
            "pointer": pointer_info,
            "step_status": step_status,
            "batch_status": result.status.value,
            "desktop": desktop_summary,
            "frames_sent": frames_sent,
            "watch_starts": adapter.watch_starts,
            "permissions_entries": adapter.permissions_entered,
            "close": close_info,
            "errors": errors,
        }
        print(json.dumps(summary))
        if not ok and srv:
            print("[server log tail]\n" + tail_log(srv, 1500), file=sys.stderr)
        if not ok and not args.report_only:
            return 1
        return 0
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}", "errors": errors,
                          "url": args.url or ""}))
        if srv:
            print("[server log tail]\n" + tail_log(srv, 2500), file=sys.stderr)
        return 1
    finally:
        if srv:
            rc = stop_server(srv)
            print(f"[e2e] server stopped rc={rc} log={srv['log_path']}")


if __name__ == "__main__":
    sys.exit(main())
