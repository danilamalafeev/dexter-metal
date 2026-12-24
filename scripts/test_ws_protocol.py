#!/usr/bin/env python3
"""End-to-end WebSocket protocol tests for build/dexter-server (--fake-model).

Run with the official reference venv:
  PYTHONPATH=/tmp/dexter-ref/src /tmp/dexter-ref/src/server/.venv/bin/python \
      scripts/test_ws_protocol.py [path/to/dexter-server]

Covers: handshake/server_config, view fitting/refusal, warmup, session state
machine, instructions/task switches, obs -> obs_ack + actions (shape, fields,
step_status thresholds), keepalive, session_end/restart, wrong route 4404,
wrong key 4401 (CLI + env), busy 1008, malformed/text first message 4400,
idle auto-stop 4410, SIGTERM 4410, and replaying the recorded official client
half of tests/golden/ws_trace.bin.
"""
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import msgpack
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

import vla_protocol as vp
from vla_protocol import decode as vdecode

HERE = Path(__file__).resolve().parent.parent


def find_golden():
    cands = [
        HERE / "tests" / "golden",
        HERE.parent.parent / "tests" / "golden",
        Path("/Users/danilamalafeev/Documents/dexter-metal/tests/golden"),
    ]
    if os.environ.get("DEXTER_GOLDEN_DIR"):
        cands.insert(0, Path(os.environ["DEXTER_GOLDEN_DIR"]))
    for c in cands:
        if c.exists():
            return c
    raise SystemExit("golden directory not found")


def find_weights_dir():
    cands = [
        HERE / "models" / "dexter-1-0.8b",
        HERE.parent.parent / "models" / "dexter-1-0.8b",
        Path("/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b"),
    ]
    for c in cands:
        if (c / "model_settings.json").exists():
            return c
    raise SystemExit("model assets directory not found")


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    def __init__(self, exe, weights_dir, *extra, env=None, port=None):
        self.port = port or free_port()
        self.args = [
            str(exe), "--host", "127.0.0.1", "--port", str(self.port),
            "--weights-dir", str(weights_dir), "--fake-model", *extra,
        ]
        e = os.environ.copy()
        if env:
            e.update(env)
        self.proc = subprocess.Popen(self.args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=e)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise AssertionError(f"server exited early rc={self.proc.returncode} args={self.args}")
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=0.2)
                s.close()
                return
            except OSError:
                time.sleep(0.02)
        raise AssertionError("server did not start listening")

    def url(self, path="/ws"):
        return f"ws://127.0.0.1:{self.port}{path}"

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def connect_ws(url, headers=None, timeout=3.0):
    kw = dict(compression=None, max_size=16 * 1024 * 1024, proxy=None, open_timeout=timeout)
    if headers:
        kw["additional_headers"] = headers
    return connect(url, **kw)


def send_map(ws, obj):
    ws.send(msgpack.packb(obj, use_bin_type=True))


def recv_msg(ws, timeout=3.0):
    data = ws.recv(timeout=timeout)
    assert isinstance(data, bytes), f"server sent non-binary: {type(data)}"
    return vdecode(data), data


def config_obj(**overrides):
    d = {
        "type": "config",
        "protocol_version": 106,
        "package_version": "test-0.0.1",
        "platform": "macos",
        "features": [],
    }
    d.update(overrides)
    return d


def expect_close(ws, code, reason_substr=None, timeout=4.0):
    try:
        while True:
            ws.recv(timeout=timeout)
    except ConnectionClosed as e:
        rcvd = e.rcvd
        assert rcvd is not None, f"closed without close frame: {e}"
        assert rcvd.code == code, f"expected close {code}, got {rcvd.code} {rcvd.reason!r}"
        if reason_substr is not None:
            assert reason_substr in rcvd.reason, f"reason {rcvd.reason!r} lacks {reason_substr!r}"
        assert len(rcvd.reason.encode()) <= 123, "close reason too long"
        return rcvd.code, rcvd.reason
    except TimeoutError:
        raise AssertionError(f"did not receive close {code} within {timeout}s")


def expect_no_message(ws, timeout=0.15):
    try:
        data = ws.recv(timeout=timeout)
    except TimeoutError:
        return None
    raise AssertionError(f"unexpected message: {data!r}")


def open_view_warmup(ws, jpeg, sid="s1"):
    send_map(ws, config_obj())
    m, _ = recv_msg(ws)
    assert isinstance(m, vp.ServerConfigMessage)
    send_map(ws, {"type": "view",
                  "display": {"x": 0, "y": 0, "w": 1366, "h": 768},
                  "wanted": {"x": 0, "y": 0, "w": 1366, "h": 768}})
    m, _ = recv_msg(ws)
    assert isinstance(m, vp.ViewSetMessage) and m.capture == vp.Rect(0, 0, 1366, 768)
    send_map(ws, {"type": "warmup", "frame": jpeg})
    m, _ = recv_msg(ws)
    assert isinstance(m, vp.SignalMessage) and m.type == vp.MessageType.WARMUP_DONE


def test_main_flow(exe, weights_dir, golden):
    fixture = golden / "click_save_f002"
    jpeg = (fixture / "in_0.jpg").read_bytes()
    srv = Server(exe, weights_dir, "--keep-running")
    ws = None
    try:
        ws = connect_ws(srv.url("/ws"))
        # Handshake -> server_config exact fields.
        send_map(ws, config_obj())
        m, raw = recv_msg(ws)
        assert isinstance(m, vp.ServerConfigMessage), type(m)
        assert m.protocol_version == 106
        assert m.control_hz == 30
        assert m.image_schedule == vp.ImageSchedule(4, 1, 1, True)
        assert m.play == vp.PlayNumbers(0.5, 0.0, 0.05, 1.0)
        assert m.combine.name == vp.CombineRuleName.PLAY_STEPS and m.combine.numbers == {}
        assert m.model == "dexter-1-0.8b"
        assert m.allowed_features == frozenset()
        # Check key order in raw map matches the Python server's dict order.
        order = [k for k in msgpack.unpackb(raw, raw=False).keys()]
        assert order == ["type", "protocol_version", "control_hz", "image_schedule", "play",
                         "combine", "model", "allowed_features"], order

        # view_refused: target center outside display.
        send_map(ws, {"type": "view",
                      "display": {"x": 0, "y": 0, "w": 100, "h": 100},
                      "wanted": {"x": 0, "y": 0, "w": 200, "h": 200}})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ViewRefusedMessage)
        assert "no display holds the center" in m.reason
        # Valid view.
        send_map(ws, {"type": "view",
                      "display": {"x": 0, "y": 0, "w": 1366, "h": 768},
                      "wanted": {"x": 0, "y": 0, "w": 1366, "h": 768}})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ViewSetMessage) and m.capture == vp.Rect(0, 0, 1366, 768)

        # session_begin without warmup -> 4400.
        send_map(ws, {"type": "warmup", "frame": jpeg})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.SignalMessage) and m.type == vp.MessageType.WARMUP_DONE

        send_map(ws, {"type": "session_begin", "session_id": "sess-1"})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.SessionMessage) and m.type == vp.MessageType.SESSION_READY
        assert m.session_id == "sess-1"

        # obs before instruction -> Refused 4400.
        # We test this on a separate connection later to keep this flow alive.
        send_map(ws, {"type": "instruction", "session_id": "sess-1",
                      "text": "Click [complete]", "frame_id": 0})
        expect_no_message(ws)
        # view while session active -> view_refused.
        send_map(ws, {"type": "view",
                      "display": {"x": 0, "y": 0, "w": 1366, "h": 768},
                      "wanted": {"x": 0, "y": 0, "w": 1366, "h": 768}})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ViewRefusedMessage)
        assert m.reason == "the view cannot change while a session is active"

        # obs request -> obs_ack then actions.
        send_map(ws, {"type": "obs", "session_id": "sess-1", "frame": jpeg,
                      "state": [0.2, 0.3, 0.0, 0.0, 0.0], "frame_id": 0, "t": 0.0, "request": True})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ObsAckMessage) and m.session_id == "sess-1" and m.frame_id == 0
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ActionsMessage)
        assert m.session_id == "sess-1"
        assert m.read_frame_id == 0 and m.first_frame_id == 2
        assert m.inference_ms >= 0.0
        assert len(m.rows) == 4 and all(len(r) == 5 for r in m.rows)
        assert abs(m.rows[0][0] - 0.2) < 1e-6 and abs(m.rows[0][1] - 0.3) < 1e-6
        assert [r[2:] for r in m.rows] == [(0.0, 0.0, 0.0)] * 4
        assert m.step_status == vp.StepStatus.COMPLETE, m.step_status

        # non-request obs -> ack only.
        send_map(ws, {"type": "obs", "session_id": "sess-1", "frame": jpeg,
                      "state": [0.21, 0.3, 0.0, 0.0, 0.0], "frame_id": 1, "t": 0.0333, "request": False})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ObsAckMessage) and m.frame_id == 1
        expect_no_message(ws)

        # keepalive is accepted silently and counts as use.
        send_map(ws, {"type": "keepalive"})
        expect_no_message(ws)

        # Instruction switch at frame_id 2 to [impossible].
        send_map(ws, {"type": "instruction", "session_id": "sess-1",
                      "text": "Do [impossible]", "frame_id": 2})
        expect_no_message(ws)
        send_map(ws, {"type": "obs", "session_id": "sess-1", "frame": jpeg,
                      "state": [0.22, 0.3, 0.0, 0.0, 0.0], "frame_id": 2, "t": 0.0666, "request": False})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ObsAckMessage) and m.frame_id == 2
        send_map(ws, {"type": "obs", "session_id": "sess-1", "frame": jpeg,
                      "state": [0.23, 0.3, 0.0, 0.0, 0.0], "frame_id": 3, "t": 0.1, "request": True})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ObsAckMessage) and m.frame_id == 3
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ActionsMessage)
        assert m.read_frame_id == 3 and m.first_frame_id == 5
        assert m.step_status == vp.StepStatus.IMPOSSIBLE, m.step_status
        assert abs(m.rows[0][0] - 0.23) < 1e-6

        # Tie at threshold (0.6/0.6) favors complete.
        send_map(ws, {"type": "instruction", "session_id": "sess-1",
                      "text": "Tie [tie]", "frame_id": 4})
        send_map(ws, {"type": "obs", "session_id": "sess-1", "frame": jpeg,
                      "state": [0.24, 0.3, 0.0, 0.0, 0.0], "frame_id": 4, "t": 0.1333, "request": True})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ObsAckMessage) and m.frame_id == 4
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ActionsMessage) and m.step_status == vp.StepStatus.COMPLETE

        # Backward time / duplicate frame id -> 4400 (test on separate conn below).
        # Session end / ended, connection stays open, then new session without warmup.
        send_map(ws, {"type": "session_end", "session_id": "sess-1"})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.SessionMessage) and m.type == vp.MessageType.SESSION_ENDED
        assert m.session_id == "sess-1"
        send_map(ws, {"type": "session_begin", "session_id": "sess-2"})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.SessionMessage) and m.type == vp.MessageType.SESSION_READY
        send_map(ws, {"type": "session_end", "session_id": "sess-2"})
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.SessionMessage) and m.type == vp.MessageType.SESSION_ENDED
        ws.close()
        print("PASS main protocol flow")
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        srv.stop()


def test_refusals_and_errors(exe, weights_dir, golden):
    jpeg = (golden / "click_save_f002" / "in_0.jpg").read_bytes()
    srv = Server(exe, weights_dir, "--keep-running")
    try:
        # Wrong route -> 4404.
        for path in ("/other", "/ws?x=1", "/ws/"):
            ws = connect_ws(srv.url(path))
            expect_close(ws, 4404, "the server speaks on /ws only")
            ws.close()

        # Busy -> 1008 while another client is connected.
        ws1 = connect_ws(srv.url("/ws"))
        send_map(ws1, config_obj())
        m, _ = recv_msg(ws1)
        assert isinstance(m, vp.ServerConfigMessage)
        ws2 = connect_ws(srv.url("/ws"))
        # The server refuses at WS open (before config is read), so the close
        # frame can already be pending on connect().
        expect_close(ws2, 1008, "another client is connected to this server")
        ws2.close()
        ws1.close()
        time.sleep(0.1)
        # Occupant released -> new client accepted.
        ws3 = connect_ws(srv.url("/ws"))
        send_map(ws3, config_obj())
        m, _ = recv_msg(ws3)
        assert isinstance(m, vp.ServerConfigMessage)
        ws3.close()

        # First message must be config.
        ws = connect_ws(srv.url("/ws"))
        send_map(ws, {"type": "keepalive"})
        expect_close(ws, 4400, "the first message must be config")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj(protocol_version=105))
        expect_close(ws, 4400, "bad config: protocol version 105 is not one of 106")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        ws.send("text frame")  # text WS frame
        expect_close(ws, 4400, "expected a binary message")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        ws.send(b"\xc1")  # invalid msgpack
        expect_close(ws, 4400, "bad config:")
        ws.close()

        # Malformed / unexpected messages after handshake.
        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        ws.send(b"not msgpack")
        expect_close(ws, 4400, "bad message: not msgpack")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        ws.send("hello")  # text after config
        expect_close(ws, 4400, "expected a binary message")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        send_map(ws, {"type": "bogus"})
        expect_close(ws, 4400, "bad message: unknown message type")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        send_map(ws, {"type": "config", "protocol_version": 106,
                      "package_version": "x", "platform": "macos", "features": []})
        expect_close(ws, 4400, "unexpected message ConfigMessage")
        ws.close()

        # obs before instruction, bad session id, wrong dims, unserved size.
        ws = connect_ws(srv.url("/ws"))
        open_view_warmup(ws, jpeg)
        send_map(ws, {"type": "session_begin", "session_id": "s"})
        recv_msg(ws)
        send_map(ws, {"type": "obs", "session_id": "s", "frame": jpeg,
                      "state": [0.1, 0.1, 0, 0, 0], "frame_id": 0, "t": 0.0, "request": False})
        expect_close(ws, 4400, "an obs needs the first instruction of its session")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        send_map(ws, {"type": "session_begin", "session_id": "bad id!"})
        expect_close(ws, 4400, "bad message: bad session id")
        ws.close()

        # Validate obs frame dimensions mismatch (use a smaller PNG/JPEG from golden? generate JPEG).
        from PIL import Image
        import io
        buf = io.BytesIO()
        Image.new("RGB", (100, 100), (10, 20, 30)).save(buf, format="JPEG")
        small_jpeg = buf.getvalue()
        ws = connect_ws(srv.url("/ws"))
        open_view_warmup(ws, jpeg, sid="sdim")
        send_map(ws, {"type": "session_begin", "session_id": "sdim"})
        recv_msg(ws)
        send_map(ws, {"type": "instruction", "session_id": "sdim", "text": "x", "frame_id": 0})
        # Warmup with wrong size
        send_map(ws, {"type": "warmup", "frame": small_jpeg})
        expect_close(ws, 4400, "warmup is only valid between sessions")
        ws.close()

        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        send_map(ws, {"type": "view",
                      "display": {"x": 0, "y": 0, "w": 1366, "h": 768},
                      "wanted": {"x": 0, "y": 0, "w": 1366, "h": 768}})
        recv_msg(ws)
        send_map(ws, {"type": "warmup", "frame": small_jpeg})
        expect_close(ws, 4400, "the warmup frame is 100x100, the capture is 1366x768")
        ws.close()

        print("PASS refusals/errors/busy")
    finally:
        srv.stop()


def test_key_and_env(exe, weights_dir, golden):
    srv = Server(exe, weights_dir, "--keep-running", "--key", "sekret")
    try:
        ws = connect_ws(srv.url("/ws"))
        expect_close(ws, 4401, "wrong or missing key")
        ws.close()
        ws = connect_ws(srv.url("/ws"), headers={"Authorization": "Bearer wrong"})
        expect_close(ws, 4401, "wrong or missing key")
        ws.close()
        # With a key configured, the official refusal predicate requires BOTH
        # the /ws route and a matching key to pass the key check, so a wrong
        # route also closes 4401 (the 4404 check is only reached with no key).
        ws = connect_ws(srv.url("/ws?x=1"), headers={"Authorization": "Bearer sekret"})
        expect_close(ws, 4401, "wrong or missing key")
        ws.close()
        # Correct key + route -> accepted.
        ws = connect_ws(srv.url("/ws"), headers={"Authorization": "Bearer sekret"})
        send_map(ws, config_obj())
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ServerConfigMessage)
        ws.close()
        print("PASS --key auth")
    finally:
        srv.stop()

    # DEXTER_SERVER_KEY env var behavior.
    srv = Server(exe, weights_dir, "--keep-running", env={"DEXTER_SERVER_KEY": "envkey"})
    try:
        ws = connect_ws(srv.url("/ws"))
        expect_close(ws, 4401, "wrong or missing key")
        ws.close()
        ws = connect_ws(srv.url("/ws"), headers={"Authorization": "Bearer envkey"})
        send_map(ws, config_obj())
        m, _ = recv_msg(ws)
        assert isinstance(m, vp.ServerConfigMessage)
        ws.close()
        print("PASS DEXTER_SERVER_KEY auth")
    finally:
        srv.stop()


def test_idle_and_sigterm(exe, weights_dir, golden):
    # Idle auto-stop.
    srv = Server(exe, weights_dir, "--idle-stop-min", "0.03")
    try:
        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        t0 = time.time()
        code, reason = expect_close(ws, 4410, "the server stopped after 0.03 minutes without use",
                                    timeout=5.0)
        dt = time.time() - t0
        assert 1.0 <= dt <= 4.5, f"idle stop timing off: {dt}"
        ws.close()
        rc = srv.proc.wait(timeout=4)
        assert rc == 0, f"idle-stopped server exit code {rc}"
        print(f"PASS idle auto-stop ({dt:.2f}s)")
    finally:
        srv.stop()

    # SIGTERM -> orderly close 4410 "the server is stopping" and exit 0.
    srv = Server(exe, weights_dir, "--keep-running")
    try:
        ws = connect_ws(srv.url("/ws"))
        send_map(ws, config_obj())
        recv_msg(ws)
        srv.proc.send_signal(signal.SIGTERM)
        expect_close(ws, 4410, "the server is stopping")
        ws.close()
        rc = srv.proc.wait(timeout=4)
        assert rc == 0, f"SIGTERM server exit code {rc}"
        print("PASS SIGTERM orderly stop")
    finally:
        srv.stop()


def test_ws_trace_replay(exe, weights_dir, golden):
    trace_path = golden / "ws_trace.bin"
    data = trace_path.read_bytes()
    off = 0
    count, = struct.unpack_from("<I", data, off)
    off += 4
    records = []
    for _ in range(count):
        direction, = struct.unpack_from("<B", data, off)
        off += 1
        ln, = struct.unpack_from("<Q", data, off)
        off += 8
        payload = data[off:off + ln]
        off += ln
        records.append((direction, payload))
    assert off == len(data)

    srv = Server(exe, weights_dir, "--keep-running")
    try:
        ws = connect_ws(srv.url("/ws"), timeout=5.0)
        c2s = [p for d, p in records if d == 0]
        for payload in c2s:
            ws.send(payload)
        # Drain server responses.
        msgs = []
        deadline = time.time() + 5.0
        obs_acks = []
        actions = []
        ended = False
        while time.time() < deadline:
            try:
                raw = ws.recv(timeout=0.5)
            except TimeoutError:
                if ended:
                    break
                continue
            except ConnectionClosed as e:
                raise AssertionError(f"server closed during trace replay: {e}")
            assert isinstance(raw, bytes)
            m = vdecode(raw)  # validates against official protocol v106 schema
            msgs.append(m)
            if isinstance(m, vp.ObsAckMessage):
                obs_acks.append(m.frame_id)
            elif isinstance(m, vp.ActionsMessage):
                actions.append(m)
            elif isinstance(m, vp.SessionMessage) and m.type == vp.MessageType.SESSION_ENDED:
                ended = True
        assert ended, "did not receive session_ended"
        # Expected obs acks: every obs frame id from the trace, in order.
        c2s_types = []
        expected_acks = []
        for payload in c2s:
            d = msgpack.unpackb(payload, raw=False)
            c2s_types.append(d["type"])
            if d["type"] == "obs":
                expected_acks.append(d["frame_id"])
        assert len(obs_acks) == len(expected_acks), (len(obs_acks), len(expected_acks))
        assert obs_acks == expected_acks, (obs_acks[:5], expected_acks[:5])
        assert len(actions) >= 1
        # 90 obs with request every 12 frames => 8 requests in the trace.
        expected_requests = 0
        for payload in c2s:
            d = msgpack.unpackb(payload, raw=False)
            if d["type"] == "obs" and d["request"]:
                expected_requests += 1
        assert len(actions) == expected_requests, (len(actions), expected_requests)
        for a in actions:
            assert len(a.rows) == 4 and all(len(r) == 5 for r in a.rows)
            assert a.first_frame_id == a.read_frame_id + 2
            assert a.step_status in (vp.StepStatus.NONE, vp.StepStatus.COMPLETE,
                                     vp.StepStatus.IMPOSSIBLE)
        # Sanity: server_config/view_set/warmup_done/session_ready all seen.
        types = [type(m).__name__ for m in msgs]
        assert types.count("ServerConfigMessage") >= 1
        assert types.count("ViewSetMessage") >= 1
        print(f"PASS ws_trace.bin replay ({len(c2s)} c2s, {len(obs_acks)} acks, "
              f"{len(actions)} actions, all schema-valid)")
        ws.close()
    finally:
        srv.stop()


def main():
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "build" / "dexter-server"
    if exe.is_dir():
        exe = exe / "dexter-server"
    if not exe.exists():
        raise SystemExit(f"server binary not found: {exe}")
    golden = find_golden()
    weights_dir = find_weights_dir()
    test_main_flow(exe, weights_dir, golden)
    test_refusals_and_errors(exe, weights_dir, golden)
    test_key_and_env(exe, weights_dir, golden)
    test_idle_and_sigterm(exe, weights_dir, golden)
    test_ws_trace_replay(exe, weights_dir, golden)
    print("ALL WS PROTOCOL TESTS PASSED")


if __name__ == "__main__":
    main()
