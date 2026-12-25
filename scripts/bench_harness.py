#!/usr/bin/env python3
"""Benchmark harness for official MLX server and dexter-metal.

Modes:
  official-runner : in-process official MlxRunner latency breakdown (prep/ViT/lang/heads)
  official-ws     : official `dexter-server --device mlx` end-to-end WS latency
  dexter-metal-ws : dexter-metal server end-to-end WS latency (same synthetic client)
  record-trace    : record raw msgpack WS trace against a server -> tests/golden/ws_trace.bin

All GPU-touching modes acquire /tmp/m5_gpu.lock unless --no-lock is given.
"""
import argparse
import io
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_lock import GpuLock  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_frame(w, h, idx, cursor=(0.5, 0.5)):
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
    # deterministic noise
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(idx)
    arr = (arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16)).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=50)
    return buf.getvalue()


def gen_frames(w, h, n):
    import numpy as np

    out = [make_frame(w, h, i) for i in range(n)]
    times = [i / 30.0 for i in range(n)]
    states = [(0.3 + 0.3 * (i / max(1, n - 1)), 0.5, 0.0, 0.0, 0.0) for i in range(n)]
    return out, times, states


def official_runner_bench(n_iters=20):
    import numpy as np
    from dexter_mlx.backbone import MlxBackbone, load_backbone_weights
    from dexter_mlx.decoder import TextShape
    from dexter_mlx.vision import VisionShape
    from dexter_model.episode import decode_jpeg_chw, obs_frame_dt
    from dexter_model.inference import (
        decode_steps,
        load_checkpoint_stats,
        load_row_preparation,
        read_outputs,
        select_outputs,
    )
    from dexter_model.policy import GuiVLAConfig, history_state
    from dexter_model.prefix import assemble_prefix_batch, count_head_slots, count_layout_tokens, build_batch_layout
    from dexter_server.config import CAPTURE_SIZES
    from dexter_server.mlx_runner import MlxRunner, load_heads
    from dexter_server.runner import loadable_checkpoint, Fire
    from transformers import AutoConfig
    import mlx.core as mx
    import torch

    model_dir = Path(os.environ.get("DEXTER_MODEL_RAW", "/tmp/dexter-model"))
    mx.set_cache_limit(0)
    with loadable_checkpoint(model_dir) as ckpt:
        pretrained = ckpt / "pretrained_model"
        config = GuiVLAConfig.from_pretrained(pretrained)
        config.pad_language_to = "max_length"
        preparation = load_row_preparation(ckpt)
        vlm = AutoConfig.from_pretrained(config.vlm_model_name)
        action_stats = load_checkpoint_stats(pretrained)["action"]
        backbone = MlxBackbone(
            TextShape.read(vlm.text_config, config.num_vlm_layers),
            VisionShape.read(vlm.vision_config),
            config.action_dim,
            config.head_token_count,
        )
        load_backbone_weights(backbone, pretrained / "model.safetensors", mx.float16)
        heads = load_heads(config, vlm.text_config.hidden_size, pretrained / "model.safetensors")
        runner = MlxRunner(preparation, backbone, heads, config, vlm.vision_config, action_stats, CAPTURE_SIZES)
    runner.model_config = config
    w, h = 1366, 768
    jpegs, times, states = gen_frames(w, h, 80)
    chw = [decode_jpeg_chw(j) for j in jpegs]
    fire = Fire(
        [jpegs[79], jpegs[73]],
        states[20:80],
        times[20:80],
        times[20],
        "Device: pc. Screen: 1366x768. Task: Click the Save button",
    )
    # warmup
    for _ in range(3):
        runner.run(fire)
    rows = []
    phases = {"prep": [], "vit_frame": [], "vit_fovea": [], "language": [], "heads": [], "total": []}
    for it in range(n_iters):
        t0 = time.perf_counter()
        fire_i = Fire(
            [jpegs[79], jpegs[73]],
            states[20:80],
            times[20:80],
            times[20],
            fire.task,
        )
        prepared = runner.prepare(fire_i)
        t1 = time.perf_counter()
        inputs = prepared.inputs
        dtype = backbone.embed_tokens.weight.dtype
        t2 = time.perf_counter()
        frame_tokens = backbone.encode_image(inputs.frame)
        mx.eval(frame_tokens)
        t3 = time.perf_counter()
        fovea_tokens = backbone.encode_image(inputs.fovea)
        mx.eval(fovea_tokens)
        t4 = time.perf_counter()
        from dexter_mlx.backbone import gather_slots

        sources = {
            inputs.segments["TEXT"]: backbone.embed_tokens(mx.array(inputs.token_ids)),
            inputs.segments["STATE"]: backbone.state_proj(mx.array(inputs.projection_state).astype(dtype)),
            inputs.segments["FOVEA"]: fovea_tokens[None],
            inputs.segments["FRAME"]: frame_tokens[None],
            inputs.segments["HEAD"]: backbone.head_tokens.weight[None],
        }
        embeds = gather_slots(inputs, sources)
        hidden = backbone.language(embeds, inputs.positions)
        mx.eval(hidden)
        t5 = time.perf_counter()
        with torch.inference_mode():
            hidden_np = np.asarray(hidden.astype(mx.float32))
            prefix = assemble_prefix_batch(
                prepared.layout,
                torch.from_numpy(np.asarray(embeds.astype(mx.float32))),
                count_layout_tokens(prepared.layout),
                count_head_slots(prepared.layout),
            )
            aux = heads.predict_heads(torch.from_numpy(hidden_np), prefix)
            x_t = decode_steps(heads, aux, prepared.state, prepared.batch.get("observation.source_screen_wh"))
            outputs = select_outputs(config, x_t, prepared.batch, action_stats, aux)
            host = read_outputs(outputs)
        t6 = time.perf_counter()
        phases["prep"].append((t1 - t0) * 1000)
        phases["vit_frame"].append((t3 - t2) * 1000)
        phases["vit_fovea"].append((t4 - t3) * 1000)
        phases["language"].append((t5 - t4) * 1000)
        phases["heads"].append((t6 - t5) * 1000)
        phases["total"].append((t6 - t0) * 1000)
    # also whole runner.run timing (includes heads from prepared flow)
    for _ in range(5):
        runner.run(fire)
    run_ms = []
    for _ in range(n_iters):
        t = time.perf_counter()
        runner.run(fire)
        run_ms.append((time.perf_counter() - t) * 1000)

    def stats(v):
        v = sorted(v)
        return {"p50": round(statistics.median(v), 2), "p95": round(v[min(len(v) - 1, int(len(v) * 0.95))], 2), "min": round(v[0], 2)}

    out = {k: stats(v) for k, v in phases.items()}
    out["runner_run"] = stats(run_ms)
    print(json.dumps(out, indent=1))
    return out


def ws_client_loop(url, jpeg_fn, n_frames=120, requests=None, key=None, instruction="Click the Save button", record_path=None):
    """Drive server with official protocol module. Returns per-request round trip latencies."""
    sys.path.insert(0, "/tmp/dexter-ref/src")
    import msgpack
    from websockets.sync.client import connect
    from vla_protocol import messages as thin
    from vla_protocol import Rect

    headers = None if key is None else {"Authorization": f"Bearer {key}"}
    latencies = []
    records = [] if record_path else None
    with connect(url, compression=None, additional_headers=headers, max_size=None) as ws:
        def send(bytes_data, desc=None):
            if records is not None:
                records.append({"dir": "c2s", "t": time.time(), "data": bytes_data})
            ws.send(bytes_data)

        def recv():
            data = ws.recv()
            if records is not None:
                records.append({"dir": "s2c", "t": time.time(), "data": data})
            return thin.decode(data)

        send(thin.encode(thin.ConfigMessage("0.1.5", "macos")))
        cfg = recv()
        assert isinstance(cfg, thin.ServerConfigMessage), cfg
        w, h = 1366, 768
        display = Rect(0, 0, w, h)
        send(thin.encode(thin.ViewMessage(display, display)))
        vs = recv()
        assert isinstance(vs, thin.ViewSetMessage), vs
        capture = vs.capture
        send(thin.encode(thin.WarmupMessage(jpeg_fn(0))))
        while True:
            m = recv()
            if isinstance(m, thin.SignalMessage) and m.type is thin.MessageType.WARMUP_DONE:
                break
            raise AssertionError(m)
        sid = "s1"
        send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, sid)))
        m = recv()
        assert isinstance(m, thin.SessionMessage) and m.type is thin.MessageType.SESSION_READY, m
        send(thin.encode(thin.InstructionMessage(sid, instruction, 0)))
        req_set = set(requests) if requests is not None else set(range(0, n_frames, 12))
        start = time.perf_counter()
        pending = None
        for f in range(n_frames):
            target = start + f / 30.0
            dt = target - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            state = (0.3 + 0.3 * (f / max(1, n_frames - 1)), 0.5, 0.0, 0.0, 0.0)
            is_req = f in req_set
            send(thin.encode(thin.ObsMessage(sid, jpeg_fn(f), state, f, f / 30.0, is_req)))
            if is_req:
                pending = (f, time.perf_counter())
            # drain socket non-blockingly enough: recv expected obs_ack and possibly actions
            while True:
                try:
                    data = ws.recv(timeout=0.0)
                except Exception:
                    break
                if records is not None:
                    records.append({"dir": "s2c", "t": time.time(), "data": data})
                m = thin.decode(data)
                if isinstance(m, thin.ActionsMessage):
                    if pending is not None:
                        latencies.append((time.perf_counter() - pending[1]) * 1000)
                        pending = None
        # drain remaining actions
        deadline = time.time() + 10.0
        while len(latencies) < len(req_set) and time.time() < deadline:
            try:
                data = ws.recv(timeout=5.0)
            except Exception:
                break
            if records is not None:
                records.append({"dir": "s2c", "t": time.time(), "data": data})
            m = thin.decode(data)
            if isinstance(m, thin.ActionsMessage) and pending is not None:
                latencies.append((time.perf_counter() - pending[1]) * 1000)
                pending = None
        send(thin.encode(thin.SessionMessage(thin.MessageType.SESSION_END, sid)))
        deadline = time.time() + 2.0
        while time.time() < deadline:
            try:
                data = ws.recv(timeout=0.5)
            except Exception:
                break
            if records is not None:
                records.append({"dir": "s2c", "t": time.time(), "data": data})
            m = thin.decode(data)
            if isinstance(m, thin.SessionMessage) and m.type is thin.MessageType.SESSION_ENDED:
                break
    if record_path:
        Path(record_path).parent.mkdir(parents=True, exist_ok=True)
        with open(record_path, "wb") as f:
            n = len(records)
            f.write(len(records).to_bytes(4, "little"))
            # store frames separately: format header count + (u8 dir, u64 len, data)
            f.seek(0)
            f.write(n.to_bytes(4, "little"))
            for r in records:
                d = r["data"]
                f.write(bytes([0 if r["dir"] == "c2s" else 1]))
                f.write(len(d).to_bytes(8, "little"))
                f.write(d)
    return latencies


def ws_bench(url, n_frames=120, requests=None, key=None, record_path=None):
    frames = [make_frame(1366, 768, i) for i in range(n_frames)]
    lats = ws_client_loop(url, lambda i: frames[i % len(frames)], n_frames, requests, key, record_path=record_path)
    lats = sorted(lats)
    if not lats:
        print("no actions received")
        return {}
    out = {
        "n": len(lats),
        "p50_ms": round(statistics.median(lats), 2),
        "p95_ms": round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 2),
        "min_ms": round(lats[0], 2),
        "max_ms": round(lats[-1], 2),
    }
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["official-runner", "official-ws", "dexter-metal-ws", "record-trace", "bench-official"])
    ap.add_argument("--url", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--record", default=None)
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()
    lock = GpuLock()
    if not args.no_lock:
        lock.__enter__()
    try:
        if args.mode == "official-runner":
            official_runner_bench(args.iters)
        elif args.mode == "official-ws" or args.mode == "record-trace":
            # spawn official server
            port = free_port()
            env = os.environ.copy()
            env["PYTHONPATH"] = "/tmp/dexter-ref/src"
            cmd = [
                "/tmp/dexter-ref/src/server/.venv/bin/python", "-m", "dexter_server.server",
                "serve", "--host", "127.0.0.1", "--port", str(port), "--device", "mlx", "--keep-running",
            ]
            logf = open("/tmp/dexter_official_server.log", "w")
            proc = subprocess.Popen(cmd, env=env, cwd="/tmp/dexter-ref/src/server", stdout=logf, stderr=logf)
            try:
                url = f"ws://127.0.0.1:{port}/ws"
                # wait ready by connect retry
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError("official server died: " + open("/tmp/dexter_official_server.log").read()[-2000:])
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                            break
                    except OSError:
                        time.sleep(0.5)
                if args.mode == "official-ws":
                    ws_bench(url, args.frames, key=args.key)
                else:
                    out = args.record or str(PROJECT / "tests" / "golden" / "ws_trace.bin")
                    # record with fixed request pattern
                    ws_bench(url, args.frames, key=args.key, record_path=out)
            finally:
                proc.terminate()
                try:
                    proc.wait(5)
                except Exception:
                    proc.kill()
                logf.close()
        elif args.mode == "dexter-metal-ws":
            url = args.url or "ws://127.0.0.1:8765/ws"
            ws_bench(url, args.frames, key=args.key, record_path=args.record)
        elif args.mode == "bench-official":
            official_runner_bench(args.iters)
    finally:
        if not args.no_lock:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    main()
