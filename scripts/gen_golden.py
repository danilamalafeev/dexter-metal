#!/usr/bin/env python3
"""Generate deterministic golden fixtures using the official Dexter MLX runner.

Run with the official dexter-server venv python (needs dexter_model/dexter_mlx):
  PYTHONPATH=/tmp/dexter-ref/src /tmp/dexter-ref/src/server/.venv/bin/python scripts/gen_golden.py
Must be run under scripts/gpu_lock.py (uses MLX GPU).
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parent.parent
_REF_DIR = Path(os.environ.get("DEXTER_REF_DIR", "/tmp/dexter-ref"))
MODEL_DIR = Path(os.environ.get("DEXTER_MODEL_RAW", os.environ.get("DEXTER_MODEL_DIR", "/tmp/dexter-model")))
sys.path.insert(0, str(_REF_DIR / "src"))


def make_trajectory(name, w, h, n_frames, requests, instruction, state_fn, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    base = Image.new("RGB", (w, h), (245, 245, 248))
    d = ImageDraw.Draw(base)
    d.rectangle([0, 0, w, 44], fill=(40, 44, 60))
    d.rectangle([24, 14, 240, 34], fill=(80, 96, 130))
    d.rectangle([w - 180, 12, w - 12, 36], fill=(200, 205, 220))
    for i in range(6):
        x0 = 80 + (i % 3) * (w // 3)
        y0 = 120 + (i // 3) * (h // 3)
        d.rectangle([x0, y0, x0 + w // 4, y0 + h // 6], outline=(120, 130, 150), width=3)
    for i, req in enumerate(requests):
        # vary a highlighted element per request index so frames differ meaningfully
        d.rectangle([100 + i * 60, 200 + i * 20, 340 + i * 60, 280 + i * 20], fill=(70 + i * 30 % 150, 120, 200))
    base_arr = np.asarray(base).astype(np.uint8)
    for f in range(n_frames):
        arr = base_arr.copy()
        # small deterministic animated element (progress bar) + noise
        p = int((f / max(1, n_frames - 1)) * (w - 300))
        arr[300:318, 150 : 150 + p] = np.array([60, 160, 90], dtype=np.uint8)
        noise = rng.integers(-3, 4, size=(h, w, 1), dtype=np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # moving cursor marker
        x, y, _l, _r, _s = state_fn(f)
        cx, cy = int(x * w), int(y * h)
        arr[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3] = np.array([250, 30, 30], dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=50)
        frames.append(buf.getvalue())
    times = [f / 30.0 for f in range(n_frames)]
    states = [list(state_fn(f)) for f in range(n_frames)]
    return {
        "name": name,
        "width": w,
        "height": h,
        "jpegs": frames,
        "times": times,
        "states": states,
        "requests": requests,
        "instruction": instruction,
    }


def build_scenarios():
    scenarios = []

    def s_click(f):
        t = f / 79.0
        return (0.25 + 0.35 * t, 0.4 + 0.15 * t, 1.0 if f in (60, 61) else 0.0, 0.0, 0.0)

    scenarios.append(
        make_trajectory(
            "click_save", 1366, 768, 80, [2, 30, 45, 60, 75],
            "Click the Save button", s_click, seed=1,
        )
    )

    def s_drag(f):
        t = min(1.0, f / 78.0)
        return (0.2 + 0.5 * t, 0.72 + 0.02 * np.sin(f / 4.0), 1.0 if 20 <= f < 62 else 0.0, 0.0, 0.0)

    scenarios.append(
        make_trajectory(
            "drag_slider", 1280, 800, 80, [1, 25, 50, 70],
            "Drag the slider to the right", s_drag, seed=2,
        )
    )

    def s_scroll(f):
        return (0.55, 0.5, 0.0, 0.0, 1.0 if f % 10 == 5 else 0.0)

    scenarios.append(
        make_trajectory(
            "scroll_page", 1366, 768, 72, [4, 36, 68],
            "Scroll down the page", s_scroll, seed=3,
        )
    )

    def s_hover(f):
        return (0.15 + 0.6 * (f / 71.0), 0.18, 0.0, 0.0, 0.0)

    scenarios.append(
        make_trajectory(
            "hover_menu", 1512, 982, 72, [0, 20, 40, 60],
            "Hover over the File menu", s_hover, seed=4,
        )
    )

    def s_done(f):
        return (0.48, 0.5, 0.0, 0.0, 0.0)

    scenarios.append(
        make_trajectory(
            "done_impossible", 1024, 768, 72, [0, 30, 60],
            "The window is closed, the task is done", s_done, seed=5,
        )
    )
    return scenarios


def dump_fire(runner, scenario, frame_idx, session_id, state_obj, out_dir, fire_id, torch, np):
    from dexter_model.episode import decode_jpeg_chw, obs_frame_dt
    from dexter_model.prefix import (
        assemble_prefix_batch,
        build_batch_layout,
        count_head_slots,
        count_layout_tokens,
    )
    from dexter_model.inference import (
        decode_steps,
        read_outputs,
        require_step_pointer,
        select_outputs,
    )
    from dexter_model.policy import history_state
    from dexter_mlx.backbone import gather_slots
    import mlx.core as mx

    fdir = out_dir / fire_id
    fdir.mkdir(parents=True, exist_ok=True)
    call = state_obj.take_call()
    assert call is not None
    fire = call.fire
    meta = {
        "fire_id": fire_id,
        "scenario": scenario["name"],
        "frame_idx": frame_idx,
        "session_id": session_id,
        "width": scenario["width"],
        "height": scenario["height"],
        "task": fire.task,
        "instruction_start": fire.instruction_start,
        "times": list(fire.times),
        "states": [list(s) for s in fire.states],
        "n_jpegs": len(fire.jpegs),
    }
    for i, j in enumerate(fire.jpegs):
        (fdir / f"in_{i}.jpg").write_bytes(j)

    t0 = time.perf_counter()
    prepared = runner.prepare(fire)
    prep_ms = (time.perf_counter() - t0) * 1000
    layout = prepared.layout
    inputs = prepared.inputs
    batch = prepared.batch
    st = history_state(runner.model_config, batch)[0]

    def save_np(name, arr, dtype=None):
        a = np.asarray(arr)
        if dtype is not None:
            a = a.astype(dtype)
        np.save(fdir / f"{name}.npy", a)

    # layout
    save_np("token_ids", layout.token_ids[0], np.int32)
    save_np("segment", layout.segment[0], np.int32)
    save_np("index", layout.index[0], np.int32)
    save_np("pad_masks", layout.pad_masks[0], np.uint8)
    save_np("att_masks", layout.att_masks[0], np.uint8)
    save_np("positions", layout.positions[0].T, np.int32)  # [T,3]
    save_np("image_positions", layout.image_positions[0], np.float32)
    save_np("image_sizes", layout.image_sizes[0], np.float32)
    meta["prompt_lengths"] = int(layout.prompt_lengths[0])
    meta["seq_len"] = int(layout.pad_masks.shape[1])

    # preprocessed pixels (frame both temporal frames stacked, fovea)
    frame_pix = batch["observation.images.front"][0]  # (T=2,C,H,W)
    fovea_pix = batch["fovea"][0]  # (C,672,672)
    save_np("frame_pixels", frame_pix.numpy(), np.float32)
    save_np("fovea_pixels", fovea_pix.numpy(), np.float32)
    save_np("fovea_box", batch["fovea_box"][0].numpy(), np.float32)
    save_np("source_wh", batch["observation.source_screen_wh"][0].numpy(), np.float32)
    save_np("projection_state", inputs.projection_state[0], np.float32)
    meta["frame_grid"] = [inputs.frame.height, inputs.frame.width]
    meta["fovea_grid"] = [inputs.fovea.height, inputs.fovea.width]

    backbone = runner.backbone
    dtype = backbone.embed_tokens.weight.dtype
    t_vis = time.perf_counter()
    frame_tokens = backbone.encode_image(inputs.frame)
    mx.eval(frame_tokens)
    vis_frame_ms = (time.perf_counter() - t_vis) * 1000
    t_vis = time.perf_counter()
    fovea_tokens = backbone.encode_image(inputs.fovea)
    mx.eval(fovea_tokens)
    vis_fovea_ms = (time.perf_counter() - t_vis) * 1000
    save_np("vit_frame_tokens", np.asarray(frame_tokens.astype(mx.float32)), np.float32)
    save_np("vit_fovea_tokens", np.asarray(fovea_tokens.astype(mx.float32)), np.float32)

    sources = {
        inputs.segments["TEXT"]: backbone.embed_tokens(mx.array(inputs.token_ids)),
        inputs.segments["STATE"]: backbone.state_proj(mx.array(inputs.projection_state).astype(dtype)),
        inputs.segments["FOVEA"]: fovea_tokens[None],
        inputs.segments["FRAME"]: frame_tokens[None],
        inputs.segments["HEAD"]: backbone.head_tokens.weight[None],
    }
    embeds = gather_slots(inputs, sources)
    mx.eval(embeds)
    save_np("embeds", np.asarray(embeds.astype(mx.float32)), np.float32)

    t_lang = time.perf_counter()
    hidden = backbone.language(embeds, inputs.positions)
    mx.eval(hidden)
    lang_ms = (time.perf_counter() - t_lang) * 1000
    hidden_np = np.asarray(hidden.astype(mx.float32))
    save_np("hidden", hidden_np, np.float32)

    t_heads = time.perf_counter()
    prefix = assemble_prefix_batch(
        layout,
        torch.from_numpy(np.asarray(embeds.astype(mx.float32))),
        count_layout_tokens(layout),
        count_head_slots(layout),
    )
    with torch.inference_mode():
        auxiliary = runner.heads.predict_heads(torch.from_numpy(hidden_np), prefix)
        require_step_pointer(auxiliary)
        # raw logits for debugging
        status_hidden = prefix.select_head_hidden(torch.from_numpy(hidden_np), from_end=runner.heads.head_token_offset["status"], count=runner.model_config.status_token_count)
        action_hidden = prefix.select_head_hidden(torch.from_numpy(hidden_np), from_end=runner.heads.head_token_offset["pointer"], count=runner.model_config.action_token_count)
        status_logits = runner.heads.task_status_head.project(status_hidden)
        gesture_logits = runner.heads.step_expert.project(action_hidden)
        x_t = decode_steps(runner.heads, auxiliary, prepared.state, batch.get("observation.source_screen_wh"))
        outputs = select_outputs(runner.model_config, x_t, batch, runner.action_stats, auxiliary)
        host = read_outputs(outputs)
    heads_ms = (time.perf_counter() - t_heads) * 1000
    actions, raw, pointer, status = host
    gesture = int(gesture_logits.argmax(-1).item())
    save_np("pointer_xy", pointer[0], np.float32)
    save_np("status_probs", status[0], np.float32)
    save_np("status_logits", status_logits[0].numpy(), np.float32)
    save_np("gesture_logits", gesture_logits[0].numpy(), np.float32)
    save_np("actions", actions[0], np.float32)
    save_np("raw", raw[0], np.float32)
    meta.update(
        {
            "gesture": gesture,
            "pointer_xy": [float(v) for v in pointer[0]],
            "status_probs": [float(v) for v in status[0]],
            "timings_ms": {
                "prep": prep_ms,
                "vit_frame": vis_frame_ms,
                "vit_fovea": vis_fovea_ms,
                "language": lang_ms,
                "heads": heads_ms,
                "total": prep_ms + vis_frame_ms + vis_fovea_ms + lang_ms + heads_ms,
            },
        }
    )
    with open(fdir / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT / "tests" / "golden"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    import torch

    from dexter_mlx.backbone import MlxBackbone
    from dexter_mlx.decoder import TextShape
    from dexter_mlx.vision import VisionShape
    from dexter_model.inference import load_checkpoint_stats, load_row_preparation
    from dexter_model.policy import GuiVLAConfig
    from dexter_server.config import CAPTURE_SIZES
    from dexter_server.mlx_runner import MlxRunner, load_heads
    from dexter_server.runner import loadable_checkpoint
    from dexter_server.config import PROMPT_DEVICE
    from dexter_model.episode import format_task_prompt
    from dexter_server.session import ConnectionState, JpegFrame, Observation
    import mlx.core as mx
    from transformers import AutoConfig

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(0)
    with loadable_checkpoint(MODEL_DIR) as checkpoint_dir:
        pretrained = checkpoint_dir / "pretrained_model"
        config = GuiVLAConfig.from_pretrained(pretrained)
        config.pad_language_to = "max_length"
        preparation = load_row_preparation(checkpoint_dir)
        vlm = AutoConfig.from_pretrained(config.vlm_model_name)
        action_stats = load_checkpoint_stats(pretrained)["action"]
        backbone = MlxBackbone(
            TextShape.read(vlm.text_config, config.num_vlm_layers),
            VisionShape.read(vlm.vision_config),
            config.action_dim,
            config.head_token_count,
        )
        from dexter_mlx.backbone import load_backbone_weights
        load_backbone_weights(backbone, pretrained / "model.safetensors", mx.float16)
        heads = load_heads(config, vlm.text_config.hidden_size, pretrained / "model.safetensors")
        runner = MlxRunner(preparation, backbone, heads, config, vlm.vision_config, action_stats, CAPTURE_SIZES)
    runner.model_config = config

    scenarios = build_scenarios()
    manifest = {"fixtures": [], "generated_at": time.time()}
    count = 0
    for scenario in scenarios:
        w, h = scenario["width"], scenario["height"]
        capture = __import__("vla_protocol").Rect(0, 0, w, h)
        prompt = format_task_prompt(scenario["instruction"].strip(), PROMPT_DEVICE, w, h)
        cfg = runner.checkpoint
        state = ConnectionState(cfg, prompt)
        session_id = "s1"
        state.begin(session_id)
        req_set = set(scenario["requests"])
        fire_index = 0
        for f in range(len(scenario["jpegs"])):
            jpeg = scenario["jpegs"][f]
            jf = JpegFrame.read(jpeg)
            is_req = f in req_set
            state.observe(
                Observation(session_id, jf, scenario["states"][f], f, scenario["times"][f], is_req)
            )
            if is_req and state.request_pending:
                fire_id = f"{scenario['name']}_f{f:03d}"
                meta = dump_fire(runner, scenario, f, session_id, state, out_dir, fire_id, torch, np)
                meta["out_dir"] = fire_id
                manifest["fixtures"].append(meta)
                count += 1
                print(f"[golden] {fire_id} seq={meta['seq_len']} gesture={meta['gesture']} ptr={meta['pointer_xy']} timings={meta['timings_ms']}", flush=True)
                if args.limit and count >= args.limit:
                    break
        if args.limit and count >= args.limit:
            break
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"wrote {len(manifest['fixtures'])} fixtures to {out_dir}")


if __name__ == "__main__":
    main()
