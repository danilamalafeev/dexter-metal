# Dexter-1-0.8B exact wire protocol, preprocessing & architecture spec

Sources of truth (read-only): `/tmp/dexter-ref` (Steelman-Labs/dexter main, protocol v106,
dexter-server 0.1.5) and `/tmp/dexter-model` (SteelmanLabs/Dexter-1-0.8B, rev
`af3ca1d275c6dbde87c8848fa14e76214d22e91e`). Every statement below is taken from that code;
"NOTE" marks where the task prompt's assumptions differ from the actual shipped protocol.

## 0. Headline corrections vs. the task brief

- **NOT JSON.** All WebSocket messages are **binary MessagePack** maps with a `"type"` string key.
  There are **no JSON frames** and no HTTP endpoints on the self-hosted server (hosted API only).
- **NOT "4x33ms mouse states out" in isolation.** Server returns `actions` = `chunk_size` (4) rows of
  5 floats at 30 Hz (33.3 ms), plus `first_frame_id = read_frame_id + 2`, `inference_ms`, `step_status`.
- Sequence length is ~1110-1120 tokens (not exactly 1280), composed of instruction text (~15-30
  tokens) + 2 temporal-stacked screen frames as one image (up to 480 tokens) + fovea crop (441 tokens)
  + 60 history state tokens + 15 timestamp strings (~105 tokens) + 4 learned head tokens + vision markers.
- Actual frame preprocessing is **one image of 2 temporal frames** (temporal patch size 2), not two
  separately encoded ViT images. `F(t-200ms)` and `F(t)` share one patch embedding (linear over
  concatenated channels). Fovea crop is from the newest frame only.
- Model width is `hidden=1024`, not `D=5120` (that was the 27B engine header in AGENTS.md).

## 1. Transport / WebSocket wire protocol

Server: `dexter-server serve --host 127.0.0.1 --port 8765 --device mlx [--keep-running | --idle-stop-min M]`
- Route: `GET /ws` only, **no query string**. No subprotocol. `permessage-deflate` disabled
  (`compression=None`), `max_size = 16 MiB`, websockets `ping_interval=20 s`, `ping_timeout=20 s`,
  `close_timeout=2 s`.
- Optional auth: env `DEXTER_SERVER_KEY` (must be non-empty if set). If set, HTTP upgrade must carry
  exactly one `Authorization: Bearer <key>` header (constant-time compare).
- Refusals at WS open (close codes, UTF-8 reason <=123 bytes):
  - wrong/missing key (when key configured) → `4401` "wrong or missing key" (checked BEFORE route check)
  - wrong route/query → `4404` "the server speaks on /ws only"
  - server stopping → `4410` reason
  - another client connected (occupant open) → `1008` "another client is connected to this server"
  - handshake/bad message/semantic refusal during play → `4400` (code `REFUSED`) reason truncated 123 bytes
  - model call raised / bad shape → `1011` "the model call failed: ..."
- Idle auto-stop: default 15 minutes without *use*; any received message resets `last_use` (open silent
  session does NOT count). `--keep-running` disables; `--idle-stop-min M` overrides; when stopped,
  all clients closed with `4410`. SIGTERM/SIGINT → orderly stop reason "the server is stopping".
- Only one client at a time per server (occupant = connection currently serving, not just connected? It is set in `take_client` and cleared when serve_client returns).

### 1.1 Message envelope (msgpack map)

Every frame is a binary WebSocket message = msgpack map containing `"type": <string>`. All numeric
fields must be finite numbers; ints reject bools; strings fields exact. Protocol version constant: `106`
(`protocol_version` in config/server_config must be `106`; otherwise refused).
`session_id` regex: `^[A-Za-z0-9_-]{1,64}$`. State row width = 5. Row width = 5.
Fields are encoded in the order shown below by Python dicts (msgpack map order); decoder accepts any order.

Client → Server:
| type | fields |
|---|---|
| `config` (MUST be first message) | `protocol_version: int(106), package_version: str, platform: str("macos"/"linux"/"windows"), features: [str]` (features currently `[]`, or subset of `play_settings`,`step_mode`,`debug_data`; server ignores requested features and replies allowed_features `[]`) |
| `view` | `display: {x,y,w,h} (ints, w,h>=1), wanted: {x,y,w,h}` |
| `warmup` | `frame: bytes` (JPEG) |
| `session_begin` | `session_id: str` |
| `session_end` | `session_id: str` |
| `instruction` | `session_id: str, text: str (non-blank), frame_id: int` |
| `obs` | `session_id: str, frame: bytes (JPEG; non-nil), state: [5 floats], frame_id: int, t: float, request: bool` |
| `keepalive` | `{}` (no other fields; ignored, still counts as use) |

Server → Client:
| type | fields |
|---|---|
| `server_config` | `protocol_version:106, control_hz:30, image_schedule:{request_stride:4, images_per_request:1, image_stride:1, image_on_every_capture:true}, play:{button_threshold:0.5, cursor_deadzone:0.0, scroll_threshold:0.05, scroll_gain:1.0}, combine:{name:"play_steps", numbers:{}}, model:"dexter-1-0.8b", allowed_features:[]` |
| `view_set` | `capture: {x,y,w,h}` |
| `view_refused` | `reason: str` |
| `warmup_done` | `{}` |
| `session_ready` | `session_id` |
| `session_ended` | `session_id` |
| `obs_ack` | `session_id, frame_id` (sent for every obs, in order, after state append) |
| `actions` | `session_id, rows: [[5 floats] x 4], first_frame_id: int, read_frame_id: int, inference_ms: float, step_status: "none"|"complete"|"impossible"` |
| `view_refused` etc. | as above |

Global value `model_settings.json` (shipped):
```json
{"name":"dexter-1-0.8b",
 "play":{"button_threshold":0.5,"cursor_deadzone":0.0,"scroll_threshold":0.05,"scroll_gain":1.0},
 "combine":{"name":"play_to_end","numbers":{}},
 "step_status":{"complete_threshold":0.6,"impossible_threshold":0.6}}
```
Server validates settings keys exactly; converts combine rule `play_to_end` to wire `play_steps`.
`--settings` / `DEXTER_MODEL_SETTINGS` may override.

### 1.2 Connection state machine (exact)

1. WS connect → server waits for first binary message. It MUST decode to `config` (msgpack map with
   valid protocol_version etc.). Otherwise close `4400` reason `bad config: ...` / `the first message must be config`.
   Server logs client package/platform, creates `ConnectionState(task="no instruction yet")`, sends `server_config`.
2. `view`: refused while session active (`view_refused` "the view cannot change while a session is active").
   Otherwise fits `wanted` inside `display` using served grids (see §2.1) and replies `view_set {capture}`
   or `view_refused {reason}`. `capture` is saved; reset to None on every `view` attempt before fitting.
3. `warmup` (between sessions only): requires view set; JPEG decoded to (h,w) must exactly equal
   `(capture.h, capture.w)`; if this capture size has not been checked yet, runs a probe model call:
   `task = format_task_prompt(PROBE_INSTRUCTION="Move the cursor to the center of the screen.",
   device="pc", capture.w, capture.h)` = `Device: pc. Screen: WxH. Task: Move the cursor to the center of the screen.`,
   single observation `state=[0]*5, frame_id=0, t=0.0, request=true` (history has 1 row, both input frames are
   the warmup frame). Checks result shape, marks size checked. Replies `warmup_done {}`.
4. `session_begin`: requires view set and capture size warmed; under model lock resets ConnectionState
   (`session_id`, history clear, request_pending=false) and sets `session_id`; replies `session_ready`.
   (Cannot begin while a session is active: ValueError → refused 4400.)
5. `instruction`: requires active session; `prompt = "Device: pc. Screen: WxH. Task: " + text.strip()`
   (if text starts with `Device: <token>. ` regex, that baked device is kept and prefix not doubled;
   server always passes device "pc" when no baked device). 
   - First instruction of session: sets `state.task = prompt`, `task_set=true` (no task switch recorded).
   - Later instruction: `history.switch_task(session_id, prompt, frame_id)` — applies to frames with
     `frame_id >= that frame_id`. No reply.
6. `obs`: requires active session, `task_set`, JPEG dimensions == capture (w,h). If
   `is_still_hold(newest_state, state)` (both states have any click dim nonzero AND same x,y as newest
   row) then the previous newest history row is dropped before appending. Appends
   `(frame, state, frame_id, t)` (t must not go backward; frame_id must be strictly increasing).
   If `request` true → `request_pending=true`. Sends `obs_ack {session_id, frame_id}`. A model task runs
   asynchronously: when request_pending and session active, **takes the newest history row as call frame**
   and builds a Fire via `read_window(end=len-1, click_hold_ms=50)` (see §1.3), clears request_pending.
   If multiple obs arrive before the model runs, only the newest window is used (requests coalesce).
   Result → `actions` message (unless session ended/closing while call was in flight, then dropped).
7. `session_end`: requires active session; marks closing, drops in-flight result, clears state,
   replies `session_ended`; connection stays open for another session.
8. Unknown/unexpected message type or malformed msgpack/schema → close `4400`.
9. Any text WS frame → close `4400` "expected a binary message".

### 1.3 Fire construction / ObservationHistory (exact)

Constants from config.json: `control_hz=30`, `history_stride=1`, `action_offset=2`, `chunk_size=4`,
`n_history_cursor_states=60`, `input_frame_stride_ms=200`, `click_hold_ms=50`.
- History stores all obs since session start (`_frames` list trims to `frames_kept` but the latest 60 rows
  always have frames; frames_kept = 2*(ceil(200*30/1000)+2*1)=2*(6+2)=16).
- `offsets = obs_history_native_offsets(60,1,30,30) = [-(60-1-h)*1 rounded*30/30] = [-59..0]` (rows before newest).
- Call frame row `end = len(history)-1`; `horizon_s = (1 - offsets[0])/control_hz = 2.0`.
- Selected rows: `first = bisect_right(times, times[end]-2.0)`; `rows = clamp(end + offsets, first..end)`
  → oldest row clamped to earliest row still within the 2 s horizon. So `len(states)==60` always.
- Button placement: window rows states are re-placed by click placement algorithm (`_place_buttons`) with
  origin `times[0]` (session first obs time), `src_period_s=1/control_hz`, `click_hold_ms=50`,
  `hold_steps=floor((0.050+0.001)/(1/30))=1`. Simulates client 30 Hz state behavior: each press at source
  row gets snapped to grid step `floor((t - origin + eps)*30 + 0.5)` (clamped), hold lasts hold_steps=1
  unless real release is later; consecutive presses must be >=2 steps apart (`first[i]=min(first[i], first[i+1]-2)`);
  stop is min of release step / next press -1 / first+hold_steps; stop>=first+1. Only when history starts
  earlier than placement start is a prefix dropped (`_placement_start`) computed from click_hold reach
  (0.050+3/30=0.15 s) and button-down rows; normally for a 2s window starting at times[first], placement
  start <= first so all 60 rows are preserved (states within window re-placed).
- Input frames: `slots = find_input_frame_slots(times_window, 200)`:
  `newest=len-1`; `earlier = bisect_right(times, times[newest]-0.200+0.001) - 1`; if earlier>=0 use it else newest.
  `frames = [frame at rows[earlier], frame at rows[newest]]` (same frame twice if history <200ms).
  `jpegs = [earlier.jpeg, newest.jpeg]`; `times = window times`; `instruction_start = times[row of
  start_frame]`; `task = task in force at newest frame_id` (task switches with switch_frame <= call frame_id).

### 1.4 Step status & outgoing decoding

- Model returns `pointer_xy` (2 floats clamped [0,1]), `task_status` = softmax of 3 logits
  `[in_progress, complete, impossible]`, gesture argmax of 7 logits `[up, hold, click, double_click,
  right_click, scroll_up, scroll_down]`.
- `decide_step_status`: complete = p[1], impossible = p[2]; crosses_complete = complete >= 0.6,
  crosses_impossible = impossible >= 0.6. If both, whichever probability is larger wins (complete on tie
  `complete >= impossible`); neither → `"none"`; else `"complete"` or `"impossible"`.
- `actions` rows 4x5 = [x_norm, y_norm, left(0/1), right(0/1), scroll(-1/0/+1)]:
  - `x,y` = pointer_xy (same on all 4 rows) in [0,1] normalized frame coordinates.
  - gesture rules (current `held = newest state left button value > 0`; left_free = gesture in
    {right_click, scroll_up, scroll_down}):
    - `left[row] = (gesture==HOLD || (row==0 && (gesture!=UP || held)) || (gesture==DOUBLE_CLICK && row==2)) && !left_free`
    - `right[row] = (gesture==RIGHT_CLICK && row==0)`
    - `scroll[row=0] = +1 (SCROLL_UP) / -1 (SCROLL_DOWN)`, other rows 0.
  - `first_frame_id = call.frame_id + 2` (action_offset), `read_frame_id = call.frame_id`,
    `inference_ms = elapsed ms of runner.fire` (float, wall clock).
- Client uses `request_stride=4` frames (chunk size) and `next_request = start + max(1, 4-2)=start+2`
  unless double press (`presses_twice` → next after 4) etc. `scroll_threshold=0.05`,
  `button_threshold=0.5` applied by client (server sends raw 0/1 and -1/0/+1).
- Values arriving at server from client: state = `(x_norm, y_norm, left_down 0/1, right_down 0/1, scroll_value)` where
  `x_norm=(px-rect.x)/rect.w` in [0,1], button floats 0/1, scroll is last unreported nonzero scroll value in
  [-1,1] (0 if none since last obs).

## 2. Preprocessing (exact)

### 2.1 View fitting / grids
- Processor `preprocessor_config.json`: `patch_size=16, temporal_patch_size=2, merge_size=2,
  image_mean=[0.5,0.5,0.5], image_std=[0.5,0.5,0.5]`, size shortest_edge=65536, longest_edge=16777216.
- Policy caps `effective_max_image_pixels = min(...)=518400` (model config `max_image_pixels`).
- `NativeFrameSpec`: `factor = patch_size*merge_size = 32`, `min_pixels=65536`, `max_pixels=518400`,
  `fovea_crop_px=224`, `fovea_render_px=672`.
- `native_grid(w,h)` = Qwen2VL `smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=518400)`
  returning `(grid_w, grid_h)` in pixels (multiples of 32, total in [min,max]). Exact served capture
  sizes and their native grids:
  | capture (w×h) | native resize (w×h) | frame token grid (h/32, w/32) | tokens |
  |---|---|---|---|
  | 1366×768 | 960×512 | (16,30) | 480 |
  | 1280×800 | 896×544 | (17,28) | 476 |
  | 1512×982 | 864×576 | (18,27) | 486 |
  | 1024×768 | 800×608 | (19,25) | 475 |
  (`served grids` in fit_target are tuples `(grid_w, grid_h)` = (960,512),(896,544),(864,576),(800,608).)
- `fit_view(display, wanted)`: `fit_target(wanted, frame=wanted-size, displays=[display], served)`:
  if `native_grid(wanted.w, wanted.h)` is itself a served grid → capture=wanted. Else find display holding
  center of wanted; compute fit_capture over served grids: largest_crop then smallest_grow within display;
  error → view_refused. If fit size and frame != wanted size → TargetNotServed. Result placed centered in
  wanted and clamped inside display. (Server supports only the 4 capture sizes above; clients normally ask
  a 1366×768 display or window whose capture fits one of them.)

### 2.2 Images
- JPEG decode via PIL `Image.open(bytes).convert("RGB")` → uint8 RGB HWC → CHW tensor.
- Input frame stack: `find_stackable_input_frames([earlier,newest])`: if same shape use both in order
  (0,1); else use `(newest,newest)` twice. Image tensor shape (T=2, C=3, H, W).
- Resize: `torchvision.transforms.v2.functional.resize(frames, [grid_h, grid_w],
  InterpolationMode.BILINEAR, antialias=True)`. Applied to last 3 dims equally to both frames. Output
  shape (2,3,grid_h,grid_w) (grid_h=512,grid_w=960 for 1366×768 capture).
- Normalize: `(x/255 - 0.5)/0.5` = `x/127.5 - 1` in float32 → tensor (2,3,H',W'), later batch shape
  (1,2,3,H',W').
- Fovea: from newest frame only (raw uint8 source, NOT resized) and newest raw state XY (in [0,1]):
  - `center_px = round(cursor_xy * [W, H])` (int64, round half to even in torch? `torch.round` half-to-even)
  - `origin = clamp(center_px - 112, min=min(0, W-224), max=max(0, W-224))` per axis (W/H >=224 for all served
    sizes so origin in [0, W-224], crop is 224x224)
  - `box = [origin_x/W, origin_y/H, 224/W, 224/H]` (4 float32)
  - resize crop 224x224 → 672x672 bilinear antialias True, normalize (x/255-0.5)/0.5 → (1,3,672,672).
- Patchify (`flat_patchify_qwen_vision`): for images (B=1,T=2,C=3,H,W) with patch=16, merge=2:
  grid_h=H/16, grid_w=W/16; patches count = grid_h*grid_w; per-patch vector length = C*T*16*16 = 1536
  with element order (C, T, Ph, Pw) over reshape [B, gh/2, gw/2, merge_h(2), merge_w(2), C, T, 16, 16]
  (i.e. patch order: merged-block rows, merged-block cols, inner 2x2 merge order).
  Same patchify for frame (grid 32x60 → 1920 patches) and fovea (grid 42x42 → 1764 patches).

### 2.3 State normalization & projection
- Raw state rows (60x5) values in [0,1] (x,y normalized, buttons 0/1, scroll [-1,1]).
- Preprocessor MEAN_STD with mean=std=[0.5]*5 → `state_norm = 2*raw - 1` (for x,y this gives [-1,1];
  buttons ±1; scroll ±1).
- `action_coordinates.encode(state, source_wh=[W,H])` copies state and for XY only:
  `proj[:, :2] = ((state_norm[:, :2] + 1)*0.5*[W,H] - mean_xy) / scale_px` with
  `pixel_mean_xy=(650.0169387569567, 382.25309131441554)`, `pixel_scale_px=296.3851072094528`;
  columns 2..4 unchanged (`state_norm`). `state_proj = Linear(5->1024,bias)` (weights fp16) on these rows.
- History state row cursor for layout positions: `cursor_unit = (raw_xy + 1)/2 = raw_xy` (since raw xy is
  in [0,1]! NOTE: `cursor_unit_xy(state)` is applied to **batch['observation.state']** AFTER preprocessor
  normalization = 2*raw-1; so cursor_unit=(2*raw-1+1)/2 = raw in [0,1]. Correct.)
- Fovea uses raw newest xy in [0,1] as well.

### 2.4 Sequence layout (single sample, layout v2)
Segment ids: TEXT=0, STATE=1, FOVEA=2, HEAD=4, FRAME=5.
Text tokenizer: Qwen3.5 byte-level BPE (tokenizer.json, vocab 248044 + 26 added tokens), no chat
template, `add_special_tokens=False`, BUT the SmolVLA preprocessor's NewLineProcessor appends a
trailing `\n` to the prompt before tokenization (e.g. 23 prompt tokens for the 1366x768 click_save
task, last token id 198 newline). Special ids: vision_start=248053, vision_end=248054,
image_pad=248056. Example: `"Device: pc. Screen: 960x512. Task: Click Save"` → ids
`[6768,25,12927,13,13548,25,220,24,21,15,87,20,16,17,13,5261,25,8916,9949]` (19 tokens) before
the trailing newline processor; in layout the prompt has the trailing newline token 198.
Preprocessed.token_ids is the compact TEXT token bank (length = #TEXT tokens, e.g. 132), indexed
by `index[t]` for TEXT slots; FRAME/FOVEA/STATE/HEAD use their own ordinals. Golden
`frame_pixels.npy`/`fovea_pixels.npy` store resized uint8 as float32 (0..255); model normalization
is `(v/255-0.5)/0.5`.
Timestamps: `"<{:.2f} seconds>"` e.g. `<0.00 seconds>` → `[27,15,13,15,15,6283,29]` (7 tokens).

Token stream order:
1. Prompt token ids (segment TEXT, index 0..P-1), positions: all 3 rows = positional counter p (starts 0).
2. vision_start id (TEXT, sequential pos), then FRAME token grid `h_tok=h'/32, w_tok=w'/32` tokens
   (segment FRAME, index 0..h_tok*w_tok-1) in row-major order (row-major of merged tokens), then
   vision_end id (TEXT).
   - Text position counter `pos` increments by 1 per text token. Before FRAME tokens pos = P+1.
   - FRAME positions: t=pos (call it `start`), h=start+row (row 0..h_tok-1), w=start+col (col 0..w_tok-1)
     for token index row*w_tok+col. After image pos += max(h_tok, w_tok).
3. vision_start, FOVEA tokens grid 21x21=441 (segment FOVEA), vision_end.
   - FOVEA positions: `t=start_fovea`, and h,w = FRAME span patch position at the frame patch under the
     fovea patch centre: for fovea token (r,c) with 21x21 grid, centre & size from
     `build_patch_geometry(grid=(21,21), box=fovea_box)`:
     `xy` = (col, row) as float; `size = box[2:]/(21,21) = (224/(W*21), 224/(H*21))`;
     `centres = box[:2] + (xy+0.5)*size` (in frame-normalized coordinates);
     `patch_under(centres, frame_grid)`: `col_row = clamp(centres)*[w_tok,h_tok]` floored, clamped to
     grid-1; `(row, col) = flip(col_row)`; FRAME position = (start, start+row, start+col).
4. History rows in chronological order (oldest → newest), 60 rows total:
   - For row with `rows_before_newest = 59 - row_idx` (>0) and `(rows_before_newest - 2) % 4 == 0`
     (i.e. rows_before_newest = 2,6,10,...,58 → 15 rows: indices row_idx=57,53,...,1):
     insert timestamp tokens `"<{:.2f} seconds>"` (segment TEXT) where seconds = `times[row] - times[0]`
     (window oldest time), formatted `%.2f`; sequential positions from pos; pos increments.
   - Then one STATE token per row (segment STATE, index=row_idx 0..59), position linked to FRAME span at
     cursor: `cursor_unit = raw_xy`; `patch_under(cursor_unit, frame_grid)` → (row,col); position =
     (start, start+row, start+col). No pos increment.
5. HEAD: 4 learned tokens (segment HEAD, index 0..3), positions sequential (p,p,p), pos increments by 4.
   Head token ordering: tokens [T-4,T-3] are the **status** pair, [T-2,T-1] are the shared
   **pointer/intent** action pair.

Total example: 23 prompt + 4 markers + 480 frame + 441 fovea + 60 state + 15*7 timestamp + 4 head = 1117.
For 1366x768 capture. (Sequence length varies by prompt token count and number of rows in window.)

All `pad_masks` and `att_masks` are True (plain causal prefix; no padding since batch=1).

### 2.5 mRoPE positions
`position_ids` 3 rows (t,h,w) per token as above. For text tokens all three equal to running `pos`.
Text decoder RoPE:
- `head_dim=256`, `partial_rotary_factor=0.25` → `rotary_dim=64`.
- exponents = arange(0,64,2)/64 (float32); inverse = 1 / (rope_theta=10,000,000)^exponents.
- freqs[axis] = positions[axis]*inverse shape [T,32].
- interleaved = freqs[0]; for row=1: `interleaved[..., 1:33:3] = freqs[1][..., 1:33:3]` (11 entries);
  row=2: `interleaved[..., 2:30:3] = freqs[2][..., 2:30:3]` (10 entries).
- emb = concat(interleaved, interleaved) [T,64]; cos/sin = cos(emb), sin(emb).
- Apply to first 64 of each 256 head dim: `x[..., :64]*cos + rotate_half(x[..., :64])*sin` where
  `rotate_half(x)=concat(-x[...,32:], x[...,:32])`, then concat with unchanged dims 64..255.

## 3. Model architecture (from pretrained_model/config.json + weights)

### 3.1 Weight inventory (486 tensors, all stored F32 in checkpoint; 4,433,386,744 bytes)
- `model.vlm_with_expert.vlm.model.visual.*` — Qwen3.5 ViT (12 blocks)
- `model.vlm_with_expert.vlm.model.language_model.*` — Qwen3.5 text decoder (24 layers, no lm_head needed)
- `model.state_proj.{weight,bias}` — 5→1024
- `model.head_tokens.weight` — [4,1024] learned head tokens
- `model.pointer_head.{image_norm? no params, query,key,prompt_query}.{weight,bias}` (6 tensors; query [256,2048], key [256,1026], prompt_query [256,1024])
- `model.task_status_head.projection.{weight,bias}` — [3,2048]
- `model.step_expert.projection.{weight,bias}` — [7,2048]
- `model.vlm_with_expert.vlm.lm_head.weight` — [248320,1024], unused; excluded by converter.
Full per-tensor list: `.research/weights_inventory.txt`.
Conversion for runtime (matching MlxRunner): backbone tensors fp16 except FP32 suffixes
(`A_log`, `dt_bias`, `*.layernorm.weight`, `q_norm.weight`, `k_norm.weight`, `language_model.norm.weight`,
`linear_attn.norm.weight`); heads (pointer/status/step/head_tokens) run **FP32**; `state_proj` runs fp16.
Checkpoint transforms: patch_embed.proj.weight [768,3,2,16,16] → [768,1536]; conv1d.weight [6144,1,4]→[6144,4].

### 3.2 Vision tower (Qwen3.5 ViT)
- Input: flat patches (N=gh*gw, 1536) fp16, grid height gh, width gw (frame 32×60, fovea 42×42).
- `patch_embed`: Linear(1536→768) + bias. (No conv; linearized.)
- `pos_embed`: learned table [2304,768] over 48×48 grid (`num_position_embeddings=2304`, side=48).
  Bilinear interpolation table: `rows=linspace(0,47,gh)`, `cols=linspace(0,47,gw)`;
  floor/ceil clipped to 47; weights (1-dh)(1-dw), (1-dh)dw, dh(1-dw), dh*dw; indices r*s+c;
  table reshaped into patch order via `merge_order` (grid reshaped [gh//2, 2, gw//2, 2] → transposed
  [gh//2, gw//2, 2, 2] → flat) matching patchify order. hidden = patch_embed(x) + interpolated pos.
- Vision RoPE: head_dim=768/12=64; `rotary_dim = head_dim//2 = 32`; inverse theta=10000.0:
  `inv = 1/(10000^(arange(0,32,2)/32))` (16 freqs); table = outer(arange(max(gh,gw)), inv) [max,16];
  positions = (row,col) per patch in merged patch order (row-major within 2x2 blocks: [gh//2,gw//2,2,2]);
  `rotary = table[positions].reshape(N,32)`; `emb = concat(rotary,rotary)` [N,64]; cos/sin.
  Apply full rotary over the 64 head dims: q*cos + rotate_half(q)*sin with rotate_half half=32.
- 12 blocks (pre-norm):
  - `norm1` LayerNorm(768, eps=1e-6, weight+bias) → attention:
    `qkv = Linear(768→2304, bias)` reshape [N,3,12,64]; q,k RoPE; non-causal full attention across all
    N patches (scale 1/8, SDPA over 12 heads); `proj = Linear(768→768, bias)`.
  - residual add; `norm2` LayerNorm; `mlp`: `linear_fc1` Linear(768→3072,bias) → GELU tanh-approx
    (`0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715 x^3)))`) → `linear_fc2` Linear(3072→768,bias); residual add.
- `merger` (after all 12 blocks): `norm = LayerNorm(768, eps=1e-6, weight+bias)` (trained weights, not
  elementwise affine false); reshape [N//4, 3072] (patch order already 2x2 contiguous); `linear_fc1`
  Linear(3072→3072, bias) → **exact GELU (erf)** (MLX `nn.gelu`; NOTE config hidden_act says
  gelu_pytorch_tanh but MLX merger uses exact gelu) → `linear_fc2` Linear(3072→1024, bias).
  Output tokens [gh/2*gw/2, 1024] (frame 16×30=480, fovea 21×21=441). All fp16 (except none FP32).
- Frame and fovea images encoded independently by the same tower.

### 3.3 Text decoder (Qwen3.5 0.8B, 24 layers, hidden 1024)
- `embed_tokens`: Embedding(248320,1024) fp16 (only prompt/timestamp token ids used).
- Inputs: embeds [1,T,1024] gathered by segment: TEXT=embed_tokens(token_id), STATE=state_proj(proj_state),
  FOVEA=fovea vit tokens, FRAME=frame vit tokens, HEAD=learned [4,1024] fp16. (gather via segment+index;
  pad all true). Then 24 decoder layers with residual.
- Norm: **centred RMSNorm**: `y = rms_norm(x_fp32, weight=1+w, eps=1e-6)` cast back to fp16, where
  `rms_norm(x,w)=x * rsqrt(mean(x^2)+eps) * w`. Weight stored fp32, `1+w` applied.
  Same for input_layernorm, post_attention_layernorm, final `norm`, q_norm, k_norm. eps=1e-6.
- Layer types: layers 0,1,2 L, 3 F, 4,5,6 L, 7 F, 8,9,10 L, 11 F, 12,13,14 L, 15 F, 16,17,18 L, 19 F,
  20,21,22 L, 23 F (18 GatedDeltaNet `linear_attention`, 6 FullAttention every 4th layer).
- **GatedDeltaNet layer** (x 1024):
  - `in_proj_qkv`: Linear(1024→6144, no bias) → `mixed`; causal depthwise conv1d kernel 4 (weight
    [6144,4], pad 3 zeros on left) → SiLU.
  - split q [T,16,128], k [T,16,128], v [T,16,128] (key_width=value_width=2048).
  - `in_proj_b` Linear(1024→16) → sigmoid(fp32) = beta [T,16].
  - `in_proj_a` Linear(1024→16) → fp32 + `dt_bias[16]` → softplus → `log_decay = -exp(A_log[16]) * softplus`;
    `decay = exp(log_decay)` per (t,head) fp32.
  - L2-normalize q and k over last dim fp32: `x * rsqrt(sum(x^2)+1e-6)`; q *= 1/sqrt(128).
  - Gated delta rule fp32 from zero initial state per value head (16), state [Dv=128, Dk=128]:
    for t=0..T-1: `state *= decay[t,h]`; `memory = sum_d state[d,:?] * k[t,d]` (state indexed [Dv,Dk],
    memory[v] = dot(state[v,:], k[t,:])); `delta = (v[t,h,v] - memory) * beta[t,h]`;
    `state[v,:] += k[t,:]*delta`; `out[t,h,v] = dot(state[v,:], q[t,:])`. (Exact MLX kernel,
    same recurrence as FLA chunked rule with single pass, zero state.) out cast fp16.
  - `in_proj_z` Linear(1024→2048) → z [T,16,128] fp16.
  - `GatedNorm`: `normed = rms_norm(out.fp32, eps=1e-6)` (no affine) * `norm.weight[128]` fp32 *
    `silu(z.fp32)` → cast fp16; flatten [T,2048].
  - `out_proj`: Linear(2048→1024, no bias).
- **FullAttention layer**:
  - `q_proj`: Linear(1024→4096, no bias) → reshape [T,8,512]; `query=[:, :256]`, `gate=[:, 256:]`.
  - `q_norm` centred rms (1+w_q, eps) on query last dim 256 (fp32 compute → fp16);
  - `k_proj`: Linear(1024→512) → [T,2,256] → k_norm centred rms;
  - `v_proj`: Linear(1024→512) → [T,2,256];
  - MRoPE on first 64 dims of q and k (2 KV heads shared across 4 q heads GQA).
  - causal SDPA, scale 1/sqrt(256), 8 q heads, 2 kv heads, fp16.
  - output [T,8,256] → [T,2048], multiply `sigmoid(gate)` [T,2048] (fp16/fp32 elementwise; MLX: `out *
    mx.sigmoid(gate.reshape(...))` in fp16), `o_proj` Linear(2048→1024, no bias).
- **MLP**: `gate_proj` Linear(1024→3584), `up_proj` Linear(1024→3584), `down_proj` Linear(3584→1024),
  no bias; `down(silu(gate)*up)` fp16.
- Layer residual: `mixed = x + attn_or_gdn(centred_rms(x, input_layernorm))`;
  `out = mixed + mlp(centred_rms(mixed, post_attention_layernorm))`.
- Final: `hidden = centred_rms(x, layers.norm.weight, eps=1e-6)`; output cast **float32** [1,T,1024] to heads.

### 3.4 Heads (all FP32; input hidden fp32 from backbone)
Let H = last hidden states [T,1024]; `pad_len=T`.
- `pointer_vector = concat(H[T-2], H[T-1])` [2048] (last two head tokens).
- `status_vector = concat(H[T-4], H[T-3])` [2048] (first two head tokens).
- **PointerHead**:
  - `image_norm`: LayerNorm(1024, eps=1e-5, no affine) applied to image mask tokens (FRAME+FOVEA) and to
    prompt tokens (TEXT? `prompt_mask = arange(T) < prompt_lengths`, where prompt_lengths = number of
    language prompt tokens = P, the first P tokens = instruction tokens only, NOT timestamps!).
  - `query_norm`: LayerNorm(2048, eps=1e-5, no affine) on pointer_vector → `query = Linear(2048→256)+b`.
  - `key = Linear(1026→256)+b` applied to `cat(image_norm(H_image), image_positions[image])` where
    image tokens are FRAME + FOVEA (image_sizes all > 0), image_positions = centres (in frame-normalized
    coords, FRAME: (col+0.5)/w_tok, (row+0.5)/h_tok; FOVEA: fovea_box origin + (col+0.5)*box_size).
  - prompt queries: `prompt_query` Linear(1024→256)+b applied to `image_norm(H_prompt)` [P,1024].
  - `queries = cat([query[None], prompt_queries])` [P+1,256]; scores = queries @ key^T / sqrt(256)
    [P+1, N_img]; heatmap = logsumexp(scores, dim=0) [N_img] (masked non-image to -inf).
  - Global-first pointer decode:
    - full = FRAME tokens (image_mask & ~crop_mask); best = argmax(heatmap[full]); centre/size from that
      FRAME token.
    - crop tokens = FOVEA. `covered` = is centre inside fovea bbox computed from crop token positions/sizes
      (`low = min(pos - size/2)`, `high = max(pos + size/2)` over crop tokens; centre >= low and < high).
    - `nearby` = crop tokens with `|pos - centre| <= 1.5*size` per axis.
    - if covered && nearby.any(): mask = nearby else mask = full.
    - soft-argmax: among `mask & heuristic same_scale & near best` where best = argmax of heatmap over
      mask; near = |pos - centre_best| <= 1.5*size_best; same_scale = sizes equal size_best both dims;
      weights = softmax(heatmap masked to -inf outside near&same_scale&mask); xy = sum(weights * positions)
      [2] in frame-normalized [0,1]; clamp to [0,1] when returning outputs.
- **TaskStatusHead**: `logits[3] = Linear(2048→3)(status_vector)`; probabilities = softmax(logits).
- **StepExpert**: `logits[7] = Linear(2048→7)(pointer_vector)` (same vector as pointer query!).
  If current newest state left>0, mask logits[4,5,6] to -inf; gesture = argmax.
- Output `pointer_xy` = xy (unclamped internally; clamped when returned), `status_probs` [3], `gesture` id.
- `decode_steps` + `select_outputs` as §1.4; raw/actions are 4x5. `actions` rows float32.

## 4. Official server timing & golden traces
See `.research/PHASE0_RESULTS.md` (generated by `scripts/gen_golden.py` / `scripts/bench_harness.py`) for:
official MLX baseline latency breakdown (prep / ViT / backbone / heads / WS round trip), golden fixtures
in `tests/golden/`, and ranked bottlenecks.
