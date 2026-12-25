# OpenSkydive `/v1/responses` contract and local `bonsai2_llm` bridge design

Source of truth: `/Users/danilamalafeev/Documents/open-skydive` (HEAD at Phase 2.5 integration;
`open_skydive` 0.1.0, pinned `dexter` submodule 0.1.4, protocol v106). Everything below is
taken verbatim from the source cited; no guessed fields.

## 1. HTTP endpoint, headers, transport behavior

Defined in `src/open_skydive/agent/model.py` (`Model.__init__`, `_attempt`, `_raise_status`,
`_wait_s`) and `settings.py`:

- **URL**: `settings.openai_base_url.rstrip("/") + "/responses"`. `OPENAI_BASE_URL` must be
  `http://` or `https://` and may carry a path prefix (e.g. `/v1`), so the request is
  **`POST {OPENAI_BASE_URL}/responses`** (e.g. `http://127.0.0.1:8080/v1/responses`). Trailing
  slash in the base URL is stripped (tested in `tests/agent/test_model.py`).
- **Method/body**: `POST`, JSON (`httpx.AsyncClient.stream("POST", url, json=body,
  headers=headers)`), `follow_redirects=False` (a 3xx is an error; the API key never follows
  redirects).
- **Headers**: exactly `Authorization: Bearer {OPENAI_API_KEY}` plus httpx's
  `content-type: application/json` and standard `accept: */*`. No other custom headers.
- **Timeouts** (`httpx.Timeout`): connect `5.0 s`, read gap `120.0 s`, write `120.0 s`, pool
  `5.0 s`.
- **Status handling**:
  - `200` required for success; on non-200 it reads the body and raises `ModelError`
    (`"model returned HTTP {status}: {text}"`, key redacted).
  - **Retryable** (raised as `_Transient`): status `408`, `409`, `429`, any `>=500`, and
    transport errors (`httpx.TransportError`). `Retry-After` is honored (float seconds or HTTP
    date). `MODEL_RETRIES=2` means up to 2 extra attempts, backoff
    `min(0.5 * 2^attempt, 8.0) * (1 - 0.25 * random())`. If streamed text was already handed to
    the task (`on_text` called), a transient failure becomes `ReplyCut` and is **not** retried.
  - Other 4xx are fatal `ModelError` (no retry).
  - Malformed SSE JSON / non-object event / missing `response.completed` / failed end event
    are fatal `ModelError`; a stream that closes before `response.completed` without a failed
    end event is `_Transient` (retried).
- **Request cancellation**: `Task` cancels in-flight `model.complete()` futures on supersede
  or stop. The local adapter should tolerate client disconnect/cancel.
- **Concurrency**: `MAX_MODEL_CALLS` (default `2`) bounds concurrent TURN/RECONCILE requests in
  `Task._slots_full` (`task.py`). Summary compression calls (`Compression`) and spoken-verdict
  calls (`read_verdict`) are launched outside this slot count, so up to 4 concurrent requests
  are possible in edge cases (2 task calls + compression + verdict reading). No
  `previous_response_id`, no server-side state: every request is stateless; history is resent
  in `input`. `LOOKAHEAD_STEPS=1`, `COMPACT_TOKENS=150000`, `KEEP_TURNS=4`.

## 2. Request JSON body (exact)

`ModelRequest` dataclass in `agent/model.py`; `ModelRequest.body(params)` returns
`{**params, **asdict(self)}`. Verified by `test_request_body_has_the_responses_shape`:

```json
{
  "model": "<OPENAI_MODEL>",
  "input": [ ... ],
  "store": false,
  "include": ["reasoning.encrypted_content"],
  "text": {"format": {"type": "json_object"}},
  "stream": true,
  "...": "any extra fields from OPENAI_MODEL_PARAMS merged at top level"
}
```

- `store` is always literal `false`; `include` is always literal
  `["reasoning.encrypted_content"]`; `text` is always `{"format":{"type":"json_object"}}`;
  `stream` is always `true`.
- `OPENAI_MODEL_PARAMS` (env JSON object, default `{}`): arbitrary extra top-level fields
  sent unchanged (nested objects preserved; tests pass `temperature`, `max_tokens`,
  `reasoning`, `extra_body`, etc.). It is validated at settings load to **not** contain any
  reserved key: `model`, `input`, `store`, `include`, `text`, `stream`.
- **No `tools`/`tool_choice`/function-calling API is used**, no `response_format`, no
  `previous_response_id`, no `max_output_tokens` unless the user puts it in
  `OPENAI_MODEL_PARAMS`, and no `json_schema` request field. The reply schema is embedded as
  text in the system message (`Conversation._system_text`); the only structured-output request
  is `text.format.type = "json_object"`.

### `input` item shapes (`Conversation.messages` + `Task._launch`)

`input` is a list of Responses-style message/items in this order:

1. **System message** (always first):
   ```json
   {"role": "system", "content": "<prompt.md + \"\\n\\nToday's date is YYYY-MM-DD.\\n\\nReply schema:\\n\" + compact_json(reply_schema)>"}
   ```
   `prompt.md` is `src/open_skydive/agent/prompt.md`; `reply_schema` is the Pydantic JSON
   schema of the `Reply` union (see §5), serialized with `separators=(",", ":")`.
2. **Conversation history turns** in order (each `Turn` in `Conversation._turns`):
   - For an assistant turn with reasoning: its saved `reasoning` items are spliced verbatim
     as top-level input items before the assistant message. Each is exactly a response
     `output` item with `type == "reasoning"` as returned in the previous `response.completed`
     (typically `{"type":"reasoning","id":...,"summary":[...],"encrypted_content":"..."}`).
     OpenSkydive sends these items back byte-for-byte; it does not parse `encrypted_content`.
   - Then `{"role": "user"|"assistant", "content": "<text>"}` (plain string content). User text
     may be prefixed `Instruction {n}: ...` or `Answer to your question: ...`; assistant text
     is the raw JSON reply text (or accepted/edited JSON text).
3. **Final user message** (always last): role `"user"` with **content as a list of exactly two
   parts**:
   ```json
   {
     "role": "user",
     "content": [
       {"type": "input_text", "text": "<current_text>"},
       {"type": "input_image", "image_url": "data:image/jpeg;base64,<base64 JPEG>"}
     ]
   }
   ```
   - `current_text` = `state` string if the last history turn is not a user turn; otherwise the
     last user turn is popped and `current_text = last_user_text + "\n\n" + state`.
   - `state` string (`Desktop.Observation.state` + `Task._launch`) = newline-joined lines:
     - `pointer: ready` or `pointer: unavailable, <session shown>`
     - `batch: <running|held ...|none running>`
     - `playing: <step id label for N s|nothing>`
     - `queued: <line>` per pending step
     - optional `waiting for the user to approve <step>: <question> Effect if approved: <effect>`
     - `result: <line>` per result line, `refused: <line>` per refusal
     - `frame: <W>x<H> pixels, <the whole screen | only the area ...>`
     - `window <id>: "<label>" at Rect(x=..., y=..., w=..., h=...)` per window
     - `Through instruction <seq>`
     - `Plan JSON`: `{"revision": R, "accepted_plan": [{"id","instruction_ids","item","done"}], "actions": [{"action": {...}, "progress": "queued|playing|done|..."}]}`
     - optional `The batch is paused until the user answers your question.`,
       `Lookahead: ...`, `Reconcile these unexecuted proposals against the current screen:\n...`
   - **Image encoding**: `observation.jpeg` is produced by
     `Desktop.observe`: `session.frame(view, limits=point_size_limits(display))` from
     `dexter_client`. `Desktop.IMAGE_TOKEN_SIDE = 28`, `IMAGE_MAX_SIDE = 2576`,
     `IMAGE_MAX_TOKENS = 4784`. `point_size_limits(display)`: `shown_side = max(display.w, display.h)`,
     `max_side = min(max(ceil(display.w/28), ceil(display.h/28)) * 28, 2576)`,
     `max_tokens = min(ceil(display.w/28) * ceil(display.h/28), 4784)`, `token_side = 28`.
     For a 1366×768 display: tiles 49×28, `max_side=2156`, `max_tokens=1372`, `shown_side=1366`;
     the frame stays 1366×768. `dexter_client/frame.py` only resizes when outside those limits
     (LANCZOS, then JPEG re-encode at `vla_client.config.JPEG_QUALITY = 50`); otherwise it
     sends the adapter's JPEG bytes unchanged. When a reply carried `look` (area in screenshot
     pixels), the next view is that crop (`area_of`) and the image is the enlarged area crop.
   - Image-only and text-only additional model calls use the same `complete()` envelope:
     - `Model.summarize(history)`: 2 messages (`system` prompt, `user` JSON history string),
       no image.
     - `Model.read_verdict(question, answer)`: 2 messages (`system` `VERDICT_PROMPT`, `user`
       JSON `{question, answer}`), no image.

## 3. Response contract (SSE streaming only)

`Model._read_stream`/`_read_event`/`_read_reply` in `agent/model.py`; tests in
`tests/agent/test_model.py`:

- Server must respond `HTTP 200` with `Content-Type: text/event-stream`.
- The client iterates `response.aiter_lines()`; **only lines starting with `data:` are
  processed**. `event:` lines and blank lines are ignored. After `data:` it strips whitespace
  and `json.loads` the rest, which must be a JSON object.
- Required/relevant SSE event objects (`"type"` field):
  - `{"type": "response.output_text.delta", "delta": "<chunk>"}` — appends `delta` to the
    accumulated text; if an `on_text` callback was supplied (TURN/RECONCILE requests while the
    batch is not held), calls `on_text(accumulated_text)` after every delta. The task's
    streaming parser (`reply.streamed_reply`) scans the partial text for closed objects in a
    top-level `"actions"` or `"set"` array to start playing actions before the full reply.
  - `{"type": "response.output_item.added", "item": {"type": "message"}}` — optional; if
    `item.type == "message"`, resets the accumulated text to `""`.
  - `{"type": "response.completed", "response": { ... }}` — **mandatory terminator**; the value
    of `"response"` is passed to `_read_reply`. The stream must contain this event; otherwise
    the request fails as incomplete/transient.
  - `{"type": "response.incomplete"|"response.failed"|"error", ...}` — fatal `ModelError`
    (message includes the event JSON; API key is redacted). Other SSE event types are parsed
    and ignored.
- `response` object requirements (`_read_reply`):
  - `output`: required list. Every item with `type == "reasoning"` is collected verbatim
    (`ModelReply.reasoning`) and replayed in the next request's `input`. There must be
    **exactly one** item with `type == "message"`; zero or >1 is an error.
  - `status`: optional, defaults to `"completed"`; if present must be exactly `"completed"`
    (anything else is an error).
  - The message's `content` must be a list with **exactly one part** whose `type` is
    `"output_text"` and whose `text` is a string (`kinds == ["output_text"]`). Multiple parts or
    other part types (`refusal`, etc.) are rejected.
  - `usage`: optional dict. `input_tokens` must be an `int > 0` (else ignored with warning);
    optional `input_tokens_details.cached_tokens`, `output_tokens`,
    `output_tokens_details.reasoning_tokens` are read if ints `>= 0`. `input_tokens` drives
    history compaction (`COMPACT_TOKENS=150000`). Missing usage is tolerated but compaction
    never triggers; include it.
  - The response object's `id`, `model`, `created_at`, etc. are **not read**. There is no
    `function_call` handling anywhere: the planner's "tools" are JSON actions inside the model's
    JSON text output, parsed by `open_skydive.agent.reply.parse_reply`.
- Example minimal SSE sequence accepted by open-skydive:
  ```
  data: {"type":"response.output_item.added","item":{"type":"message"}}

  data: {"type":"response.output_text.delta","delta":"{\"kind\":\"continue\"}"}

  data: {"type":"response.completed","response":{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"{\"kind\":\"continue\"}"}]}],"usage":{"input_tokens":123,"output_tokens":5}}}

  ```
  Streaming the final JSON in multiple `delta` chunks is strongly preferred so early action
  streaming works; a single delta containing the full JSON before `response.completed` is
  accepted. Plain non-SSE JSON is **not** accepted (`_read_stream` sees no `data:` lines and
  retries as a closed stream).

## 4. Text format the model must produce (`reply.py`)

The system prompt asks for exactly one JSON object (a surrounding ```json fence is tolerated
by `parse_reply`; no other text). `reply_schema()` is the Pydantic JSON schema of the `Reply`
discriminated union; `pydantic` models are `extra="forbid"`, strict ints where noted.
Required fields by `kind`:

- `submit`: `kind:"submit"`, `actions` (non-empty list of DesktopAction, unique `id`),
  optional `plan` (list of PlanItem, non-empty if present), optional `look` (`{x>=0,y>=0,w>0,h>0}`
  strict ints).
- `edit`: `kind:"edit"`, `set` (alias for `set_`, list of DesktopAction, default `[]`),
  `remove` (list of ids, default `[]`); at least one of `set`/`remove` must be non-empty; ids
  cannot appear in both. Optional `plan`, `look`; every top-level action needs `plan_item_id`.
- `continue`, `stop_batch`: optional `plan`, `look`.
- `ask`: `text` (non-empty), optional `choices` (list of non-empty strings), optional `plan`,`look`.
- `say`: `text`; optional `plan`,`look`.
- `finish`: `text`; optional `plan`,`look`.
- PlanItem: `{id: str, instruction_ids: [str,...>=1], item: str, done: bool}`; ids unique.
- Every top-level action has `id` matching `^[A-Za-z0-9][A-Za-z0-9_.-]*$` and optional
  `plan_item_id` (required in practice for top-level actions; must exist in plan if plan
  non-empty).
- DesktopAction by `tool` (all `extra="forbid"`):
  - `pointer`: `instruction` non-empty string, optional `window` strict int, optional `area` Look;
    optional `plan_item_id`.
  - `click`: strict int `x,y`, `button` `"left"|"right"`, `count` 1..3.
  - `drag`: `x,y,to_x,to_y` strict ints.
  - `move`: `x,y` strict ints.
  - `scroll`: `x,y,notches` strict ints, `notches != 0`.
  - `type`: `text` non-empty string.
  - `press_key`: `keys` non-empty list of non-empty key names (handled/checked by
    `dexter_client`).
  - `wait`: `seconds` >0 and ≤ `dexter_client.MAX_WAIT_S` (=20.0).
  - `confirm`: `question` non-empty, `action` = one BasicAction (not nested confirm); adds an
    approval gate in OpenSkydive.

Streaming early parse details (`reply.streamed_reply`/`closed_objects`): it looks for a
top-level `"actions"` or `"set"` key followed by `[` and extracts each fully closed `{...}`
action object in order, then tries `parse_reply(prefix + "]}")`. For `submit` it requires a
`plan` already present; for `edit` it streams `set` additions. JSON key order matters only in
that `actions`/`set` must appear after the fields needed to validate the partial substructure
(normal output order as in `prompt.md` examples works).

## 5. Minimal local `bonsai2_llm` bridge design

A thin local HTTP server (stdlib/httpx/uvicorn-free is fine) on `http://127.0.0.1:8080`
implementing **`POST /v1/responses`** with SSE:

1. Parse request JSON; accept and ignore `store`, `include`, `text` (validate
   `text.format.type == "json_object"` if present), pass through `OPENAI_MODEL_PARAMS` fields
   if useful (temperature/top_p/max tokens); accept `model`, `stream` (always true from
   OpenSkydive; implement SSE regardless).
2. Convert `input` items into the Bonsai chat prompt:
   - system message string → system turn;
   - assistant/user string messages → text turns (replayed reasoning items can be dropped or
     rendered as assistant reasoning if desired; OpenSkydive tolerates their omission — it only
     round-trips them if returned);
   - final user content list: `input_text` parts plus `input_image` JPEG data URL(s) → decode
     base64 JPEG, run the Bonsai Qwen3.5 `mmproj` vision tower and insert the required image
     tokens at the image position (`vision_start=248053`, `image_pad=248056`, `vision_end=248054`,
     temporal_patch 2, merge 2, patch 16). Use the pack's `chat_template.jinja`,
     `tokenizer.json`, `preprocessor_config.json` / `video_preprocessor_config.json`
     (Qwen3VL processor, mean/std 0.5, smart_resize factor 32, min 65536, max pixels as in
     processor config) so tokenization matches mlx-vlm/llama.cpp. System prompt is
     `prompt.md` + date + compact reply schema (~10–12 KB text, ~3–4K tokens).
3. Generate constrained JSON (`text.format.type=json_object`, Qwen reply schema); stream
   `response.output_text.delta` chunks as they decode (for OpenSkydive early actions) and finish
   with `response.completed` carrying `output:[{type:"message",role:"assistant",content:[{type:"output_text",text:"<JSON>"}]}]`
   and `usage:{input_tokens,output_tokens}`. Do not return multiple message items or extra
   content part types. No encrypted reasoning is required; return `output` with just the one
   message (or reasoning items with `type:"reasoning"` if you want them replayed).
4. Support up to 2 concurrent TURN/RECONCILE requests plus occasional summary/verdict calls
   (serialize model execution or batch carefully; 27B engine is memory-bandwidth/GPU bound).
   Handle client cancellation and read-gap timeout (120 s). Return HTTP 5xx only for real
   overload so OpenSkydive retries.

### Bonsai 2.5 27B `mmproj` Qwen3.5 ViT vs dexter-metal's working ViT

From `prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit` `config.json` and `model.safetensors` header
(`vision_tower.*`, all F16, unrotated/unquantized — the pack README/runtime confirms "the
vision tower is the stock Qwen tower: unrotated, unquantized, plain FP16 passthrough"):

| property | dexter-metal Qwen3.5 ViT (works) | Bonsai 2.5 27B mmproj ViT | impact |
|---|---:|---:|---|
| tensor name prefix | `model.vlm_with_expert.vlm.model.visual.*` | `vision_tower.*` | rename in loader |
| depth | 12 | **27** | 2.25× blocks (333 vision tensors total) |
| hidden_size | 768 | **1152** | all shapes/GEMM K/N |
| num_heads / head_dim | 12 / 64 | **16 / 72** (1152/16; not power-of-two) | head_dim 72: rotary dim 36 (18 freqs) and attention math need padded/FP16 path |
| intermediate_size | 3072 | **4304** (not multiple of 64) | pad K/N to 4352 for MPP matmul2d or use 16-aligned path |
| out_hidden_size | 1024 | **5120** | merger output feeds text hidden 5120 |
| merger | norm 768; fc1 3072→3072; fc2 3072→1024 | norm 1152; fc1 **4608→4608** (1152×2²); fc2 **4608→5120** | merger GEMMs bigger; exact GELU as before |
| MLP act | gelu_pytorch_tanh | gelu_pytorch_tanh | same |
| qkv | 2304×768 + bias 2304 | **3456×1152 + bias 3456** | qkv out = 3*1152 |
| attn proj | 768×768 + bias | **1152×1152 + bias** | |
| MLP fc1/fc2 | 768↔3072 + biases | **1152↔4304 + biases** | fc2 K=4304 pad |
| patch_embed | weight `[768,3,2,16,16]` (flattened c,t,ph,pw), bias [768] | `vision_tower.patch_embed.proj.weight` **`[1152,2,16,16,3]`**, bias [1152] | permute `[2,16,16,3]→[3,2,16,16]` to match Dexter flat patchify `(C,T,Ph,Pw)` |
| pos_embed | `[2304,768]` (48×48) | `vision_tower.pos_embed.weight` `[2304,1152]` | same 48×48 grid interpolation |
| deepstack | `[]` | `[]` | none |
| patch/temporal/merge | 16 / 2 / 2 | 16 / 2 / 2 | same patchify / token grid math |
| weights precision | FP16 ViT (plus FP16/W8A8 hybrid) | FP16, unquantized | easy reuse of Metal 4.1 ViT code with generalized constants |

The text side (for context, `text_config`): 64 layers, hidden 5120, intermediate 17408,
full_attention_interval 4 (48 GDN + 16 FullAttn), 24 q heads / 4 kv heads d=256, GDN 16 key
heads / 48 value heads d=128, partial rotary 0.25, mrope_section [11,11,10], rope_theta 1e7,
vocab 248320, same special ids; language weights are ternary g128 in a blockwise Hadamard
basis with `hadamard.json` and a `Packed` runtime activation transform (already handled by
`bonsai2_llm` engine; not part of the mmproj). OpenSkydive needs only the thin `/v1/responses`
SSE adapter plus this generalized Qwen3.5 ViT + Bonsai 2.5 27B prefill/decode; no tool-calling
protocol, no server-side conversation state, and no image-specific API beyond embedded JPEG
data URLs.
