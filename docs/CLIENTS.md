# Clients and API examples

[Installation](INSTALL.md) · [Web UI](../webui/README.md) · [Configuration](CONFIGURATION.md) · [Documentation](README.md)

Use port **5300** for inference. The optional control panel on port **5380** has a separate API. For a remote server, [forward the ports over SSH](INSTALL.md#remote-access) first. These examples assume `api-key = off`. When authentication is enabled, add `Authorization: Bearer <key>` or `x-api-key: <key>` to inference requests.

```bash
curl -fsS http://127.0.0.1:5300/v1/models
```

Read `data[0].id` and `data[0].context_length` from the result. For OpenAI-compatible clients, set the base URL to `http://127.0.0.1:5300/v1` and use that model ID. To change the model, [switch the server profile](INSTALL.md#add-a-model-later). Changing a request's `model` field alone leaves the same weights loaded.

## Responses

For a multi-turn coding task, send the code once and pass the response ID with the next instruction. This example uses `jq` to extract the ID.

```bash
url=http://127.0.0.1:5300/v1/responses
id=$(curl -fsS "$url" -H 'Content-Type: application/json' \
  -d '{"input":"Review this Python function: def first(xs): return xs[0]"}' | jq -er '.id') &&
curl -fsS "$url" -H 'Content-Type: application/json' \
  -d "{\"previous_response_id\":\"$id\",\"input\":\"Add a test for the empty case.\"}"
```

A live session can reuse its KV state and prefill just the new input. The server keeps a bounded in-memory response history, so clients should retain the conversation in case a restart or eviction invalidates the ID.

- **Streaming.** Use `"stream": true` over HTTP for SSE, or connect to `ws://127.0.0.1:5300/v1/responses`. WebSocket clients can send `response.cancel` during generation. Events include `response.output_text.delta`, `response.reasoning_text.delta` and `response.function_call_arguments.delta`.
- **Tools.** Flat and nested function schemas work. Return results as `function_call_output` items. Use `tool_choice` and `parallel_tool_calls` to constrain calls.
- **Reasoning.** Set `reasoning.effort` to `none`, `low`, `medium` or `high`. The mapping depends on the model.

## Chat and Completions

```bash
curl -fsSN http://127.0.0.1:5300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"stream":true,"messages":[{"role":"user","content":"Explain a git rebase in two sentences."}]}'
```

`/v1/chat/completions` supports tool calls, log probabilities, `min_p` and presence, frequency and repetition penalties. The legacy `/v1/completions` route also handles batched prompts, `n`, `best_of`, `suffix` and `echo`. Use `/tokenize` and `/detokenize` to inspect the token stream.

## Vision input

Check that `/health` reports `"vision":{"enabled":true}`. The [model downloads](INSTALL.md#manual-downloads) include `vision.faf` beside the weights. Qwen also requires `config.json` and `preprocessor_config.json` beside the tokenizer. Set `vision = /path/to/vision.faf` (default `off`; legacy `on` loads sibling `vision.faf` beside `--weights` or `vision.strixw` fallback on Qwen models) and send a local PNG as an inline data URL on Linux.

```bash
{
  printf '%s' '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'
  base64 -w 0 image.png
  printf '%s' '"}},{"type":"text","text":"What is in this image?"}]}]}'
} | curl -fsS http://127.0.0.1:5300/v1/chat/completions \
      -H 'Content-Type: application/json' --data-binary @-
```

Responses accepts `input_image` parts in user messages and `function_call_output` items. A continuation retains the image even if the server has to rebuild the slot. Remote URLs, `file` and `file_id` inputs return HTTP 400, as do image requests without a vision encoder.

The server preprocesses two images concurrently by default (`vision-preprocess-limit`, maximum 16). Retry HTTP 503 if that limit is reached. Check `faf_agg_vision_images_total` and `faf_agg_vision_seconds_total` on `/metrics`, or `vision=` in debug logs.

## Image generation

Txt2img runs on the separate `faf-image` role server (profiles [`deploy/faf-image.qwen-image-2.1.conf`](../deploy/faf-image.qwen-image-2.1.conf) /
[`flux2-klein-9b.conf`](../deploy/faf-image.flux2-klein-9b.conf), port 5310; packs and converters in [WEIGHTS_IMAGE.md](WEIGHTS_IMAGE.md)). It serves one stack,
auto-detected from `image-gen-dir`: FLUX.2-klein-9B when `flux2_dit.faf` is present, else Qwen-Image-2.1.

```bash
curl -fsS http://127.0.0.1:5310/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt":"a red bicycle leaning against a white wall","size":"1024x1024","steps":28,"seed":7}' \
  | jq -r '.data[0].b64_json' | base64 -d > out.png
```

`size` (`WxH`) or `width`/`height`; `steps` and `seed` optional. The reply is the OpenAI shape: PNG bytes in
`data[0].b64_json`. Sides are multiples of 16, bounded by the joint-sequence cap (see WEIGHTS_IMAGE.md).

## Video generation

Txt2vid and image-to-video run on the separate `faf-video` role server (profile
[`deploy/faf-video.wan2.2-ti2v-5b.conf`](../deploy/faf-video.wan2.2-ti2v-5b.conf) /
[`ltx-2.5.conf`](../deploy/faf-video.ltx-2.5.conf), port 5320; packs in [WEIGHTS_VIDEO.md](WEIGHTS_VIDEO.md)).
Rendering is slow, so `POST /v1/videos` returns a job immediately and you poll:

```bash
id=$(curl -fsS http://127.0.0.1:5320/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt":"a violinist on a rain-soaked stage","width":512,"height":512,"num_frames":121,"steps":8,"seed":42}' | jq -er '.id')
curl -fsS "http://127.0.0.1:5320/v1/videos/$id"            # {id, status: queued|running|completed|failed}
curl -fsS "http://127.0.0.1:5320/v1/videos/$id/mp4"    -o out.mp4   # h264 + AAC (LTX)
curl -fsS "http://127.0.0.1:5320/v1/videos/$id/content" -o out.gif   # GIF
```

- **Fields.** `prompt` required; `negative_prompt`, `guidance_scale` (>= 1), `width`/`height`, `num_frames`, `steps`, `seed`, `fps` optional. One render runs at a time; jobs queue.
- **Image-to-video.** Add `"image"` as a `data:` URL or a server-side file path; it is resized to the output resolution and becomes frame 0.
- **Audio.** The LTX-2.5 backend renders 48 kHz stereo; fetch it with `GET /v1/videos/{id}/audio` (404 on audio-less backends). `GET /v1/videos/{id}/content` serves the GIF.

## Anthropic Messages

`POST /v1/messages` and `POST /v1/messages/count_tokens` share the chat template, prompt cache, tool parser and vision path with Chat Completions. The examples use the Qwen4 profile from the [quick start](../README.md#quick-start). If you serve another model, replace `thinkingcap-qwen4-35b-a3b` throughout with its ID from `/v1/models`.

### Claude Code

Point Claude Code at the server root and map each model tier to the active profile.

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:5300
export ANTHROPIC_AUTH_TOKEN=local  # replace with the configured API key when enabled
export ANTHROPIC_MODEL=thinkingcap-qwen4-35b-a3b
export ANTHROPIC_DEFAULT_OPUS_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$ANTHROPIC_MODEL"
export CLAUDE_CODE_SUBAGENT_MODEL="$ANTHROPIC_MODEL"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
claude
```

The example caps the client context at 262,144 tokens. Keep it within the server's `context_length`. Avoid a `claude-` prefix in the model ID so the client applies `CLAUDE_CODE_MAX_CONTEXT_TOKENS`. Disabling the attribution header keeps the first system block stable for prompt-cache reuse.

### opencode

Merge this provider into `opencode.json`. Use a provider ID other than `anthropic` and avoid `claude` in the model ID.

```json
{
  "provider": {
    "faf": {
      "npm": "@ai-sdk/anthropic",
      "options": { "baseURL": "http://127.0.0.1:5300/v1", "apiKey": "local" },
      "models": {
        "thinkingcap-qwen4-35b-a3b": {
          "tool_call": true, "reasoning": true, "temperature": true, "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 131072, "output": 32768 }
        }
      }
    }
  },
  "model": "faf/thinkingcap-qwen4-35b-a3b"
}
```

### Messages compatibility

| Feature | Behavior |
|---|---|
| Input | Text, base64 images, text documents, `tool_use`, `tool_result` and thinking blocks. PDF, URL or file sources and a final assistant prefill return HTTP 400. |
| Tools | Custom client tools such as Claude Code's `Bash` and opencode's `edit` work. Anthropic-defined tools such as `bash_*`, `text_editor_*` and `web_search_*` return HTTP 400. |
| Generation | Supports `stop_sequences`, `temperature`, `top_p`, `top_k`, `tool_choice` (`auto`, `any`, `tool`), `disable_parallel_tool_use`, `output_config.effort` and JSON schema output. |
| Thinking | `enabled` accepts `budget_tokens`. `adaptive` enables thinking. The server emits placeholder signatures and ignores returned signatures. |
| SSE | `message_start`, keep-alive `ping` events, tool arguments streamed one parameter at a time, then `message_delta` and `message_stop` or an error. |
| Usage | `input_tokens` excludes hits counted in `cache_read_input_tokens`. `cache_creation_input_tokens` is zero. An overlong prompt returns `prompt is too long: N tokens > M maximum` so the client can compact history. |
