# Clients and API examples

[Installation](INSTALL.md) · [Web UI](../webui/README.md) · [Configuration](CONFIGURATION.md) · [Documentation](README.md)

Use port **5300** for inference. The optional control panel on port **5380** has a separate API. These examples assume a local server with `api-key = off`. When authentication is enabled, add `Authorization: Bearer <key>` or `x-api-key: <key>` to inference requests.

```bash
curl -fsS http://127.0.0.1:5300/v1/models
```

Read `data[0].id` and `data[0].context_length` from the result. For OpenAI-compatible clients, set the base URL to `http://127.0.0.1:5300/v1` and use that model ID.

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

Place `vision.faf` next to the model weights and keep `vision = on`. Qwen uses its Qwen3-VL encoder and Mistral 5 Nano uses Pixtral. Send a local PNG as an inline data URL on Linux.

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

## Anthropic Messages

`POST /v1/messages` and `POST /v1/messages/count_tokens` share the chat template, prompt cache, tool parser and vision path with Chat Completions. The examples below assume the Qwen 3.8 Flash Next profile. Substitute the ID from `/v1/models` if you serve another model.

### Claude Code

Point Claude Code at the server root and map each model tier to the active profile.

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:5300
export ANTHROPIC_AUTH_TOKEN=local  # replace with the configured API key when enabled
export ANTHROPIC_MODEL=qwen3.8-flash-next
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

The example limits the client to Qwen 3.8's native window. Avoid a `claude-` prefix in the model ID so the client applies `CLAUDE_CODE_MAX_CONTEXT_TOKENS`. Disabling the attribution header keeps the first system block stable for prompt-cache reuse.

### opencode

Merge this provider into `opencode.json`. Use a provider ID other than `anthropic` and avoid `claude` in the model ID.

```json
{
  "provider": {
    "faf": {
      "npm": "@ai-sdk/anthropic",
      "options": { "baseURL": "http://127.0.0.1:5300/v1", "apiKey": "local" },
      "models": {
        "qwen3.8-flash-next": {
          "tool_call": true, "reasoning": true, "temperature": true, "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 131072, "output": 32768 }
        }
      }
    }
  },
  "model": "faf/qwen3.8-flash-next"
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
