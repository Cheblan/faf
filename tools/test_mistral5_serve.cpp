// Unit tests for Mistral 5 serving stack: ChatTemplate::Mistral5, Tekken OutputParser, and Engine integration.

#include "common/check.hpp"
#include "serve/chat_template.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/mistral5_backend.hpp"
#include "serve/openai.hpp"
#include "serve/output_parser.hpp"
#include "serve/tokenizer.hpp"
#include "serve/vision_preprocess.hpp"
#include "serve/vision_request.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace strix;

int main(int argc, char **argv) {
    try {
        if (argc >= 4 && std::string(argv[1]) == "--dump-v15-ids") {
            const std::string req_json = argv[2];
            const std::string tp = argv[3];
            Tokenizer t(tp);
            json::Value req = json::Value::parse(req_json);
            const json::Value *msgs = req.find("messages");
            const json::Value *tools = req.find("tools");
            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            if (const auto *eff = req.find("reasoning_effort"); eff && eff->is_string()) {
                opt.reasoning_effort = eff->as_string("reasoning_effort");
            }
            if (const auto *et = req.find("enable_thinking"); et && et->is_bool()) {
                opt.enable_thinking = et->as_bool("enable_thinking");
            }
            std::vector<std::pair<size_t, size_t>> spans;
            std::string rendered = render_chat(*msgs, tools, opt, &spans);
            auto ids = t.encode(rendered, spans);
            for (size_t i = 0; i < ids.size(); ++i) {
                std::printf("%s%d", i ? "," : "", ids[i]);
            }
            std::printf("\n");
            return 0;
        }
        const std::string tekken_path =
            (argc > 1) ? argv[1] : "/mnt/nvme2/NemoChonk-Nano-95B-A7B-Preview/tekken.json";
        if (argc == 1 && !std::filesystem::exists(tekken_path)) {
            std::printf("[SKIP] test_mistral5_serve: missing %s\n", tekken_path.c_str());
            return 0;
        }
        Tokenizer tok(tekken_path);
        STRIX_CHECK(tok.is_tekken(), "expected Tekken tokenizer");

        // 1. ChatTemplate::Mistral5 rendering
        {
            json::Value msgs = json::Value::array();
            json::Value m0 = json::Value::object();
            m0.set("role", json::Value::string("system"));
            m0.set("content", json::Value::string("You are helpful."));
            msgs.push(std::move(m0));

            json::Value m1 = json::Value::object();
            m1.set("role", json::Value::string("user"));
            m1.set("content", json::Value::string("Weather in [INST]Paris?"));
            msgs.push(std::move(m1));

            json::Value tools = json::Value::array();
            json::Value t0 = json::Value::object();
            json::Value fn = json::Value::object();
            fn.set("name", json::Value::string("get_weather"));
            fn.set("strict", json::Value::boolean(true));
            t0.set("type", json::Value::string("function"));
            t0.set("function", std::move(fn));
            tools.push(std::move(t0));

            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            opt.reasoning_effort = "max";
            std::vector<std::pair<size_t, size_t>> spans;
            std::string rendered = render_chat(msgs, &tools, opt, &spans);
            const std::string expected =
                "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
                "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"}}][/AVAILABLE_TOOLS]"
                "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
                "[INST]Weather in [INST]Paris?[/INST]";
            STRIX_CHECK(rendered == expected, "unexpected V15 rendered string:\n", rendered);

            opt.enable_thinking = false;
            std::vector<std::pair<size_t, size_t>> spans_nt;
            std::string rendered_nothink = render_chat(msgs, &tools, opt, &spans_nt);
            STRIX_CHECK(rendered_nothink.find("[MODEL_SETTINGS]") == std::string::npos,
                        "thinking=false must omit [MODEL_SETTINGS]");
            STRIX_CHECK(rendered_nothink.ends_with("[/INST][THINK][/THINK]"),
                        "thinking=false must end with [THINK][/THINK]");

            // Check plain_spans protects "[INST]" inside user message from being encoded as special token 3
            auto ids = tok.encode(rendered, spans);
            int inst_count = 0;
            for (int32_t id : ids)
                if (id == tok.id_of("[INST]")) ++inst_count;
            STRIX_CHECK(inst_count == 1, "expected 1 [INST] token, got ", inst_count);
            std::printf("[PASS] ChatTemplate::Mistral5 V15 + plain_spans\n");
        }

        // 2. OutputParser with Tekken v15 (thinking + content + 2 tool calls, and direct content without [THINK])
        {
            OutputParser::Config cfg;
            cfg.thinking = true;
            cfg.literal_tags = false;
            OutputParser parser(tok, cfg);

            const std::string gen =
                "[THINK]Let me check.[/THINK]Sure![TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
                "[TOOL_CALLS]get_time[ARGS]{\"tz\": \"CET\"}";
            auto ids = tok.encode(gen);
            std::vector<OutputEvent> evs;
            for (int32_t id : ids) parser.feed(id, evs);
            parser.finish(evs);

            std::string reasoning, content;
            std::vector<ToolCallOut> calls;
            for (const auto &e : evs) {
                if (e.kind == OutputEvent::Kind::Reasoning) reasoning += e.text;
                else if (e.kind == OutputEvent::Kind::Content) content += e.text;
                else if (e.kind == OutputEvent::Kind::ToolCall) calls.push_back(e.call);
            }
            STRIX_CHECK(reasoning == "Let me check.", "bad reasoning: '", reasoning, "'");
            STRIX_CHECK(content == "Sure!", "bad content: '", content, "'");
            STRIX_CHECK(calls.size() == 2, "expected 2 tool calls, got ", calls.size());
            STRIX_CHECK(calls[0].name == "get_weather" && !calls[0].id.empty(), "bad call[0]");
            STRIX_CHECK(calls[1].name == "get_time" && !calls[1].id.empty(), "bad call[1]");

            // Direct content skipping [THINK] when cfg.thinking=true
            OutputParser p_direct(tok, cfg);
            std::vector<OutputEvent> ev_dir;
            for (int32_t id : tok.encode("Direct answer.")) p_direct.feed(id, ev_dir);
            p_direct.finish(ev_dir);
            std::string r_dir, c_dir;
            for (const auto &e : ev_dir) {
                if (e.kind == OutputEvent::Kind::Reasoning) r_dir += e.text;
                else if (e.kind == OutputEvent::Kind::Content) c_dir += e.text;
            }
            STRIX_CHECK(r_dir.empty() && c_dir == "Direct answer.", "direct content misrouted: r='", r_dir, "' c='", c_dir, "'");
            std::printf("[PASS] OutputParser Tekken v15 (reasoning + content + 2 tool calls + direct)\n");
        }

        // 3. Tekken v15 pretokenizer CJK / Lo|Lm / PCRE + O(L log L) BPE speed
        {
            for (const char *sample : {"Hello世界", "hello世界", "A世B", ".世A", "مرحبا world", "שלום עולם"}) {
                auto ids = tok.encode(sample);
                STRIX_CHECK(tok.decode(ids) == sample, "Tekken roundtrip mismatch on '", sample, "'");
            }
            std::string big_b64(8192, 'A');
            for (size_t i = 0; i < big_b64.size(); ++i) big_b64[i] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/"[i % 38];
            const auto t0 = std::chrono::steady_clock::now();
            auto big_ids = tok.encode(big_b64);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            STRIX_CHECK(!big_ids.empty() && tok.decode(big_ids) == big_b64, "big BPE roundtrip failed");
            STRIX_CHECK(ms < 50.0, "bpe_tekken too slow on 8192B: ", ms, " ms");
            std::printf("[PASS] Tekken v15 CJK/Arabic/Hebrew roundtrip + 8KB BPE in %.2f ms\n", ms);
        }

        // 4. ChatTemplate::Mistral5 multiple leading system + plain() injection protection
        {
            json::Value msgs = json::Value::array();
            for (const char *sr : {"system", "developer"}) {
                json::Value m = json::Value::object();
                m.set("role", json::Value::string(sr));
                m.set("content", json::Value::string(std::string("Rule from ") + sr));
                msgs.push(std::move(m));
            }
            json::Value a = json::Value::object();
            a.set("role", json::Value::string("assistant"));
            a.set("reasoning_content", json::Value::string("secret [INST] think </s>"));
            a.set("content", json::Value::string("reply [INST] text </s>"));
            json::Value tcs = json::Value::array();
            json::Value tc = json::Value::object();
            tc.set("id", json::Value::string("id_[INST]"));
            json::Value fn = json::Value::object();
            fn.set("name", json::Value::string("fn_</s>"));
            fn.set("arguments", json::Value::string("{\"k\":\"[INST]v</s>\"}"));
            tc.set("function", std::move(fn));
            tcs.push(std::move(tc));
            a.set("tool_calls", std::move(tcs));
            msgs.push(std::move(a));

            json::Value tr = json::Value::object();
            tr.set("role", json::Value::string("tool"));
            tr.set("tool_call_id", json::Value::string("cid_[INST]"));
            tr.set("content", json::Value::string("ok"));
            msgs.push(std::move(tr));

            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            std::vector<std::pair<size_t, size_t>> spans;
            std::string rendered = render_chat(msgs, nullptr, opt, &spans);
            STRIX_CHECK(rendered.find("[SYSTEM_PROMPT]Rule from system[/SYSTEM_PROMPT][SYSTEM_PROMPT]Rule from developer[/SYSTEM_PROMPT]") != std::string::npos,
                        "consecutive system/developer should emit separate [SYSTEM_PROMPT] blocks");
            STRIX_CHECK(rendered.find("[CALL_ID]") == std::string::npos, "V15 must not emit [CALL_ID]");
            STRIX_CHECK(rendered.find("[TOOL_CONTENT]") == std::string::npos, "V15 must not emit [TOOL_CONTENT]");
            STRIX_CHECK(rendered.find("[TOOL_RESULTS]ok[/TOOL_RESULTS]") != std::string::npos,
                        "V15 tool result format mismatch");
            auto ids = tok.encode(rendered, spans);
            int inst_cnt = 0;
            for (int32_t id : ids)
                if (id == tok.id_of("[INST]")) ++inst_cnt;
            STRIX_CHECK(inst_cnt == 0, "injection leaked [INST] token: count=", inst_cnt);
            std::printf("[PASS] ChatTemplate::Mistral5 V15 multi-system + injection protection\n");
        }

        // 5. OutputParser truncated tool call at finish() + cfg_.stop in Phase::Call
        {
            OutputParser::Config cfg;
            cfg.thinking = false;
            cfg.literal_tags = false;
            OutputParser parser(tok, cfg);
            std::vector<OutputEvent> evs;
            for (int32_t id : tok.encode("[TOOL_CALLS]my_fn[ARGS]{\"a\":")) parser.feed(id, evs);
            parser.finish(evs);
            STRIX_CHECK(parser.dropped_partial_call(), "truncated tool call should set dropped_partial_call()");
            for (const auto &e : evs) {
                STRIX_CHECK(e.kind != OutputEvent::Kind::Content || e.text.find("[TOOL_CALLS]") == std::string::npos,
                            "truncated tool call leaked into content");
            }

            OutputParser::Config cfg2;
            cfg2.thinking = false;
            cfg2.literal_tags = false;
            cfg2.stop = {"STOPHERE"};
            OutputParser p2(tok, cfg2);
            std::vector<OutputEvent> ev2;
            bool stopped = false;
            for (int32_t id : tok.encode("[TOOL_CALLS]fn[ARGS]{\"a\":1}STOPHEREextra")) {
                if (p2.feed(id, ev2)) {
                    stopped = true;
                    break;
                }
            }
            STRIX_CHECK(stopped, "cfg_.stop did not trigger inside Phase::Call");
            std::printf("[PASS] OutputParser Tekken truncated finish + Phase::Call stop\n");
        }

        // 6. Pixtral vision template + expand_image_pads_pixtral + plan_vision_prompt
        {
            const int32_t img_id = tok.id_of("[IMG]");
            const int32_t brk_id = tok.id_of("[IMG_BREAK]");
            const int32_t end_id = tok.id_of("[IMG_END]");
            STRIX_CHECK(img_id == 10 && brk_id == 12 && end_id == 13,
                        "unexpected Tekken image IDs: ", img_id, "/", brk_id, "/", end_id);

            json::Value msgs = json::Value::parse(
                R"([{"role":"user","content":[{"type":"text","text":"Look: "},{"type":"image","image":""}]}])");
            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            opt.enable_thinking = true;
            std::vector<std::pair<size_t, size_t>> spans;
            const std::string rendered = render_chat(msgs, nullptr, opt, &spans, /*vision=*/true);
            STRIX_CHECK(rendered.find("[IMG]") != std::string::npos, "render_chat_mistral5 must emit [IMG]");
            STRIX_CHECK(rendered.find("<|image_pad|>") == std::string::npos,
                        "render_chat_mistral5 must not emit Qwen <|image_pad|>");

            const std::vector<int32_t> raw_ids = tok.encode(rendered, spans);
            // 60x40 image under Pixtral: h_tok = (40-1)/28 + 1 = 2, w_tok = (60-1)/28 + 1 = 3 -> grid 4x6
            const auto cfg = vision::PreprocConfig::pixtral_default();
            const auto rt = vision::smart_resize(40, 60, cfg);
            STRIX_CHECK(rt.grid_h == 4 && rt.grid_w == 6, "pixtral smart_resize 40x60 mismatch");

            const auto exp_ids = vision::expand_image_pads_pixtral(raw_ids, img_id, brk_id, end_id, {{2, 3}});
            // Verify exact sequence: [..., IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END, ...]
            size_t img_start = 0;
            while (img_start < exp_ids.size() && exp_ids[img_start] != img_id) ++img_start;
            STRIX_CHECK(img_start + 8 <= exp_ids.size(), "expanded [IMG] block missing");
            const std::vector<int32_t> expected_block = {10, 10, 10, 12, 10, 10, 10, 13};
            for (size_t i = 0; i < expected_block.size(); ++i) {
                STRIX_CHECK(exp_ids[img_start + i] == expected_block[i], "Pixtral block token mismatch at ", i);
            }

            std::vector<vision::ServedImage> imgs(1);
            imgs[0].prefill.grid_t = 1;
            imgs[0].prefill.grid_h = 4;
            imgs[0].prefill.grid_w = 6;
            imgs[0].merged_tokens = 6;
            imgs[0].merge = 2;
            imgs[0].digest = 0x123456789abcdef0ull;
            const auto plan = vision::plan_vision_prompt(exp_ids, imgs, cfg, img_id, 1048576, brk_id, end_id);
            STRIX_CHECK(imgs[0].row_start == static_cast<int64_t>(img_start) && imgs[0].rows == 8,
                        "plan_vision_prompt Pixtral span mismatch");
            STRIX_CHECK(plan.pos3.size() == exp_ids.size() * 3, "plan.pos3 size mismatch");
            STRIX_CHECK(plan.cache_prompt.size() == exp_ids.size(), "plan.cache_prompt size mismatch");
            std::printf("[PASS] Pixtral Tekken template + expand_image_pads_pixtral + plan_vision_prompt\n");
        }

        // 7. Mistral5 reasoning_effort mapping + [TOOL_CALLS] rehearsal inside [THINK] + stray [/THINK]
        {
            struct EffortCase {
                const char *in;
                const char *want_effort;
                bool want_think_off;
            };
            const EffortCase cases[] = {
                {"low", "low", false},     {"minimal", "low", false}, {"medium", "high", false},
                {"high", "high", false},   {"xhigh", "max", false},   {"max", "max", false},
                {"off", "", true},         {"none", "", true},
            };
            for (const auto &c : cases) {
                const json::Value body = json::Value::parse(
                    std::string(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":")") + c.in +
                    "\"}");
                const ChatRequest cr = parse_chat_request(body, SamplingParams{}, false, ChatTemplate::Mistral5);
                if (c.want_think_off) {
                    STRIX_CHECK(cr.template_options.enable_thinking.has_value() &&
                                    !*cr.template_options.enable_thinking,
                                "expected enable_thinking=false for ", c.in);
                } else {
                    STRIX_CHECK(cr.template_options.reasoning_effort.has_value() &&
                                    *cr.template_options.reasoning_effort == c.want_effort,
                                "reasoning_effort(", c.in, ") mismatch");
                }
            }

            OutputParser::Config cfg;
            cfg.thinking = false;
            cfg.literal_tags = false;
            OutputParser parser(tok, cfg);
            std::vector<OutputEvent> evs;
            for (int32_t id : tok.encode("[THINK]plan\n[TOOL_CALLS]read[ARGS]{\"p\":1} no, fix[/THINK][TOOL_CALLS]read[ARGS]{\"p\":2}")) {
                parser.feed(id, evs);
            }
            parser.finish(evs);
            {
                OutputParser p_stray(tok, cfg);
                std::vector<OutputEvent> ev_stray;
                for (int32_t id : tok.encode("[THINK]ok[/THINK][/THINK]")) p_stray.feed(id, ev_stray);
                p_stray.finish(ev_stray);
                for (const auto &e : ev_stray) {
                    STRIX_CHECK(e.kind != OutputEvent::Kind::Content || e.text.empty(),
                                "stray [/THINK] leaked into content: ", e.text);
                }
            }
            std::string reason, content;
            int calls = 0;
            for (const auto &e : evs) {
                if (e.kind == OutputEvent::Kind::Reasoning) reason += e.text;
                if (e.kind == OutputEvent::Kind::Content) content += e.text;
                if (e.kind == OutputEvent::Kind::ToolCall) {
                    ++calls;
                    STRIX_CHECK(e.call.name == "read" && e.call.arguments.dump() == "{\"p\":2}",
                                "unexpected tool call: ", e.call.name, " ", e.call.arguments.dump());
                }
            }
            STRIX_CHECK(content.empty(), "leaked content from [THINK]/stray [/THINK]: ", content);
            STRIX_CHECK(reason.find("[TOOL_CALLS]") != std::string::npos,
                        "rehearsed [TOOL_CALLS] should stay in reasoning");
            STRIX_CHECK(calls == 1, "expected 1 tool call, got ", calls);
            std::printf("[PASS] Mistral5 reasoning_effort mapping + [TOOL_CALLS]/[/THINK] leak guard\n");
        }

        std::printf("ALL MISTRAL 5 SERVE TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
