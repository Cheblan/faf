// Unit tests for Mistral 5 serving stack: ChatTemplate::Mistral5, Tekken OutputParser, and Engine integration.

#include "common/check.hpp"
#include "serve/chat_template.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/mistral5_backend.hpp"
#include "serve/output_parser.hpp"
#include "serve/tokenizer.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strix;

int main(int argc, char **argv) {
    try {
        const std::string tekken_path =
            (argc > 1) ? argv[1] : "/mnt/nvme2/NemoChonk-Nano-95B-A7B-Preview/tekken.json";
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
            t0.set("type", json::Value::string("function"));
            t0.set("function", std::move(fn));
            tools.push(std::move(t0));

            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            opt.reasoning_effort = "max";
            std::vector<std::pair<size_t, size_t>> spans;
            std::string rendered = render_chat(msgs, &tools, opt, &spans);
            STRIX_CHECK(rendered.find("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]") == 0,
                        "bad model settings");
            STRIX_CHECK(rendered.find("[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]") != std::string::npos,
                        "missing system prompt");
            STRIX_CHECK(rendered.find("[AVAILABLE_TOOLS]") != std::string::npos, "missing tools");
            STRIX_CHECK(rendered.find("[INST]Weather in [INST]Paris?[/INST][THINK]") != std::string::npos,
                        "missing user/think");

            // Check plain_spans protects "[INST]" inside user message from being encoded as special token 3
            auto ids = tok.encode(rendered, spans);
            int inst_count = 0;
            for (int32_t id : ids)
                if (id == tok.id_of("[INST]")) ++inst_count;
            STRIX_CHECK(inst_count == 1, "expected 1 [INST] token, got ", inst_count);
            std::printf("[PASS] ChatTemplate::Mistral5 + plain_spans\n");
        }

        // 2. OutputParser with Tekken v15 (thinking + content + 2 tool calls)
        {
            OutputParser::Config cfg;
            cfg.thinking = true;
            cfg.literal_tags = false;
            OutputParser parser(tok, cfg);

            const std::string gen =
                "Let me check.[/THINK]Sure![TOOL_CALLS]get_weather[CALL_ID]c1[ARGS]{\"city\":\"Paris\"}"
                "[TOOL_CALLS]get_time[ARGS]{\"tz\":\"CET\"}";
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
            STRIX_CHECK(calls[0].name == "get_weather" && calls[0].id == "c1", "bad call[0]");
            STRIX_CHECK(calls[1].name == "get_time" && !calls[1].id.empty(), "bad call[1]");
            std::printf("[PASS] OutputParser Tekken v15 (reasoning + content + 2 tool calls)\n");
        }

        std::printf("ALL MISTRAL 5 SERVE TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
