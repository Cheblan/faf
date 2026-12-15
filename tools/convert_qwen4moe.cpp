#include "formats/convert_qwen4moe.hpp"
#include "tools/convert_common.hpp"

int main(int argc, char **argv) {
    return strix::tools::run_convert_main("convert_qwen4moe", argc, argv, [](strix::ConvertOptions &o) {
        strix::Qwen4MoeTextConfig tc;
        const std::string path = o.src_dir + "/config.json";
        if (std::filesystem::exists(path)) {
            const strix::json::Value cfg = strix::tools::read_config_json(path);
            if (const strix::json::Value *t = cfg.find("text_config"); t && t->is_object()) {
                if (const strix::json::Value *v = t->find("num_experts_per_tok"); v && v->is_int())
                    tc.top_k = v->as_int("text_config.num_experts_per_tok");
                if (const strix::json::Value *v = t->find("indexer_budget"); v && v->is_int())
                    tc.qsa_budget = v->as_int("text_config.indexer_budget");
                if (const strix::json::Value *v = t->find("max_position_embeddings"); v && v->is_int())
                    tc.trained_positions = v->as_int("text_config.max_position_embeddings");
                if (const strix::json::Value *v = t->find("ple_conv_kernel_size"); v && v->is_int())
                    tc.ple_taps = v->as_int("text_config.ple_conv_kernel_size");
                if (const strix::json::Value *v = t->find("rms_norm_eps"); v && v->is_number())
                    tc.rms_norm_eps = (float)v->as_double("text_config.rms_norm_eps");
                if (const strix::json::Value *rp = t->find("rope_parameters"); rp && rp->is_object()) {
                    if (const strix::json::Value *v = rp->find("rope_theta"); v && v->is_number())
                        tc.rope_theta = (float)v->as_double("text_config.rope_parameters.rope_theta");
                }
            }
            strix::tools::populate_vision_config(cfg, path, o);
        } else {
            STRIX_CHECK(!o.vision, "convert --vision: can't open '", path, "' (vision_config comes from it)");
        }
        strix::convert_qwen4moe(o, tc);
    });
}
