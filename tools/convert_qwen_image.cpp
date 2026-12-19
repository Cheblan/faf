#include "formats/convert_qwen_image.hpp"

#include "tools/convert_common.hpp"

// convert_qwen_image: Qwen-Image-2.1 checkpoint -> qwen_image_{dit,txt,vae}.faf (BF16 pass).
// See formats/convert_qwen_image.hpp for the fusion/naming/rounding contract.

namespace {

int64_t jint(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_int(), "convert: ", path, ".", key, " is missing or not an integer");
    return v->as_int(path + "." + key);
}

double jdouble(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_number(), "convert: ", path, ".", key, " is missing or not a number");
    return v->as_double(path + "." + key);
}

std::vector<double> jdouble_array(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_array(), "convert: ", path, ".", key, " is missing or not an array");
    const auto &arr = v->as_array(path + "." + key);
    std::vector<double> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i)
        out.push_back(arr[i].as_double(path + "." + key + "[" + std::to_string(i) + "]"));
    return out;
}

strix::QwenImageConfig parse_configs(const std::string &src) {
    strix::QwenImageConfig c;

    const strix::json::Value dit = strix::tools::read_config_json(src + "/transformer/config.json");
    c.dit_heads = jint(dit, "num_attention_heads", "transformer/config");
    c.dit_head_dim = jint(dit, "attention_head_dim", "transformer/config");
    c.dit_hidden = c.dit_heads * c.dit_head_dim;
    c.dit_layers = jint(dit, "num_layers", "transformer/config");
    c.dit_mlp = c.dit_hidden * jint(dit, "mlp_ratio", "transformer/config");
    c.dit_in_ch = jint(dit, "in_channels", "transformer/config");
    c.dit_patch = jint(dit, "patch_size", "transformer/config");
    c.dit_eps = jdouble(dit, "eps", "transformer/config");

    const strix::json::Value tecfg = strix::tools::read_config_json(src + "/text_encoder/config.json");
    const strix::json::Value *tc = tecfg.find("text_config");
    STRIX_CHECK(tc != nullptr && tc->is_object(), "convert: text_encoder/config.json has no text_config object");
    c.txt_layers = jint(*tc, "num_hidden_layers", "text_config");
    c.txt_hidden = jint(*tc, "hidden_size", "text_config");
    c.txt_heads = jint(*tc, "num_attention_heads", "text_config");
    c.txt_kv_heads = jint(*tc, "num_key_value_heads", "text_config");
    c.txt_head_dim = jint(*tc, "head_dim", "text_config");
    c.txt_vocab = jint(*tc, "vocab_size", "text_config");
    c.txt_rope_theta = jdouble(*tc, "rope_theta", "text_config");
    c.txt_rms_eps = jdouble(*tc, "rms_norm_eps", "text_config");

    const strix::json::Value vaecfg = strix::tools::read_config_json(src + "/vae/config.json");
    c.vae_z_dim = jint(vaecfg, "z_dim", "vae/config");
    c.vae_spatial = jint(vaecfg, "scale_factor_spatial", "vae/config");
    c.vae_temporal = jint(vaecfg, "scale_factor_temporal", "vae/config");
    c.latents_mean = jdouble_array(vaecfg, "latents_mean", "vae/config");
    c.latents_std = jdouble_array(vaecfg, "latents_std", "vae/config");
    STRIX_CHECK(c.latents_mean.size() == (size_t)c.vae_z_dim && c.latents_std.size() == (size_t)c.vae_z_dim,
                "convert: vae latents_mean/std length != z_dim ", c.vae_z_dim);

    return c;
}

}  // namespace

int main(int argc, char **argv) {
    return strix::tools::run_convert_main("convert_qwen_image", argc, argv, [](strix::ConvertOptions &o) {
        strix::convert_qwen_image(o, parse_configs(o.src_dir));
    });
}
