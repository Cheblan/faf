#include "formats/convert_wan.hpp"

#include "tools/convert_common.hpp"

// convert_wan: Wan2.2-TI2V-5B checkpoint -> wan_{dit,txt,vae}.faf (BF16 pass). See convert_wan.hpp.

namespace {

int64_t jint(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_int(), "convert_wan: ", path, ".", key, " missing/not int");
    return v->as_int(path + "." + key);
}
double jdouble(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_number(), "convert_wan: ", path, ".", key, " missing/not number");
    return v->as_double(path + "." + key);
}
std::vector<int64_t> jint_array(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_array(), "convert_wan: ", path, ".", key, " missing/not array");
    const auto &a = v->as_array(path + "." + key);
    std::vector<int64_t> out;
    for (size_t i = 0; i < a.size(); ++i) out.push_back(a[i].as_int(path + "." + key));
    return out;
}
std::vector<double> jdouble_array(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_array(), "convert_wan: ", path, ".", key, " missing/not array");
    const auto &a = v->as_array(path + "." + key);
    std::vector<double> out;
    for (size_t i = 0; i < a.size(); ++i) out.push_back(a[i].as_double(path + "." + key));
    return out;
}

strix::WanConfig parse_configs(const std::string &src) {
    strix::WanConfig c;
    const strix::json::Value dit = strix::tools::read_config_json(src + "/transformer/config.json");
    c.dit_heads = jint(dit, "num_attention_heads", "transformer");
    c.dit_head_dim = jint(dit, "attention_head_dim", "transformer");
    c.dit_hidden = c.dit_heads * c.dit_head_dim;
    c.dit_layers = jint(dit, "num_layers", "transformer");
    c.dit_ffn = jint(dit, "ffn_dim", "transformer");
    c.dit_in_ch = jint(dit, "in_channels", "transformer");
    c.dit_text_dim = jint(dit, "text_dim", "transformer");
    c.dit_freq_dim = jint(dit, "freq_dim", "transformer");
    c.dit_rope_max = jint(dit, "rope_max_seq_len", "transformer");
    const std::vector<int64_t> patch = jint_array(dit, "patch_size", "transformer");
    STRIX_CHECK(patch.size() == 3, "convert_wan: transformer.patch_size must be [t,h,w]");
    c.dit_patch_t = patch[0], c.dit_patch_h = patch[1], c.dit_patch_w = patch[2];
    c.dit_eps = jdouble(dit, "eps", "transformer");

    const strix::json::Value vae = strix::tools::read_config_json(src + "/vae/config.json");
    c.vae_z_dim = jint(vae, "z_dim", "vae");
    c.vae_spatial = jint(vae, "scale_factor_spatial", "vae");
    c.vae_temporal = jint(vae, "scale_factor_temporal", "vae");
    c.vae_base = jint(vae, "base_dim", "vae");
    c.vae_dec_base = jint(vae, "decoder_base_dim", "vae");
    c.vae_in_ch = jint(vae, "in_channels", "vae");
    c.vae_num_res = jint(vae, "num_res_blocks", "vae");
    c.vae_dim_mult = jint_array(vae, "dim_mult", "vae");
    c.latents_mean = jdouble_array(vae, "latents_mean", "vae");
    c.latents_std = jdouble_array(vae, "latents_std", "vae");
    STRIX_CHECK(c.latents_mean.size() == (size_t)c.vae_z_dim && c.latents_std.size() == (size_t)c.vae_z_dim,
                "convert_wan: vae latents length != z_dim");
    return c;
}

}  // namespace

int main(int argc, char **argv) {
    strix::ConvertOptions o;
    bool plan = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const char *f) {
            STRIX_CHECK(i + 1 < argc, f, " needs a value");
            return std::string(argv[++i]);
        };
        if (a == "--src") o.src_dir = value("--src");
        else if (a == "--out") o.out_dir = value("--out");
        else if (a == "--plan") plan = true;
        else {
            std::fprintf(stderr, "usage: convert_wan --src DIR [--out DIR] [--plan]\n");
            return 2;
        }
    }
    STRIX_CHECK(!o.src_dir.empty() && (plan || !o.out_dir.empty()), "convert_wan: --src and (unless --plan) --out");
    o.plan_only = plan;
    try {
        const strix::WanResult r = strix::convert_wan(o, parse_configs(o.src_dir));
        std::printf("convert_wan: %zu tensors, %.2f GB src -> %.2f GB out in %.1fs\n", r.tensors,
                    r.source_bytes / 1e9, r.output_bytes / 1e9, r.seconds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "convert_wan: %s\n", e.what());
        return 1;
    }
}
