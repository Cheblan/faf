#include "formats/convert_flux2.hpp"

#include "tools/convert_common.hpp"

#include <cmath>

// convert_flux2: FLUX.2-klein-9B checkpoint -> flux2_{dit,txt,vae}.faf (BF16 pass).
// See formats/convert_flux2.hpp for the fusion/naming/rounding contract and the two
// meta-dump corrections validated against the real shard headers (index wins).

namespace {

int64_t jint(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_int(), "convert_flux2: ", path, ".", key, " is missing or not an integer");
    return v->as_int(path + "." + key);
}

// A JSON number that must be a whole value (FLUX.2's config writes mlp_ratio as 3.0, a Float).
int64_t jint_exact(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_number(), "convert_flux2: ", path, ".", key, " is missing or not a number");
    const double d = v->as_double(path + "." + key);
    STRIX_CHECK(d == std::floor(d) && std::abs(d) < 1e15, "convert_flux2: ", path, ".", key, " is not a whole number");
    return (int64_t)d;
}

double jdouble(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_number(), "convert_flux2: ", path, ".", key, " is missing or not a number");
    return v->as_double(path + "." + key);
}

bool jbool(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_bool(), "convert_flux2: ", path, ".", key, " is missing or not a bool");
    return v->as_bool(path + "." + key);
}

std::vector<int64_t> jint_array(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_array(), "convert_flux2: ", path, ".", key, " is missing or not an array");
    const auto &arr = v->as_array(path + "." + key);
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i)
        out.push_back(arr[i].as_int(path + "." + key + "[" + std::to_string(i) + "]"));
    return out;
}

std::vector<double> jdouble_array(const strix::json::Value &o, const char *key, const std::string &path) {
    const strix::json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_array(), "convert_flux2: ", path, ".", key, " is missing or not an array");
    const auto &arr = v->as_array(path + "." + key);
    std::vector<double> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i)
        out.push_back(arr[i].as_double(path + "." + key + "[" + std::to_string(i) + "]"));
    return out;
}

strix::Flux2Config parse_configs(const std::string &src) {
    strix::Flux2Config c;

    // DiT (transformer/config.json). patch_size is 1 here (the meta dump's 2 was wrong): the 128
    // input channels are the VAE's own 2x2-patchified 32-channel latent, so the DiT patchifies
    // nothing. out_channels is null -> diffusers resolves out_channels or in_channels = 128, which
    // is what proj_out's [128, 4096] in the shard headers confirms.
    const strix::json::Value dit = strix::tools::read_config_json(src + "/transformer/config.json");
    c.dit_heads = jint(dit, "num_attention_heads", "transformer/config");
    c.dit_head_dim = jint(dit, "attention_head_dim", "transformer/config");
    c.dit_hidden = c.dit_heads * c.dit_head_dim;
    c.dit_layers = jint(dit, "num_layers", "transformer/config");
    c.dit_single_layers = jint(dit, "num_single_layers", "transformer/config");
    c.dit_mlp = c.dit_hidden * jint_exact(dit, "mlp_ratio", "transformer/config");
    c.dit_in_ch = jint(dit, "in_channels", "transformer/config");
    c.dit_patch = jint(dit, "patch_size", "transformer/config");
    {
        // out_channels is null in this config -> diffusers resolves `out_channels or in_channels`
        // (= 128, matching proj_out's [128, 4096] rows = patch^2 * out_channels).
        const strix::json::Value *oc = dit.find("out_channels");
        c.dit_out_ch =
                (oc != nullptr && oc->is_int()) ? oc->as_int("transformer/config.out_channels") : c.dit_in_ch;
    }
    c.dit_joint_dim = jint(dit, "joint_attention_dim", "transformer/config");
    c.dit_timestep_guidance_ch = jint(dit, "timestep_guidance_channels", "transformer/config");
    c.dit_guidance_embeds = jbool(dit, "guidance_embeds", "transformer/config");
    c.dit_rope_theta = jdouble(dit, "rope_theta", "transformer/config");
    c.dit_eps = jdouble(dit, "eps", "transformer/config");
    c.dit_axes_dims_rope = jint_array(dit, "axes_dims_rope", "transformer/config");

    // Text (text_encoder/config.json): a plain Qwen3ForCausalLM config. Accept a "text_config"
    // wrapper if a release ever adds one; FLUX.2-klein-9B's is top-level.
    const strix::json::Value tecfg = strix::tools::read_config_json(src + "/text_encoder/config.json");
    const strix::json::Value *tc = tecfg.find("text_config");
    STRIX_CHECK(tc == nullptr || tc->is_object(), "convert_flux2: text_encoder/config.json text_config is not an object");
    const strix::json::Value &t = tc ? *tc : tecfg;
    c.txt_layers = jint(t, "num_hidden_layers", "text_encoder/config");
    c.txt_hidden = jint(t, "hidden_size", "text_encoder/config");
    c.txt_heads = jint(t, "num_attention_heads", "text_encoder/config");
    c.txt_kv_heads = jint(t, "num_key_value_heads", "text_encoder/config");
    c.txt_head_dim = jint(t, "head_dim", "text_encoder/config");
    c.txt_vocab = jint(t, "vocab_size", "text_encoder/config");
    c.txt_mlp = jint(t, "intermediate_size", "text_encoder/config");
    c.txt_rope_theta = jdouble(t, "rope_theta", "text_encoder/config");
    c.txt_rms_eps = jdouble(t, "rms_norm_eps", "text_encoder/config");

    // VAE (vae/config.json - AutoencoderKLFlux2). This config carries NO latents_mean/std and no
    // scale_factor_* keys; they are parsed only if a release adds them (then they ride in meta).
    const strix::json::Value vae = strix::tools::read_config_json(src + "/vae/config.json");
    c.vae_z_dim = jint(vae, "latent_channels", "vae/config");
    c.vae_in_ch = jint(vae, "in_channels", "vae/config");
    c.vae_out_ch = jint(vae, "out_channels", "vae/config");
    c.vae_sample_size = jint(vae, "sample_size", "vae/config");
    c.vae_patch_size = jint_array(vae, "patch_size", "vae/config");
    STRIX_CHECK(c.vae_patch_size.size() == 2, "convert_flux2: vae/config patch_size must be [h, w]");
    c.vae_force_upcast = jbool(vae, "force_upcast", "vae/config");
    const strix::json::Value *lm = vae.find("latents_mean"), *ls = vae.find("latents_std");
    if (lm != nullptr || ls != nullptr) {
        STRIX_CHECK(lm != nullptr && ls != nullptr, "convert_flux2: vae/config has only one of latents_mean/std");
        c.latents_mean = jdouble_array(vae, "latents_mean", "vae/config");
        c.latents_std = jdouble_array(vae, "latents_std", "vae/config");
        STRIX_CHECK(c.latents_mean.size() == (size_t)c.vae_z_dim && c.latents_std.size() == (size_t)c.vae_z_dim,
                    "convert_flux2: vae latents_mean/std length != latent_channels ", c.vae_z_dim);
        c.have_latents_stats = true;
    }
    const strix::json::Value *ss = vae.find("scale_factor_spatial"), *st = vae.find("scale_factor_temporal");
    if (ss != nullptr) c.vae_scale_spatial = ss->as_int("vae/config.scale_factor_spatial");
    if (st != nullptr) c.vae_scale_temporal = st->as_int("vae/config.scale_factor_temporal");

    return c;
}

}  // namespace

int main(int argc, char **argv) {
    return strix::tools::run_convert_main("convert_flux2", argc, argv, [](strix::ConvertOptions &o) {
        strix::convert_flux2(o, parse_configs(o.src_dir));
    });
}
