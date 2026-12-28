#pragma once

// Zero-dependency FP64 full-rank K x K second-moment eigensolver for Activation PCA basis construction + SPCA v3 cache.
// Given sampled hidden states U [N, K] (BF16), accumulates uncentered unit-normalized second moments
//   M_x = (1 / N) * sum_t (x_t * x_t^T) / ||x_t||_2^2
// in FP64 (no 1024-sample dual-Gram rank ceiling) and returns orthonormal rows E [R, K] (BF16) spanning the top R
// principal directions, used by Two-Stage draft/LM heads (kernels/draft2s).

#include <cstdint>
#include <string>
#include <vector>

namespace faf {

enum class ActPcaTemplate {
    Qwen38,
    Qwen4,
    Mistral5,
};

// Computes top-R orthonormal principal components E [R, K] (BF16) from u_bf16 [N, K] via full-rank K x K FP64 M_x.
std::vector<uint16_t> compute_act_pca_basis_bf16(const uint16_t *u_bf16, int64_t N, int64_t K, int64_t R);

// Atomic SPCA v3 cache persistence keyed by weights fingerprint, rank R, and hidden dimension K.
// has_valid_act_pca_cache validates header, fingerprint, R, and payload size without loading the matrix.
bool has_valid_act_pca_cache(const std::string &path, const std::string &fingerprint, int64_t R);
bool load_act_pca_cache(const std::string &path, const std::string &fingerprint, int64_t R, int64_t K,
                        std::vector<uint16_t> &out_bf16);
bool save_act_pca_cache(const std::string &path, const std::string &fingerprint, int64_t R, int64_t K,
                        const std::vector<uint16_t> &e_bf16);

// Portable content-based SPCA v3 fingerprint (model_id + .faf header index hash + file size + cal_tag).
// Deliberately excludes weights_path, mtime, and runtime flags so pre-calibrated sidecars shipped in
// <weights_dir>/calibration/ hit reliably across machines and downloads.
std::string compute_act_pca_fingerprint(const std::string &weights_path, const std::string &model_id,
                                        const std::string &cal_tag);

// Calibration sidecar directory layout helpers (<weights_dir>/calibration/<filename>, with optional fallback dir).
std::string calibration_primary_path(const std::string &weights_path, const std::string &filename);
std::string calibration_fallback_path(const std::string &weights_path, const std::string &filename,
                                      const std::string &fallback_dir);

// Creates parent directory if needed and verifies real write+unlink permission via O_CREAT|O_EXCL probe.
bool probe_calibration_file_writable(const std::string &path, std::string &err_out);

// Selects a writable destination for a calibration cache miss (primary first, then fallback if non-empty).
// Throws with exact checked paths, OS errors, and remediation steps when neither location is writable.
std::string select_writable_calibration_path(const std::string &primary_path, const std::string &fallback_path,
                                             const char *label);

// Standalone embedded multi-domain calibration documents formatted with the target model's native chat template.
std::vector<std::string> default_act_pca_calibration_docs(ActPcaTemplate tmpl = ActPcaTemplate::Qwen38);

// Concatenated calibration text (kept for callers/tests expecting a single string).
std::string default_act_pca_calibration_text(ActPcaTemplate tmpl = ActPcaTemplate::Qwen38);

}  // namespace faf
