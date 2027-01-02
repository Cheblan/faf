#include "runtime/kv_page_pool.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/log.hpp"
#include "kernels/copy_pieces.hpp"

#include <algorithm>
#include <cstring>

namespace faf::runtime {

namespace {

constexpr size_t kPageAlign = 256;
// A workgroup moves one piece of at most kMaxPiece bytes. The smallest usual one is a page's row of block keys, 1 KiB:
// the piece list has room for a window full of those.
constexpr size_t kMaxPiece = 16 << 10, kSmallPiece = 1 << 10;

size_t align_up(size_t v, size_t a = kPageAlign) { return (v + a - 1) / a * a; }

size_t act_elem_bytes(kernels::Act act) {
    FAF_CHECK(act == kernels::Act::BF16 || act == kernels::Act::F32, "KvPagePool: unsupported activation dtype ",
                (int)act);
    return act == kernels::Act::F32 ? 4 : 2;
}

struct PoolLayout {
    std::vector<size_t> attn_kv_off;
    std::vector<size_t> attn_k_off;
    std::vector<size_t> attn_v_off;
    std::vector<size_t> attn_bk_off;
    size_t mtp_k_off = 0;
    size_t mtp_v_off = 0;
    size_t mtp_bk_off = 0;
    size_t page_bytes = 0;
};

PoolLayout compute_layout(const KvPoolSpec &spec) {
    FAF_CHECK(spec.n_attn_layers >= 1, "KvPagePool: n_attn_layers = ", spec.n_attn_layers, ", expected >= 1");
    FAF_CHECK(spec.W >= 1 && spec.W % kernels::kKv8Block == 0, "KvPagePool: W = ", spec.W,
                ", expected a positive multiple of ", kernels::kKv8Block);
    if (spec.has_qsa) {
        FAF_CHECK(spec.qsa_d >= 8 && spec.qsa_d % 8 == 0, "KvPagePool: qsa_d = ", spec.qsa_d,
                    ", expected a multiple of 8");
        FAF_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
                    ", expected >= 1");
    }
    if (spec.has_mtp) {
        FAF_CHECK(spec.mtp_W >= 1 && spec.mtp_W % kernels::kKv8Block == 0, "KvPagePool: mtp_W = ", spec.mtp_W,
                    ", expected a positive multiple of ", kernels::kKv8Block);
        if (spec.mtp_has_qsa) {
            FAF_CHECK(spec.mtp_qsa_d >= 8 && spec.mtp_qsa_d % 8 == 0, "KvPagePool: mtp_qsa_d = ", spec.mtp_qsa_d,
                        ", expected a multiple of 8");
            FAF_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
                        ", expected >= 1");
        }
    }

    const size_t e = act_elem_bytes(spec.act);
    PoolLayout L;
    size_t cur = 0;

    FAF_CHECK(!(spec.kv_q8 && spec.kv_bf16z), "KvPagePool: kv_q8 and kv_bf16z are mutually exclusive");
    if (spec.kv_bf16z) {
        FAF_CHECK(spec.act == kernels::Act::BF16, "KvPagePool: bf16z requires BF16 activations");
        FAF_CHECK(spec.W >= 32 && spec.W <= 1024 && (spec.W % 32) == 0, "KvPagePool: bf16z W=", spec.W,
                  ", expected multiple of 32 in [32, 1024]");
        FAF_CHECK(spec.bf16z_e_base <= 255u, "KvPagePool: bf16z_e_base=", spec.bf16z_e_base, " > 255");
    }
    if (spec.kv_q8) {
        L.attn_kv_off.resize((size_t)spec.n_attn_layers);
        const size_t kv8_sz = kernels::kv8_bytes(kKvPageSize, spec.W);
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_kv_off[(size_t)i] = cur;
            cur += kv8_sz;
        }
    } else if (spec.kv_bf16z) {
        L.attn_k_off.resize((size_t)spec.n_attn_layers);
        L.attn_v_off.resize((size_t)spec.n_attn_layers);
        const size_t kvz_sz = kernels::bf16z_plane_bytes(spec.W);
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_k_off[(size_t)i] = cur;
            cur += kvz_sz;
            cur = align_up(cur);
            L.attn_v_off[(size_t)i] = cur;
            cur += kvz_sz;
        }
    } else {
        L.attn_k_off.resize((size_t)spec.n_attn_layers);
        L.attn_v_off.resize((size_t)spec.n_attn_layers);
        const size_t kv_sz = (size_t)kKvPageSize * (size_t)spec.W * e;
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_k_off[(size_t)i] = cur;
            cur += kv_sz;
            cur = align_up(cur);
            L.attn_v_off[(size_t)i] = cur;
            cur += kv_sz;
        }
    }

    if (spec.has_qsa) {
        L.attn_bk_off.resize((size_t)spec.n_attn_layers);
        const size_t bk_sz = (size_t)spec.qsa_keys_per_page * (size_t)spec.qsa_d * e;
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_bk_off[(size_t)i] = cur;
            cur += bk_sz;
        }
    }

    if (spec.has_mtp) {
        const bool use_mtp_bf16z = spec.kv_bf16z && spec.mtp_bf16z;
        const size_t mtp_kv_sz = use_mtp_bf16z ? kernels::bf16z_plane_bytes(spec.mtp_W)
                                               : (size_t)kKvPageSize * (size_t)spec.mtp_W * e;
        if (use_mtp_bf16z) {
            FAF_CHECK(spec.mtp_W == spec.W, "KvPagePool: bf16z requires mtp_W == W (", spec.mtp_W, " vs ", spec.W, ")");
        }
        cur = align_up(cur);
        L.mtp_k_off = cur;
        cur += mtp_kv_sz;
        cur = align_up(cur);
        L.mtp_v_off = cur;
        cur += mtp_kv_sz;
        if (spec.mtp_has_qsa) {
            const size_t mtp_bk_sz = (size_t)spec.qsa_keys_per_page * (size_t)spec.mtp_qsa_d * e;
            cur = align_up(cur);
            L.mtp_bk_off = cur;
            cur += mtp_bk_sz;
        }
    }

    L.page_bytes = align_up(cur);
    return L;
}

}  // namespace

size_t KvPagePool::bytes_per_page(const KvPoolSpec &spec) { return compute_layout(spec).page_bytes; }

KvPagePool::KvPagePool(const KvPoolSpec &spec, int64_t pool_capacity_tokens, bool precommit, size_t staging_bytes)
    : spec_(spec) {
    FAF_CHECK(pool_capacity_tokens >= kKvPageSize, "KvPagePool: pool_capacity_tokens = ", pool_capacity_tokens,
                ", expected >= ", kKvPageSize);
    PoolLayout L = compute_layout(spec_);
    attn_kv_off_ = std::move(L.attn_kv_off);
    attn_k_off_ = std::move(L.attn_k_off);
    attn_v_off_ = std::move(L.attn_v_off);
    attn_bk_off_ = std::move(L.attn_bk_off);
    mtp_k_off_ = L.mtp_k_off;
    mtp_v_off_ = L.mtp_v_off;
    mtp_bk_off_ = L.mtp_bk_off;
    page_bytes_ = L.page_bytes;

    total_pages_ = (pool_capacity_tokens + kKvPageSize - 1) / kKvPageSize;
    FAF_CHECK(total_pages_ <= INT32_MAX / kKvPageSize, "KvPagePool: total_pages ", total_pages_,
              " - the attention kernels pack page id * ", kKvPageSize, " + row into an int32");

    const size_t bytes = (size_t)total_pages_ * page_bytes_;
    slab_ = DeviceBuffer<uint8_t>(bytes, "kv_page_pool");
    if ((precommit || spec_.kv_bf16z) && bytes > 0) {
        // bf16z headers MUST start zeroed even when precommit == false so first do_init never frees random raw_slots.
        FAF_HIP_CHECK(hipMemset(slab_.get(), 0, bytes), "KvPagePool: precommit/zero bf16z slab");
    }
    if (spec_.kv_bf16z) {
        // Reserve a small raw-BF16 overflow slab (~1/64 of logical planes, floor 16) so even rare
        // escape-heavy or adversarial pages remain 100.000% 0-ULP lossless.
        const int64_t total_planes = total_pages_ * ((int64_t)spec_.n_attn_layers * 2 + (spec_.has_mtp && spec_.mtp_bf16z ? 2 : 0));
        const int32_t max_slots = static_cast<int32_t>(std::max<int64_t>(16, (total_planes + 63) / 64));
        const size_t raw_elems = static_cast<size_t>(max_slots) * static_cast<size_t>(kKvPageSize * spec_.W);
        bf16z_raw_slab_ = DeviceBuffer<uint16_t>(raw_elems, "bf16z raw overflow");
        bf16z_next_slot_ = DeviceBuffer<uint32_t>(1, "bf16z overflow counter");
        bf16z_err_flag_ = DeviceBuffer<uint32_t>(1, "bf16z overflow err");
        bf16z_slot_state_ = DeviceBuffer<uint32_t>(static_cast<size_t>(max_slots), "bf16z overflow slot_state");
        FAF_HIP_CHECK(hipMemset(bf16z_next_slot_.get(), 0, sizeof(uint32_t)), "KvPagePool: zero bf16z counter");
        FAF_HIP_CHECK(hipMemset(bf16z_err_flag_.get(), 0, sizeof(uint32_t)), "KvPagePool: zero bf16z err");
        FAF_HIP_CHECK(hipMemset(bf16z_slot_state_.get(), 0, static_cast<size_t>(max_slots) * sizeof(uint32_t)),
                      "KvPagePool: zero bf16z slot_state");
        bf16z_ovf_ = {bf16z_raw_slab_.get(), bf16z_next_slot_.get(), bf16z_err_flag_.get(),
                      bf16z_slot_state_.get(), max_slots, spec_.W};
        for (Staging *s : {&export_, &import_}) {
            s->bf16z_bt = DeviceBuffer<int32_t>(static_cast<size_t>(total_pages_), "bf16z copy bt");
            s->bf16z_slots = DeviceBuffer<int32_t>(static_cast<size_t>(total_pages_), "bf16z raw slots");
            s->bf16z_bt_host = PinnedHostBuffer(static_cast<size_t>(total_pages_) * sizeof(int32_t),
                                                 "bf16z copy bt host");
            s->bf16z_err_host = PinnedHostBuffer(sizeof(uint32_t), "bf16z err host");
        }
    }
    // Allocated (and precommitted) here, so that no save or restore can run out of memory halfway.
    if (staging_bytes > 0) {
        FAF_CHECK(staging_bytes % kSmallPiece == 0, "KvPagePool: ", staging_bytes,
                    " bytes of staging, expected a multiple of ", kSmallPiece);
        const size_t list_bytes = staging_bytes / kSmallPiece * sizeof(kernels::CopyPiece);
        try {
            for (Staging *s : {&export_, &import_}) {
                s->pieces = PinnedHostBuffer(list_bytes, "kv copy pieces");
                DeviceBuffer<uint8_t> window(staging_bytes, "kv copy staging");
                if (precommit)
                    FAF_HIP_CHECK(hipMemset(window.get(), 0, staging_bytes), "KvPagePool: precommit staging");
                s->window = std::move(window);
            }
        } catch (const std::exception &e) {
            slog(LogLevel::Warning, "kv pool: no staging for the prompt cache's copies, they go piece by piece: %s",
                 e.what());
        }
    }

    refcount_.assign((size_t)total_pages_, 0);
    lru_prev_.assign((size_t)total_pages_, -1);
    lru_next_.assign((size_t)total_pages_, -1);
    in_lru_.assign((size_t)total_pages_, 0);
    chain_hash_.assign((size_t)total_pages_, 0);
    parent_hash_.assign((size_t)total_pages_, 0);
    page_index_.assign((size_t)total_pages_, -1);
    page_tokens_.resize((size_t)total_pages_);
    for (int64_t i = 0; i < total_pages_; ++i) {
        lru_push_back_locked((int32_t)i);
    }
}

void KvPagePool::lru_push_back_locked(int32_t pid) {
    if (in_lru_[(size_t)pid]) return;
    lru_prev_[(size_t)pid] = lru_tail_;
    lru_next_[(size_t)pid] = -1;
    if (lru_tail_ >= 0) lru_next_[(size_t)lru_tail_] = pid;
    else lru_head_ = pid;
    lru_tail_ = pid;
    in_lru_[(size_t)pid] = 1;
    ++lru_size_;
}

void KvPagePool::lru_push_front_locked(int32_t pid) {
    if (in_lru_[(size_t)pid]) return;
    lru_prev_[(size_t)pid] = -1;
    lru_next_[(size_t)pid] = lru_head_;
    if (lru_head_ >= 0) lru_prev_[(size_t)lru_head_] = pid;
    else lru_tail_ = pid;
    lru_head_ = pid;
    in_lru_[(size_t)pid] = 1;
    ++lru_size_;
}

void KvPagePool::lru_remove_locked(int32_t pid) {
    if (!in_lru_[(size_t)pid]) return;
    const int32_t p = lru_prev_[(size_t)pid];
    const int32_t n = lru_next_[(size_t)pid];
    if (p >= 0) lru_next_[(size_t)p] = n;
    else lru_head_ = n;
    if (n >= 0) lru_prev_[(size_t)n] = p;
    else lru_tail_ = p;
    lru_prev_[(size_t)pid] = -1;
    lru_next_[(size_t)pid] = -1;
    in_lru_[(size_t)pid] = 0;
    --lru_size_;
}

int32_t KvPagePool::lru_pop_front_locked() {
    const int32_t pid = lru_head_;
    FAF_CHECK(pid >= 0, "KvPagePool::lru_pop_front_locked: empty");
    lru_remove_locked(pid);
    return pid;
}

void KvPagePool::invalidate_page_locked(int32_t pid) {
    const uint64_t h = chain_hash_[(size_t)pid];
    if (h != 0) {
        auto it = prefix_map_.find(h);
        if (it != prefix_map_.end()) {
            auto &v = it->second;
            v.erase(std::remove(v.begin(), v.end(), pid), v.end());
            if (v.empty()) prefix_map_.erase(it);
        }
        chain_hash_[(size_t)pid] = 0;
        parent_hash_[(size_t)pid] = 0;
        page_index_[(size_t)pid] = -1;
        page_tokens_[(size_t)pid].clear();
    }
}

int32_t KvPagePool::find_page_locked(uint64_t h, int32_t page_idx, const int32_t *tokens) const {
    auto it = prefix_map_.find(h);
    if (it == prefix_map_.end()) return -1;
    for (int32_t pid : it->second) {
        if (page_index_[(size_t)pid] != page_idx) continue;
        const auto &pt = page_tokens_[(size_t)pid];
        if (pt.size() == (size_t)kKvPageSize &&
            std::memcmp(pt.data(), tokens, (size_t)kKvPageSize * sizeof(int32_t)) == 0) {
            return pid;
        }
    }
    return -1;
}

int64_t KvPagePool::free_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_size_;
}

int64_t KvPagePool::cached_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (int32_t pid = lru_head_; pid >= 0; pid = lru_next_[(size_t)pid]) {
        if (chain_hash_[(size_t)pid] != 0) ++n;
    }
    return n;
}

bool KvPagePool::ensure_pages(std::vector<int32_t> &block_table, int64_t tokens) {
    if (tokens <= 0) return true;
    const int64_t need = (tokens + kKvPageSize - 1) / kKvPageSize;
    if ((int64_t)block_table.size() >= need) return true;
    const int64_t add = need - (int64_t)block_table.size();

    std::lock_guard<std::mutex> lk(mu_);
    if (lru_size_ < add) return false;
    block_table.reserve((size_t)need);
    for (int64_t i = 0; i < add; ++i) {
        const int32_t pid = lru_pop_front_locked();
        FAF_CHECK(refcount_[(size_t)pid] == 0, "KvPagePool::ensure_pages: free page ", pid, " has refcount ",
                    refcount_[(size_t)pid]);
        invalidate_page_locked(pid);
        refcount_[(size_t)pid] = 1;
        block_table.push_back(pid);
    }
    return true;
}

void KvPagePool::truncate_pages(std::vector<int32_t> &block_table, int64_t keep_tokens) {
    const int64_t keep = keep_tokens <= 0 ? 0 : (keep_tokens + kKvPageSize - 1) / kKvPageSize;
    if ((int64_t)block_table.size() <= keep) return;

    std::lock_guard<std::mutex> lk(mu_);
    while ((int64_t)block_table.size() > keep) {
        const int32_t pid = block_table.back();
        block_table.pop_back();
        FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::truncate_pages: invalid pid ", pid);
        FAF_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::truncate_pages: pid ", pid, " already has refcount 0");
        if (--refcount_[(size_t)pid] == 0) {
            if (spec_.kv_bf16z && chain_hash_[(size_t)pid] == 0) lru_push_front_locked(pid);
            else lru_push_back_locked(pid);
        }
    }
}

void KvPagePool::retain_page(int32_t pid) {
    std::lock_guard<std::mutex> lk(mu_);
    FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::retain_page: invalid pid ", pid);
    FAF_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::retain_page: cannot retain free pid ", pid);
    ++refcount_[(size_t)pid];
}

void KvPagePool::release_page(int32_t pid) {
    std::lock_guard<std::mutex> lk(mu_);
    FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::release_page: invalid pid ", pid);
    FAF_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::release_page: pid ", pid, " already has refcount 0");
    if (--refcount_[(size_t)pid] == 0) {
        if (spec_.kv_bf16z && chain_hash_[(size_t)pid] == 0) lru_push_front_locked(pid);
        else lru_push_back_locked(pid);
    }
}

int32_t KvPagePool::refcount(int32_t pid) const {
    std::lock_guard<std::mutex> lk(mu_);
    FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::refcount: invalid pid ", pid);
    return refcount_[(size_t)pid];
}

int64_t KvPagePool::count_private_pages(const std::vector<int32_t> &block_table) const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (int32_t pid : block_table) {
        if (pid >= 0 && pid < total_pages_ && refcount_[(size_t)pid] == 1) ++n;
    }
    return n;
}

uint64_t KvPagePool::hash_page(uint64_t prev_hash, const int32_t *tokens) {
    uint64_t h = prev_hash != 0 ? prev_hash : 0x9e3779b97f4a7c15ULL;
    for (int64_t i = 0; i < kKvPageSize; ++i) {
        uint64_t x = (uint64_t)(uint32_t)tokens[i] + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        h ^= x + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
    }
    return h == 0 ? 1 : h;
}

uint64_t KvPagePool::publish_pages(const std::vector<int32_t> &block_table, const int32_t *tokens,
                                   int64_t n_complete_pages) {
    if (n_complete_pages <= 0) return 0;
    FAF_CHECK((int64_t)block_table.size() >= n_complete_pages, "KvPagePool::publish_pages: block_table size ",
                block_table.size(), " < ", n_complete_pages);
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t h = 0;
    for (int64_t k = 0; k < n_complete_pages; ++k) {
        const int32_t *ptok = tokens + k * kKvPageSize;
        const int32_t pid = block_table[(size_t)k];
        // Each aligned prefill chunk republishes earlier pages. Reuse the result only for identical hash inputs.
        const auto &saved = page_tokens_[(size_t)pid];
        if (chain_hash_[(size_t)pid] != 0 && page_index_[(size_t)pid] == (int32_t)k &&
            parent_hash_[(size_t)pid] == h && saved.size() == (size_t)kKvPageSize &&
            std::memcmp(saved.data(), ptok, (size_t)kKvPageSize * sizeof(int32_t)) == 0) {
            h = chain_hash_[(size_t)pid];
            continue;
        }
        const uint64_t parent = h;
        h = hash_page(parent, ptok);
        if (chain_hash_[(size_t)pid] == h && page_index_[(size_t)pid] == (int32_t)k) continue;
        if (find_page_locked(h, (int32_t)k, ptok) >= 0) continue;
        invalidate_page_locked(pid);
        chain_hash_[(size_t)pid] = h;
        parent_hash_[(size_t)pid] = parent;
        page_index_[(size_t)pid] = (int32_t)k;
        page_tokens_[(size_t)pid].assign(ptok, ptok + kKvPageSize);
        prefix_map_[h].push_back(pid);
    }
    return h;
}

void KvPagePool::probe_prefix(const int32_t *tokens, int64_t n_tokens,
                              std::vector<uint64_t> &out_chain_hashes) const {
    out_chain_hashes.clear();
    const int64_t n_pages = n_tokens / kKvPageSize;
    if (n_pages <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t h = 0;
    for (int64_t k = 0; k < n_pages; ++k) {
        const int32_t *ptok = tokens + k * kKvPageSize;
        h = hash_page(h, ptok);
        if (find_page_locked(h, (int32_t)k, ptok) < 0) break;
        out_chain_hashes.push_back(h);
    }
}

bool KvPagePool::acquire_shared_prefix(const int32_t *tokens, int64_t n_pages, std::vector<int32_t> &out_pids) {
    out_pids.clear();
    if (n_pages <= 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    out_pids.reserve((size_t)n_pages);
    uint64_t h = 0;
    for (int64_t k = 0; k < n_pages; ++k) {
        const int32_t *ptok = tokens + k * kKvPageSize;
        h = hash_page(h, ptok);
        const int32_t pid = find_page_locked(h, (int32_t)k, ptok);
        if (pid < 0) {
            for (int32_t p : out_pids) {
                if (--refcount_[(size_t)p] == 0) lru_push_back_locked(p);
            }
            out_pids.clear();
            return false;
        }
        if (refcount_[(size_t)pid] == 0) lru_remove_locked(pid);
        ++refcount_[(size_t)pid];
        out_pids.push_back(pid);
    }
    return true;
}

bool KvPagePool::ensure_private_page(std::vector<int32_t> &block_table, size_t page_idx, hipStream_t stream,
                                     bool *replaced) {
    if (replaced) *replaced = false;
    FAF_CHECK(page_idx < block_table.size(), "KvPagePool::ensure_private_page: page_idx ", page_idx,
                " >= size ", block_table.size());
    int32_t old_pid = -1;
    int32_t new_pid = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        old_pid = block_table[page_idx];
        if (refcount_[(size_t)old_pid] == 1) {
            // The caller is about to overwrite positions inside this page; unindex it so no future
            // prefix lookup can match stale tokens on mutated KV data.
            invalidate_page_locked(old_pid);
            return true;
        }
        if (lru_size_ == 0) return false;
        new_pid = lru_pop_front_locked();
        invalidate_page_locked(new_pid);
        refcount_[(size_t)new_pid] = 1;
        block_table[page_idx] = new_pid;
    }
    std::vector<uint32_t> bf16z_offs;
    if (spec_.kv_bf16z) {
        bf16z_offs.reserve(attn_k_off_.size() + attn_v_off_.size() + (spec_.has_mtp && spec_.mtp_bf16z ? 2u : 0u));
        for (size_t off : attn_k_off_) bf16z_offs.push_back(static_cast<uint32_t>(off));
        for (size_t off : attn_v_off_) bf16z_offs.push_back(static_cast<uint32_t>(off));
        if (spec_.has_mtp && spec_.mtp_bf16z) {
            bf16z_offs.push_back(static_cast<uint32_t>(mtp_k_off_));
            bf16z_offs.push_back(static_cast<uint32_t>(mtp_v_off_));
        }
        // NEW HIGH-1 fix: free any raw_slots previously owned by `new_pid` BEFORE D2D overwrite clobbers its headers!
        kernels::bf16z_release_page_planes(slab_.get() + (size_t)new_pid * page_bytes_, bf16z_offs.data(),
                                           static_cast<int>(bf16z_offs.size()), bf16z_ovf_, stream);
    }
    FAF_HIP_CHECK(hipMemcpyAsync(slab_.get() + (size_t)new_pid * page_bytes_,
                                   slab_.get() + (size_t)old_pid * page_bytes_, page_bytes_,
                                   hipMemcpyDeviceToDevice, stream),
                    "KvPagePool::ensure_private_page: D2D copy");
    if (spec_.kv_bf16z) {
        uint8_t *new_page = slab_.get() + (size_t)new_pid * page_bytes_;
        for (size_t i = 0; i < bf16z_offs.size(); i += kernels::kMaxBf16zCowPlanes) {
            const int cnt = static_cast<int>(std::min<size_t>(kernels::kMaxBf16zCowPlanes, bf16z_offs.size() - i));
            kernels::bf16z_cow_fixup_page(new_page, bf16z_offs.data() + i, cnt, spec_.W, bf16z_ovf_, stream);
        }
        uint32_t err = 0u;
        FAF_HIP_CHECK(hipMemcpyAsync(&err, bf16z_err_flag_.get(), sizeof(uint32_t), hipMemcpyDeviceToHost, stream),
                      "KvPagePool::ensure_private_page: bf16z err d2h");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::ensure_private_page: sync");
        if (err != 0u) {
            // Reclaim any raw_slots allocated on planes 0..k-1 before rolling back new_pid, and clear sticky err_flag.
            kernels::bf16z_release_page_planes(new_page, bf16z_offs.data(),
                                               static_cast<int>(bf16z_offs.size()), bf16z_ovf_, stream);
            FAF_HIP_CHECK(hipMemsetAsync(bf16z_err_flag_.get(), 0, sizeof(uint32_t), stream),
                          "KvPagePool::ensure_private_page: clear bf16z err");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::ensure_private_page: rollback sync");
            {
                std::lock_guard<std::mutex> lk(mu_);
                block_table[page_idx] = old_pid;
            }
            release_page(new_pid);
            FAF_FAIL("KvPagePool::ensure_private_page: bf16z raw overflow slab exhausted during CoW fixup");
        }
    } else {
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::ensure_private_page: sync");
    }
    release_page(old_pid);
    if (replaced) *replaced = true;
    return true;
}

void KvPagePool::sync_block_table(const std::vector<int32_t> &host, DeviceBuffer<int32_t> &dev, size_t &synced_pages,
                                  hipStream_t stream) {
    if (synced_pages >= host.size()) {
        synced_pages = host.size();
        return;
    }
    FAF_CHECK(dev.size() >= host.size(), "KvPagePool::sync_block_table: device table has ", dev.size(),
                " entries, need ", host.size());
    const size_t n = host.size() - synced_pages;
    FAF_HIP_CHECK(hipMemcpyAsync(dev.get() + synced_pages, host.data() + synced_pages, n * sizeof(int32_t),
                                   hipMemcpyHostToDevice, stream),
                    "KvPagePool::sync_block_table");
    synced_pages = host.size();
}

namespace {
void copy_chunk(uint8_t *host, uint8_t *dev, size_t bytes, bool to_host, hipStream_t stream, const char *what) {
    if (!bytes) return;
    if (to_host) {
        FAF_HIP_CHECK(hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost, stream), "KvPagePool export: ", what);
    } else {
        FAF_HIP_CHECK(hipMemcpyAsync(dev, host, bytes, hipMemcpyHostToDevice, stream), "KvPagePool import: ", what);
    }
}
}  // namespace

void KvPagePool::copy_spans(const std::vector<Span> &spans, uint8_t *&cur, bool to_host, hipStream_t stream) const {
    Staging &st = to_host ? export_ : import_;
    if (spans.size() < 2 || st.window.size() == 0) {
        for (const Span &s : spans) {
            copy_chunk(cur, s.dev, s.bytes, to_host, stream, s.what);
            cur += s.bytes;
        }
        return;
    }
    std::lock_guard<std::mutex> lock(st.mu);
    auto *const pieces = static_cast<kernels::CopyPiece *>(st.pieces.get());
    const int64_t max_pieces = (int64_t)(st.pieces.size() / sizeof(kernels::CopyPiece));
    int64_t n = 0;
    size_t used = 0;  // of the window
    const auto flush = [&] {
        if (to_host) kernels::copy_pieces(pieces, n, st.window.get(), true, stream);
        copy_chunk(cur, st.window.get(), used, to_host, stream, spans.front().what);
        if (!to_host) kernels::copy_pieces(pieces, n, st.window.get(), false, stream);
        // The launch reads the pinned list when it runs: the next window's pieces may replace it only after that.
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool: ", spans.front().what);
        cur += used;
        n = 0, used = 0;
    };
    try {
        for (Span s : spans) {
            FAF_CHECK(((uintptr_t)s.dev | s.bytes) % 16 == 0, "KvPagePool: ", s.what, ": ", s.bytes, " bytes at ",
                        (const void *)s.dev, " are not in units of 16");
            while (s.bytes > 0) {
                if (used == st.window.size() || n == max_pieces) flush();
                const size_t len = std::min({s.bytes, kMaxPiece, st.window.size() - used});
                pieces[n++] = {s.dev, (uint32_t)used, (uint32_t)len};
                s.dev += len, s.bytes -= len, used += len;
            }
        }
        flush();
    } catch (...) {
        (void)hipStreamSynchronize(stream);  // the next call may come on another stream
        throw;
    }
}

void KvPagePool::copy_kv8(const std::vector<int32_t> &bt, int attn_idx, uint8_t *&cur, int64_t n, int64_t from,
                          int64_t W, bool to_host, hipStream_t stream) const {
    constexpr int64_t G = kernels::kKv8Group;
    constexpr int64_t kGroupsPerPage = kKvPageSize / G;  // 8
    const int64_t ga = from / G, gb = n / G;
    if (gb <= ga) return;
    const size_t kc_off = 0;
    const size_t kp_off = (size_t)(kKvPageSize * W);
    const size_t vc_off = kp_off + (size_t)(kGroupsPerPage * W) * 4;
    const size_t vp_off = vc_off + (size_t)(kKvPageSize * W);
    const size_t nb = (size_t)(W / kernels::kKv8Block);
    uint8_t *base = attn_kv_base(attn_idx);
    std::vector<Span> spans;

    auto pass = [&](size_t sec_off, size_t bytes_per_group, const char *what) {
        int64_t g = ga;
        while (g < gb) {
            const int64_t p = g / kGroupsPerPage, gp = g % kGroupsPerPage;
            const int64_t cnt = std::min(gb - g, kGroupsPerPage - gp);
            FAF_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_kv8: page ", p, " out of bounds (",
                        bt.size(), ")");
            uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + sec_off + (size_t)gp * bytes_per_group;
            spans.push_back({dev, (size_t)cnt * bytes_per_group, what});
            g += cnt;
        }
    };
    pass(kc_off, (size_t)(G * W), "8-bit K codes");
    pass(kp_off, (size_t)W * 4, "8-bit K params");
    pass(vc_off, (size_t)(G * W), "8-bit V codes");
    pass(vp_off, (size_t)G * nb * 4, "8-bit V params");
    copy_spans(spans, cur, to_host, stream);
}

void KvPagePool::copy_plain_kv(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t n, int64_t from,
                               size_t row_bytes, bool to_host, hipStream_t stream, const char *what) const {
    std::vector<Span> spans;
    int64_t r = from;
    while (r < n) {
        const int64_t p = r >> kKvPageShift, rp = r & kKvPageMask;
        const int64_t cnt = std::min(n - r, kKvPageSize - rp);
        FAF_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_plain_kv: page ", p, " out of bounds (",
                    bt.size(), ")");
        uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + (size_t)rp * row_bytes;
        spans.push_back({dev, (size_t)cnt * row_bytes, what});
        r += cnt;
    }
    copy_spans(spans, cur, to_host, stream);
}

void KvPagePool::clear_bf16z_err_flag(hipStream_t stream) const {
    if (!spec_.kv_bf16z) return;
    FAF_HIP_CHECK(hipMemsetAsync(bf16z_err_flag_.get(), 0, sizeof(uint32_t), stream),
                  "KvPagePool::clear_bf16z_err_flag");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::clear_bf16z_err_flag sync");
}

void KvPagePool::check_bf16z_overflow(const char *what, hipStream_t stream, bool clear_on_err) const {
    if (!spec_.kv_bf16z) return;
    uint32_t err = 0u;
    FAF_HIP_CHECK(hipMemcpyAsync(&err, bf16z_err_flag_.get(), sizeof(uint32_t), hipMemcpyDeviceToHost, stream),
                  what, ": bf16z err d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), what, ": bf16z err sync");
    if (err != 0u) {
        if (clear_on_err) clear_bf16z_err_flag(stream);
        FAF_FAIL(what, ": bf16z raw overflow slab exhausted (max_slots=", bf16z_ovf_.max_slots, ")");
    }
}

void KvPagePool::reset_bf16z_overflow(hipStream_t stream) {
    if (!spec_.kv_bf16z) return;
    // NEW CRITICAL-1 fix: clear all prefix-cache index metadata BEFORE zeroing slab_, so no later request can
    // hit a published prefix and attend over wiped all-zero pages.
    {
        std::lock_guard<std::mutex> lk(mu_);
        prefix_map_.clear();
        std::fill(chain_hash_.begin(), chain_hash_.end(), 0u);
        std::fill(parent_hash_.begin(), parent_hash_.end(), 0u);
        std::fill(page_index_.begin(), page_index_.end(), -1);
        for (auto &tv : page_tokens_) tv.clear();
    }
    // Zero slab headers/data too so no freed page retains a stale (flags=1, raw_slot>=0) that would
    // double-free an active overflow slot on its next re-initialization.
    FAF_HIP_CHECK(hipMemsetAsync(slab_.get(), 0, slab_.size(), stream), "KvPagePool::reset_bf16z_overflow: slab");
    FAF_HIP_CHECK(hipMemsetAsync(bf16z_next_slot_.get(), 0, sizeof(uint32_t), stream),
                  "KvPagePool::reset_bf16z_overflow: next_slot");
    FAF_HIP_CHECK(hipMemsetAsync(bf16z_err_flag_.get(), 0, sizeof(uint32_t), stream),
                  "KvPagePool::reset_bf16z_overflow: err_flag");
    FAF_HIP_CHECK(hipMemsetAsync(bf16z_slot_state_.get(), 0, bf16z_slot_state_.size() * sizeof(uint32_t), stream),
                  "KvPagePool::reset_bf16z_overflow: slot_state");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::reset_bf16z_overflow: sync");
}

void KvPagePool::copy_bf16z_kv(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t n, int64_t from,
                               bool to_host, hipStream_t stream, const char *what) const {
    FAF_CHECK(spec_.kv_bf16z, "KvPagePool::copy_bf16z_kv: pool is not bf16z");
    if (n <= from) return;
    const int64_t W = spec_.W;
    const size_t row_bytes = static_cast<size_t>(W) * sizeof(uint16_t);
    const int64_t n_rows = n - from;
    const int64_t n_pages = (n + kKvPageSize - 1) / kKvPageSize;
    FAF_CHECK((int64_t)bt.size() >= n_pages, "KvPagePool::copy_bf16z_kv: block_table too small");
    FAF_CHECK(n_pages <= total_pages_, "KvPagePool::copy_bf16z_kv: n_pages ", n_pages, " > total_pages ", total_pages_);

    Staging &st = to_host ? export_ : import_;
    std::lock_guard<std::mutex> lock(st.mu);
    std::memcpy(st.bf16z_bt_host.get(), bt.data(), static_cast<size_t>(n_pages) * sizeof(int32_t));
    FAF_HIP_CHECK(hipMemcpyAsync(st.bf16z_bt.get(), st.bf16z_bt_host.get(),
                                 static_cast<size_t>(n_pages) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                  "KvPagePool::copy_bf16z_kv bt H2D: ", what);

    DeviceBuffer<uint16_t> fallback_tmp;
    uint8_t *win_ptr = st.window.get();
    int64_t chunk_rows = (st.window.size() >= row_bytes) ? static_cast<int64_t>(st.window.size() / row_bytes) : 0;
    if (chunk_rows == 0) {
        chunk_rows = std::min<int64_t>(n_rows, 1024);
        fallback_tmp = DeviceBuffer<uint16_t>(static_cast<size_t>(chunk_rows * W), "bf16z copy fallback tmp");
        win_ptr = reinterpret_cast<uint8_t *>(fallback_tmp.get());
    }

    try {
        for (int64_t pos = from; pos < n; pos += chunk_rows) {
            const int64_t rows = std::min<int64_t>(chunk_rows, n - pos);
            const size_t bytes = static_cast<size_t>(rows) * row_bytes;
            if (to_host) {
                kernels::bf16z_expand_paged_plane(base, (int64_t)page_bytes_, st.bf16z_bt.get(), W, pos, pos + rows,
                                                  win_ptr, W, bf16z_ovf_, stream);
                FAF_HIP_CHECK(hipMemcpyAsync(cur, win_ptr, bytes, hipMemcpyDeviceToHost, stream),
                              "KvPagePool::copy_bf16z_kv D2H: ", what);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::copy_bf16z_kv sync D2H");
            } else {
                FAF_HIP_CHECK(hipMemcpyAsync(win_ptr, cur, bytes, hipMemcpyHostToDevice, stream),
                              "KvPagePool::copy_bf16z_kv H2D: ", what);
                kernels::bf16z_encode_paged_plane(win_ptr, W, rows, pos, base, (int64_t)page_bytes_,
                                                  st.bf16z_bt.get(), W, spec_.bf16z_e_base, bf16z_ovf_, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::copy_bf16z_kv sync H2D");
            }
            cur += bytes;
        }
        if (!to_host) {
            auto *err_host = static_cast<uint32_t *>(st.bf16z_err_host.get());
            *err_host = 0u;
            FAF_HIP_CHECK(hipMemcpyAsync(err_host, bf16z_err_flag_.get(), sizeof(uint32_t), hipMemcpyDeviceToHost,
                                         stream),
                          "KvPagePool::copy_bf16z_kv err d2h: ", what);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::copy_bf16z_kv err sync: ", what);
            if (*err_host != 0u) {
                clear_bf16z_err_flag(stream);
                FAF_FAIL("KvPagePool::copy_bf16z_kv: bf16z raw overflow slab exhausted during import of ", what);
            }
        }
    } catch (...) {
        (void)hipStreamSynchronize(stream);
        throw;
    }
}

namespace {
inline void bf16z_split_range(int64_t from, int64_t n, int64_t &p_first, int64_t &p_last, int64_t &head_end,
                              int64_t &tail_start) {
    if (n <= from) {
        p_first = p_last = head_end = tail_start = 0;
        return;
    }
    p_first = (from + kKvPageSize - 1) / kKvPageSize;
    p_last = n / kKvPageSize;
    if (p_last <= p_first) {
        // No full page completely inside [from, n) -> all raw head rows.
        p_first = p_last = 0;
        head_end = n;
        tail_start = n;
    } else {
        head_end = p_first * kKvPageSize;
        tail_start = p_last * kKvPageSize;
    }
}
}  // namespace

size_t KvPagePool::bf16z_native_bytes(int64_t W, int64_t n, int64_t from) {
    if (n <= from) return 0;
    int64_t p_first = 0, p_last = 0, head_end = 0, tail_start = 0;
    bf16z_split_range(from, n, p_first, p_last, head_end, tail_start);
    const size_t row_bytes = static_cast<size_t>(W) * sizeof(uint16_t);
    return static_cast<size_t>(head_end - from) * row_bytes +
           static_cast<size_t>(p_last - p_first) * kernels::bf16z_plane_bytes(W) +
           static_cast<size_t>(n - tail_start) * row_bytes;
}

void KvPagePool::bf16z_full_page_range(int64_t from, int64_t n, int64_t &p_first, int64_t &p_last) {
    int64_t head_end = 0, tail_start = 0;
    bf16z_split_range(from, n, p_first, p_last, head_end, tail_start);
}

namespace {
void validate_bf16z_native_page(const uint8_t *pg, int64_t W, const char *what) {
    kernels::Bf16zPageHdr hdr{};
    std::memcpy(&hdr, pg, sizeof(hdr));
    FAF_CHECK(hdr.raw_slot == -1, what, ": verbatim bf16z page has raw_slot=", hdr.raw_slot, " (expected -1)");
    FAF_CHECK(hdr.e_base <= 255u, what, ": invalid e_base=", hdr.e_base);
    FAF_CHECK(hdr.n_esc <= static_cast<uint32_t>(kernels::kBf16zMaxEsc), what, ": invalid n_esc=", hdr.n_esc);
    FAF_CHECK(hdr.flags == 1u, what, ": invalid flags=", hdr.flags, " (expected 1)");
    const uint8_t *re_base = pg + kernels::bf16z_row_esc_offset(W);
    for (int64_t r = 0; r < kernels::kBf16zPageRows; ++r) {
        uint64_t re = 0ull;
        std::memcpy(&re, re_base + static_cast<size_t>(r) * sizeof(uint64_t), sizeof(re));
        if ((re & 1ull) != 0ull) {
            const uint32_t off = static_cast<uint32_t>((re >> 8) & 0xFFFFull);
            const uint32_t cnt = static_cast<uint32_t>((re >> 24) & 0xFFFFull);
            FAF_CHECK(off + cnt <= static_cast<uint32_t>(kernels::kBf16zMaxEsc), what,
                      ": row_esc slice out of bounds off=", off, " cnt=", cnt, " at row ", r);
        }
    }
}
}  // namespace

size_t KvPagePool::bf16z_native_ovf_bytes(const std::vector<int32_t> &bt, uint8_t *base, int64_t n, int64_t from,
                                          hipStream_t stream) const {
    if (!spec_.kv_bf16z || n <= from) return 0;
    int64_t p_first = 0, p_last = 0, head_end = 0, tail_start = 0;
    bf16z_split_range(from, n, p_first, p_last, head_end, tail_start);
    const int64_t n_full = p_last - p_first;
    if (n_full <= 0) return 0;
    FAF_CHECK((int64_t)bt.size() >= p_last, "KvPagePool::bf16z_native_ovf_bytes: block_table too small");
    FAF_CHECK(p_last <= total_pages_, "KvPagePool::bf16z_native_ovf_bytes: p_last ", p_last, " > total_pages ",
              total_pages_);
    Staging &st = export_;
    std::lock_guard<std::mutex> lock(st.mu);
    size_t extra = 0;
    try {
        std::memcpy(st.bf16z_bt_host.get(), bt.data(), static_cast<size_t>(p_last) * sizeof(int32_t));
        FAF_HIP_CHECK(hipMemcpyAsync(st.bf16z_bt.get(), st.bf16z_bt_host.get(),
                                     static_cast<size_t>(p_last) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                      "bf16z_native_ovf_bytes bt");
        kernels::bf16z_read_page_raw_slots(base, (int64_t)page_bytes_, st.bf16z_bt.get(), p_first, p_last,
                                           st.bf16z_slots.get(), stream);
        FAF_HIP_CHECK(hipMemcpyAsync(st.bf16z_bt_host.get(), st.bf16z_slots.get(),
                                     static_cast<size_t>(n_full) * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                      "bf16z_native_ovf_bytes d2h");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bf16z_native_ovf_bytes sync");
        const auto *slots = static_cast<const int32_t *>(st.bf16z_bt_host.get());
        const size_t entry_bytes = sizeof(Bf16zNativeOvfHdr) + kernels::bf16z_raw_plane_bytes(spec_.W);
        for (int64_t i = 0; i < n_full; ++i) {
            if (slots[i] >= 0) extra += entry_bytes;
        }
    } catch (...) {
        (void)hipStreamSynchronize(stream);
        throw;
    }
    return extra;
}

void KvPagePool::export_bf16z_kv_native(
    const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t n, int64_t from, uint32_t plane_id,
    std::vector<std::pair<Bf16zNativeOvfHdr, std::vector<uint16_t>>> &ovf_out, hipStream_t stream,
    const char *what) const {
    FAF_CHECK(spec_.kv_bf16z, "KvPagePool::export_bf16z_kv_native: pool is not bf16z");
    if (n <= from) return;
    int64_t p_first = 0, p_last = 0, head_end = 0, tail_start = 0;
    bf16z_split_range(from, n, p_first, p_last, head_end, tail_start);
    if (head_end > from) {
        copy_bf16z_kv(bt, base, cur, head_end, from, true, stream, what);
    }
    const int64_t n_full = p_last - p_first;
    if (n_full > 0) {
        FAF_CHECK((int64_t)bt.size() >= p_last, "KvPagePool::export_bf16z_kv_native: block_table too small");
        FAF_CHECK(p_last <= total_pages_, "KvPagePool::export_bf16z_kv_native: p_last ", p_last, " > total_pages ",
                  total_pages_);
        const size_t plane_sz = kernels::bf16z_plane_bytes(spec_.W);
        std::vector<Span> spans;
        spans.reserve(static_cast<size_t>(n_full));
        for (int64_t pg = p_first; pg < p_last; ++pg) {
            spans.push_back({base + static_cast<size_t>(bt[static_cast<size_t>(pg)]) * page_bytes_, plane_sz, what});
        }
        uint8_t *full_start = cur;
        copy_spans(spans, cur, true, stream);
        // Check for any rare raw_slot >= 0 full pages so even noise pages stay 100% 0-ULP lossless.
        std::vector<int32_t> slots(static_cast<size_t>(n_full), -1);
        {
            Staging &st = export_;
            std::lock_guard<std::mutex> lock(st.mu);
            try {
                std::memcpy(st.bf16z_bt_host.get(), bt.data(), static_cast<size_t>(p_last) * sizeof(int32_t));
                FAF_HIP_CHECK(hipMemcpyAsync(st.bf16z_bt.get(), st.bf16z_bt_host.get(),
                                             static_cast<size_t>(p_last) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                              "export_bf16z_kv_native bt");
                kernels::bf16z_read_page_raw_slots(base, (int64_t)page_bytes_, st.bf16z_bt.get(), p_first, p_last,
                                                   st.bf16z_slots.get(), stream);
                FAF_HIP_CHECK(hipMemcpyAsync(st.bf16z_bt_host.get(), st.bf16z_slots.get(),
                                             static_cast<size_t>(n_full) * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                              "export_bf16z_kv_native slots d2h");
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "export_bf16z_kv_native slots sync");
                std::memcpy(slots.data(), st.bf16z_bt_host.get(), static_cast<size_t>(n_full) * sizeof(int32_t));
            } catch (...) {
                (void)hipStreamSynchronize(stream);
                throw;
            }
        }
        const size_t raw_elems = static_cast<size_t>(kKvPageSize * spec_.W);
        for (int64_t i = 0; i < n_full; ++i) {
            if (slots[static_cast<size_t>(i)] < 0) continue;
            // Clear raw_slot in the serialized header so import never misinterprets the old pool's slot index.
            auto *hdr = reinterpret_cast<kernels::Bf16zPageHdr *>(full_start + static_cast<size_t>(i) * plane_sz);
            hdr->raw_slot = -1;
            std::vector<uint16_t> raw(raw_elems);
            FAF_HIP_CHECK(hipMemcpyAsync(raw.data(), bf16z_ovf_.slab + static_cast<size_t>(slots[static_cast<size_t>(i)]) * raw_elems,
                                         raw_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream),
                          "export_bf16z_kv_native ovf d2h");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "export_bf16z_kv_native ovf sync");
            ovf_out.push_back({{plane_id, static_cast<uint32_t>(p_first + i)}, std::move(raw)});
        }
    }
    if (n > tail_start) {
        copy_bf16z_kv(bt, base, cur, n, tail_start, true, stream, what);
    }
}

void KvPagePool::import_bf16z_kv_native(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t n,
                                        int64_t from, hipStream_t stream, const char *what) const {
    FAF_CHECK(spec_.kv_bf16z, "KvPagePool::import_bf16z_kv_native: pool is not bf16z");
    if (n <= from) return;
    int64_t p_first = 0, p_last = 0, head_end = 0, tail_start = 0;
    bf16z_split_range(from, n, p_first, p_last, head_end, tail_start);
    if (head_end > from) {
        copy_bf16z_kv(bt, base, cur, head_end, from, false, stream, what);
    }
    const int64_t n_full = p_last - p_first;
    if (n_full > 0) {
        FAF_CHECK((int64_t)bt.size() >= p_last, "KvPagePool::import_bf16z_kv_native: block_table too small");
        FAF_CHECK(p_last <= total_pages_, "KvPagePool::import_bf16z_kv_native: p_last ", p_last, " > total_pages ",
                  total_pages_);
        const size_t plane_sz = kernels::bf16z_plane_bytes(spec_.W);
        // Validate every verbatim compressed page on host BEFORE touching GPU pages or releasing raw_slots!
        for (int64_t i = 0; i < n_full; ++i) {
            validate_bf16z_native_page(cur + static_cast<size_t>(i) * plane_sz, spec_.W, what);
        }
        // Free any old raw overflow slots owned by pages about to be overwritten verbatim!
        {
            Staging &st = import_;
            std::lock_guard<std::mutex> lock(st.mu);
            try {
                std::memcpy(st.bf16z_bt_host.get(), bt.data(), static_cast<size_t>(p_last) * sizeof(int32_t));
                FAF_HIP_CHECK(hipMemcpyAsync(st.bf16z_bt.get(), st.bf16z_bt_host.get(),
                                             static_cast<size_t>(p_last) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                              "import_bf16z_kv_native bt");
                kernels::bf16z_release_page_raw_slots(base, (int64_t)page_bytes_, st.bf16z_bt.get(), p_first, p_last,
                                                      bf16z_ovf_, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "import_bf16z_kv_native release sync");
            } catch (...) {
                (void)hipStreamSynchronize(stream);
                throw;
            }
        }
        std::vector<Span> spans;
        spans.reserve(static_cast<size_t>(n_full));
        for (int64_t pg = p_first; pg < p_last; ++pg) {
            spans.push_back({base + static_cast<size_t>(bt[static_cast<size_t>(pg)]) * page_bytes_, plane_sz, what});
        }
        copy_spans(spans, cur, false, stream);
    }
    if (n > tail_start) {
        copy_bf16z_kv(bt, base, cur, n, tail_start, false, stream, what);
    }
}

void KvPagePool::import_bf16z_native_ovf(const std::vector<int32_t> &bt, uint8_t *base, uint32_t page_idx,
                                         int64_t n, int64_t from, const uint8_t *raw_bf16, hipStream_t stream,
                                         const char *what) const {
    int64_t p_first = 0, p_last = 0, head_end = 0, tail_start = 0;
    bf16z_split_range(from, n, p_first, p_last, head_end, tail_start);
    FAF_CHECK(spec_.kv_bf16z && static_cast<int64_t>(page_idx) >= p_first &&
                  static_cast<int64_t>(page_idx) < p_last && (size_t)page_idx < bt.size(),
              "KvPagePool::import_bf16z_native_ovf: page_idx=", page_idx, " outside [", p_first, ", ", p_last, ")");
    const int64_t pos0 = static_cast<int64_t>(page_idx) * kKvPageSize;
    uint8_t *cur = const_cast<uint8_t *>(raw_bf16);
    copy_bf16z_kv(bt, base, cur, pos0 + kKvPageSize, pos0, false, stream, what);
}

void KvPagePool::copy_block_keys(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t b0, int64_t b1,
                                 int64_t D, size_t e, bool to_host, hipStream_t stream) const {
    if (b1 <= b0) return;
    const int64_t chunks = D / 8;
    const size_t pitch = (size_t)(kKvPageQsaBlocks * 8) * e;
    std::vector<Span> spans;
    for (int64_t c = 0; c < chunks; ++c) {
        int64_t b = b0;
        while (b < b1) {
            const int64_t p = b / kKvPageQsaBlocks, bp = b % kKvPageQsaBlocks;
            const int64_t cnt = std::min(b1 - b, kKvPageQsaBlocks - bp);
            FAF_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_block_keys: page ", p, " out of bounds (",
                        bt.size(), ")");
            uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + (size_t)c * pitch + (size_t)(bp * 8) * e;
            spans.push_back({dev, (size_t)(cnt * 8) * e, "block keys"});
            b += cnt;
        }
    }
    copy_spans(spans, cur, to_host, stream);
}

}  // namespace faf::runtime
