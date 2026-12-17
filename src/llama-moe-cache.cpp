#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-qwen4-nopause.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        bool gpu = false; // the lookup of these layers runs on the GPU: the GPU can read their host experts by itself
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        size_t hits = 0, misses = 0, cpu = 0; // of the CPU lookup of this layer, for state_json (the GPU lookup counts in lstats)
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group
    int32_t  n_stage   = 0; // prompt mode (QWEN4_PROMPT_STAGE=0 turns it off): staging slots per group, one per expert
    bool     fill      = false; // prompt fill (QWEN4_PROMPT_FILL=0 turns it off): prompt batches fill empty slots
    bool     pool      = false; // QWEN4_POOL_CLASS=1: pooled ClassLRU on the GPU

    // slots per layer of the lookup on the GPU, 0 = lookup on the CPU
    int32_t nopause = 0;
    bool    nopause_asked = false; // --moe-cache-nopause is set, also if the lookup had to stay on the CPU
    std::vector<qwen4_nopause_layer> np;      // [n_layer] read by the GPU op through the op params
    std::vector<ggml_tensor *>       np_state; // [n_group] device state of the layers of the group
    std::vector<size_t>              np_stats; // [n_group] offset of the hit and miss counters in np_state
    size_t n_small = 0;                        // small ubatches seen by log_progress

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t slots_per_layer) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)), nopause_asked(slots_per_layer > 0) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        std::vector<size_t> layer_bytes(model.layers.size(), 0);
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
                layer_bytes[il]        += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled (use --n-cpu-moe to keep experts in host memory)\n", __func__);
            return;
        }

        if (slots_per_layer > 0) {
            if (slots_per_layer < n_expert_used) {
                LLAMA_LOG_WARN("%s: %d slots per layer are too few for the %d experts of one token, using %d\n", __func__, slots_per_layer, (int) n_expert_used, (int) n_expert_used);
                slots_per_layer = n_expert_used;
            }
            std::string why = np_unsupported();
            std::vector<int32_t> on_cpu; // layers whose host experts the GPU can not read by itself
            if (why.empty() && !no_alloc) {
                // only the layers whose experts are in pinned memory keep the GPU lookup, the others move to groups with the CPU lookup
                // (a PC may pin only part of the experts: then the lookup is not turned off for all layers)
                const size_t n_group = groups.size();
                for (size_t ig = 0; ig < n_group; ++ig) {
                    std::vector<int32_t> keep;
                    group moved;
                    for (int32_t il : groups[ig].layers) {
                        if (np_readable(model, groups[ig], il)) {
                            keep.push_back(il);
                        } else {
                            moved.layers.push_back(il);
                            moved.host_bytes += layer_bytes[il];
                            on_cpu.push_back(il);
                        }
                    }
                    if (keep.empty()) {
                        continue; // the whole group keeps the CPU lookup
                    }
                    groups[ig].gpu = true;
                    if (!moved.layers.empty()) {
                        GGML_ASSERT(groups[ig].n_scalar == 0); // np_unsupported rejects models with scales
                        moved.id         = groups[ig].id;
                        moved.ref        = llama_moe_cache_layer_experts(model.layers[moved.layers[0]]);
                        moved.scale_rows = groups[ig].scale_rows;
                        groups[ig].layers      = keep;
                        groups[ig].host_bytes -= moved.host_bytes;
                        groups[ig].ref         = llama_moe_cache_layer_experts(model.layers[keep[0]]);
                        groups.push_back(std::move(moved));
                    }
                }
                std::sort(on_cpu.begin(), on_cpu.end());
                if (on_cpu.size() == layer_count()) {
                    why = "the GPU can not read the experts of layer " + std::to_string(on_cpu[0]) + " in RAM by itself. they must be in pinned memory: ";
                    if (model.load_ram_fallback) {
                        why += "the model was loaded with mmap, because too little RAM was free for --load-mode none (see the lines above). "
                            "close other programs to free RAM and start again, or set LLAMA_LOAD_RAM_CHECK=0 to load it with --load-mode none anyway "
                            "(at your own risk: filling the RAM can freeze the PC)";
                    } else {
                        why += "start with --load-mode none, and check that enough RAM is free";
                    }
                }
            } else if (why.empty()) {
                // without allocation (memory estimate) the experts have no address yet: the memory of the GPU lookup is measured
                for (group & g : groups) {
                    g.gpu = true;
                }
            }
            if (why.empty()) {
                nopause = slots_per_layer;
                if (this->cpu_share > 0.0f) {
                    LLAMA_LOG_WARN("%s: the GPU lookup computes no misses on the CPU, cpu_share is set to 0\n", __func__);
                    this->cpu_share = 0.0f;
                }
                if (!on_cpu.empty()) {
                    LLAMA_LOG_WARN("%s: the lookup runs on the GPU for %zu of %zu layers, on the CPU for %zu (layers %s): the GPU can not read their experts in RAM by itself, "
                        "they must be in pinned memory, and only part of the experts could be pinned. check that enough RAM is free\n", __func__,
                        layer_count() - on_cpu.size(), layer_count(), on_cpu.size(), ranges(on_cpu).c_str());
                    LLAMA_LOG_WARN("%s: the CPU lookup uses the same %d slots per layer, these layers are slower\n", __func__, slots_per_layer);
                }
            } else {
                for (group & g : groups) {
                    g.gpu = false;
                }
                LLAMA_LOG_WARN("%s: the lookup can not run on the GPU: %s\n", __func__, why.c_str());
                LLAMA_LOG_WARN("%s: using the lookup on the CPU with the same %d slots per layer, this is slower\n", __func__, slots_per_layer);
            }
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = this->cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        // prompt mode: batches too large for the slots read the cached experts from the cache and the others
        // from n_expert staging slots after the cached ones, filled by the GPU op
        // on by default: QWEN4_PROMPT_STAGE=0 saves the memory of the staging slots, QWEN4_PROMPT_FILL=0 leaves empty slots empty
        auto env_on = [](const char * name) {
            const char * p = getenv(name);
            return p == nullptr || *p == '\0' || atoi(p) > 0;
        };
        if (nopause > 0 && env_on("QWEN4_PROMPT_STAGE")) {
            const int64_t n_expert = groups[0].ref[0]->ne[2];
            if (n_expert <= QWEN4_NOPAUSE_MAX_EXPERT && std::all_of(groups.begin(), groups.end(), [&](const group & g) { return g.ref[0]->ne[2] == n_expert; })) {
                n_stage = (int32_t) n_expert;
                fill    = env_on("QWEN4_PROMPT_FILL");
                LLAMA_LOG_WARN("%s: prompt mode on: %d staging slots per group, prompts %s\n", __func__, n_stage, fill ? "fill empty slots" : "leave empty slots empty");
            } else {
                LLAMA_LOG_WARN("%s: prompt mode off: it needs the same number of experts in every layer, at most %d\n", __func__, QWEN4_NOPAUSE_MAX_EXPERT);
            }
        }
        if (const char * p = getenv("QWEN4_POOL_CLASS"); nopause > 0 && p != nullptr && atoi(p) > 0) {
            pool = true;
            LLAMA_LOG_WARN("%s: pooled ClassLRU on: the layers of a group share its slots\n", __func__);
        }
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + stage(g) + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + stage(g) + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(this->cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            if (slots_per_layer > 0) {
                // with the GPU lookup each layer owns its slots, with the CPU lookup the layers of the group share them
                g.n_slots = std::min<int32_t>(slots_per_layer, n_expert)*(int32_t) g.layers.size();
            } else {
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                    g.n_slots++;
                }
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + (g.gpu ? 1 : 0);
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + stage(g) + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + stage(g) + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero + stage(g), bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero + stage(g), 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero + stage(g), scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);

            if (g.gpu) {
                np_state.resize(groups.size(), nullptr);
                np_stats.resize(groups.size(), 0);
                const size_t bytes = np_state_layout(g, nullptr, ig);
                np_state[ig] = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) bytes);
                ggml_format_name(np_state[ig], "moe_cache.%zu.nopause_state", ig);
                devices[g.id].buf_size += GGML_PAD(bytes, ggml_backend_buft_get_alignment(devices[g.id].buft));
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            if (slots_per_layer > 0 && !no_alloc) {
                // the slots set the size, not a budget. on Windows the driver may use slow shared memory instead of failing
                size_t mem_free  = 0;
                size_t mem_total = 0;
                ggml_backend_dev_memory(ggml_backend_buft_get_device(d.buft), &mem_free, &mem_total);
                if (d.buf_size > mem_free) {
                    LLAMA_LOG_WARN("%s: the MoE cache needs %.0f MiB, but %s has only %.0f MiB free: use fewer than %d slots per layer (--moe-cache-nopause)\n", __func__,
                        d.buf_size/1024.0/1024.0, ggml_backend_buft_name(d.buft), mem_free/1024.0/1024.0, slots_per_layer);
                }
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            if (nopause > 0) {
                np.assign(layers.size(), qwen4_nopause_layer{});
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    if (groups[ig].n_slots == 0 || !groups[ig].gpu) {
                        continue;
                    }
                    std::vector<uint8_t> img(ggml_nbytes(np_state[ig]), 0);
                    np_state_layout(groups[ig], img.data(), ig);
                    ggml_backend_tensor_set(np_state[ig], img.data(), 0, img.size());
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        const bool mixed = lookup_name() == "mixed";
        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_WARN("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_WARN("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)%s\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used), mixed ? (g.gpu ? ", lookup on the GPU" : ", lookup on the CPU") : "");
                }
            }
        }
    }

    // the layers of all groups
    size_t layer_count() const {
        size_t n = 0;
        for (const group & g : groups) {
            n += g.layers.size();
        }
        return n;
    }

    // sorted layers as "3, 25-39"
    static std::string ranges(const std::vector<int32_t> & ls) {
        std::string res;
        for (size_t i = 0; i < ls.size();) {
            size_t j = i;
            while (j + 1 < ls.size() && ls[j + 1] == ls[j] + 1) {
                j++;
            }
            res += (res.empty() ? "" : ", ") + std::to_string(ls[i]) + (j > i ? "-" + std::to_string(ls[j]) : "");
            i = j + 1;
        }
        return res;
    }

    // why the lookup can not run on the GPU for the layers of any group, empty if it can (if their experts are where the GPU can read them)
    // the staging slots of group g: only the GPU lookup has the prompt mode
    int32_t stage(const group & g) const {
        return g.gpu ? n_stage : 0;
    }

    // where the lookup runs, for the hit-rate line: "GPU", "CPU", or "mixed" (GPU for some layers, CPU for the others)
    std::string lookup_name() const {
        const bool any_gpu = std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.gpu && g.n_slots > 0; });
        const bool any_cpu = std::any_of(groups.begin(), groups.end(), [](const group & g) { return !g.gpu && g.n_slots > 0; });
        return any_gpu && any_cpu ? "mixed" : any_gpu ? "GPU" : "CPU";
    }

    std::string np_unsupported() const {
        for (const group & g : groups) {
            if (g.n_scalar > 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & r) { return r[0] > 0 || r[1] > 0; })) {
                return "the experts of this model have scales";
            }
            if (g.ref.size() > QWEN4_NOPAUSE_MAX_PROJ) {
                return "the layers of this model have too many expert tensors";
            }
            if (n_expert_used > QWEN4_NOPAUSE_MAX_USED) {
                return "this model uses too many experts per token";
            }
            if (std::any_of(g.ref.begin(), g.ref.end(), [](const ggml_tensor * t) { return t->nb[2] % 16 != 0; })) {
                return "the size of an expert is not a multiple of 16 bytes";
            }
        }
        return "";
    }

    // if the GPU can read the host experts of layer il of group g by itself: asks the device with their real addresses
    // (they must be in pinned memory; a PC may pin only part of them)
    bool np_readable(const llama_model & model, const group & g, int32_t il) const {
        const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        qwen4_nopause_layer L = {};
        L.n_expert = (int32_t) g.ref[0]->ne[2];
        L.n_used   = n_expert_used;
        L.cap      = QWEN4_NOPAUSE_MAX_IDS;
        L.stage0   = -1;
        L.n_proj   = (int32_t) experts.size();
        for (int32_t ip = 0; ip < L.n_proj; ++ip) {
            L.host[ip]  = experts[ip]->data;
            L.esize[ip] = experts[ip]->nb[2];
        }
        ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * sel = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_expert_used);
        ggml_tensor * op  = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1, 1, 1, &sel, 1, nullptr, 1, (void *) QWEN4_NOPAUSE_OP_ID);
        const qwen4_nopause_layer * desc = &L;
        memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS], &desc, sizeof(desc));
        return ggml_backend_supports_op(devices[g.id].backend, op);
    }

    // the device state of the GPU lookup of group ig: per layer where[n_expert], owner[cap], last[cap], tick, miss list,
    // then the hit and miss counters; returns its size; with img, writes the start values and fills np
    size_t np_state_layout(const group & g, uint8_t * img, size_t ig) {
        const int32_t n_expert = g.ref[0]->ne[2];
        const int32_t cap      = g.n_slots/(int32_t) g.layers.size();
        auto * base = img != nullptr ? (uint8_t *) np_state[ig]->data : nullptr;
        size_t off = 0;
        auto take = [&](size_t n) { const size_t o = off; off += GGML_PAD(n, 16); return o; };
        for (size_t k = 0; k < g.layers.size(); ++k) {
            const int32_t il = g.layers[k];
            const size_t o_where = take(sizeof(int32_t)*n_expert);
            const size_t o_owner = take(sizeof(int32_t)*cap);
            const size_t o_last  = take(sizeof(uint32_t)*cap);
            const size_t o_tick  = take(sizeof(uint32_t));
            const size_t o_miss  = take(sizeof(int32_t)*(1 + 2*std::max<int32_t>(QWEN4_NOPAUSE_MAX_IDS, n_expert)));
            const size_t o_lst   = take(4*sizeof(unsigned long long));
            if (img == nullptr) {
                continue;
            }
            std::fill((int32_t *) (img + o_where), (int32_t *) (img + o_where) + n_expert, -1);
            std::fill((int32_t *) (img + o_owner), (int32_t *) (img + o_owner) + cap, -1);
            qwen4_nopause_layer & L = np[il];
            L.n_expert = n_expert;
            L.n_used   = n_expert_used;
            L.cap      = cap;
            L.slot0    = (int32_t) k*cap;
            L.stage0   = n_stage > 0 ? g.n_slots : -1;
            L.fill     = fill && !pool ? 1 : 0; // the pooled rule keeps its own slot order, no fill there
            L.n_proj   = (int32_t) layers[il].experts.size();
            for (int32_t ip = 0; ip < L.n_proj; ++ip) {
                L.host[ip]  = layers[il].experts[ip]->data;
                L.bank[ip]  = g.banks[ip]->data;
                L.esize[ip] = layers[il].experts[ip]->nb[2];
            }
            L.where = (int32_t  *) (base + o_where);
            L.owner = (int32_t  *) (base + o_owner);
            L.last  = (uint32_t *) (base + o_last);
            L.tick  = (uint32_t *) (base + o_tick);
            L.miss  = (int32_t  *) (base + o_miss);
            L.lstats = (unsigned long long *) (base + o_lst);
        }
        if (pool) {
            const int32_t n_key   = n_expert*(int32_t) g.layers.size();
            const size_t  o_pwh   = take(sizeof(int32_t)*n_key);
            const size_t  o_pown  = take(sizeof(int32_t)*g.n_slots);
            const size_t  o_plast = take(sizeof(uint32_t)*g.n_slots);
            const size_t  o_pcls  = take(sizeof(int32_t)*g.n_slots);
            const size_t  o_ptick = take(sizeof(uint32_t));
            const size_t  o_crf   = take(sizeof(float)*n_key);
            const size_t  o_luse  = take(sizeof(uint32_t)*n_key);
            if (img != nullptr) {
                std::fill((int32_t *) (img + o_pwh), (int32_t *) (img + o_pwh) + n_key, -1);
                std::fill((int32_t *) (img + o_pown), (int32_t *) (img + o_pown) + g.n_slots, -1);
                for (size_t k = 0; k < g.layers.size(); ++k) {
                    const int32_t il = g.layers[k];
                    qwen4_nopause_layer & L = np[il];
                    L.pool_n     = g.n_slots;
                    L.pool_k     = (int32_t) k;
                    L.pool_first = k == 0 ? 1 : 0;
                    L.pool_where = (int32_t  *) (base + o_pwh);
                    L.pool_owner = (int32_t  *) (base + o_pown);
                    L.pool_last  = (uint32_t *) (base + o_plast);
                    L.pool_cls   = (int32_t  *) (base + o_pcls);
                    L.pool_tick  = (uint32_t *) (base + o_ptick);
                    L.where      = L.pool_where + k*n_expert;
                    L.crf        = (float    *) (base + o_crf) + k*n_expert;
                    L.luse       = (uint32_t *) (base + o_luse) + k*n_expert;
                }
            }
        }
        const size_t o_stats = take(2*sizeof(unsigned long long));
        if (img != nullptr) {
            np_stats[ig] = o_stats;
            for (int32_t il : g.layers) {
                np[il].stats = (unsigned long long *) (base + o_stats);
            }
        }
        return off;
    }

    // hits and misses of the small ubatches, of the CPU lookup and of the GPU lookup's counters
    void small_totals(size_t & hits, size_t & misses) {
        hits   = stats_small.hits;
        misses = stats_small.misses;
        for (size_t ig = 0; ig < np_state.size(); ++ig) {
            if (np_state[ig] != nullptr && np_state[ig]->buffer != nullptr) {
                unsigned long long st[2];
                ggml_backend_tensor_get(np_state[ig], st, np_stats[ig], sizeof(st));
                hits   += st[0];
                misses += st[1];
            }
        }
    }

    void log_progress(int64_t n_tokens) {
        if (n_tokens > 8 || ++n_small % 64 != 0) {
            return;
        }
        size_t hits, misses;
        small_totals(hits, misses);
        if (hits + misses == 0) {
            return;
        }
        LLAMA_LOG_WARN("llama_moe_cache: %s lookup after %zu small ubatches: hits = %zu, misses = %zu, hit rate = %.2f%%\n",
            lookup_name().c_str(), n_small, hits, misses, 100.0*hits/(hits + misses));
    }

    // the shelf as JSON, for a viewer (llama_moe_cache_state_json), schema "moe_cache_state/1":
    //   lookup: "GPU", "CPU" or "mixed"; n_expert_used; half_life (tokens, ClassLRU); n_class
    //   totals: small/large {hits, misses, cpu, bytes} of the CPU lookup, gpu {hits, misses} of the GPU lookup's counters,
    //           copied {experts, bytes} read from the cache by large batches
    //   groups: the layers that share banks; rule "lru" (GPU, each layer its own slots, least recently used goes),
    //           "pooled_classlru" (GPU, QWEN4_POOL_CLASS=1) or "classlru" (CPU), both: the layers share the group's slots
    //           age_unit: the clock that ages are counted in; expert_bytes: bytes uploaded per miss
    //           slots: one entry per slot, null if empty, else [layer, expert, age, class, crf], class and crf -1 if the rule has none
    //   layers: per cached layer {il, group, hits, misses, cpu, prompt_hits, prompt_misses}
    std::string state_json() {
        std::string out;
        out.reserve(1 << 16);
        // never cuts an entry: a cut one would break the JSON
        auto add = [&](const char * fmt, auto... v) {
            char tmp[256];
            const int n = snprintf(tmp, sizeof(tmp), fmt, v...);
            GGML_ASSERT(n >= 0 && n < (int) sizeof(tmp));
            out.append(tmp, n);
        };
        // a program that uses this library may have set a locale with a decimal comma
        auto addf = [&](double v) {
            if (!std::isfinite(v)) {
                out += "-1";
                return;
            }
            char tmp[32];
            snprintf(tmp, sizeof(tmp), "%.4g", v);
            std::replace(tmp, tmp + strlen(tmp), ',', '.');
            out += tmp;
        };
        // a device name can be long and hold any character (an RPC device has its host in it)
        auto add_str = [&](const char * s) {
            out += '"';
            for (; *s != '\0'; ++s) {
                if (*s == '"' || *s == '\\') {
                    out += '\\';
                }
                out += (unsigned char) *s < 0x20 ? ' ' : *s;
            }
            out += '"';
        };

        unsigned long long gpu_hits = 0, gpu_misses = 0;
        std::vector<std::vector<uint8_t>> img(groups.size()); // the device state of each group of the GPU lookup
        for (size_t ig = 0; ig < groups.size() && ig < np_state.size() && !np.empty(); ++ig) { // no np: no memory was allocated
            if (np_state[ig] != nullptr && np_state[ig]->buffer != nullptr) {
                img[ig].resize(ggml_nbytes(np_state[ig]));
                ggml_backend_tensor_get(np_state[ig], img[ig].data(), 0, img[ig].size());
                const auto * st = (const unsigned long long *) (img[ig].data() + np_stats[ig]);
                gpu_hits   += st[0];
                gpu_misses += st[1];
            }
        }
        // a pointer into the device state of group ig, as seen in its host copy
        auto at = [&](size_t ig, const void * p) -> const uint8_t * {
            return img[ig].data() + ((const uint8_t *) p - (const uint8_t *) np_state[ig]->data);
        };

        out += "{\"schema\":\"moe_cache_state/1\",\"lookup\":\"" + lookup_name() + "\"";
        add(",\"n_expert_used\":%d,\"half_life\":", n_expert_used);
        addf(moe_cache_lru::crf_half_life);
        add(",\"n_class\":%d", moe_cache_lru::n_class);
        auto stat = [&](const char * name, const stats & st) {
            add("\"%s\":{\"hits\":%zu,\"misses\":%zu,\"cpu\":%zu,\"bytes\":%zu}", name, st.hits, st.misses, st.cpu, st.bytes);
        };
        out += ",\"totals\":{";
        stat("small", stats_small); out += ",";
        stat("large", stats_large);
        add(",\"gpu\":{\"hits\":%llu,\"misses\":%llu}", gpu_hits, gpu_misses);
        add(",\"copied\":{\"experts\":%zu,\"bytes\":%zu}}", stats_copy.hits, stats_copy.bytes);

        out += ",\"groups\":[";
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            const bool on_gpu = g.gpu && !img[ig].empty();
            const int32_t n_expert = g.ref[0]->ne[2];
            size_t expert_bytes = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                expert_bytes += g.ref[ip]->nb[2] + (g.scale_rows[ip][0] + g.scale_rows[ip][1])*sizeof(float);
            }
            const char * rule = !g.gpu ? "classlru" : pool ? "pooled_classlru" : "lru";
            out += ig > 0 ? ",{" : "{";
            add("\"id\":%zu,\"device\":", ig);
            add_str(ggml_backend_name(devices[g.id].backend));
            add(",\"lookup\":\"%s\",\"rule\":\"%s\"", g.gpu ? "GPU" : "CPU", rule);
            add(",\"n_expert\":%d,\"n_slots\":%d,\"slots_per_layer\":%d", n_expert, g.n_slots, g.layers.empty() ? 0 : g.n_slots/(int32_t) g.layers.size());
            add(",\"expert_bytes\":%zu,\"age_unit\":\"%s\"", expert_bytes, !g.gpu ? "tokens of the layer" : pool ? "ubatches of the group" : "lookups of the layer");
            out += ",\"layers\":[";
            for (size_t k = 0; k < g.layers.size(); ++k) {
                add(k > 0 ? ",%d" : "%d", g.layers[k]);
            }
            out += "],\"slots\":[";
            int32_t n_out = 0;
            auto slot = [&](int32_t il, int32_t e, long long age, int cls, double crf) {
                out += n_out++ > 0 ? "," : "";
                if (e < 0) {
                    out += "null";
                    return;
                }
                add("[%d,%d,%lld,%d,", il, e, age, cls);
                addf(crf);
                out += "]";
            };
            if (!g.gpu) {
                const moe_cache_lru & lru = g.lru;
                for (int32_t s = 0; s < lru.n_slots; ++s) {
                    const int32_t key = lru.key_of[s];
                    if (key < 0) {
                        slot(-1, -1, 0, 0, 0);
                        continue;
                    }
                    const int32_t il = lru.key_layer(key);
                    slot(il, lru.key_expert(key), (long long) (lru.clock[il] - lru.last_use[key]), lru.list_of[s], lru.decayed_crf(il, key));
                }
            } else if (on_gpu && pool) {
                const qwen4_nopause_layer & L0 = np[g.layers[0]];
                const auto * owner = (const int32_t  *) at(ig, L0.pool_owner);
                const auto * last  = (const uint32_t *) at(ig, L0.pool_last);
                const auto * cls   = (const int32_t  *) at(ig, L0.pool_cls);
                const uint32_t tick = *(const uint32_t *) at(ig, L0.pool_tick);
                for (int32_t s = 0; s < L0.pool_n; ++s) {
                    const int32_t key = owner[s];
                    if (key < 0 || key/n_expert >= (int32_t) g.layers.size()) {
                        slot(-1, -1, 0, 0, 0);
                        continue;
                    }
                    const qwen4_nopause_layer & L = np[g.layers[key/n_expert]];
                    const int32_t e = key % n_expert;
                    const float    crf = ((const float    *) at(ig, L.crf))[e];
                    const uint32_t lu  = ((const uint32_t *) at(ig, L.luse))[e];
                    slot(g.layers[key/n_expert], e, (long long) (tick - last[s]), cls[s], lu != 0 ? crf*std::exp2(-(double) (tick - lu)/QWEN4_POOL_HALF_LIFE) : 0.0);
                }
            } else if (on_gpu) {
                for (int32_t il : g.layers) {
                    const qwen4_nopause_layer & L = np[il];
                    const auto * owner = (const int32_t  *) at(ig, L.owner);
                    const auto * last  = (const uint32_t *) at(ig, L.last);
                    const uint32_t tick = *(const uint32_t *) at(ig, L.tick);
                    for (int32_t s = 0; s < L.cap; ++s) {
                        slot(il, owner[s], (long long) (tick - last[s]), -1, -1.0);
                    }
                }
            }
            out += "]}";
        }

        out += "],\"layers\":[";
        bool first = true;
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0) {
                continue;
            }
            unsigned long long h = l.hits, m = l.misses, ph = 0, pm = 0;
            if (groups[l.ig].gpu && !img[l.ig].empty() && il < np.size()) {
                const auto * ls = (const unsigned long long *) at(l.ig, np[il].lstats);
                h += ls[0]; m += ls[1]; ph = ls[2]; pm = ls[3];
            }
            add(first ? "{\"il\":%zu" : ",{\"il\":%zu", il);
            add(",\"group\":%d,\"hits\":%llu,\"misses\":%llu,\"cpu\":%zu", l.ig, h, m, l.cpu);
            add(",\"prompt_hits\":%llu,\"prompt_misses\":%llu}", ph, pm);
            first = false;
        }
        out += "]}";
        return out;
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        if (groups[l.ig].gpu) {
            // the GPU lookup handles ubatches whose selected experts fit in the slots of one layer
            // without allocation (memory estimate) there is no device state: the layer reads the host experts
            const int64_t cap = groups[l.ig].n_slots/(int64_t) groups[l.ig].layers.size();
            if (np.empty() || n_tokens == 0) {
                return nullptr;
            }
            // larger batches read the cache in prompt mode (staging slots), or the host experts without it
            if (n_tokens*n_expert_used > std::min<int64_t>(cap, QWEN4_NOPAUSE_MAX_IDS) && n_stage == 0) {
                return nullptr;
            }
            return l.slot_map; // only says that the layer reads the cache, the GPU op replaces the slot map
        }

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        l.hits   += n_hit;
        l.misses += fills.size() + cpu.size();
        l.cpu    += cpu.size();

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_WARN("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t nopause) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, nopause)) {
}

void llama_moe_cache::log_progress(int64_t n_tokens) {
    pimpl->log_progress(n_tokens);
}

std::string llama_moe_cache::state_json() {
    return pimpl->state_json();
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

void llama_moe_cache::compute_on_device(ggml_backend_sched_t sched, const ggml_tensor * w, ggml_tensor * mm) const {
    const auto it = pimpl->bindings.find(w);
    if (!pimpl->nopause_asked || it == pimpl->bindings.end()) {
        return;
    }
    ggml_backend_t backend = pimpl->backend(it->second.il);
    if (ggml_backend_supports_op(backend, mm)) {
        ggml_backend_sched_set_tensor_backend(sched, mm, backend);
    }
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    if (pimpl->groups[pimpl->layers[il].ig].gpu) {
        // the GPU op reads the selected experts, fetches the misses into the banks and returns their slots, all on the device
        const auto & grp = pimpl->groups[pimpl->layers[il].ig];
        ggml_tensor * args[GGML_MAX_SRC] = {};
        int n_args = 0;
        args[n_args++] = ids;
        for (ggml_tensor * bank : grp.banks) {
            args[n_args++] = bank;
        }
        args[n_args++] = pimpl->np_state[pimpl->layers[il].ig];
        ggml_tensor * slots = ggml_custom_4d(ctx0, GGML_TYPE_I32, ggml_nelements(ids), 1, 1, 1, args, n_args, nullptr, 1, (void *) QWEN4_NOPAUSE_OP_ID);
        const qwen4_nopause_layer * desc = &pimpl->np[il];
        memcpy(&slots->op_params[GGML_INTERNAL_OP_PARAMS], &desc, sizeof(desc));
        if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
            return {}; // this batch reads the host experts
        }
        ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
        g.cb(slots, "ffn_moe_slots", il);
        pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
        ggml_build_forward_expand(g.gf, slots);
        return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), nullptr };
    }

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
