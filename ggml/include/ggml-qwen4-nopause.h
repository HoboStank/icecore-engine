#pragma once

// one layer of the MoE cache lookup that runs on the GPU (llama_moe_cache with --moe-cache-nopause)
// the internal op QWEN4_NOPAUSE_OP_ID reads the selected experts, keeps the least recently used rule on the GPU,
// pulls the missing experts from host memory into the banks and returns the bank slot of each selected expert

#include <stdint.h>

#define QWEN4_NOPAUSE_OP_ID    "qwen4_moe_nopause"
#define QWEN4_NOPAUSE_MAX_PROJ 4
#define QWEN4_NOPAUSE_MAX_IDS  64
#define QWEN4_NOPAUSE_MAX_USED 32 // experts per token
#define QWEN4_NOPAUSE_MAX_EXPERT 512 // prompt mode marks the needed experts of a layer in shared memory

struct qwen4_nopause_layer {
    int32_t n_expert;
    int32_t n_used;  // experts per token
    int32_t cap;     // slots of this layer
    int32_t slot0;   // first slot of this layer in the banks
    int32_t n_proj;
    const void * host[QWEN4_NOPAUSE_MAX_PROJ];  // host experts, pinned and readable by the device
    void       * bank[QWEN4_NOPAUSE_MAX_PROJ];  // device banks
    uint64_t     esize[QWEN4_NOPAUSE_MAX_PROJ]; // bytes of one expert, a multiple of 16
    int32_t  * where;  // [n_expert] slot of each expert in this layer, -1 if not cached
    int32_t  * owner;  // [cap] expert in each slot, -1 if empty
    uint32_t * last;   // [cap] tick of the last use
    uint32_t * tick;   // [1] lookups of this layer
    int32_t  * miss;   // [1 + 2*max(QWEN4_NOPAUSE_MAX_IDS, n_expert)] number of misses, then (expert, slot) pairs
    int32_t  stage0;   // prompt mode (QWEN4_PROMPT_STAGE): first of n_expert staging slots of the group in the banks, -1 = off
    int32_t  fill;     // prompt fill (QWEN4_PROMPT_FILL): a prompt batch puts the experts it fetches into the empty slots of the layer
    unsigned long long * stats; // [2] hits and misses of all layers of the group
    unsigned long long * lstats; // [4] hits and misses of this layer, then of its prompt batches (distinct experts)
    // pooled ClassLRU (QWEN4_POOL_CLASS=1), llama.cpp's replacement rule on the GPU: the layers of a group share its
    // slots; victim = the slot with the highest age/2^class, class = min(7, floor(log2(CRF))), CRF = uses decayed with
    // a half-life of QWEN4_POOL_HALF_LIFE group ticks; empty slots first, lowest slot on ties
    int32_t    pool_n;     // slots of the group, 0 = off (the least recently used slot of the layer, above)
    int32_t    pool_k;     // index of this layer in its group, the key of a slot is pool_k*n_expert + expert
    int32_t    pool_first; // 1 for the first layer of the group, whose lookup moves the group tick once per ubatch
    int32_t  * pool_where; // [layers of the group * n_expert] slot of each key, -1 if not cached; where = this layer's part
    int32_t  * pool_owner; // [pool_n] key in each slot, -1 if empty
    uint32_t * pool_last;  // [pool_n] group tick of the last use
    int32_t  * pool_cls;   // [pool_n] class at the last use
    uint32_t * pool_tick;  // [1] group tick, starts at 0, the first ubatch is tick 1
    float    * crf;        // [n_expert] CRF of the experts of this layer
    uint32_t * luse;       // [n_expert] group tick of their last use, 0 = never
};

#define QWEN4_POOL_HALF_LIFE 128.0f
