#include "internal-ops.cuh"
#include "ggml-qwen4-nopause.h"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// MoE cache lookup on the GPU, see ggml-qwen4-nopause.h
// one warp: hits refresh their tick; each miss takes the least recently used slot of the layer (lowest slot on ties)
// slots used by this ubatch carry the current tick, so a later miss of the same ubatch cannot evict them
static __global__ void qwen4_nopause_lookup(const qwen4_nopause_layer L, const int32_t * ids, const int n_ids, int32_t * out) {
    const int lane = threadIdx.x;
    uint32_t tick = 0;
    if (lane == 0) {
        tick = *L.tick + 1;
        *L.tick = tick;
    }
    tick = __shfl_sync(0xffffffffu, tick, 0);

    int n_hit  = 0;
    int n_miss = 0;
    for (int t0 = 0; t0 < n_ids; t0 += L.n_used) {
        int  e       = -1;
        bool is_miss = false;
        if (lane < L.n_used) {
            e = ids[t0 + lane];
            const int s = L.where[e];
            if (s >= 0) {
                L.last[s] = tick;
                out[t0 + lane] = L.slot0 + s;
            } else {
                is_miss = true;
            }
        }
        unsigned mask = __ballot_sync(0xffffffffu, is_miss);
        n_hit += L.n_used - __popc(mask);
        __syncwarp();
        while (mask) {
            const int j = __ffs(mask) - 1;
            mask &= mask - 1;
            const int ej = __shfl_sync(0xffffffffu, e, j);
            int s = L.where[ej]; // an earlier token of this ubatch may have brought it in
            if (s >= 0) {
                if (lane == 0) {
                    L.last[s] = tick;
                }
                n_hit++;
            } else {
                uint32_t bv = 0xffffffffu;
                int      bs = 0x7fffffff;
                for (int k = lane; k < L.cap; k += 32) {
                    const uint32_t v = L.last[k];
                    if (v < bv || (v == bv && k < bs)) {
                        bv = v;
                        bs = k;
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    const uint32_t v2 = __shfl_down_sync(0xffffffffu, bv, off);
                    const int      s2 = __shfl_down_sync(0xffffffffu, bs, off);
                    if (v2 < bv || (v2 == bv && s2 < bs)) {
                        bv = v2;
                        bs = s2;
                    }
                }
                s = __shfl_sync(0xffffffffu, bs, 0);
                if (lane == 0) {
                    const int old = L.owner[s];
                    if (old >= 0) {
                        L.where[old] = -1;
                    }
                    L.owner[s]  = ej;
                    L.where[ej] = s;
                    L.last[s]   = tick;
                    L.miss[1 + 2*n_miss] = ej;
                    L.miss[2 + 2*n_miss] = s;
                }
                n_miss++;
            }
            if (lane == 0) {
                out[t0 + j] = L.slot0 + s;
            }
            __syncwarp();
        }
    }
    if (lane == 0) {
        L.miss[0] = n_miss;
        atomicAdd(&L.stats[0], (unsigned long long) n_hit);
        atomicAdd(&L.stats[1], (unsigned long long) n_miss);
        L.lstats[0] += (unsigned long long) n_hit;  // only this kernel writes the counters of its layer
        L.lstats[1] += (unsigned long long) n_miss;
    }
}

// pooled ClassLRU (QWEN4_POOL_CLASS=1), see ggml-qwen4-nopause.h; one block: thread 0 keeps the per-token order of
// llama.cpp's rule (CRF of every selected expert first, then the hits, then the misses in ascending expert order),
// the whole block searches the group's slots for each victim
// score of a slot: empty = highest; used at this tick by this layer = 0 (never evicted while its ubatch needs it);
// used at this tick by another layer = 1; else (age << (7 - class)) + 1, the order of age/2^class
#define QWEN4_POOL_THREADS 256

static __device__ __forceinline__ int32_t qwen4_pool_class(const float crf) {
    const int c = (int) floorf(log2f(crf));
    return c < 0 ? 0 : (c > 7 ? 7 : c);
}

static __global__ void qwen4_nopause_pool(const qwen4_nopause_layer L, const int32_t * ids, const int n_ids, int32_t * out) {
    __shared__ uint32_t           tick;
    __shared__ int                n_ms;
    __shared__ int                ms_e[32]; // misses of the token: expert, then its pick
    __shared__ int                ms_j[32];
    __shared__ unsigned long long red_v[QWEN4_POOL_THREADS/32];
    __shared__ int                red_s[QWEN4_POOL_THREADS/32];
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    if (tid == 0) {
        if (L.pool_first) {
            *L.pool_tick += 1;
        }
        tick = *L.pool_tick;
    }
    __syncthreads();
    int n_hit  = 0; // counted by thread 0
    int n_miss = 0;
    for (int t0 = 0; t0 < n_ids; t0 += L.n_used) {
        if (tid == 0) {
            for (int j = 0; j < L.n_used; ++j) {
                const int      e  = ids[t0 + j];
                const uint32_t lu = L.luse[e];
                L.crf[e]  = lu != 0 ? L.crf[e]*exp2f(-(float) (tick - lu)/QWEN4_POOL_HALF_LIFE) + 1.0f : 1.0f;
                L.luse[e] = tick;
            }
            int nm = 0;
            for (int j = 0; j < L.n_used; ++j) {
                const int e = ids[t0 + j];
                const int s = L.where[e];
                if (s >= 0) {
                    L.pool_last[s] = tick;
                    L.pool_cls[s]  = qwen4_pool_class(L.crf[e]);
                    out[t0 + j]    = s;
                    n_hit++;
                } else {
                    int k = nm++; // insertion sort, ascending expert
                    while (k > 0 && ms_e[k - 1] > e) {
                        ms_e[k] = ms_e[k - 1];
                        ms_j[k] = ms_j[k - 1];
                        k--;
                    }
                    ms_e[k] = e;
                    ms_j[k] = j;
                }
            }
            n_ms = nm;
        }
        __syncthreads();
        const int nm = n_ms;
        for (int m = 0; m < nm; ++m) {
            unsigned long long bv = 0;
            int                bs = 0x7fffffff;
            for (int k = tid; k < L.pool_n; k += blockDim.x) {
                const int32_t  o = L.pool_owner[k];
                const uint32_t t = L.pool_last[k];
                unsigned long long v;
                if (o < 0) {
                    v = ~0ull;
                } else if (t == tick) {
                    v = o/L.n_expert == L.pool_k ? 0ull : 1ull;
                } else {
                    v = ((unsigned long long) (tick - t) << (7 - L.pool_cls[k])) + 1ull;
                }
                if (v > bv || (v == bv && k < bs)) {
                    bv = v;
                    bs = k;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                const unsigned long long v2 = __shfl_down_sync(0xffffffffu, bv, off);
                const int                s2 = __shfl_down_sync(0xffffffffu, bs, off);
                if (v2 > bv || (v2 == bv && s2 < bs)) {
                    bv = v2;
                    bs = s2;
                }
            }
            if (lane == 0) {
                red_v[warp] = bv;
                red_s[warp] = bs;
            }
            __syncthreads();
            if (tid == 0) {
                for (int w = 1; w < (int) blockDim.x/32; ++w) {
                    if (red_v[w] > bv || (red_v[w] == bv && red_s[w] < bs)) {
                        bv = red_v[w];
                        bs = red_s[w];
                    }
                }
                const int s   = bs;
                const int e   = ms_e[m];
                const int old = L.pool_owner[s];
                if (old >= 0) {
                    L.pool_where[old] = -1;
                }
                L.pool_owner[s] = L.pool_k*L.n_expert + e;
                L.where[e]      = s;
                L.pool_last[s]  = tick;
                L.pool_cls[s]   = qwen4_pool_class(L.crf[e]);
                L.miss[1 + 2*n_miss] = e;
                L.miss[2 + 2*n_miss] = s - L.slot0; // the fetch kernel adds slot0
                out[t0 + ms_j[m]] = s;
                n_miss++;
            }
            __syncthreads();
        }
        __syncthreads(); // every thread has read n_ms before thread 0 writes the next token's
    }
    if (tid == 0) {
        L.miss[0] = n_miss;
        atomicAdd(&L.stats[0], (unsigned long long) n_hit);
        atomicAdd(&L.stats[1], (unsigned long long) n_miss);
        L.lstats[0] += (unsigned long long) n_hit;
        L.lstats[1] += (unsigned long long) n_miss;
    }
}

// prompt mode: a batch too large for the slots of its layer reads the cached experts from their slots and
// the others from the group's staging slots (stage0 + expert), which the fetch kernel fills; the cache is not changed,
// so the experts of generation stay in it; one block, the needed experts are marked in shared memory
// prompt fill (L.fill): an uncached expert the batch needs goes into an empty slot of the layer if there is one
// (ascending experts into ascending empty slots, so a run is repeatable) instead of its staging slot; slots that hold
// an expert are never taken, so a warm cache is not changed; the filled slots carry the layer's current tick
static __global__ void qwen4_nopause_prompt(const qwen4_nopause_layer L, const int32_t * ids, const int n_ids, int32_t * out) {
    __shared__ int8_t  need[QWEN4_NOPAUSE_MAX_EXPERT];  // 0 unused, 1 cached, 2 staged, 3 filled into an empty slot
    __shared__ int32_t slot[QWEN4_NOPAUSE_MAX_EXPERT];  // the slot each needed expert is read from (in out's numbering)
    __shared__ int8_t  empty[QWEN4_NOPAUSE_MAX_EXPERT]; // fill: 1 if the layer's slot is empty (cap <= n_expert)
    __shared__ int    n_miss;
    __shared__ int    n_hit;
    __shared__ int    n_empty;
    for (int e = threadIdx.x; e < L.n_expert; e += blockDim.x) {
        need[e] = 0;
    }
    if (threadIdx.x == 0) {
        n_miss  = 0;
        n_hit   = 0;
        n_empty = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        need[ids[i]] = 1; // every writer of e writes the same value
    }
    const bool fill = L.fill != 0 && L.pool_n == 0 && L.cap <= QWEN4_NOPAUSE_MAX_EXPERT;
    if (fill) {
        for (int k = threadIdx.x; k < L.cap; k += blockDim.x) {
            const bool is_empty = L.owner[k] < 0;
            empty[k] = is_empty ? 1 : 0;
            if (is_empty) {
                atomicAdd(&n_empty, 1);
            }
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < L.n_expert; e += blockDim.x) {
        if (need[e] != 0) {
            const int s = L.where[e];
            need[e] = s >= 0 ? 1 : 2;
            slot[e] = s >= 0 ? (L.pool_n > 0 ? s : L.slot0 + s) : L.stage0 + e; // pooled slots count from the bank start
        }
    }
    __syncthreads();
    if (fill && n_empty > 0 && threadIdx.x == 0) {
        const uint32_t tick = *L.tick; // prompts do not move the tick
        int k = 0;
        for (int e = 0; e < L.n_expert; ++e) {
            if (need[e] != 2) {
                continue;
            }
            while (k < L.cap && !empty[k]) {
                k++;
            }
            if (k == L.cap) {
                break;
            }
            L.owner[k] = e;
            L.where[e] = k;
            L.last[k]  = tick;
            need[e]    = 3;
            slot[e]    = L.slot0 + k;
            k++;
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < L.n_expert; e += blockDim.x) {
        if (need[e] >= 2) {
            const int k = atomicAdd(&n_miss, 1);
            L.miss[1 + 2*k] = e;
            L.miss[2 + 2*k] = slot[e] - L.slot0; // the fetch kernel adds slot0
        } else if (need[e] == 1) {
            atomicAdd(&n_hit, 1);
        }
    }
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        out[i] = slot[ids[i]];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        L.miss[0]   = n_miss;
        L.lstats[2] += (unsigned long long) n_hit;
        L.lstats[3] += (unsigned long long) n_miss;
    }
}

// device threads read the missing experts from pinned host memory over PCIe into their slots, no copy engine
static __global__ void qwen4_nopause_fetch(const qwen4_nopause_layer L) {
    const int nm = L.miss[0];
    if (nm == 0) {
        return;
    }
    size_t per[QWEN4_NOPAUSE_MAX_PROJ];
    size_t total = 0;
    for (int k = 0; k < L.n_proj; ++k) {
        per[k]  = L.esize[k]/16;
        total  += (size_t) nm*per[k];
    }
    for (size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x*blockDim.x) {
        size_t c = i;
        int k = 0;
        while (c >= (size_t) nm*per[k]) {
            c -= (size_t) nm*per[k];
            k++;
        }
        const int    m   = (int) (c/per[k]);
        const size_t off = c - (size_t) m*per[k];
        const size_t e   = (size_t) L.miss[1 + 2*m];
        const size_t s   = (size_t) (L.slot0 + L.miss[2 + 2*m]);
        ((uint4 *) L.bank[k])[s*per[k] + off] = ((const uint4 *) L.host[k])[e*per[k] + off];
    }
}

static const qwen4_nopause_layer * ggml_cuda_qwen4_nopause_layer(const ggml_tensor * op) {
    const qwen4_nopause_layer * L;
    memcpy(&L, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(L));
    return L;
}

static bool ggml_cuda_qwen4_nopause_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    const qwen4_nopause_layer * L = ggml_cuda_qwen4_nopause_layer(op);
    if (L == nullptr || ids == nullptr || ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(ids) || !ggml_is_contiguous(op) || ggml_nelements(ids) != ggml_nelements(op) ||
        ggml_nelements(ids) % L->n_used != 0 || L->n_used > 32 || L->n_proj < 1 || L->n_proj > QWEN4_NOPAUSE_MAX_PROJ) {
        return false;
    }
    // small batches go through the cache, larger ones need the prompt mode
    const bool small = ggml_nelements(ids) <= QWEN4_NOPAUSE_MAX_IDS && ggml_nelements(ids) <= L->cap;
    if (!small && (L->stage0 < 0 || L->n_expert > QWEN4_NOPAUSE_MAX_EXPERT)) {
        return false;
    }
    // the fetch kernel reads the host experts through their host address
    for (int k = 0; k < L->n_proj; ++k) {
        cudaPointerAttributes attr;
        if (cudaPointerGetAttributes(&attr, L->host[k]) != cudaSuccess || attr.type != cudaMemoryTypeHost ||
                attr.devicePointer != L->host[k] || L->esize[k] % 16 != 0) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: host experts %d are not pinned memory at the same device address\n", __func__, k);
            return false;
        }
    }
    return true;
}

static void ggml_cuda_qwen4_nopause(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const qwen4_nopause_layer * L = ggml_cuda_qwen4_nopause_layer(dst);
    const int n_ids = (int) ggml_nelements(dst->src[0]);
    if (n_ids <= QWEN4_NOPAUSE_MAX_IDS && n_ids <= L->cap && L->pool_n > 0) {
        qwen4_nopause_pool<<<1, QWEN4_POOL_THREADS, 0, ctx.stream()>>>(*L, (const int32_t *) dst->src[0]->data, n_ids, (int32_t *) dst->data);
    } else if (n_ids <= QWEN4_NOPAUSE_MAX_IDS && n_ids <= L->cap) {
        qwen4_nopause_lookup<<<1, 32, 0, ctx.stream()>>>(*L, (const int32_t *) dst->src[0]->data, n_ids, (int32_t *) dst->data);
    } else {
        qwen4_nopause_prompt<<<1, 1024, 0, ctx.stream()>>>(*L, (const int32_t *) dst->src[0]->data, n_ids, (int32_t *) dst->data);
    }
    qwen4_nopause_fetch<<<2*ggml_cuda_info().devices[ctx.device].nsm, 256, 0, ctx.stream()>>>(*L);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
    { QWEN4_NOPAUSE_OP_ID,   ggml_cuda_qwen4_nopause_supported,  ggml_cuda_qwen4_nopause  },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
