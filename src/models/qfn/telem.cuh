#pragma once
// Zero-overhead CUDA-Graph-safe live telemetry for QEngine (Qwen4-35B-A3B / Flash-Next).
// V2 Architecture (<1% overhead even at 300+ tok/s with DFlash2 & CUDA Graphs):
//   - Mode 0 (OFF): 0 telemetry work -> strictly 0.000% overhead.
//   - Mode 1 (FAST): Fused directly into k_route_f's tail (0 extra kernel launches on layers 0..39!)
//     staging 320-byte records into L2-cached VRAM (telem_stage_d_[41], 13 KB total).
//     At Layer 39 (once per step), a single coalesced 128-bit uint4 burst kernel (k_telem_flush)
//     streams all 40 records (12.8 KB = 800 uint4s) to mapped host RAM with ONE __threadfence_system().
//   - Mode 2 (FULL): Stages routing + x_norm + 4x Hyper-Connection norms + steering dot-product into
//     L2-cached VRAM (zero PCIe traffic per layer), then flushes all 40 layers in the same 1-shot burst.

#include <cstdint>
#include <cstddef>

// Included inside `namespace flash` from engine.h.

constexpr uint32_t kTelemMagic   = 0x51544C31u; // 'QTL1'
constexpr uint32_t kTelemVersion = 1u;
constexpr int      kTelemMaxRows = 8;
constexpr int      kTelemMaxK    = 8;           // Qwen4-35B TOPK=8 (all routed experts captured)
constexpr uint32_t kTelemRingCap = 16384u;      // Power of 2 (~400 full 40-layer decode steps, 5 MB)

// Flags in TelemRec::flags
constexpr uint8_t kTelemFlagPrefill  = 1u << 0;
constexpr uint8_t kTelemFlagFullAttn = 1u << 1;
constexpr uint8_t kTelemFlagMtp      = 1u << 2;
constexpr uint8_t kTelemFlagSteer    = 1u << 3;
constexpr uint8_t kTelemFlagFullMode = 1u << 4;
constexpr uint8_t kTelemFlagPle      = 1u << 5;

// Residency codes in TelemRec::exp_res[r][k] and TelemCtrl::exp_residency[li][e]
constexpr uint8_t kTelemResCold   = 0u; // Host RAM (PCIe fetch / cold miss)
constexpr uint8_t kTelemResCached = 1u; // Dynamically cached in VRAM (expert cache hit)
constexpr uint8_t kTelemResPinned = 2u; // Permanently resident in VRAM
constexpr uint8_t kTelemResRemote = 3u; // Owned by peer GPU (multi-GPU EP)

struct alignas(16) TelemRec {
    uint32_t seq;         // 1-based monotonic sequence (stamped by k_telem_flush before fence)
    uint32_t step;        // GPU *stepc_
    uint64_t t_ns;        // GPU %globaltimer nanoseconds
    uint16_t layer;       // 0..LAYERS-1, or LAYERS for MTP
    uint8_t  rows;        // recorded rows (1..8)
    uint8_t  flags;       // kTelemFlag*
    uint32_t m_total;     // actual batch/chunk row count m
    // Layer-level scalar telemetry (row 0 summary)
    float    x_norm;      // L2 norm of MoE input x_ [mode >= 2]
    float    hc_norm[4];  // L2 norms of 4 HC residual streams R_[0..3] [mode >= 2]
    float    router_ent;  // Normalized Shannon entropy of row 0 top-K weights (0..1)
    float    sh_gate;     // Shared expert sigmoid gate gsh_[0] (0..1)
    float    steer_dot;   // Dot product <x_, steer_vec[layer]> [mode >= 2 & steer loaded]
    float    top1_wt;     // Row 0 top-1 expert routing weight
    uint32_t cold_hits;   // Number of cold (host-RAM) expert picks across recorded rows
    // Routing picks for up to 8 rows (covers DFlash2/MTP speculative verify bursts)
    uint16_t exp_id[kTelemMaxRows][kTelemMaxK];  // 128 B
    uint8_t  exp_wt[kTelemMaxRows][kTelemMaxK];  // 64 B (round(weight * 255))
    uint8_t  exp_res[kTelemMaxRows][kTelemMaxK]; // 64 B (kTelemRes*)
};
static_assert(sizeof(TelemRec) == 320, "TelemRec ABI size must stay 320 bytes");
static_assert(sizeof(TelemRec) % 16 == 0, "TelemRec must be 16-byte aligned for uint4 burst copy");

struct alignas(64) TelemCtrl {
    uint32_t magic;
    uint32_t version;
    uint32_t layers;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t ple_layer;
    uint32_t ring_cap;
    uint32_t rec_bytes;
    volatile uint32_t mode;       // 0=OFF, 1=FAST, 2=FULL
    volatile uint32_t write_seq;  // latest published sequence number (monotonic)
    uint32_t full_attn_mask_lo;   // bitmask of full-attention layers (0..31)
    uint32_t full_attn_mask_hi;   // bitmask of full-attention layers (32..63)
    uint32_t steer_loaded;        // 1 if steering vectors are loaded on GPU
    uint32_t ec_enabled;          // 1 if dynamic expert cache is active
    uint32_t _pad[2];
    // Lock-free expert-cache summary published periodically on worker thread (never stalls GPU):
    // [dec_steps, dec_touch, dec_miss, copies, resident, ncold, live_slots, slots, pf_touch, pf_miss]
    int64_t  ec_stats[10];
    // Static/dynamic residency map snapshot [LAYERS][NE] updated on host (zero GPU overhead)
    uint8_t  exp_residency[64][512]; // fixed max dims for stable ABI (only [layers][num_experts] valid)
};

#if defined(__CUDACC__) && defined(FLASH_TELEM_KERNELS)
__device__ __forceinline__ uint64_t telem_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Inline helper fused into k_route_f's tail (zero extra kernel launches on layers 0..39 in FAST mode!).
// Runs inside k_route_f's single last block (512 threads), writes ONLY to L2-cached VRAM `rec`.
__device__ __forceinline__ void telem_stage_in_route_f(
    TelemRec* __restrict__ rec,
    const int* __restrict__ gsel,
    const float* __restrict__ gw,
    const float* __restrict__ gsh,
    const int* __restrict__ gmap,
    const ColdTab& ct,
    int ndev,
    const unsigned* __restrict__ stepc,
    int m,
    int layer,
    uint8_t flags,
    int tid)
{
    __shared__ uint32_t s_cold;
    __shared__ float    s_ent;
    __shared__ float    s_top1;
    if (tid == 0) { s_cold = 0u; s_ent = 0.f; s_top1 = 0.f; }
    __syncthreads();

    if (tid < 64) {
        const int rm = m < kTelemMaxRows ? m : kTelemMaxRows;
        const int tk = TOPK < kTelemMaxK ? TOPK : kTelemMaxK;
        const int r = tid / kTelemMaxK;
        const int k = tid % kTelemMaxK;
        uint16_t eid = 0;
        uint8_t ewt = 0;
        uint8_t eres = kTelemResPinned;
        float wf = 0.f;
        if (r < rm && k < tk) {
            const int id = gsel[r * TOPK + k];
            wf = gw[r * TOPK + k];
            eid = (uint16_t)(id >= 0 && id < NE ? id : 0);
            int q = __float2int_rn(wf * 255.f);
            ewt = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
            if (gmap) {
                const int li = gmap[eid * NGRP];
                if (li < 0) eres = kTelemResRemote;
                else if (li >= ndev) {
                    if (ct.ptr) {
                        const uintptr_t p = ct.ptr[li - ndev];
                        eres = (p & 1) ? kTelemResCold : kTelemResCached;
                    } else {
                        eres = kTelemResCold;
                    }
                }
            }
            if (eres == kTelemResCold) atomicAdd(&s_cold, 1u);
        }
        rec->exp_id[r][k] = eid;
        rec->exp_wt[r][k] = ewt;
        rec->exp_res[r][k] = eres;

        if (tid < 32) {
            float term = 0.f;
            if (tid < tk) {
                const float w0 = fmaxf(wf, 1e-7f);
                term = -wf * __logf(w0);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                term += __shfl_xor_sync(0xffffffffu, term, off);
            if (tid == 0) {
                s_ent = term * (1.f / __logf((float)tk));
                s_top1 = wf;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        rec->seq        = 0u;
        rec->step       = stepc ? *stepc : 0u;
        rec->t_ns       = telem_globaltimer();
        rec->layer      = (uint16_t)layer;
        rec->rows       = (uint8_t)(m < kTelemMaxRows ? m : kTelemMaxRows);
        rec->flags      = flags;
        rec->m_total    = (uint32_t)m;
        rec->x_norm     = 0.f;
        rec->hc_norm[0] = 0.f;
        rec->hc_norm[1] = 0.f;
        rec->hc_norm[2] = 0.f;
        rec->hc_norm[3] = 0.f;
        rec->router_ent = s_ent;
        rec->sh_gate    = gsh ? gsh[0] : 0.f;
        rec->steer_dot  = 0.f;
        rec->top1_wt    = s_top1;
        rec->cold_hits  = s_cold;
    }
}

// Fast-path staging kernel (for prefill / m > 8 batched paths): writes ONLY to L2-cached VRAM `rec`.
__global__ void __launch_bounds__(64) k_telem_fast(
    const int* __restrict__ gsel,
    const float* __restrict__ gw,
    const float* __restrict__ gsh,
    const int* __restrict__ gmap,
    ColdTab ct,
    int ndev,
    const unsigned* __restrict__ stepc,
    TelemRec* __restrict__ rec,
    int m,
    int layer,
    uint8_t flags)
{
    __shared__ uint32_t s_cold;
    __shared__ float    s_ent;
    __shared__ float    s_top1;
    const int tid = threadIdx.x;
    const int rm = m < kTelemMaxRows ? m : kTelemMaxRows;
    const int stride = (m > kTelemMaxRows) ? (m / kTelemMaxRows) : 1;
    const int tk = TOPK < kTelemMaxK ? TOPK : kTelemMaxK;

    if (tid == 0) { s_cold = 0u; s_ent = 0.f; s_top1 = 0.f; }
    __syncthreads();

    const int r = tid / kTelemMaxK;
    const int k = tid % kTelemMaxK;
    uint16_t eid = 0;
    uint8_t ewt = 0;
    uint8_t eres = kTelemResPinned;
    float wf = 0.f;

    if (r < rm && k < tk) {
        const int src_r = (m > kTelemMaxRows) ? (r * stride) : r;
        const int id = gsel[src_r * TOPK + k];
        wf = gw[src_r * TOPK + k];
        eid = (uint16_t)(id >= 0 && id < NE ? id : 0);
        int q = __float2int_rn(wf * 255.f);
        ewt = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
        if (gmap) {
            const int li = gmap[eid * NGRP];
            if (li < 0) eres = kTelemResRemote;
            else if (li >= ndev) {
                if (ct.ptr) {
                    const uintptr_t p = ct.ptr[li - ndev];
                    eres = (p & 1) ? kTelemResCold : kTelemResCached;
                } else {
                    eres = kTelemResCold;
                }
            }
        }
        if (eres == kTelemResCold) atomicAdd(&s_cold, 1u);
    }
    rec->exp_id[r][k] = eid;
    rec->exp_wt[r][k] = ewt;
    rec->exp_res[r][k] = eres;

    if (tid < 32) {
        float term = 0.f;
        if (tid < tk) {
            const float w0 = fmaxf(wf, 1e-7f);
            term = -wf * __logf(w0);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            term += __shfl_xor_sync(0xffffffffu, term, off);
        if (tid == 0) {
            s_ent = term * (1.f / __logf((float)tk));
            s_top1 = wf;
        }
    }
    __syncthreads();

    if (tid == 0) {
        rec->seq        = 0u;
        rec->step       = stepc ? *stepc : 0u;
        rec->t_ns       = telem_globaltimer();
        rec->layer      = (uint16_t)layer;
        rec->rows       = (uint8_t)rm;
        rec->flags      = flags;
        rec->m_total    = (uint32_t)m;
        rec->x_norm     = 0.f;
        rec->hc_norm[0] = 0.f;
        rec->hc_norm[1] = 0.f;
        rec->hc_norm[2] = 0.f;
        rec->hc_norm[3] = 0.f;
        rec->router_ent = s_ent;
        rec->sh_gate    = gsh ? gsh[0] : 0.f;
        rec->steer_dot  = 0.f;
        rec->top1_wt    = s_top1;
        rec->cold_hits  = s_cold;
    }
}

// Full staging kernel (mode == 2): writes ONLY to L2-cached VRAM `rec` (zero PCIe traffic per layer!).
__global__ void __launch_bounds__(256) k_telem_full(
    const int* __restrict__ gsel,
    const float* __restrict__ gw,
    const float* __restrict__ gsh,
    const int* __restrict__ gmap,
    ColdTab ct,
    int ndev,
    const bf16* __restrict__ x,
    const float* __restrict__ R,
    const float* __restrict__ steer_dir,
    const unsigned* __restrict__ stepc,
    TelemRec* __restrict__ rec,
    int m,
    int layer,
    uint8_t flags)
{
    __shared__ uint32_t s_cold;
    __shared__ float    s_ent;
    __shared__ float    s_top1;
    __shared__ float    s_red[8][6];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rm = m < kTelemMaxRows ? m : kTelemMaxRows;
    const int stride = (m > kTelemMaxRows) ? (m / kTelemMaxRows) : 1;
    const int tk = TOPK < kTelemMaxK ? TOPK : kTelemMaxK;

    if (tid == 0) { s_cold = 0u; s_ent = 0.f; s_top1 = 0.f; }
    __syncthreads();

    if (tid < 64) {
        const int r = tid / kTelemMaxK;
        const int k = tid % kTelemMaxK;
        uint16_t eid = 0;
        uint8_t ewt = 0;
        uint8_t eres = kTelemResPinned;
        float wf = 0.f;
        if (r < rm && k < tk) {
            const int src_r = (m > kTelemMaxRows) ? (r * stride) : r;
            const int id = gsel[src_r * TOPK + k];
            wf = gw[src_r * TOPK + k];
            eid = (uint16_t)(id >= 0 && id < NE ? id : 0);
            int q = __float2int_rn(wf * 255.f);
            ewt = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
            if (gmap) {
                const int li = gmap[eid * NGRP];
                if (li < 0) eres = kTelemResRemote;
                else if (li >= ndev) {
                    if (ct.ptr) {
                        const uintptr_t p = ct.ptr[li - ndev];
                        eres = (p & 1) ? kTelemResCold : kTelemResCached;
                    } else {
                        eres = kTelemResCold;
                    }
                }
            }
            if (eres == kTelemResCold) atomicAdd(&s_cold, 1u);
        }
        rec->exp_id[r][k] = eid;
        rec->exp_wt[r][k] = ewt;
        rec->exp_res[r][k] = eres;

        if (tid < 32) {
            float term = 0.f;
            if (tid < tk) {
                const float w0 = fmaxf(wf, 1e-7f);
                term = -wf * __logf(w0);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                term += __shfl_xor_sync(0xffffffffu, term, off);
            if (tid == 0) {
                s_ent = term * (1.f / __logf((float)tk));
                s_top1 = wf;
            }
        }
    }

    float x_sq = 0.f, s_dot = 0.f;
    float hc_sq[4] = {0.f, 0.f, 0.f, 0.f};
    if (x) {
        for (int d = tid; d < H; d += 256) {
            const float xv = __bfloat162float(x[d]);
            x_sq += xv * xv;
            if (steer_dir) s_dot += xv * steer_dir[d];
        }
    }
    if (R) {
        for (int d = tid; d < H; d += 256) {
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const float rv = R[s * H + d];
                hc_sq[s] += rv * rv;
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x_sq     += __shfl_xor_sync(0xffffffffu, x_sq, off);
        hc_sq[0] += __shfl_xor_sync(0xffffffffu, hc_sq[0], off);
        hc_sq[1] += __shfl_xor_sync(0xffffffffu, hc_sq[1], off);
        hc_sq[2] += __shfl_xor_sync(0xffffffffu, hc_sq[2], off);
        hc_sq[3] += __shfl_xor_sync(0xffffffffu, hc_sq[3], off);
        s_dot    += __shfl_xor_sync(0xffffffffu, s_dot, off);
    }
    if (lane == 0) {
        s_red[warp][0] = x_sq;
        s_red[warp][1] = hc_sq[0];
        s_red[warp][2] = hc_sq[1];
        s_red[warp][3] = hc_sq[2];
        s_red[warp][4] = hc_sq[3];
        s_red[warp][5] = s_dot;
    }
    __syncthreads();

    if (tid == 0) {
        float tot[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < 8; w++)
            for (int j = 0; j < 6; j++) tot[j] += s_red[w][j];

        rec->seq        = 0u;
        rec->step       = stepc ? *stepc : 0u;
        rec->t_ns       = telem_globaltimer();
        rec->layer      = (uint16_t)layer;
        rec->rows       = (uint8_t)rm;
        rec->flags      = flags | kTelemFlagFullMode;
        rec->m_total    = (uint32_t)m;
        rec->x_norm     = sqrtf(tot[0]);
        rec->hc_norm[0] = sqrtf(tot[1]);
        rec->hc_norm[1] = sqrtf(tot[2]);
        rec->hc_norm[2] = sqrtf(tot[3]);
        rec->hc_norm[3] = sqrtf(tot[4]);
        rec->router_ent = s_ent;
        rec->sh_gate    = gsh ? gsh[0] : 0.f;
        rec->steer_dot  = tot[5];
        rec->top1_wt    = s_top1;
        rec->cold_hits  = s_cold;
    }
}

// Single-shot coalesced 128-bit (uint4) burst flush from L2 VRAM staging buffer to mapped host ring.
// Launches ONCE per decode step (at Layer 39): 40 x 320 B = 12.8 KB = 800 coalesced uint4 writes (~12 us total!).
__global__ void __launch_bounds__(256) k_telem_flush(
    const TelemRec* __restrict__ stage,
    int n_recs,
    unsigned* __restrict__ d_seq,
    TelemCtrl* __restrict__ ctrl,
    TelemRec* __restrict__ ring)
{
    __shared__ uint32_t s_base;
    const int tid = threadIdx.x;
    if (tid == 0) s_base = atomicAdd(d_seq, (unsigned)n_recs);
    __syncthreads();

    constexpr int kU4PerRec = sizeof(TelemRec) / sizeof(uint4); // 20
    const int total_u4 = n_recs * kU4PerRec;
    const uint32_t base = s_base;

    for (int i = tid; i < total_u4; i += 256) {
        const int r = i / kU4PerRec;
        const int w = i % kU4PerRec;
        const uint32_t dst_slot = (base + (uint32_t)r) & (kTelemRingCap - 1u);
        uint4 v = reinterpret_cast<const uint4*>(stage + r)[w];
        if (w == 0) v.x = base + (uint32_t)r + 1u; // stamp monotonic 1-based seq in word 0!
        reinterpret_cast<uint4*>(ring + dst_slot)[w] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        ctrl->write_seq = base + (uint32_t)n_recs;
    }
}
#endif // __CUDACC__ && FLASH_TELEM_KERNELS
