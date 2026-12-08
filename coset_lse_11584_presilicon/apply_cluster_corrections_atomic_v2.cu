// apply_cluster_corrections_atomic_v2.cu — Unified Pass-2 (64-det, stride=4) + Pass-3 (128-det, stride=6)
// Race-Free Atomic Cluster Write-Back Kernels (sm_86, 0/0 Spills, RED.E.XOR.STRONG.GPU!)
#include <stdint.h>

struct u128_det { uint64_t lo, hi; };

struct ClusterJob64Closed { // sizeof == 5136 B, align == 8
    uint64_t syndrome_mask;
    int32_t  num_vars;
    int32_t  shot_id;
    uint64_t col_check_mask[256];
    uint32_t col_log_mask[256];
    float    abs_llr[256];
    int32_t  global_var_idx[256];
};

struct ClusterJob128Closed { // sizeof == 10776 B, align == 8
    u128_det syndrome_mask;
    int32_t  num_vars;
    int32_t  shot_id;
    u128_det col_check_mask[384];
    uint32_t col_log_mask[384];
    float    abs_llr[384];
    int32_t  global_var_idx[384];
};

extern "C" __global__ void apply_cluster_corrections_atomic_64_kernel(
    const ClusterJob64Closed* __restrict__ jobs,
    const uint64_t* __restrict__ out_err_bitmap,
    const uint8_t*  __restrict__ out_rank_def,
    int32_t num_jobs, int32_t V_words,
    uint32_t* __restrict__ hard_bits
) {
    const int jid = blockIdx.x;
    if (jid >= num_jobs || out_rank_def[jid] != 0u) return;
    const ClusterJob64Closed& job = jobs[jid];
    const uint64_t* bm = out_err_bitmap + static_cast<size_t>(jid) * 4;
    uint32_t* shot_bits = hard_bits + static_cast<size_t>(job.shot_id) * V_words;
    for (int i = threadIdx.x; i < job.num_vars; i += blockDim.x) {
        if (((bm[i >> 6] >> (i & 63)) & 1ull) != 0ull) {
            const int gv = job.global_var_idx[i];
            atomicXor(&shot_bits[gv >> 5], 1u << (gv & 31));
        }
    }
}

extern "C" __global__ void apply_cluster_corrections_atomic_128_kernel(
    const ClusterJob128Closed* __restrict__ jobs,
    const uint64_t* __restrict__ out_err_bitmap,
    const uint8_t*  __restrict__ out_rank_def,
    int32_t num_jobs, int32_t V_words,
    uint32_t* __restrict__ hard_bits
) {
    const int jid = blockIdx.x;
    if (jid >= num_jobs || out_rank_def[jid] != 0u) return;
    const ClusterJob128Closed& job = jobs[jid];
    const uint64_t* bm = out_err_bitmap + static_cast<size_t>(jid) * 6;
    uint32_t* shot_bits = hard_bits + static_cast<size_t>(job.shot_id) * V_words;
    for (int i = threadIdx.x; i < job.num_vars; i += blockDim.x) {
        if (((bm[i >> 6] >> (i & 63)) & 1ull) != 0ull) {
            const int gv = job.global_var_idx[i];
            atomicXor(&shot_bits[gv >> 5], 1u << (gv & 31));
        }
    }
}
