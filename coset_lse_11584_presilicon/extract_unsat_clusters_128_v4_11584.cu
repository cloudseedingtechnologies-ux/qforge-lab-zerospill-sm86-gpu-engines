// QForge / Antigravity — Pass-3 128-Detector Closed-Interior Cluster Extractor (`extract_unsat_clusters_128_closed.cu`)
// Bit-packed `uint32_t* hard_bits` unified ABI (matches `apply_cluster_corrections_atomic_128_kernel` directly!),
// MAX_M_V3 = 11584 (covers IBM-Gross, Champ1, Symons-192, SL(2,5) [[240,12]] 2880 dets!), MAX_C128 = 128, MAX_V128 = 384.
// Strict closed-interior admission (`forall c2 in v2c[v], c2 in comp`) -> 0 boundary leaks (Lean Proof #10)!
#include <stdint.h>
#include <float.h>
#include <math.h>

constexpr int MAX_M_V3 = 11584;
constexpr int MAX_C128 = 128;
constexpr int MAX_V128 = 384;

struct u128_det { uint64_t lo, hi; };

struct ClusterJob128Closed { // sizeof == 10776 B, align == 8
    u128_det syndrome_mask;
    int32_t  num_vars;
    int32_t  shot_id;
    u128_det col_check_mask[MAX_V128];
    uint32_t col_log_mask[MAX_V128];
    float    abs_llr[MAX_V128];
    int32_t  global_var_idx[MAX_V128];
};

__device__ __forceinline__ void u128_set_bit(u128_det& a, int r) {
    if (r < 64) a.lo |= (1ull << r);
    else        a.hi |= (1ull << (r - 64));
}

extern "C" __global__ void __launch_bounds__(128, 3)
extract_unsat_clusters_128_v4_11584_kernel(
    const int32_t* __restrict__ unconv_shots, int32_t num_unconv,
    int32_t M_det, int32_t V_faults, int32_t V_words,
    const uint8_t*  __restrict__ syndromes,
    const uint32_t* __restrict__ hard_bits,    // Unified bit-packed hard decision [num_shots * V_words]
    const float*    __restrict__ post_buf,
    const uint32_t* __restrict__ var_log_mask,
    const int32_t*  __restrict__ c2v_off, const int32_t* __restrict__ c2v_idx,
    const int32_t*  __restrict__ v2c_off, const int32_t* __restrict__ v2c_idx,
    ClusterJob128Closed* __restrict__ jobs128, int32_t* __restrict__ cnt128, int32_t cap128,
    uint8_t* __restrict__ shot_needs_cpu_fb,
    float early_stop_llr
) {
    if (blockIdx.x >= num_unconv) return;
    const int tid  = threadIdx.x;
    const int shot = unconv_shots[blockIdx.x];
    if (M_det > MAX_M_V3) { if (tid == 0) shot_needs_cpu_fb[shot] = 1u; return; }

    __shared__ uint8_t s_unsat[MAX_M_V3];       // 11,584 B
    __shared__ uint8_t s_in_comp[MAX_M_V3];     // 11,584 B
    __shared__ int16_t s_comp_c[MAX_C128];      //   256 B
    __shared__ int32_t s_cand_v[MAX_V128];      // 1,536 B
    __shared__ float   s_cand_llr[MAX_V128];    // 1,536 B
    __shared__ int32_t s_nc, s_nv, s_ovf, s_slot; //  16 B -> Total = 26,512 B (< 48 KB!) << 48 KB!

    const uint8_t*  syn_s = syndromes + static_cast<size_t>(shot) * static_cast<size_t>(M_det);
    const uint32_t* hb_s  = hard_bits + static_cast<size_t>(shot) * static_cast<size_t>(V_words);
    const float*    llr_s = post_buf  + static_cast<size_t>(shot) * static_cast<size_t>(V_faults);

    // STEP 1: Compute residual syndrome of bit-packed `hard_bits`
    for (int c = tid; c < M_det; c += blockDim.x) {
        uint8_t par = syn_s[c];
        for (int e = c2v_off[c]; e < c2v_off[c + 1]; ++e) {
            const int v = c2v_idx[e];
            par ^= static_cast<uint8_t>((hb_s[v >> 5] >> (v & 31)) & 1u);
        }
        s_unsat[c]   = par & 1u;
        s_in_comp[c] = 0u;
    }
    if (tid == 0) s_ovf = 0;
    __syncthreads();

    for (int seed = 0; seed < M_det; ++seed) {
        if (s_unsat[seed] == 0u || s_in_comp[seed] != 0u) continue;

        if (tid == 0) {
            s_comp_c[0]     = static_cast<int16_t>(seed);
            s_in_comp[seed] = 2u;
            s_nc = 1;
            for (int grow = 0; grow < (MAX_C128 - 1) && s_nc < MAX_C128; ++grow) {
                int   best_c   = -1;
                float best_key = FLT_MAX;
                for (int i = 0; i < s_nc; ++i) {
                    const int c = s_comp_c[i];
                    for (int e = c2v_off[c]; e < c2v_off[c + 1]; ++e) {
                        const int v = c2v_idx[e];
                        const float w = fabsf(llr_s[v]);
                        for (int k = v2c_off[v]; k < v2c_off[v + 1]; ++k) {
                            const int c2 = v2c_idx[k];
                            if (s_in_comp[c2] != 0u) continue;
                            const float key = s_unsat[c2] ? (w - 1000.0f) : w;
                            if (key < best_key) { best_key = key; best_c = c2; }
                        }
                    }
                }
                if (best_c < 0 || (best_key > early_stop_llr && s_nc >= 64)) break;
                s_in_comp[best_c] = 2u;
                s_comp_c[s_nc++]  = static_cast<int16_t>(best_c);
            }
            s_nv = 0;
        }
        __syncthreads();

        // STEP 2: Strict Closed-Interior Variable Admission (Zero Boundary Leak by Proof #10!)
        if (tid == 0) {
            for (int i = 0; i < s_nc; ++i) {
                const int c = s_comp_c[i];
                for (int e = c2v_off[c]; e < c2v_off[c + 1]; ++e) {
                    const int v = c2v_idx[e];
                    int min_c = c;
                    bool all_inside = true;
                    for (int k = v2c_off[v]; k < v2c_off[v + 1]; ++k) {
                        const int c2 = v2c_idx[k];
                        if (s_in_comp[c2] != 2u) { all_inside = false; break; }
                        if (c2 < min_c) min_c = c2;
                    }
                    if (!all_inside || min_c != c) continue;
                    const float av = fabsf(llr_s[v]);
                    if (s_nv < MAX_V128 || av < s_cand_llr[MAX_V128 - 1]) {
                        int pos = (s_nv < MAX_V128) ? s_nv++ : (MAX_V128 - 1);
                        while (pos > 0 && s_cand_llr[pos - 1] > av) {
                            s_cand_llr[pos] = s_cand_llr[pos - 1];
                            s_cand_v[pos]   = s_cand_v[pos - 1];
                            --pos;
                        }
                        s_cand_llr[pos] = av;
                        s_cand_v[pos]   = v;
                    }
                }
            }
            for (int i = 0; i < s_nc; ++i) {
                const int c = s_comp_c[i];
                s_in_comp[c] = s_unsat[c] ? 1u : 0u;
            }
        }
        __syncthreads();

        if (tid == 0) s_slot = atomicAdd(cnt128, 1);
        __syncthreads();
        const int32_t slot = s_slot;
        if (slot < cap128) {
            const int nc = s_nc, nv = s_nv;
            if (tid == 0) {
                u128_det smask{0ull, 0ull};
                for (int r = 0; r < nc; ++r) {
                    if (s_unsat[s_comp_c[r]]) u128_set_bit(smask, r);
                }
                jobs128[slot].syndrome_mask = smask;
                jobs128[slot].num_vars      = nv;
                jobs128[slot].shot_id       = shot;
            }
            for (int idx = tid; idx < nv; idx += blockDim.x) {
                const int gv = s_cand_v[idx];
                u128_det cm{0ull, 0ull};
                for (int k = v2c_off[gv]; k < v2c_off[gv + 1]; ++k) {
                    const int c2 = v2c_idx[k];
                    for (int r = 0; r < nc; ++r) {
                        if (s_comp_c[r] == c2) { u128_set_bit(cm, r); break; }
                    }
                }
                jobs128[slot].col_check_mask[idx] = cm;
                jobs128[slot].col_log_mask[idx]   = var_log_mask[gv];
                jobs128[slot].abs_llr[idx]        = s_cand_llr[idx];
                jobs128[slot].global_var_idx[idx] = gv;
            }
        } else if (tid == 0) {
            s_ovf = 1;
        }
        __syncthreads();
    }
    if (tid == 0) shot_needs_cpu_fb[shot] = static_cast<uint8_t>(s_ovf);
}
