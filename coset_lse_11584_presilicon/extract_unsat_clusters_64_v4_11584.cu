// extract_unsat_clusters_64_v3.cu — Unified Bit-Packed 64-Det Closed-Hull Extractor (sm_86, 0/0 Spills!)
#include <stdint.h>
#include <float.h>
#include <math.h>

constexpr int MAX_M_V3  = 11584;
constexpr int MAX_V64_3 = 256;

struct ClusterJob64Closed { // Exact ABI match: sizeof == 5136 B, align == 8
    uint64_t syndrome_mask;
    int32_t  num_vars;
    int32_t  shot_id;
    uint64_t col_check_mask[MAX_V64_3];
    uint32_t col_log_mask[MAX_V64_3];
    float    abs_llr[MAX_V64_3];
    int32_t  global_var_idx[MAX_V64_3];
};

extern "C" __global__ void __launch_bounds__(128, 4)
extract_unsat_clusters_64_v4_11584_kernel(
    const int32_t*  __restrict__ unconv_shots, int32_t num_unconv,
    int32_t M_det, int32_t V_faults,
    const uint8_t*  __restrict__ syndromes,
    uint32_t*       __restrict__ hard_bits,     // Bit-packed: [num_shots * V_words], V_words = (V_faults + 31) >> 5
    const float*    __restrict__ post_buf,
    const float*    __restrict__ cesaro_buf,    // Pass nullptr on Pass 2 to skip Step 0 after Pass-1 atomicXor!
    const uint32_t* __restrict__ var_log_mask,
    const int32_t*  __restrict__ c2v_off, const int32_t* __restrict__ c2v_idx,
    const int32_t*  __restrict__ v2c_off, const int32_t* __restrict__ v2c_idx,
    ClusterJob64Closed* __restrict__ jobs64, int32_t* __restrict__ cnt64, int32_t cap64,
    uint8_t*        __restrict__ shot_needs_pass2,
    float early_stop_llr                        // Pass 1: 4.5f | Pass 2 (Arm 4/5): FLT_MAX
) {
    if (blockIdx.x >= num_unconv) return;
    const int tid  = threadIdx.x;
    const int shot = unconv_shots[blockIdx.x];

    if (M_det > MAX_M_V3) {
        if (tid == 0) shot_needs_pass2[shot] = 1u;
        return;
    }

    __shared__ uint8_t s_unsat[MAX_M_V3];    // 11,584 B
    __shared__ uint8_t s_in_comp[MAX_M_V3];  // 11,584 B
    __shared__ int16_t s_comp_c[64];         //   128 B
    __shared__ int32_t s_cand_v[MAX_V64_3];  // 1,024 B
    __shared__ float   s_cand_llr[MAX_V64_3];// 1,024 B
    __shared__ int32_t s_nc, s_nv, s_ovf, s_slot; // 16 B (Total = 25,360 B (< 48 KB!) < 48 KB!)

    const int32_t  V_words = (V_faults + 31) >> 5;
    const uint8_t* syn_s   = syndromes + static_cast<size_t>(shot) * M_det;
    uint32_t*      hrd_s   = hard_bits + static_cast<size_t>(shot) * V_words;
    const float*   llr_s   = post_buf  + static_cast<size_t>(shot) * V_faults;

    // STEP 0: Race-Free Bit-Packed Cesaro Rescue via Warp `__ballot_sync` Word Stores
    if (cesaro_buf != nullptr) {
        const float* ces_s = cesaro_buf + static_cast<size_t>(shot) * V_faults;
        int local_ces_bad = 0;
        for (int c = tid; c < M_det; c += blockDim.x) {
            uint8_t par = syn_s[c];
            for (int e = c2v_off[c]; e < c2v_off[c + 1]; ++e) {
                if (ces_s[c2v_idx[e]] < 0.0f) par ^= 1u;
            }
            if ((par & 1u) != 0u) local_ces_bad = 1;
        }
        if (__syncthreads_or(local_ces_bad) == 0) {
            const int wid       = tid >> 5;
            const int lane      = tid & 31;
            const int num_warps = blockDim.x >> 5;
            for (int w = wid; w < V_words; w += num_warps) {
                const int  v       = (w << 5) + lane;
                const bool bit_one = (v < V_faults) && (ces_s[v] < 0.0f);
                const uint32_t packed_word = __ballot_sync(0xffffffffu, bit_one);
                if (lane == 0) hrd_s[w] = packed_word;
            }
            if (tid == 0) shot_needs_pass2[shot] = 0u;
            return;
        }
    }

    // STEP 1: Compute residual unsatisfied detectors from bit-packed `hrd_s`
    for (int c = tid; c < M_det; c += blockDim.x) {
        uint8_t par = syn_s[c];
        for (int e = c2v_off[c]; e < c2v_off[c + 1]; ++e) {
            const int v = c2v_idx[e];
            par ^= static_cast<uint8_t>((hrd_s[v >> 5] >> (v & 31)) & 1u);
        }
        s_unsat[c]   = par & 1u;
        s_in_comp[c] = 0u;
    }
    if (tid == 0) s_ovf = 0;
    __syncthreads();

    // STEP 2: Greedy Closed-Hull Growth (up to 64 detectors) + Strict Closed-Interior Admission
    for (int seed = 0; seed < M_det; ++seed) {
        if (s_unsat[seed] == 0u || s_in_comp[seed] != 0u) continue;

        if (tid == 0) {
            s_comp_c[0]     = static_cast<int16_t>(seed);
            s_in_comp[seed] = 2u;
            int nc = 1;
            for (int grow = 0; grow < 63 && nc < 64; ++grow) {
                int   best_c   = -1;
                float best_key = FLT_MAX;
                for (int i = 0; i < nc; ++i) {
                    const int c = s_comp_c[i];
                    for (int e = c2v_off[c]; e < c2v_off[c + 1]; ++e) {
                        const int   v = c2v_idx[e];
                        const float w = fabsf(llr_s[v]);
                        for (int k = v2c_off[v]; k < v2c_off[v + 1]; ++k) {
                            const int c2 = v2c_idx[k];
                            if (s_in_comp[c2] != 0u) continue;
                            const float key = (s_unsat[c2] != 0u) ? (w - 1000.0f) : w;
                            if (key < best_key) { best_key = key; best_c = c2; }
                        }
                    }
                }
                if (best_c < 0 || (best_key > early_stop_llr && nc >= 28)) break;
                s_in_comp[best_c] = 2u;
                s_comp_c[nc++]    = static_cast<int16_t>(best_c);
            }
            s_nc = nc;

            // Strict closed-interior variable admission (`forall c2 in v2c[v], s_in_comp[c2] == 2u`)
            int nv = 0;
            for (int i = 0; i < nc; ++i) {
                const int c = s_comp_c[i];
                for (int e = c2v_off[c]; e < c2v_off[c + 1]; ++e) {
                    const int v = c2v_idx[e];
                    int  min_c      = c;
                    bool all_inside = true;
                    for (int k = v2c_off[v]; k < v2c_off[v + 1]; ++k) {
                        const int c2 = v2c_idx[k];
                        if (s_in_comp[c2] != 2u) { all_inside = false; break; }
                        if (c2 < min_c) min_c = c2;
                    }
                    if (!all_inside || min_c != c) continue;

                    const float av = fabsf(llr_s[v]);
                    if (nv < MAX_V64_3 || av < s_cand_llr[MAX_V64_3 - 1]) {
                        int pos = (nv < MAX_V64_3) ? nv++ : (MAX_V64_3 - 1);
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
            s_nv = nv;
            for (int i = 0; i < nc; ++i) {
                const int c = s_comp_c[i];
                s_in_comp[c] = (s_unsat[c] != 0u) ? 1u : 0u;
            }
            s_slot = atomicAdd(cnt64, 1);
        }
        __syncthreads();

        const int slot = s_slot;
        const int nc   = s_nc;
        const int nv   = s_nv;
        if (slot < cap64) {
            if (tid == 0) {
                uint64_t smask = 0ull;
                for (int r = 0; r < nc; ++r) {
                    if (s_unsat[s_comp_c[r]] != 0u) smask |= (1ull << r);
                }
                jobs64[slot].syndrome_mask = smask;
                jobs64[slot].num_vars      = nv;
                jobs64[slot].shot_id       = shot;
            }
            for (int idx = tid; idx < nv; idx += blockDim.x) {
                const int gv = s_cand_v[idx];
                uint64_t cm = 0ull;
                for (int k = v2c_off[gv]; k < v2c_off[gv + 1]; ++k) {
                    const int c2 = v2c_idx[k];
                    for (int r = 0; r < nc; ++r) {
                        if (s_comp_c[r] == c2) { cm |= (1ull << r); break; }
                    }
                }
                jobs64[slot].col_check_mask[idx] = cm;
                jobs64[slot].col_log_mask[idx]   = var_log_mask[gv];
                jobs64[slot].abs_llr[idx]        = s_cand_llr[idx];
                jobs64[slot].global_var_idx[idx] = gv;
            }
        } else if (tid == 0) {
            s_ovf = 1;
        }
        __syncthreads();
    }

    if (tid == 0) shot_needs_pass2[shot] = static_cast<uint8_t>(s_ovf);
}
