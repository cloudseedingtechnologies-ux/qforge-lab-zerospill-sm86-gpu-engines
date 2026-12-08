// relay_bp_s_active_11584_sm86.cu — Unified Zero-Spill Dynamic-SMEM Active-Sector Relay-BP-S (sm_86, 0/0 Spills!)
// Supports ALL active CSS-sector DEMs up to M_det <= 11,584:
//   - 12r [[762, 14/30]]: M_det =  4,953 -> M_pad =  4,960 -> dyn_smem = 40,300 B (< 48 KB, 2 blk/SM!)
//   - 12r [[1008, 30]]:   M_det =  6,552 -> M_pad =  6,560 -> dyn_smem = 53,300 B (<= 99 KB, 1 blk/SM = 16 warps/SM!)
//   - 12r [[1778, 50]]:   M_det = 11,557 -> M_pad = 11,584 -> dyn_smem = 94,120 B (<= 99 KB, 1 blk/SM = 16 warps/SM!)
// Host launch contract for dyn_smem > 48 KiB on sm_86: MUST set BOTH
//   cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100) AND
//   cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem_bytes)!
// Includes Aaronson-Watrous Cesaro Limit-Cycle Rescue (kills period-2/4 diamond stalls before LSD!) + __ldg cache hints!
#include <stdint.h>
#include <math.h>

constexpr int MAX_M_11584 = 11584; // 181 x uint64_t = 362 x uint32_t parity words!

__device__ __forceinline__ int16_t select_msg8_v4(
    int k, int16_t m0, int16_t m1, int16_t m2, int16_t m3,
    int16_t m4, int16_t m5, int16_t m6, int16_t m7
) {
    const int16_t lo = (k < 2) ? ((k == 0) ? m0 : m1) : ((k == 2) ? m2 : m3);
    const int16_t hi = (k < 6) ? ((k == 4) ? m4 : m5) : ((k == 6) ? m6 : m7);
    return (k < 4) ? lo : hi;
}

__device__ __forceinline__ uint32_t pack_qmag16_slot16_v4(float mag, uint16_t c_slot) {
    // Clamp to Q6.9 safe range (<= 63.9f -> qmag <= 32717 <= INT16_MAX) so `static_cast<int16_t>((qmag * 7u) >> 3)`
    // NEVER wraps negative (caught by Cobalt's Wave 28 CPU parity audit!).
    const float clamped = fminf(fmaxf(mag, 0.0f), 63.9f);
    uint32_t qmag = static_cast<uint32_t>(clamped * 512.0f + 0.5f);
    if (qmag > 0x7fffu) qmag = 0x7fffu;
    return (qmag << 16) | static_cast<uint32_t>(c_slot);
}

extern "C" __global__ void __launch_bounds__(512, 1)
relay_bp_s_active_11584_sm86_kernel(
    int32_t num_shots, int32_t M_det, int32_t V_faults, int32_t E_edges,
    int32_t iters_per_leg,                        // Nested 4 legs x iters_per_leg -> 0 IDIV!
    const uint8_t*  __restrict__ syndromes,       // [num_shots * M_det]
    const float*    __restrict__ prior_llr,       // [V_faults]
    const int32_t*  __restrict__ v2e_off,         // [V_faults + 1], deg_v <= 8
    const int32_t*  __restrict__ e2c_idx,         // [E_edges]
    const uint16_t* __restrict__ e2c_slot,        // [E_edges] local check neighbor slot 0..deg_c-1
    const int32_t*  __restrict__ c2v_off,         // [M_det + 1]
    const int32_t*  __restrict__ c2v_idx,         // [E_edges]
    int16_t*        __restrict__ m_c2v_q79,       // [num_shots * E_edges]
    float*          __restrict__ post_buf,        // [num_shots * V_faults]
    float*          __restrict__ cesaro_buf,      // [num_shots * V_faults]
    uint32_t*       __restrict__ hard_bits,       // [num_shots * ((V_faults + 31) >> 5)]
    uint8_t*        __restrict__ out_conv         // [num_shots] (0=unconv, 1=BP conv, 2=Cesaro rescue!)
) {
    const int shot = blockIdx.x;
    if (shot >= num_shots || M_det <= 0 || M_det > MAX_M_11584 || iters_per_leg <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int num_warps = blockDim.x >> 5; // Requires blockDim.x % 32 == 0 (256 or 512)
    const int M_pad32   = (M_det + 31) & ~31;
    const int par_words = M_pad32 >> 5;    // 362 uint32_t words (= 181 uint64_t words) at M_det = 11,557!

    // Dynamic SMEM partition: [0 .. M_pad32-1]: min1_slot | [M_pad32 .. 2*M_pad32-1]: min2_q | [2*M_pad32 .. +par_words]: s_c_par
    extern __shared__ uint32_t dyn_smem[];
    uint32_t* s_c_min1_slot = dyn_smem;
    uint32_t* s_c_min2_q    = dyn_smem + M_pad32;
    uint32_t* s_c_par       = dyn_smem + (M_pad32 << 1);

    const uint8_t* syn_s   = syndromes  + static_cast<size_t>(shot) * M_det;
    int16_t*       msg_s   = m_c2v_q79  + static_cast<size_t>(shot) * E_edges;
    float*         pst_s   = post_buf   + static_cast<size_t>(shot) * V_faults;
    float*         ces_s   = cesaro_buf + static_cast<size_t>(shot) * V_faults;
    const int32_t  V_words = (V_faults + 31) >> 5;
    uint32_t*      hrd_s   = hard_bits  + static_cast<size_t>(shot) * V_words;

    for (int e = tid; e < E_edges; e += blockDim.x) msg_s[e] = 0;
    for (int v = tid; v < V_faults; v += blockDim.x) {
        pst_s[v] = __ldg(&prior_llr[v]);
        ces_s[v] = 0.0f;
    }
    __syncthreads();

    const int   total_iters = iters_per_leg << 2;
    const int   ces_win     = (total_iters < 8) ? total_iters : 8;
    const float ces_weight  = 1.0f / static_cast<float>(ces_win);
    uint8_t conv_code = 0u;
    int  it_global = 0;
    int  mod5_cnt  = 0;

    for (int leg = 0; leg < 4 && conv_code == 0u; ++leg) {
        const float gamma = (leg == 0) ? 0.0f : ((leg == 1) ? 0.25f : ((leg == 2) ? 0.45f : 0.65f));
        const float eps   = (leg == 0) ? 0.0f : ((leg == 1) ? 0.03f : ((leg == 2) ? 0.06f : 0.10f));

        for (int lit = 0; lit < iters_per_leg; ++lit, ++it_global) {
            for (int c = tid; c < M_pad32; c += blockDim.x) {
                s_c_min1_slot[c] = 0xffffffffu;
                s_c_min2_q[c]    = 0x7fffu; // Q6.9 safe sentinel (<= INT16_MAX): avoids int16 wrap on deg_c == 1 checks!
            }
            for (int w = tid; w < par_words; w += blockDim.x) {
                uint32_t pw = 0u;
                const int base_c = w << 5;
                for (int b = 0; b < 32 && (base_c + b) < M_det; ++b) {
                    if (__ldg(&syn_s[base_c + b]) != 0u) pw |= (1u << b);
                }
                s_c_par[w] = pw;
            }
            __syncthreads();

            // V2C sweep (scalar m0..m7 -> 0 spills!)
            for (int v = tid; v < V_faults; v += blockDim.x) {
                const int e0  = __ldg(&v2e_off[v]);
                const int deg = __ldg(&v2e_off[v + 1]) - e0;
                const int16_t m0 = (deg > 0) ? msg_s[e0 + 0] : 0;
                const int16_t m1 = (deg > 1) ? msg_s[e0 + 1] : 0;
                const int16_t m2 = (deg > 2) ? msg_s[e0 + 2] : 0;
                const int16_t m3 = (deg > 3) ? msg_s[e0 + 3] : 0;
                const int16_t m4 = (deg > 4) ? msg_s[e0 + 4] : 0;
                const int16_t m5 = (deg > 5) ? msg_s[e0 + 5] : 0;
                const int16_t m6 = (deg > 6) ? msg_s[e0 + 6] : 0;
                const int16_t m7 = (deg > 7) ? msg_s[e0 + 7] : 0;

                const float eta = (2.0f * static_cast<float>((static_cast<uint32_t>(v) * 0x9E3779B9u) & 255u) / 255.0f) - 1.0f;
                const int32_t m_sum_q = static_cast<int32_t>(m0) + m1 + m2 + m3 + m4 + m5 + m6 + m7;
                const float sum_in = __ldg(&prior_llr[v]) * (1.0f + eps * eta) + static_cast<float>(m_sum_q) * (1.0f / 512.0f);

                const float post = gamma * pst_s[v] + (1.0f - gamma) * sum_in;
                pst_s[v] = post;
                if (it_global >= total_iters - ces_win) ces_s[v] += ces_weight * post;

                for (int k = 0; k < deg; ++k) {
                    const int16_t  mk   = select_msg8_v4(k, m0, m1, m2, m3, m4, m5, m6, m7);
                    const float    v2c  = sum_in - static_cast<float>(mk) * (1.0f / 512.0f);
                    const int      e    = e0 + k;
                    const int      c    = __ldg(&e2c_idx[e]);
                    const uint16_t slot = __ldg(&e2c_slot[e]);
                    if (v2c < 0.0f) atomicXor(&s_c_par[c >> 5], 1u << (c & 31));
                    const uint32_t cand    = pack_qmag16_slot16_v4(fabsf(v2c), slot);
                    const uint32_t prev    = atomicMin(&s_c_min1_slot[c], cand);
                    const uint32_t loser_q = (cand < prev) ? (prev >> 16) : (cand >> 16);
                    atomicMin(&s_c_min2_q[c], loser_q);
                }
            }
            __syncthreads();

            // Race-free C2V sweep
            for (int v = tid; v < V_faults; v += blockDim.x) {
                const int e0  = __ldg(&v2e_off[v]);
                const int deg = __ldg(&v2e_off[v + 1]) - e0;
                const int16_t m0 = (deg > 0) ? msg_s[e0 + 0] : 0;
                const int16_t m1 = (deg > 1) ? msg_s[e0 + 1] : 0;
                const int16_t m2 = (deg > 2) ? msg_s[e0 + 2] : 0;
                const int16_t m3 = (deg > 3) ? msg_s[e0 + 3] : 0;
                const int16_t m4 = (deg > 4) ? msg_s[e0 + 4] : 0;
                const int16_t m5 = (deg > 5) ? msg_s[e0 + 5] : 0;
                const int16_t m6 = (deg > 6) ? msg_s[e0 + 6] : 0;
                const int16_t m7 = (deg > 7) ? msg_s[e0 + 7] : 0;

                const float eta = (2.0f * static_cast<float>((static_cast<uint32_t>(v) * 0x9E3779B9u) & 255u) / 255.0f) - 1.0f;
                const int32_t m_sum_q = static_cast<int32_t>(m0) + m1 + m2 + m3 + m4 + m5 + m6 + m7;
                const float sum_in = __ldg(&prior_llr[v]) * (1.0f + eps * eta) + static_cast<float>(m_sum_q) * (1.0f / 512.0f);

                for (int k = 0; k < deg; ++k) {
                    const int16_t  mk    = select_msg8_v4(k, m0, m1, m2, m3, m4, m5, m6, m7);
                    const float    v2c   = sum_in - static_cast<float>(mk) * (1.0f / 512.0f);
                    const int      e     = e0 + k;
                    const int      c     = __ldg(&e2c_idx[e]);
                    const uint32_t slot  = static_cast<uint32_t>(__ldg(&e2c_slot[e]));
                    const uint32_t m1s   = s_c_min1_slot[c];
                    const uint32_t qmag  = ((m1s & 0xffffu) == slot) ? s_c_min2_q[c] : (m1s >> 16);
                    uint32_t       c_neg = (s_c_par[c >> 5] >> (c & 31)) & 1u;
                    if (v2c < 0.0f) c_neg ^= 1u;
                    const int16_t  out_q = static_cast<int16_t>((qmag * 7u) >> 3);
                    msg_s[e] = (c_neg != 0u) ? static_cast<int16_t>(-out_q) : out_q;
                }
            }
            __syncthreads();

            // Zero-IDIV mod-5 counter for exact CSR early-exit check!
            ++mod5_cnt;
            if (mod5_cnt == 5) mod5_cnt = 0;
            if (mod5_cnt == 0 || (it_global + 1 == total_iters)) {
                for (int w = wid; w < V_words; w += num_warps) {
                    const int v_idx   = (w << 5) + lane;
                    const bool is_neg = (v_idx < V_faults) && (pst_s[v_idx] < 0.0f);
                    const uint32_t hw = __ballot_sync(0xffffffffu, is_neg);
                    if (lane == 0) hrd_s[w] = hw;
                }
                __syncthreads();

                int local_bad = 0;
                for (int c = tid; c < M_det; c += blockDim.x) {
                    uint8_t par = __ldg(&syn_s[c]);
                    const int p0 = __ldg(&c2v_off[c]);
                    const int p1 = __ldg(&c2v_off[c + 1]);
                    for (int p = p0; p < p1; ++p) {
                        const int gv = __ldg(&c2v_idx[p]);
                        par ^= static_cast<uint8_t>((hrd_s[gv >> 5] >> (gv & 31)) & 1u);
                    }
                    if ((par & 1u) != 0u) local_bad = 1;
                }
                if (__syncthreads_or(local_bad) == 0) {
                    conv_code = 1u;
                    break;
                }
            }
        }
    }

    // Zero-VRAM-cost Aaronson-Watrous Cesaro Limit-Cycle Rescue (kills period-2/4 diamond stalls before LSD!):
    if (conv_code == 0u) {
        for (int w = wid; w < V_words; w += num_warps) {
            const int v_idx   = (w << 5) + lane;
            const bool is_neg = (v_idx < V_faults) && (ces_s[v_idx] < 0.0f);
            const uint32_t cw = __ballot_sync(0xffffffffu, is_neg);
            if (lane == 0) hrd_s[w] = cw;
        }
        __syncthreads();
        int ces_bad = 0;
        for (int c = tid; c < M_det; c += blockDim.x) {
            uint8_t par = __ldg(&syn_s[c]);
            const int p0 = __ldg(&c2v_off[c]);
            const int p1 = __ldg(&c2v_off[c + 1]);
            for (int p = p0; p < p1; ++p) {
                const int gv = __ldg(&c2v_idx[p]);
                par ^= static_cast<uint8_t>((hrd_s[gv >> 5] >> (gv & 31)) & 1u);
            }
            if ((par & 1u) != 0u) ces_bad = 1;
        }
        if (__syncthreads_or(ces_bad) == 0) {
            conv_code = 2u; // Rescued via Cesaro limit-cycle projection!
        } else {
            // Restore final-iterate hard_bits while preserving clean ces_s for cluster LSD column ranking!
            for (int w = wid; w < V_words; w += num_warps) {
                const int v_idx   = (w << 5) + lane;
                const bool is_neg = (v_idx < V_faults) && (pst_s[v_idx] < 0.0f);
                const uint32_t hw = __ballot_sync(0xffffffffu, is_neg);
                if (lane == 0) hrd_s[w] = hw;
            }
            __syncthreads();
        }
    }

    if (tid == 0) out_conv[shot] = conv_code;
}
