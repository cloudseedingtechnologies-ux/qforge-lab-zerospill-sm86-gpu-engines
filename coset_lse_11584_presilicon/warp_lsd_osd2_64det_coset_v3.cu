// QForge / Antigravity — 64-Detector Warp-LSD + Hoisted OSD-2 + 16-Slot Degenerate Coset LSE v3
// WAVE 10 ITS HARDENING: Moves `s_col[wid][v] = (1ull << r)` AFTER `__syncwarp()` inside the
// warp-parallel elimination loop (`if (u == v)`), eliminating the sm_86 Independent Thread Scheduling
// WAR race with zero extra barriers and 0/0 LDL/STL spills!
// Static smem: 36,256 Bytes / block (< 48 KB sm_86 limit!).
#include <cuda_runtime.h>
#include <stdint.h>
#include <float.h>
#include <math.h>

constexpr int MAX_V64 = 256;
constexpr int OSD2_K64 = 24;
constexpr int COSET_CAP = 16;

struct ClusterJob64Closed {
    uint64_t syndrome_mask;
    int32_t  num_vars;
    int32_t  shot_id;
    uint64_t col_check_mask[MAX_V64];
    uint32_t col_log_mask[MAX_V64];
    float    abs_llr[MAX_V64];
    int32_t  global_var_idx[MAX_V64];
};

__device__ __forceinline__ void eval_pivots(
    uint64_t eff_rhs, const int16_t* piv_var, const float* cost, const uint32_t* log_m,
    float& pen, uint32_t& lmask
) {
    uint64_t tmp = eff_rhs;
    while (tmp != 0ull) {
        int r  = __ffsll(static_cast<long long>(tmp)) - 1;
        int pv = piv_var[r];
        if (pv >= 0) {
            pen   += cost[pv];
            lmask ^= log_m[pv];
        }
        tmp &= (tmp - 1ull);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
warp_lsd_osd2_64det_coset_v3_kernel(
    const ClusterJob64Closed* __restrict__ jobs,
    int32_t num_jobs,
    uint64_t* __restrict__ out_err_bitmap,
    uint32_t* __restrict__ out_win_coset,
    uint8_t*  __restrict__ out_rank_def
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    if (warp_id >= num_jobs) return;

    __shared__ uint64_t s_col[8][MAX_V64];          // 16,384 B
    __shared__ float    s_cost[8][MAX_V64];         //  8,192 B
    __shared__ uint32_t s_log[8][MAX_V64];          //  8,192 B
    __shared__ int16_t  s_piv_var[8][64];           //  1,024 B
    __shared__ int16_t  s_nonpiv[8][OSD2_K64];      //    384 B
    __shared__ uint32_t s_c_mask[8][COSET_CAP];     //    512 B
    __shared__ float    s_c_minp[8][COSET_CAP];     //    512 B
    __shared__ float    s_c_sumw[8][COSET_CAP];     //    512 B
    __shared__ int32_t  s_c_rep[8][COSET_CAP];      //    512 B
    __shared__ int32_t  s_num_cosets[8];            //     32 B -> Total = 36,256 B < 48 KB!

    const ClusterJob64Closed& job = jobs[warp_id];
    const int V = job.num_vars;

    for (int v = lane; v < V; v += 32) {
        s_col[wid][v]  = job.col_check_mask[v];
        s_cost[wid][v] = job.abs_llr[v];
        s_log[wid][v]  = job.col_log_mask[v];
    }
    for (int r = lane; r < 64; r += 32) s_piv_var[wid][r] = -1;
    if (lane < COSET_CAP) {
        s_c_minp[wid][lane] = FLT_MAX;
        s_c_sumw[wid][lane] = 0.0f;
        s_c_rep[wid][lane]  = 0;
    }
    if (lane == 0) s_num_cosets[wid] = 0;
    __syncwarp();

    // 1. Exact Gauss-Jordan RREF (`v = 0..V-1` ascending |LLR|, ITS WAR-race free!)
    uint64_t rhs = job.syndrome_mask, used_r = 0ull;
    for (int v = 0; v < V; ++v) {
        uint64_t cv = s_col[wid][v];
        uint64_t avail = cv & ~used_r;
        if (avail != 0ull) {
            int r = __ffsll(static_cast<long long>(avail)) - 1;
            uint64_t unit_r = (1ull << r);
            used_r |= unit_r;
            uint64_t elim = cv ^ unit_r;
            if (lane == 0) {
                s_piv_var[wid][r] = static_cast<int16_t>(v);
                if ((rhs >> r) & 1ull) rhs ^= elim;
            }
            __syncwarp(); // Ensures all 32 lanes read `s_col[wid][v]` before write!
            for (int u = lane; u < V; u += 32) {
                if (u == v) s_col[wid][u] = unit_r;
                else if ((s_col[wid][u] >> r) & 1ull) s_col[wid][u] ^= elim;
            }
            __syncwarp();
        }
    }

    int nonpiv_cnt = 0;
    if (lane == 0) {
        out_rank_def[warp_id] = ((rhs & ~used_r) != 0ull) ? 1u : 0u;
        uint64_t ip0 = 0ull, ip1 = 0ull, ip2 = 0ull, ip3 = 0ull;
        for (int r = 0; r < 64; ++r) {
            int pv = s_piv_var[wid][r];
            if (pv >= 0) {
                uint64_t bit = 1ull << (pv & 63);
                int w = pv >> 6;
                if (w == 0) ip0 |= bit;
                else if (w == 1) ip1 |= bit;
                else if (w == 2) ip2 |= bit;
                else ip3 |= bit;
            }
        }
        for (int v = 0; v < V && nonpiv_cnt < OSD2_K64; ++v) {
            int w = v >> 6;
            uint64_t word = (w == 0) ? ip0 : ((w == 1) ? ip1 : ((w == 2) ? ip2 : ip3));
            if (((word >> (v & 63)) & 1ull) == 0ull)
                s_nonpiv[wid][nonpiv_cnt++] = static_cast<int16_t>(v);
        }
    }
    nonpiv_cnt = __shfl_sync(0xffffffffu, nonpiv_cnt, 0);
    uint32_t r_lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(rhs), 0);
    uint32_t r_hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(rhs >> 32), 0);
    uint64_t base_rhs = ((static_cast<uint64_t>(r_hi) << 32) | r_lo) & used_r;
    __syncwarp();

    auto accumulate_warp_batch = [&](bool valid, float pen, uint32_t lmask, int32_t rep_code) {
        uint32_t active = __ballot_sync(0xffffffffu, valid);
        while (active != 0u) {
            int src = __ffs(active) - 1;
            uint32_t cur_m = __shfl_sync(0xffffffffu, lmask, src);
            bool match = valid && (lmask == cur_m);
            uint32_t m_ballot = __ballot_sync(0xffffffffu, match);

            float my_p   = match ? pen : FLT_MAX;
            int32_t my_r = match ? rep_code : 0x7fffffff;
            float min_p  = my_p;
            int32_t win_r = my_r;
            for (int off = 16; off > 0; off >>= 1) {
                float op   = __shfl_xor_sync(0xffffffffu, min_p, off);
                int32_t orp = __shfl_xor_sync(0xffffffffu, win_r, off);
                if (op < min_p || (op == min_p && orp < win_r)) { min_p = op; win_r = orp; }
            }
            float w_exp = match ? expf(-(my_p - min_p)) : 0.0f;
            for (int off = 16; off > 0; off >>= 1) w_exp += __shfl_xor_sync(0xffffffffu, w_exp, off);

            if (lane == 0) {
                int nc = s_num_cosets[wid], slot = -1;
                for (int i = 0; i < nc; ++i) {
                    if (s_c_mask[wid][i] == cur_m) { slot = i; break; }
                }
                if (slot < 0 && nc < COSET_CAP) {
                    slot = nc++;
                    s_num_cosets[wid] = nc;
                    s_c_mask[wid][slot] = cur_m;
                    s_c_minp[wid][slot] = min_p;
                    s_c_sumw[wid][slot] = w_exp;
                    s_c_rep[wid][slot]  = win_r;
                } else if (slot < 0) {
                    int worst = 0;
                    float worst_ll = -s_c_minp[wid][0] + logf(fmaxf(s_c_sumw[wid][0], 1e-30f));
                    for (int i = 1; i < nc; ++i) {
                        float ll_i = -s_c_minp[wid][i] + logf(fmaxf(s_c_sumw[wid][i], 1e-30f));
                        if (ll_i < worst_ll) { worst_ll = ll_i; worst = i; }
                    }
                    float new_ll = -min_p + logf(fmaxf(w_exp, 1e-30f));
                    if (new_ll > worst_ll) {
                        s_c_mask[wid][worst] = cur_m;
                        s_c_minp[wid][worst] = min_p;
                        s_c_sumw[wid][worst] = w_exp;
                        s_c_rep[wid][worst]  = win_r;
                    }
                } else {
                    float old_m = s_c_minp[wid][slot];
                    if (min_p < old_m) {
                        s_c_sumw[wid][slot] = s_c_sumw[wid][slot] * expf(-(old_m - min_p)) + w_exp;
                        s_c_minp[wid][slot] = min_p;
                        s_c_rep[wid][slot]  = win_r;
                    } else {
                        s_c_sumw[wid][slot] += w_exp * expf(-(min_p - old_m));
                    }
                }
            }
            __syncwarp();
            active &= ~m_ballot;
        }
    };

    // 2A. Pass 0: OSD-0 (lane 0) + OSD-1 (lanes 1..nonpiv_cnt <= 24)
    {
        bool val = (lane <= nonpiv_cnt);
        uint64_t erhs  = base_rhs;
        float pen      = 0.0f;
        uint32_t lmask = 0u;
        int32_t rep    = 0;
        if (val && lane > 0) {
            int a = lane - 1;
            int v1 = s_nonpiv[wid][a];
            erhs  ^= s_col[wid][v1];
            pen   += s_cost[wid][v1];
            lmask ^= s_log[wid][v1];
            rep    = (1 << 16) | a;
        }
        if (val) eval_pivots(erhs, s_piv_var[wid], s_cost[wid], s_log[wid], pen, lmask);
        accumulate_warp_batch(val, pen, lmask, rep);
    }

    // 2B. Pass 1..K-1: HOISTED OSD-2
    for (int a = 1; a < nonpiv_cnt; ++a) {
        int v1         = s_nonpiv[wid][a];
        uint64_t rhs_a = base_rhs ^ s_col[wid][v1];
        float    pen_a = s_cost[wid][v1];
        uint32_t log_a = s_log[wid][v1];

        bool val       = (lane < a);
        uint64_t erhs  = rhs_a;
        float pen      = pen_a;
        uint32_t lmask = log_a;
        int32_t rep    = (2 << 16) | (a << 8) | lane;
        if (val) {
            int v2 = s_nonpiv[wid][lane];
            erhs  ^= s_col[wid][v2];
            pen   += s_cost[wid][v2];
            lmask ^= s_log[wid][v2];
            eval_pivots(erhs, s_piv_var[wid], s_cost[wid], s_log[wid], pen, lmask);
        }
        accumulate_warp_batch(val, pen, lmask, rep);
    }

    // 3. Select Maximum-Likelihood Coset maximizing `-min_p + logf(sum_w)`!
    if (lane == 0) {
        int nc = s_num_cosets[wid], best_slot = 0;
        float best_ll = -FLT_MAX;
        for (int i = 0; i < nc; ++i) {
            float ll = -s_c_minp[wid][i] + logf(fmaxf(s_c_sumw[wid][i], 1e-30f));
            if (ll > best_ll) { best_ll = ll; best_slot = i; }
        }
        out_win_coset[warp_id] = (nc > 0) ? s_c_mask[wid][best_slot] : 0u;
        int32_t rep = (nc > 0) ? s_c_rep[wid][best_slot] : 0;
        int mode = rep >> 16;
        uint64_t e0 = 0ull, e1 = 0ull, e2 = 0ull, e3 = 0ull;
        auto set_err_bit = [&](int idx) {
            uint64_t bit = 1ull << (idx & 63);
            int w = idx >> 6;
            if (w == 0) e0 |= bit;
            else if (w == 1) e1 |= bit;
            else if (w == 2) e2 |= bit;
            else e3 |= bit;
        };
        uint64_t win_rhs = base_rhs;
        if (mode == 1) {
            int v1 = s_nonpiv[wid][rep & 0xff];
            set_err_bit(v1);
            win_rhs ^= s_col[wid][v1];
        } else if (mode == 2) {
            int v1 = s_nonpiv[wid][(rep >> 8) & 0xff], v2 = s_nonpiv[wid][rep & 0xff];
            set_err_bit(v1);
            set_err_bit(v2);
            win_rhs ^= s_col[wid][v1] ^ s_col[wid][v2];
        }
        while (win_rhs != 0ull) {
            int r = __ffsll(static_cast<long long>(win_rhs)) - 1;
            int pv = s_piv_var[wid][r];
            if (pv >= 0) set_err_bit(pv);
            win_rhs &= (win_rhs - 1ull);
        }
        out_err_bitmap[static_cast<size_t>(warp_id) * 4 + 0] = e0;
        out_err_bitmap[static_cast<size_t>(warp_id) * 4 + 1] = e1;
        out_err_bitmap[static_cast<size_t>(warp_id) * 4 + 2] = e2;
        out_err_bitmap[static_cast<size_t>(warp_id) * 4 + 3] = e3;
    }
}
