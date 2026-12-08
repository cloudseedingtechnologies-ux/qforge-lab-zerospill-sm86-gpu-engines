// warp_lsd_osd2_128det_coset_v2.cu — Pass-3 128-Detector Closed-Hull Solver (sm_86, 0/0 Spills, ITS WAR-Race Hardened!)
// Hardening over v1: moves `s_col[wid][v] = unit_r` AFTER `__syncwarp()` (inside the warp-parallel loop when `u == v`)
// so lane 0 cannot overwrite `s_col[wid][v]` before lanes 1..31 finish reading `cv = s_col[wid][v]` under sm_86 ITS.
#include <stdint.h>
#include <float.h>
#include <math.h>

constexpr int MAX_V128   = 384;
constexpr int OSD2_K128  = 24;
constexpr int COSET_CAP3 = 16;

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

__device__ __forceinline__ u128_det u128_xor(u128_det a, u128_det b) {
    return u128_det{a.lo ^ b.lo, a.hi ^ b.hi};
}
__device__ __forceinline__ u128_det u128_andnot(u128_det a, u128_det b) {
    return u128_det{a.lo & ~b.lo, a.hi & ~b.hi};
}
__device__ __forceinline__ bool u128_nonzero(u128_det a) {
    return (a.lo | a.hi) != 0ull;
}
__device__ __forceinline__ int u128_first_bit(u128_det a) {
    return (a.lo != 0ull) ? (__ffsll(static_cast<long long>(a.lo)) - 1)
                          : (64 + __ffsll(static_cast<long long>(a.hi)) - 1);
}
__device__ __forceinline__ u128_det u128_single_bit(int r) {
    return (r < 64) ? u128_det{1ull << r, 0ull} : u128_det{0ull, 1ull << (r - 64)};
}
__device__ __forceinline__ bool u128_test_bit(u128_det a, int r) {
    return (r < 64) ? (((a.lo >> r) & 1ull) != 0ull)
                    : (((a.hi >> (r - 64)) & 1ull) != 0ull);
}
__device__ __forceinline__ u128_det shfl_u128(u128_det v, int src) {
    uint32_t l0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v.lo), src);
    uint32_t l1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v.lo >> 32), src);
    uint32_t h0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v.hi), src);
    uint32_t h1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v.hi >> 32), src);
    return u128_det{(static_cast<uint64_t>(l1) << 32) | l0,
                    (static_cast<uint64_t>(h1) << 32) | h0};
}

__device__ __forceinline__ void eval_pivots_128(
    u128_det eff_rhs, const int16_t* piv_var, const float* cost, const uint32_t* log_m,
    float& pen, uint32_t& lmask
) {
    uint64_t t0 = eff_rhs.lo;
    while (t0 != 0ull) {
        int r = __ffsll(static_cast<long long>(t0)) - 1;
        int pv = piv_var[r];
        if (pv >= 0) { pen += cost[pv]; lmask ^= log_m[pv]; }
        t0 &= (t0 - 1ull);
    }
    uint64_t t1 = eff_rhs.hi;
    while (t1 != 0ull) {
        int r = 64 + __ffsll(static_cast<long long>(t1)) - 1;
        int pv = piv_var[r];
        if (pv >= 0) { pen += cost[pv]; lmask ^= log_m[pv]; }
        t1 &= (t1 - 1ull);
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
warp_lsd_osd2_128det_coset_v2_kernel(
    const ClusterJob128Closed* __restrict__ jobs,
    int32_t num_jobs,
    uint64_t* __restrict__ out_err_bitmap, // 6 x uint64_t (384 bits) per job
    uint32_t* __restrict__ out_win_coset,
    uint8_t*  __restrict__ out_rank_def
) {
    const int warp_id = (blockIdx.x * 4) + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    if (warp_id >= num_jobs) return;

    __shared__ u128_det s_col[4][MAX_V128];        // 24,576 B
    __shared__ float    s_cost[4][MAX_V128];       //  6,144 B
    __shared__ uint32_t s_log[4][MAX_V128];        //  6,144 B
    __shared__ int16_t  s_piv_var[4][128];         //  1,024 B
    __shared__ int16_t  s_nonpiv[4][OSD2_K128];    //    192 B
    __shared__ uint32_t s_is_piv[4][12];           //    192 B (Zero local-array spills!)
    __shared__ uint64_t s_win_err[4][6];           //    192 B
    __shared__ uint32_t s_c_mask[4][COSET_CAP3];   //    256 B
    __shared__ float    s_c_minp[4][COSET_CAP3];   //    256 B
    __shared__ float    s_c_sumw[4][COSET_CAP3];   //    256 B
    __shared__ int32_t  s_c_rep[4][COSET_CAP3];    //    256 B
    __shared__ int32_t  s_num_cosets[4];           //     16 B (Total = 39,504 B < 48 KB!)

    const ClusterJob128Closed& job = jobs[warp_id];
    const int V = job.num_vars;

    for (int v = lane; v < V; v += 32) {
        s_col[wid][v]  = job.col_check_mask[v];
        s_cost[wid][v] = job.abs_llr[v];
        s_log[wid][v]  = job.col_log_mask[v];
    }
    for (int r = lane; r < 128; r += 32) s_piv_var[wid][r] = -1;
    if (lane < 12) s_is_piv[wid][lane] = 0u;
    if (lane < 6)  s_win_err[wid][lane] = 0ull;
    if (lane < COSET_CAP3) {
        s_c_minp[wid][lane] = FLT_MAX;
        s_c_sumw[wid][lane] = 0.0f;
        s_c_rep[wid][lane]  = 0;
    }
    if (lane == 0) s_num_cosets[wid] = 0;
    __syncwarp();

    // 1. Fixed Ascending Gauss-Jordan RREF (`v = 0..V-1` = lowest-|LLR| pivots first!)
    u128_det rhs = job.syndrome_mask;
    u128_det used_r{0ull, 0ull};

    for (int v = 0; v < V; ++v) {
        const u128_det cv    = s_col[wid][v];
        const u128_det avail = u128_andnot(cv, used_r);
        if (u128_nonzero(avail)) {
            const int r = u128_first_bit(avail);
            const u128_det unit_r = u128_single_bit(r);
            used_r = u128_det{used_r.lo | unit_r.lo, used_r.hi | unit_r.hi};
            const u128_det elim = u128_xor(cv, unit_r);
            if (lane == 0) {
                s_piv_var[wid][r] = static_cast<int16_t>(v);
                s_is_piv[wid][v >> 5] |= (1u << (v & 31));
                if (u128_test_bit(rhs, r)) rhs = u128_xor(rhs, elim);
            }
            __syncwarp(); // Ensures all 32 lanes finished reading `s_col[wid][v]` BEFORE write!
            for (int u = lane; u < V; u += 32) {
                if (u == v) {
                    s_col[wid][u] = unit_r;
                } else if (u128_test_bit(s_col[wid][u], r)) {
                    s_col[wid][u] = u128_xor(s_col[wid][u], elim);
                }
            }
            __syncwarp();
        }
    }

    int nonpiv_cnt = 0;
    if (lane == 0) {
        out_rank_def[warp_id] = u128_nonzero(u128_andnot(rhs, used_r)) ? 1u : 0u;
        for (int v = 0; v < V && nonpiv_cnt < OSD2_K128; ++v) {
            if (((s_is_piv[wid][v >> 5] >> (v & 31)) & 1u) == 0u) {
                s_nonpiv[wid][nonpiv_cnt++] = static_cast<int16_t>(v);
            }
        }
    }
    nonpiv_cnt = __shfl_sync(0xffffffffu, nonpiv_cnt, 0);
    const u128_det rhs_bcast = shfl_u128(rhs, 0);
    const u128_det base_rhs{rhs_bcast.lo & used_r.lo, rhs_bcast.hi & used_r.hi};
    __syncwarp();

    auto accumulate_batch = [&](bool valid, float pen, uint32_t lmask, int32_t rep_code) {
        uint32_t active = __ballot_sync(0xffffffffu, valid);
        while (active != 0u) {
            const int src = __ffs(active) - 1;
            const uint32_t cur_m = __shfl_sync(0xffffffffu, lmask, src);
            const bool match = valid && (lmask == cur_m);
            const uint32_t m_ballot = __ballot_sync(0xffffffffu, match);
            float   min_p = match ? pen : FLT_MAX;
            int32_t win_r = match ? rep_code : 0x7fffffff;
            for (int off = 16; off > 0; off >>= 1) {
                const float   op  = __shfl_xor_sync(0xffffffffu, min_p, off);
                const int32_t orp = __shfl_xor_sync(0xffffffffu, win_r, off);
                if (op < min_p || (op == min_p && orp < win_r)) { min_p = op; win_r = orp; }
            }
            float w_exp = match ? expf(-(pen - min_p)) : 0.0f;
            for (int off = 16; off > 0; off >>= 1) w_exp += __shfl_xor_sync(0xffffffffu, w_exp, off);

            if (lane == 0) {
                int nc = s_num_cosets[wid], slot = -1;
                for (int i = 0; i < nc; ++i) {
                    if (s_c_mask[wid][i] == cur_m) { slot = i; break; }
                }
                if (slot < 0 && nc < COSET_CAP3) {
                    slot = nc++;
                    s_num_cosets[wid]   = nc;
                    s_c_mask[wid][slot] = cur_m;
                    s_c_minp[wid][slot] = min_p;
                    s_c_sumw[wid][slot] = w_exp;
                    s_c_rep[wid][slot]  = win_r;
                } else if (slot < 0) { // Worst-slot eviction when 16 slots full
                    int worst = 0;
                    float worst_p = s_c_minp[wid][0];
                    for (int i = 1; i < COSET_CAP3; ++i) {
                        if (s_c_minp[wid][i] > worst_p) { worst_p = s_c_minp[wid][i]; worst = i; }
                    }
                    if (min_p < worst_p) {
                        s_c_mask[wid][worst] = cur_m;
                        s_c_minp[wid][worst] = min_p;
                        s_c_sumw[wid][worst] = w_exp;
                        s_c_rep[wid][worst]  = win_r;
                    }
                } else {
                    const float old_m = s_c_minp[wid][slot];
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

    // 2A. OSD-0 + OSD-1 in one warp pass
    {
        const bool val = (lane <= nonpiv_cnt);
        u128_det erhs = base_rhs;
        float pen = 0.0f;
        uint32_t lmask = 0u;
        int32_t rep = 0;
        if (val && lane > 0) {
            const int a = lane - 1;
            const int v1 = s_nonpiv[wid][a];
            erhs  = u128_xor(erhs, s_col[wid][v1]);
            pen   += s_cost[wid][v1];
            lmask ^= s_log[wid][v1];
            rep    = (1 << 16) | a;
        }
        if (val) eval_pivots_128(erhs, s_piv_var[wid], s_cost[wid], s_log[wid], pen, lmask);
        accumulate_batch(val, pen, lmask, rep);
    }

    // 2B. Hoisted OSD-2 (`base_rhs ^ s_col[v1]` hoisted once per outer `a`)
    for (int a = 1; a < nonpiv_cnt; ++a) {
        const int v1 = s_nonpiv[wid][a];
        const u128_det rhs_a = u128_xor(base_rhs, s_col[wid][v1]);
        const float    pen_a = s_cost[wid][v1];
        const uint32_t log_a = s_log[wid][v1];
        const bool val = (lane < a);
        u128_det erhs = rhs_a;
        float pen = pen_a;
        uint32_t lmask = log_a;
        const int32_t rep = (2 << 16) | (a << 8) | lane;
        if (val) {
            const int v2 = s_nonpiv[wid][lane];
            erhs  = u128_xor(erhs, s_col[wid][v2]);
            pen   += s_cost[wid][v2];
            lmask ^= s_log[wid][v2];
            eval_pivots_128(erhs, s_piv_var[wid], s_cost[wid], s_log[wid], pen, lmask);
        }
        accumulate_batch(val, pen, lmask, rep);
    }

    // 3. ML Coset Winner & 6-Word (384-Bit) Shared-Memory Error Reconstruction
    if (lane == 0) {
        const int nc = s_num_cosets[wid];
        int best_slot = 0;
        float best_ll = -FLT_MAX;
        for (int i = 0; i < nc; ++i) {
            const float ll = -s_c_minp[wid][i] + logf(fmaxf(s_c_sumw[wid][i], 1e-30f));
            if (ll > best_ll) { best_ll = ll; best_slot = i; }
        }
        out_win_coset[warp_id] = (nc > 0) ? s_c_mask[wid][best_slot] : 0u;
        const int32_t rep  = (nc > 0) ? s_c_rep[wid][best_slot] : 0;
        const int     mode = rep >> 16;
        u128_det win_rhs = base_rhs;
        if (mode == 1) {
            const int v1 = s_nonpiv[wid][rep & 0xff];
            s_win_err[wid][v1 >> 6] |= (1ull << (v1 & 63));
            win_rhs = u128_xor(win_rhs, s_col[wid][v1]);
        } else if (mode == 2) {
            const int v1 = s_nonpiv[wid][(rep >> 8) & 0xff];
            const int v2 = s_nonpiv[wid][rep & 0xff];
            s_win_err[wid][v1 >> 6] |= (1ull << (v1 & 63));
            s_win_err[wid][v2 >> 6] |= (1ull << (v2 & 63));
            win_rhs = u128_xor(win_rhs, u128_xor(s_col[wid][v1], s_col[wid][v2]));
        }
        uint64_t t0 = win_rhs.lo;
        while (t0 != 0ull) {
            const int r = __ffsll(static_cast<long long>(t0)) - 1;
            const int pv = s_piv_var[wid][r];
            if (pv >= 0) s_win_err[wid][pv >> 6] |= (1ull << (pv & 63));
            t0 &= (t0 - 1ull);
        }
        uint64_t t1 = win_rhs.hi;
        while (t1 != 0ull) {
            const int r = 64 + __ffsll(static_cast<long long>(t1)) - 1;
            const int pv = s_piv_var[wid][r];
            if (pv >= 0) s_win_err[wid][pv >> 6] |= (1ull << (pv & 63));
            t1 &= (t1 - 1ull);
        }
    }
    __syncwarp();
    if (lane < 6) {
        out_err_bitmap[static_cast<size_t>(warp_id) * 6 + lane] = s_win_err[wid][lane];
    }
}
