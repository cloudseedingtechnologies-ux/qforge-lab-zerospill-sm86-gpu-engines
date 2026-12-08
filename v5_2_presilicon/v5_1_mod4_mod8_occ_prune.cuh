// v5_1_mod4_mod8_occ_prune.cuh — Zero-Spill Mod-4 (Proof #33) + Mod-8 Antipodal (Proof #34) +
// Proactive Forced-Bucket Saturation Mask + Mod-5 Golden-Ratio Occupancy Gate (Proof #37) for v5.2!
// Single fused helper `occ_allow_or_dead_v5_2` returns `0ull` (all lanes) on pruned subtrees,
// `~0ull` when unsaturated, or the exact allowed bitmask on saturated subtrees (0 LDL / 0 STL, 0 IDIV / 0 UDIV!).
//
// Packed `occ_cfg` layout (1 single `uint32_t` -> minimal register footprint across DFS loop):
//   bits [ 2: 0] = mod48_flags (bit 0: Proof #33 mod-4; bit 1: Proof #34 N=1032; bit 2: Proof #34 N=1040)
//   bits [ 6: 3] = slot_g4_p1  (0 => -1 disabled; 1..5 => c_div_g slot 0..4)
//   bits [10: 7] = slot_g8_p1  (0 => -1 disabled; 1..5 => c_div_g slot 0..4)
//   bits [14:11] = slot_g5_p1  (0 => -1 disabled; 1..5 => c_div_g slot 0..4)
//   bits [17:15] = min_g5_bucket (0 => disabled; 1 => N=1035/1040; 2 => N=1030)
#pragma once
#include <stdint.h>

__device__ __forceinline__ uint32_t occ12_push_v5_1(uint32_t occ12, uint32_t x) {
    return occ12 | (1u << (x & 3u)) | (16u << (x & 7u));
}

__device__ __forceinline__ uint64_t occ_allow_or_dead_v5_2(
    uint32_t occ12, const CosetCapState& cs, int rem_picks, uint32_t occ_cfg
) {
    if (occ_cfg == 0u || rem_picks <= 0) return ~0ull;
    const int lane = threadIdx.x & 31;
    uint64_t allow = ~0ull;

    const uint32_t mod48_flags = occ_cfg & 7u;
    if (mod48_flags != 0u) {
        const uint32_t o4 = occ12 & 0xfu;
        const int empty4  = ((mod48_flags & 1u) != 0u) ? (4 - __popc(o4)) : 0;
        if (empty4 > rem_picks) return 0ull;

        uint32_t forced8 = 0u;
        const int slot_g8 = static_cast<int>((occ_cfg >> 7) & 15u) - 1;
        if ((mod48_flags & 6u) != 0u && slot_g8 >= 0) {
            const uint32_t o8 = (occ12 >> 4) & 0xffu;
            if ((mod48_flags & 2u) != 0u && (8 - __popc(o8)) > 2 + rem_picks) return 0ull;
            const int thresh = ((mod48_flags & 2u) != 0u) ? 2 : 3;
            #pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int ant = r ^ 4;
                if (((o8 >> ant) & 1u) == 0u &&
                    static_cast<int>(get_nibble_v5(cs, (slot_g8 << 3) + r)) >= thresh) {
                    forced8 |= (1u << ant);
                }
            }
            if (__popc(forced8) + empty4 > rem_picks) return 0ull;
        }

        if (__popc(forced8) + empty4 == rem_picks) {
            const int slot_g4 = static_cast<int>((occ_cfg >> 3) & 15u) - 1;
            if (!((empty4 > 0 && slot_g4 < 0) || (forced8 != 0u && slot_g8 < 0))) {
                uint64_t m48 = 0ull;
                if (empty4 > 0) {
                    #pragma unroll 1
                    for (int c = 0; c < 4; ++c) {
                        if (((o4 >> c) & 1u) == 0u) m48 |= c_coset_bits[slot_g4][c][lane];
                    }
                }
                if (forced8 != 0u) {
                    #pragma unroll 1
                    for (int r = 0; r < 8; ++r) {
                        if (((forced8 >> r) & 1u) != 0u) m48 |= c_coset_bits[slot_g8][r][lane];
                    }
                }
                allow &= m48;
            }
        }
    }

    const int slot_g5 = static_cast<int>((occ_cfg >> 11) & 15u) - 1;
    const int min_g5  = static_cast<int>((occ_cfg >> 15) & 7u);
    if (slot_g5 >= 0 && min_g5 > 0) {
        int deficit = 0;
        uint32_t def_mask = 0u;
        #pragma unroll 1
        for (int r = 0; r < 5; ++r) {
            const int cnt = static_cast<int>(get_nibble_v5(cs, (slot_g5 << 3) + r));
            if (cnt < min_g5) {
                deficit += (min_g5 - cnt);
                def_mask |= (1u << r);
            }
        }
        if (deficit > rem_picks) return 0ull;
        if (deficit == rem_picks) {
            uint64_t m5 = 0ull;
            #pragma unroll 1
            for (int r = 0; r < 5; ++r) {
                if (((def_mask >> r) & 1u) != 0u) m5 |= c_coset_bits[slot_g5][r][lane];
            }
            allow &= m5;
        }
    }
    return allow;
}
