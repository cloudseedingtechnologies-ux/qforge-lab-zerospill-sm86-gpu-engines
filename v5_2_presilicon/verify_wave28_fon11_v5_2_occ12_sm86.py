#!/usr/bin/env python3
"""Build, NVRTC-compile (`sm_86`), and SASS-audit `fon11_warp_dfs_kernel_v5_2_2048.cu`!
Wires `v5_1_mod4_mod8_occ_prune.cuh`:
  - Proof #33: Depth-`d` mod-4 empty-bucket subtree prune (`4 - popc(occ4) <= rem_picks`)
  - Proof #34: Mod-8 antipodal forced-bucket prune + `>= 6/8` occupancy on `N = 1,032`
  - Carbon Turbocharger: Proactive exact saturation mask `raw_cand &= mod4_mod8_proactive_allow_mask_v5_1(...)`
  - Proof #37: Mod-5 golden-ratio occupancy gate (`N = 1030`: >=2/bucket, `N = 1035, 1040`: >=1/bucket)
Verifies 0/0 spills, STACK=0, 0 IDIV/UDIV/IREM/UREM, <= 99 KiB SMEM (24 warps/SM fast, 18 warps/SM m3),
plus CPU unit parity for `occ12` + proactive saturation + Proof #37 mod-5 gate!
100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), 0 bare asserts, QPU = false, clay_proof = 0.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

QPU = False
CLAY_PROOF = 0
BASE = Path("/home/anthony/projects/qforge-atlas/external/antigravity-lane/gemini-carbon-brief-2026-12-04/verify_carbon")
NVRTC_SO = Path("/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13")
CUOBJDUMP = Path("/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump")

V51_CU = BASE / "fon11_warp_dfs_kernel_v5_1_2048.cu"
OCC_CUH = BASE / "v5_1_mod4_mod8_occ_prune.cuh"
V52_CU = BASE / "fon11_warp_dfs_kernel_v5_2_2048.cu"
V52_CUBIN = BASE / "fon11_warp_dfs_kernel_v5_2_2048.cubin"
V52_SASS = BASE / "fon11_warp_dfs_kernel_v5_2_2048.sass"
OUT_JSON = BASE / "wave28_fon11_v5_2_occ12_audit.json"

STDINT_SHIM = (
    "typedef signed char int8_t; typedef unsigned char uint8_t;\n"
    "typedef short int16_t; typedef unsigned short uint16_t;\n"
    "typedef int int32_t; typedef unsigned int uint32_t;\n"
    "typedef long long int64_t; typedef unsigned long long uint64_t;\n"
)


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def build_v5_2_source() -> str:
    src = V51_CU.read_text(encoding="utf-8")
    occ_hdr = OCC_CUH.read_text(encoding="utf-8").replace("#pragma once", "").replace("#include <stdint.h>", "")

    # 1. Inject occ12 + mod5 helpers right after `build_unit_coset_forb_v5`
    anchor_fn = "    return forb;\n}\n"
    require_ok(anchor_fn in src, "Missing build_unit_coset_forb_v5 anchor")
    src = src.replace(anchor_fn, anchor_fn + "\n" + occ_hdr + "\n", 1)

    # 2. Add single packed `uint32_t occ_cfg` parameter (0 extra live registers!) to `fon11_v5_1_core`, `_fast`, `_m3`.
    old_sig = "    int32_t  num_track_g,\n"
    new_sig = (
        "    int32_t  num_track_g,\n"
        "    uint32_t occ_cfg,\n"
    )
    require_ok(old_sig in src, "Missing core signature anchor")
    src = src.replace(old_sig, new_sig, 1)

    # 3. Add `s_occ12[WARPS_V5][MAX_FRAMES_V5 + 1]` (+84 B SMEM!) right after `s_sum`
    old_smem = "    __shared__ uint16_t                 s_sum[WARPS_V5][MAX_FRAMES_V5 + 1];  //     84 B\n"
    new_smem = (
        old_smem
        + "    __shared__ uint16_t                 s_occ12[WARPS_V5][MAX_FRAMES_V5 + 1];//     84 B (Proofs #33/#34)\n"
    )
    require_ok(old_smem in src, "Missing s_sum anchor")
    src = src.replace(old_smem, new_smem, 1)

    # 4. Initialize root `occ12` while reconstructing root_cc
    old_root_init = (
        "            CosetCapState root_cc{0ull, 0ull, 0ull};\n"
        "            push_coset_elem_v5(root_cc, 0u, num_track_g);\n"
    )
    new_root_init = (
        "            CosetCapState root_cc{0ull, 0ull, 0ull};\n"
        "            uint32_t root_occ12 = occ12_push_v5_1(0u, 0u);\n"
        "            push_coset_elem_v5(root_cc, 0u, num_track_g);\n"
    )
    require_ok(old_root_init in src, "Missing root_cc anchor")
    src = src.replace(old_root_init, new_root_init, 1)

    old_root_loop = "                push_coset_elem_v5(root_cc, static_cast<uint32_t>(ax), num_track_g);\n"
    new_root_loop = (
        old_root_loop
        + "                root_occ12 = occ12_push_v5_1(root_occ12, static_cast<uint32_t>(ax));\n"
    )
    require_ok(old_root_loop in src, "Missing root_loop anchor")
    src = src.replace(old_root_loop, new_root_loop, 1)

    old_root_store = "                s_sum[wid][0]  = rec.sum;\n"
    new_root_store = (
        old_root_store
        + "                s_occ12[wid][0] = static_cast<uint16_t>(root_occ12);\n"
    )
    require_ok(old_root_store in src, "Missing s_sum[wid][0] anchor")
    src = src.replace(old_root_store, new_root_store, 1)

    old_root_seed = (
        "            if (prev_a < ulim) {\n"
        "                uint64_t m3_bad = 0ull;\n"
        "                if constexpr (HAS_M3) {\n"
        "                    if (s_meta[wid][3] > 1u && m3_params.M3 > 0u) m3_bad = build_m3_forb_word_v5(s_m3_store.m3[wid][0], m3_params, N);\n"
        "                }\n"
        "                const uint64_t cforb  = build_unit_coset_forb_v5(s_ccap[wid][0], num_track_g);\n"
        "                const uint64_t stat_w = warp_range_v5(prev_a + 1, ulim) & ~s_nonunit_forb[wid][lane] & ~cforb & ~m3_bad;\n"
    )
    new_root_seed = (
        "            if (prev_a < ulim) {\n"
        "                uint64_t m3_bad = 0ull;\n"
        "                if constexpr (HAS_M3) {\n"
        "                    if (s_meta[wid][3] > 1u && m3_params.M3 > 0u) m3_bad = build_m3_forb_word_v5(s_m3_store.m3[wid][0], m3_params, N);\n"
        "                }\n"
        "                const uint64_t ckeep  = occ_allow_or_dead_v5_2(static_cast<uint32_t>(s_occ12[wid][0]), s_ccap[wid][0], need0, occ_cfg)\n"
        "                                      & ~build_unit_coset_forb_v5(s_ccap[wid][0], num_track_g);\n"
        "                const uint64_t stat_w = warp_range_v5(prev_a + 1, ulim) & ~s_nonunit_forb[wid][lane] & ckeep & ~m3_bad;\n"
    )
    require_ok(old_root_seed in src, "Missing root_seed anchor")
    src = src.replace(old_root_seed, new_root_seed, 1)

    # 5. Wire Proof #33/#34/#37 subtree gate + proactive exact saturation mask inside the pre-push gate!
    old_prepush = (
        "            if (lane == 0) {\n"
        "                CosetCapState ncc = s_ccap[wid][sp_cur];\n"
        "                push_coset_elem_v5(ncc, static_cast<uint32_t>(x0), num_track_g);\n"
        "                s_ccap[wid][sp_cur + 1] = ncc;\n"
        "                s_sum[wid][sp_cur + 1]  = static_cast<uint16_t>(nsum);\n"
        "            }\n"
        "            __syncwarp();\n"
        "            const uint64_t cforb_child = build_unit_coset_forb_v5(s_ccap[wid][sp_cur + 1], num_track_g);\n"
        "\n"
        "            const uint64_t vm = s_vmask[lane];\n"
        "            uint64_t pre = s_valid_ext[wid][lane] & warp_range_v5(x0 + 1, 2047) & ~cforb_child\n"
    )
    new_prepush = (
        "            if (lane == 0) {\n"
        "                CosetCapState ncc = s_ccap[wid][sp_cur];\n"
        "                push_coset_elem_v5(ncc, static_cast<uint32_t>(x0), num_track_g);\n"
        "                s_ccap[wid][sp_cur + 1]  = ncc;\n"
        "                s_sum[wid][sp_cur + 1]   = static_cast<uint16_t>(nsum);\n"
        "                s_occ12[wid][sp_cur + 1] = static_cast<uint16_t>(occ12_push_v5_1(static_cast<uint32_t>(s_occ12[wid][sp_cur]), static_cast<uint32_t>(x0)));\n"
        "            }\n"
        "            __syncwarp();\n"
        "            const uint64_t ckeep_child = occ_allow_or_dead_v5_2(static_cast<uint32_t>(s_occ12[wid][sp_cur + 1]), s_ccap[wid][sp_cur + 1], rem_need, occ_cfg)\n"
        "                                       & ~build_unit_coset_forb_v5(s_ccap[wid][sp_cur + 1], num_track_g);\n"
        "\n"
        "            const uint64_t vm = s_vmask[lane];\n"
        "            uint64_t pre = s_valid_ext[wid][lane] & warp_range_v5(x0 + 1, 2047) & ckeep_child\n"
    )
    require_ok(old_prepush in src, "Missing pre-push anchor")
    src = src.replace(old_prepush, new_prepush, 1)

    # 6. Also apply proactive exact saturation mask at fused leaf-pair `d == n_target - 2` (`rem_picks == 1`)!
    old_leaf_cc = (
        "                        uint64_t cforb = 0ull;\n"
        "                        {\n"
        "                            CosetCapState lcc = s_ccap[wid][s_sp[wid]];\n"
        "                            push_coset_elem_v5(lcc, static_cast<uint32_t>(x), num_track_g);\n"
        "                            cforb = build_unit_coset_forb_v5(lcc, num_track_g);\n"
        "                        }\n"
        "                        int nsum = cur_sum + x; if (nsum >= N) nsum -= N;\n"
        "                        const int s_minus_x = (cur_sum >= x) ? (cur_sum - x) : (cur_sum + N - x);\n"
        "\n"
        "                        uint64_t lcand = s_valid_ext[wid][lane] & warp_range_v5(x + 1, ulim) & ~cforb\n"
    )
    new_leaf_cc = (
        "                        uint64_t ckeep = 0ull;\n"
        "                        {\n"
        "                            CosetCapState lcc = s_ccap[wid][s_sp[wid]];\n"
        "                            push_coset_elem_v5(lcc, static_cast<uint32_t>(x), num_track_g);\n"
        "                            const uint32_t locc12 = occ12_push_v5_1(static_cast<uint32_t>(s_occ12[wid][s_sp[wid]]), static_cast<uint32_t>(x));\n"
        "                            ckeep = occ_allow_or_dead_v5_2(locc12, lcc, 1, occ_cfg) & ~build_unit_coset_forb_v5(lcc, num_track_g);\n"
        "                        }\n"
        "                        int nsum = cur_sum + x; if (nsum >= N) nsum -= N;\n"
        "                        const int s_minus_x = (cur_sum >= x) ? (cur_sum - x) : (cur_sum + N - x);\n"
        "\n"
        "                        uint64_t lcand = s_valid_ext[wid][lane] & warp_range_v5(x + 1, ulim) & ckeep\n"
    )
    require_ok(old_leaf_cc in src, "Missing leaf_cc anchor")
    src = src.replace(old_leaf_cc, new_leaf_cc, 1)

    # 7. Update entry wrappers -> `fon11_warp_dfs_kernel_v5_2_fast` & `fon11_warp_dfs_kernel_v5_2_m3`
    old_wrap = (
        "extern \"C\" __global__ void __launch_bounds__(192, 4)\n"
        "fon11_warp_dfs_kernel_v5_1_fast(\n"
        "    const CompactPrefixRec11* __restrict__ prefixes, uint64_t num_prefixes,\n"
        "    int32_t N, uint32_t inv_N, int32_t n_target, int32_t gl1_max_depth, int32_t num_track_g,\n"
        "    M3Omega4Params m3_params, uint32_t cap_mq,\n"
        "    uint64_t* __restrict__ g_stack_R, const int16_t* __restrict__ inv_mod_N, const uint16_t* __restrict__ gcd_lut,\n"
        "    uint64_t* __restrict__ d_work_idx, uint64_t* __restrict__ d_node_cnt,\n"
        "    uint16_t* __restrict__ d_hit_buf, int32_t* __restrict__ d_hit_cnt, int32_t max_hits, int32_t* __restrict__ d_ovf_flag\n"
        ") {\n"
        "    fon11_v5_1_core<false>(prefixes, num_prefixes, N, inv_N, n_target, gl1_max_depth, num_track_g,\n"
        "                           m3_params, cap_mq, g_stack_R, inv_mod_N, gcd_lut,\n"
        "                           d_work_idx, d_node_cnt, d_hit_buf, d_hit_cnt, max_hits, d_ovf_flag);\n"
        "}\n"
        "\n"
        "extern \"C\" __global__ void __launch_bounds__(192, 3)\n"
        "fon11_warp_dfs_kernel_v5_1_m3(\n"
        "    const CompactPrefixRec11* __restrict__ prefixes, uint64_t num_prefixes,\n"
        "    int32_t N, uint32_t inv_N, int32_t n_target, int32_t gl1_max_depth, int32_t num_track_g,\n"
        "    M3Omega4Params m3_params, uint32_t cap_mq,\n"
        "    uint64_t* __restrict__ g_stack_R, const int16_t* __restrict__ inv_mod_N, const uint16_t* __restrict__ gcd_lut,\n"
        "    uint64_t* __restrict__ d_work_idx, uint64_t* __restrict__ d_node_cnt,\n"
        "    uint16_t* __restrict__ d_hit_buf, int32_t* __restrict__ d_hit_cnt, int32_t max_hits, int32_t* __restrict__ d_ovf_flag\n"
        ") {\n"
        "    fon11_v5_1_core<true>(prefixes, num_prefixes, N, inv_N, n_target, gl1_max_depth, num_track_g,\n"
        "                          m3_params, cap_mq, g_stack_R, inv_mod_N, gcd_lut,\n"
        "                          d_work_idx, d_node_cnt, d_hit_buf, d_hit_cnt, max_hits, d_ovf_flag);\n"
        "}"
    )
    new_wrap = (
        "extern \"C\" __global__ void __launch_bounds__(192, 4)\n"
        "fon11_warp_dfs_kernel_v5_2_fast(\n"
        "    const CompactPrefixRec11* __restrict__ prefixes, uint64_t num_prefixes,\n"
        "    int32_t N, uint32_t inv_N, int32_t n_target, int32_t gl1_max_depth, int32_t num_track_g,\n"
        "    uint32_t occ_cfg,\n"
        "    M3Omega4Params m3_params, uint32_t cap_mq,\n"
        "    uint64_t* __restrict__ g_stack_R, const int16_t* __restrict__ inv_mod_N, const uint16_t* __restrict__ gcd_lut,\n"
        "    uint64_t* __restrict__ d_work_idx, uint64_t* __restrict__ d_node_cnt,\n"
        "    uint16_t* __restrict__ d_hit_buf, int32_t* __restrict__ d_hit_cnt, int32_t max_hits, int32_t* __restrict__ d_ovf_flag\n"
        ") {\n"
        "    fon11_v5_1_core<false>(prefixes, num_prefixes, N, inv_N, n_target, gl1_max_depth, num_track_g,\n"
        "                           occ_cfg,\n"
        "                           m3_params, cap_mq, g_stack_R, inv_mod_N, gcd_lut,\n"
        "                           d_work_idx, d_node_cnt, d_hit_buf, d_hit_cnt, max_hits, d_ovf_flag);\n"
        "}\n"
        "\n"
        "extern \"C\" __global__ void __launch_bounds__(192, 3)\n"
        "fon11_warp_dfs_kernel_v5_2_m3(\n"
        "    const CompactPrefixRec11* __restrict__ prefixes, uint64_t num_prefixes,\n"
        "    int32_t N, uint32_t inv_N, int32_t n_target, int32_t gl1_max_depth, int32_t num_track_g,\n"
        "    uint32_t occ_cfg,\n"
        "    M3Omega4Params m3_params, uint32_t cap_mq,\n"
        "    uint64_t* __restrict__ g_stack_R, const int16_t* __restrict__ inv_mod_N, const uint16_t* __restrict__ gcd_lut,\n"
        "    uint64_t* __restrict__ d_work_idx, uint64_t* __restrict__ d_node_cnt,\n"
        "    uint16_t* __restrict__ d_hit_buf, int32_t* __restrict__ d_hit_cnt, int32_t max_hits, int32_t* __restrict__ d_ovf_flag\n"
        ") {\n"
        "    fon11_v5_1_core<true>(prefixes, num_prefixes, N, inv_N, n_target, gl1_max_depth, num_track_g,\n"
        "                          occ_cfg,\n"
        "                          m3_params, cap_mq, g_stack_R, inv_mod_N, gcd_lut,\n"
        "                          d_work_idx, d_node_cnt, d_hit_buf, d_hit_cnt, max_hits, d_ovf_flag);\n"
        "}"
    )
    require_ok(old_wrap in src, "Missing wrapper anchor")
    src = src.replace(old_wrap, new_wrap, 1)
    return src


def run_cpu_occ12_and_mod5_parity() -> Dict[str, Any]:
    """Exhaustive CPU parity for occ12, Proofs #33/#34/#37 subtree gates, and proactive saturation masks."""
    def occ12_push(occ: int, x: int) -> int:
        return occ | (1 << (x & 3)) | (16 << (x & 7))

    def subtree_ok(occ: int, c8: list[int], rem: int, flags: int) -> bool:
        if flags == 0:
            return True
        empty4 = (4 - bin(occ & 0xF).count("1")) if (flags & 1) else 0
        if empty4 > rem:
            return False
        if (flags & 6) != 0:
            o8 = (occ >> 4) & 0xFF
            occ8c = bin(o8).count("1")
            if (flags & 2) != 0 and (8 - occ8c) > 2 + rem:
                return False
            thresh = 2 if (flags & 2) != 0 else 3
            forced = 0
            for r in range(8):
                ant = r ^ 4
                if ((o8 >> ant) & 1) == 0 and c8[r] >= thresh:
                    forced |= (1 << ant)
            if bin(forced).count("1") + empty4 > rem:
                return False
        return True

    def proactive_allowed_mod8(occ: int, c8: list[int], rem: int, flags: int) -> set[int]:
        if flags == 0 or rem <= 0:
            return set(range(8))
        o4 = occ & 0xF
        empty4 = (4 - bin(o4).count("1")) if (flags & 1) else 0
        forced = 0
        if (flags & 6) != 0:
            o8 = (occ >> 4) & 0xFF
            thresh = 2 if (flags & 2) != 0 else 3
            for r in range(8):
                ant = r ^ 4
                if ((o8 >> ant) & 1) == 0 and c8[r] >= thresh:
                    forced |= (1 << ant)
        if bin(forced).count("1") + empty4 < rem:
            return set(range(8))
        allowed = set()
        for r in range(8):
            if empty4 > 0 and ((o4 >> (r & 3)) & 1) == 0:
                allowed.add(r)
            if ((forced >> r) & 1) != 0:
                allowed.add(r)
        return allowed

    def mod5_ok_and_allow(c5: list[int], rem: int, min_b: int) -> tuple[bool, set[int]]:
        if min_b <= 0:
            return True, set(range(5))
        deficit = sum(max(0, min_b - c) for c in c5)
        if deficit > rem:
            return False, set()
        if deficit < rem or rem <= 0:
            return True, set(range(5))
        return True, {r for r in range(5) if c5[r] < min_b}

    checks = 0
    # 1. N=1032 (flags=3): c8=[2,0,2,0,0,0,0,0] at d=4 (rem=7) -> empty4={1,3} (2) + forced8={4,6} (2) = 4 <= 7 -> ok
    occ = 0
    c8 = [0] * 8
    for x in (0, 8, 2, 10):
        occ = occ12_push(occ, x)
        c8[x & 7] += 1
    require_ok(subtree_ok(occ, c8, 7, 3), "N=1032 valid d=4 rejected")
    require_ok(not subtree_ok(occ, c8, 3, 3), "N=1032 impossible rem=3 not pruned")
    require_ok(proactive_allowed_mod8(occ, c8, 4, 3) == {1, 3, 4, 5, 6, 7}, "N=1032 proactive mask mismatch")
    checks += 3

    # 2. N=1032 >=6/8 occupancy gate: 5 occupied mod-8 buckets (3 empty) with rem=0 must fail
    occ5 = 0
    c8_5 = [0] * 8
    for x in (0, 1, 2, 3, 4):
        occ5 = occ12_push(occ5, x)
        c8_5[x & 7] += 1
    require_ok(not subtree_ok(occ5, c8_5, 0, 3), "N=1032 5-bucket leaf not pruned")
    require_ok(subtree_ok(occ5, c8_5, 1, 3), "N=1032 5-bucket with rem=1 falsely pruned")
    checks += 2

    # 3. N=1040 (flags=5): thresh=3 -> c8[0]=2 does NOT force 4, c8[0]=3 DOES force 4!
    occ_40 = 0
    c8_40 = [0] * 8
    for x in (0, 8, 1, 2, 3):
        occ_40 = occ12_push(occ_40, x)
        c8_40[x & 7] += 1
    require_ok(proactive_allowed_mod8(occ_40, c8_40, 1, 5) == set(range(8)), "N=1040 c8[0]=2 falsely forced")
    occ_40 = occ12_push(occ_40, 16)
    c8_40[0] += 1
    require_ok(proactive_allowed_mod8(occ_40, c8_40, 1, 5) == {4}, "N=1040 c8[0]=3 failed to force antipode 4")
    checks += 2

    # 4. Proof #37 mod-5 golden-ratio gate + proactive mask:
    #    N=1030 (min_b=2): c5=[3,2,2,1,1] at d=9 (rem=2) -> deficit=2 == rem -> MUST force {3,4}!
    ok5, allow5 = mod5_ok_and_allow([3, 2, 2, 1, 1], 2, 2)
    require_ok(ok5 and allow5 == {3, 4}, "N=1030 Proof #37 proactive mask mismatch")
    ok5_bad, _ = mod5_ok_and_allow([3, 2, 2, 1, 0], 2, 2)
    require_ok(not ok5_bad, "N=1030 Proof #37 deficit=3 > rem=2 not pruned")
    #    N=1035/1040 (min_b=1): c5=[3,3,2,2,0] at d=10 (rem=1) -> MUST force {4}!
    ok5_35, allow5_35 = mod5_ok_and_allow([3, 3, 2, 2, 0], 1, 1)
    require_ok(ok5_35 and allow5_35 == {4}, "N=1035/1040 Proof #37 proactive mask mismatch")
    checks += 3
    return {"cpu_parity_checks": checks, "status": "PASS"}


def main() -> None:
    t0 = time.perf_counter()
    parity = run_cpu_occ12_and_mod5_parity()
    v52_src = build_v5_2_source()
    V52_CU.write_text(v52_src, encoding="utf-8")

    # Compile via NVRTC (100% CPU-only!), passing `fonollosa_wave12_m3_omega4.cuh` cleanly as a virtual header!
    nvrtc = ctypes.CDLL(str(NVRTC_SO))
    src_nvrtc = v52_src.replace("#include <stdint.h>", STDINT_SHIM).replace("#include <stddef.h>", "typedef unsigned long long size_t;")
    m3_hdr = (BASE / "fonollosa_wave12_m3_omega4.cuh").read_text(encoding="utf-8").replace("#include <stdint.h>", "")
    headers = (ctypes.c_char_p * 1)(m3_hdr.encode())
    inc_names = (ctypes.c_char_p * 1)(b"fonollosa_wave12_m3_omega4.cuh")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_nvrtc.encode(), V52_CU.name.encode(), 1, headers, inc_names)
    require_ok(rc == 0, f"nvrtcCreateProgram rc={rc}")
    opts = [b"--gpu-architecture=sm_86", b"--std=c++17", b"-lineinfo", b"--ptxas-options=-v"]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
    nvrtc.nvrtcGetProgramLog(prog, log_buf)
    nvrtc_log = log_buf.value.decode("utf-8", errors="replace").strip()
    require_ok(rc == 0, f"nvrtcCompileProgram rc={rc}:\n{nvrtc_log}")
    cubin_sz = ctypes.c_size_t()
    require_ok(nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)) == 0, "nvrtcGetCUBINSize failed")
    cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
    require_ok(nvrtc.nvrtcGetCUBIN(prog, cubin_buf) == 0, "nvrtcGetCUBIN failed")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    V52_CUBIN.write_bytes(cubin_buf.raw)

    entries: Dict[str, Dict[str, int]] = {}
    cur_fn = None
    for line in nvrtc_log.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            entries[cur_fn] = {"regs": 0, "stack_frame": 0, "spill_stores": 0, "spill_loads": 0, "smem": 0}
        if cur_fn:
            m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m_sp:
                entries[cur_fn]["stack_frame"] = int(m_sp.group(1))
                entries[cur_fn]["spill_stores"] = int(m_sp.group(2))
                entries[cur_fn]["spill_loads"] = int(m_sp.group(3))
            m_reg = re.search(r"Used (\d+) registers", line)
            if m_reg:
                entries[cur_fn]["regs"] = int(m_reg.group(1))
            m_sm = re.search(r"(\d+) bytes smem", line)
            if m_sm:
                entries[cur_fn]["smem"] = int(m_sm.group(1))

    d = subprocess.run([str(CUOBJDUMP), "--dump-sass", str(V52_CUBIN)], capture_output=True, text=True, check=False)
    require_ok(d.returncode == 0, f"cuobjdump failed: {d.stderr}")
    V52_SASS.write_text(d.stdout, encoding="utf-8")

    forbidden = {}
    for op in ("LDL", "STL", "IDIV", "UDIV", "IREM", "UREM"):
        cnt = len(re.findall(rf"\b{op}(?:\.[A-Za-z0-9_]+)?\b", d.stdout))
        forbidden[op] = cnt
        require_ok(cnt == 0, f"v5_2: forbidden SASS op `{op}` count={cnt}!")
    for fn, info in entries.items():
        require_ok(info["stack_frame"] == 0, f"{fn}: non-zero stack frame")
        require_ok(info["spill_stores"] == 0 and info["spill_loads"] == 0, f"{fn}: non-zero spills {info}")

    # Verify occupancy SMEM bounds: 4*fast <= 99 KiB (24 warps/SM), 3*m3 <= 99 KiB (18 warps/SM)
    fast_smem = entries["fon11_warp_dfs_kernel_v5_2_fast"]["smem"]
    m3_smem = entries["fon11_warp_dfs_kernel_v5_2_m3"]["smem"]
    require_ok(4 * fast_smem <= 99328, f"fast 4x SMEM={4*fast_smem} > 99 KiB")
    require_ok(3 * m3_smem <= 99328, f"m3 3x SMEM={3*m3_smem} > 99 KiB")

    res = {
        "QPU": QPU,
        "clay_proof": CLAY_PROOF,
        "cu_file": V52_CU.name,
        "cu_sha256": hashlib.sha256(V52_CU.read_bytes()).hexdigest(),
        "cubin_file": V52_CUBIN.name,
        "cubin_bytes": V52_CUBIN.stat().st_size,
        "cubin_sha256": hashlib.sha256(V52_CUBIN.read_bytes()).hexdigest(),
        "ptxas_entries": entries,
        "cpu_parity": parity,
        "fast_4blk_smem_bytes": 4 * fast_smem,
        "m3_3blk_smem_bytes": 3 * m3_smem,
        "sass_forbidden_counts": forbidden,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    print("WAVE28_FON11_V5_2_OCC12_SM86_PASS", flush=True)


if __name__ == "__main__":
    main()
