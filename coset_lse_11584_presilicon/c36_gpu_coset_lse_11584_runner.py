#!/usr/bin/env python3
"""Campaign 36 Unified `MAX_M_V4 = 11,584` On-GPU Relay-BP-S + Cesaro Rescue + 64/128-Det Coset-LSE Runner.

Pairs ALL 6 zero-spill `sm_86` CUBINs (`0 / 0` LDL/STL spills, `STACK = 0`, `0 IDIV/UDIV`):
  1. `relay_bp_s_active_11584_sm86.cubin`        (46 regs, dynamic SMEM 40.3 / 53.3 / 94.1 KiB <= 99 KiB + Cesaro rescue)
  2. `extract_unsat_clusters_64_v4_11584.cubin`  (59 regs, 25,360 B SMEM, closed-hull 64-det BFS)
  3. `warp_lsd_osd2_64det_coset_v3.cubin`        (56 regs, 36,256 B SMEM, ITS WAR-hardened 64-det Coset-LSE)
  4. `extract_unsat_clusters_128_v4_11584.cubin` (29 regs, 26,512 B SMEM, closed-hull 128-det BFS)
  5. `warp_lsd_osd2_128det_coset_v2.cubin`       (48 regs, 39,504 B SMEM, ITS WAR-hardened 128-det Coset-LSE)
  6. `apply_cluster_corrections_atomic_v2.cubin` (22/20 regs, 0 B SMEM, atomicXor hard-bit writeback)

Host-launch guarantees:
  - Explicit 64-bit `ctypes.c_size_t` / `c_uint64` `.argtypes` on every `libcuda.so.1` call.
  - Mandatory `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100` AND
    `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = dyn_smem_bytes` before every `relay_11584` launch!
  - Full `conv_code in {0, 1, 2}` telemetry tracking direct BP (`1`), Cesaro limit-cycle rescue (`2`),
    and cluster-LSD / CPU fallback (`0`).
  - Strict ABI guard `n_obs <= 32` for `uint32_t col_log_mask` (exact for `[[762, 14]]`, `[[762, 30]]`,
    `[[1008, 30]]` `SL2F8`; `[[1778, 50]]` requires Wave 30 `uint64_t col_log_mask` upgrade for exact 50-bit Coset-LSE!).

Compliance: QPU = False | clay_proof = 0 | 0 bare asserts | 0 /tmp writes | 0 unlink.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

QPU = False
CLAY_PROOF = 0
BASE = Path("/home/anthony/projects/qforge-atlas/external/antigravity-lane/gemini-carbon-brief-2026-12-04/verify_carbon")

MAX_M_V4 = 11584
SM86_MAX_DYN_SMEM = 99328
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9

CUBIN_FILES: Dict[str, Tuple[str, str]] = {
    "relay": ("relay_bp_s_active_11584_sm86.cubin", "relay_bp_s_active_11584_sm86_kernel"),
    "ext64": ("extract_unsat_clusters_64_v4_11584.cubin", "extract_unsat_clusters_64_v4_11584_kernel"),
    "lsd64": ("warp_lsd_osd2_64det_coset_v3.cubin", "warp_lsd_osd2_64det_coset_v3_kernel"),
    "ext128": ("extract_unsat_clusters_128_v4_11584.cubin", "extract_unsat_clusters_128_v4_11584_kernel"),
    "lsd128": ("warp_lsd_osd2_128det_coset_v2.cubin", "warp_lsd_osd2_128det_coset_v2_kernel"),
    "apply": ("apply_cluster_corrections_atomic_v2.cubin", "apply_cluster_corrections_atomic_64_kernel"),
}


class U128Det(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]


class ClusterJob64Closed(ctypes.Structure):
    _fields_ = [
        ("syndrome_mask", ctypes.c_uint64),
        ("num_vars", ctypes.c_int32),
        ("shot_id", ctypes.c_int32),
        ("col_check_mask", ctypes.c_uint64 * 256),
        ("col_log_mask", ctypes.c_uint32 * 256),
        ("abs_llr", ctypes.c_float * 256),
        ("global_var_idx", ctypes.c_int32 * 256),
    ]


class ClusterJob128Closed(ctypes.Structure):
    _fields_ = [
        ("syndrome_mask", U128Det),
        ("num_vars", ctypes.c_int32),
        ("shot_id", ctypes.c_int32),
        ("col_check_mask", U128Det * 384),
        ("col_log_mask", ctypes.c_uint32 * 384),
        ("abs_llr", ctypes.c_float * 384),
        ("global_var_idx", ctypes.c_int32 * 384),
    ]


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


require_ok(ctypes.sizeof(ClusterJob64Closed) == 5136, f"ClusterJob64Closed size={ctypes.sizeof(ClusterJob64Closed)}")
require_ok(ctypes.sizeof(ClusterJob128Closed) == 10776, f"ClusterJob128Closed size={ctypes.sizeof(ClusterJob128Closed)}")


def relay_11584_smem_and_block(M_det: int) -> Tuple[int, int, int, int]:
    """Compute exact (M_pad32, par_words, dyn_smem_bytes, block_x) for `relay_bp_s_active_11584_sm86_kernel`."""
    require_ok(1 <= M_det <= MAX_M_V4, f"M_det={M_det} outside [1, {MAX_M_V4}]")
    m_pad32 = (M_det + 31) & ~31
    par_words = m_pad32 >> 5
    dyn_bytes = ((m_pad32 << 1) + par_words) * 4
    require_ok(dyn_bytes <= SM86_MAX_DYN_SMEM, f"dyn_bytes={dyn_bytes} > {SM86_MAX_DYN_SMEM}")
    block_x = 256 if dyn_bytes <= 49152 else 512
    return m_pad32, par_words, dyn_bytes, block_x


def build_dem_csr_structures(
    h_indptr: np.ndarray, h_indices: np.ndarray, prior_p: np.ndarray, l_indptr: np.ndarray, l_indices: np.ndarray
) -> Dict[str, Any]:
    """Convert active-sector CSR parity matrix H [M_det x V_faults] + observable matrix L [k x V_faults]
    into zero-spill `relay_bp_s_active_11584` + `extract_unsat_clusters` CSR arrays (`deg_v <= 8` verified!)."""
    M_det = int(len(h_indptr) - 1)
    V_faults = int(len(prior_p))
    n_obs = int(len(l_indptr) - 1)
    require_ok(1 <= M_det <= MAX_M_V4, f"M_det={M_det} exceeds MAX_M_V4={MAX_M_V4}")
    require_ok(
        n_obs <= 32,
        f"n_obs={n_obs} exceeds uint32_t col_log_mask (32); requires uint64_t Coset-LSE upgrade for k > 32!",
    )

    c2v_off = np.ascontiguousarray(h_indptr, dtype=np.int32)
    c2v_idx = np.ascontiguousarray(h_indices, dtype=np.int32)
    E_edges = int(len(c2v_idx))

    # Build v2c CSR + local check neighbor slot `e2c_slot`
    v_deg = np.zeros(V_faults, dtype=np.int32)
    np.add.at(v_deg, c2v_idx, 1)
    max_deg_v = int(v_deg.max()) if V_faults > 0 else 0
    require_ok(max_deg_v <= 8, f"relay_11584 requires deg_v <= 8 (got max_deg_v={max_deg_v})")

    v2e_off = np.zeros(V_faults + 1, dtype=np.int32)
    np.cumsum(v_deg, out=v2e_off[1:])
    e2c_idx = np.empty(E_edges, dtype=np.int32)
    e2c_slot = np.empty(E_edges, dtype=np.uint16)
    v_cur = v2e_off[:-1].copy()
    for c in range(M_det):
        s0, s1 = int(c2v_off[c]), int(c2v_off[c + 1])
        deg_c = s1 - s0
        require_ok(deg_c <= 65535, f"Check {c} degree {deg_c} exceeds uint16_t slot")
        for slot_i, e_idx in enumerate(range(s0, s1)):
            v = int(c2v_idx[e_idx])
            pos = int(v_cur[v])
            e2c_idx[pos] = c
            e2c_slot[pos] = slot_i
            v_cur[v] = pos + 1

    # Prior LLR = log((1 - p) / p), clamped cleanly for float32 stability
    p_clip = np.clip(np.asarray(prior_p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    prior_llr = np.ascontiguousarray(np.log((1.0 - p_clip) / p_clip), dtype=np.float32)

    var_log_mask = np.zeros(V_faults, dtype=np.uint32)
    for oid in range(n_obs):
        bit = np.uint32(1 << oid)
        cols = l_indices[l_indptr[oid] : l_indptr[oid + 1]]
        var_log_mask[cols] |= bit

    return {
        "M_det": M_det,
        "V_faults": V_faults,
        "V_words": (V_faults + 31) >> 5,
        "E_edges": E_edges,
        "n_obs": n_obs,
        "max_deg_v": max_deg_v,
        "c2v_off": c2v_off,
        "c2v_idx": c2v_idx,
        "v2e_off": v2e_off,
        "e2c_idx": e2c_idx,
        "e2c_slot": e2c_slot,
        "prior_llr": prior_llr,
        "var_log_mask": var_log_mask,
    }


def residual_unsat_shots_cpu(
    c2v_off: np.ndarray, c2v_idx: np.ndarray, syndromes_u8: np.ndarray, hard_bits_u32: np.ndarray, shot_ids: np.ndarray
) -> np.ndarray:
    """Exact GF(2) residual syndrome check `H * hard ^ syn != 0` on candidate `shot_ids` (0 silent syndrome misses!)."""
    if len(shot_ids) == 0:
        return np.empty(0, dtype=np.int32)
    M_det = int(len(c2v_off) - 1)
    unsat: List[int] = []
    for s in shot_ids:
        si = int(s)
        hb = hard_bits_u32[si]
        syn_s = syndromes_u8[si]
        bad = False
        for c in range(M_det):
            par = int(syn_s[c]) & 1
            for e in range(int(c2v_off[c]), int(c2v_off[c + 1])):
                v = int(c2v_idx[e])
                par ^= int((hb[v >> 5] >> (v & 31)) & 1)
            if par != 0:
                bad = True
                break
        if bad:
            unsat.append(si)
    return np.asarray(unsat, dtype=np.int32)


class CudaCosetLSE11584Runner:
    """Direct libcuda.so.1 unified executor for all 6 zero-spill `MAX_M_V4 = 11,584` sm_86 CUBINs."""

    def __init__(self, cubin_dir: Path = BASE) -> None:
        self.cu = ctypes.CDLL("libcuda.so.1")
        self._bind_argtypes()
        self._chk(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._chk(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self._chk(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev), "cuDevicePrimaryCtxRetain")
        self._chk(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

        self.mods: Dict[str, ctypes.c_void_p] = {}
        self.fns: Dict[str, ctypes.c_void_p] = {}
        self.cubin_shas: Dict[str, str] = {}
        for key, (fname, sym) in CUBIN_FILES.items():
            p = cubin_dir / fname
            require_ok(p.exists(), f"Missing compiled CUBIN: {p}")
            data = p.read_bytes()
            self.cubin_shas[fname] = hashlib.sha256(data).hexdigest()
            mod = ctypes.c_void_p()
            self._chk(self.cu.cuModuleLoadData(ctypes.byref(mod), data), f"cuModuleLoadData({fname})")
            fn = ctypes.c_void_p()
            self._chk(self.cu.cuModuleGetFunction(ctypes.byref(fn), mod, sym.encode()), f"get_fn({sym})")
            self.mods[key] = mod
            self.fns[key] = fn
        # Also load atomic_128 from the same apply module
        fn_a128 = ctypes.c_void_p()
        self._chk(
            self.cu.cuModuleGetFunction(
                ctypes.byref(fn_a128), self.mods["apply"], b"apply_cluster_corrections_atomic_128_kernel"
            ),
            "get_fn(apply_128)",
        )
        self.fns["apply128"] = fn_a128

    def _bind_argtypes(self) -> None:
        self.cu.cuInit.argtypes = [ctypes.c_uint]
        self.cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self.cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cu.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        self.cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.cu.cuCtxSynchronize.argtypes = []
        self.cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.cu.cuDevicePrimaryCtxRelease_v2.argtypes = [ctypes.c_int]

    def _chk(self, rc: int, label: str) -> None:
        require_ok(rc == 0, f"CUDA Driver API {label} failed with rc={rc}")

    def _alloc_htod(self, arr: np.ndarray) -> ctypes.c_uint64:
        arr_c = np.ascontiguousarray(arr)
        ptr = ctypes.c_uint64(0)
        nbytes = max(16, int(arr_c.nbytes))
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), "cuMemAlloc_v2")
        if arr_c.nbytes > 0:
            self._chk(self.cu.cuMemcpyHtoD_v2(ptr, ctypes.c_void_p(arr_c.ctypes.data), int(arr_c.nbytes)), "HtoD")
        return ptr

    def decode_batch(
        self,
        csr: Dict[str, Any],
        syndromes_u8: np.ndarray,
        iters_per_leg: int = 15,
        early_stop_llr_p1: float = 4.5,
        cap64: int = 8192,
        cap128: int = 2048,
    ) -> Dict[str, Any]:
        """Run unified GPU Relay-BP-S (+ Cesaro rescue) -> 64-det Coset-LSE -> 128-det Coset-LSE on one batch!"""
        num_shots = int(syndromes_u8.shape[0])
        M_det = int(csr["M_det"])
        V_faults = int(csr["V_faults"])
        V_words = int(csr["V_words"])
        E_edges = int(csr["E_edges"])
        require_ok(syndromes_u8.shape == (num_shots, M_det), f"Syndrome shape mismatch: {syndromes_u8.shape}")
        if num_shots == 0:
            return {
                "num_shots": 0, "n_bp_direct": 0, "n_cesaro_rescue": 0,
                "n_unconv_after_bp": 0, "n_lsd64_jobs": 0, "n_lsd128_jobs": 0,
                "n_needs_cpu_fb": 0,
                "hard_bits_u32": np.empty((0, V_words), dtype=np.uint32),
                "needs_cpu_fb": np.empty(0, dtype=np.uint8),
            }

        _, _, dyn_bytes, block_x = relay_11584_smem_and_block(M_det)
        self._chk(
            self.cu.cuFuncSetAttribute(self.fns["relay"], CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
            "carveout(relay)",
        )
        self._chk(
            self.cu.cuFuncSetAttribute(
                self.fns["relay"], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_bytes
            ),
            "max_dyn_smem(relay)",
        )

        # Upload static graph + batch syndromes and allocate scratch buffers
        ptrs: List[ctypes.c_uint64] = []

        def alloc_raw(nbytes: int, zero: bool = True) -> ctypes.c_uint64:
            p = ctypes.c_uint64(0)
            self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(p), max(16, nbytes)), "alloc_raw")
            if zero and nbytes > 0:
                self._chk(self.cu.cuMemsetD8_v2(p, 0, nbytes), "memset_zero")
            ptrs.append(p)
            return p

        def upload(arr: np.ndarray) -> ctypes.c_uint64:
            p = self._alloc_htod(arr)
            ptrs.append(p)
            return p

        try:
            d_syn = upload(np.ascontiguousarray(syndromes_u8, dtype=np.uint8))
            d_prior = upload(csr["prior_llr"])
            d_v2e = upload(csr["v2e_off"])
            d_e2c = upload(csr["e2c_idx"])
            d_slot = upload(csr["e2c_slot"])
            d_c2v_off = upload(csr["c2v_off"])
            d_c2v_idx = upload(csr["c2v_idx"])
            d_vlog = upload(csr["var_log_mask"])

            d_msg = alloc_raw(num_shots * E_edges * 2, zero=False)
            d_post = alloc_raw(num_shots * V_faults * 4, zero=False)
            d_ces = alloc_raw(num_shots * V_faults * 4, zero=False)
            d_hard = alloc_raw(num_shots * V_words * 4, zero=True)
            d_conv = alloc_raw(num_shots, zero=True)

            c_shots = ctypes.c_int32(num_shots)
            c_M = ctypes.c_int32(M_det)
            c_V = ctypes.c_int32(V_faults)
            c_Vw = ctypes.c_int32(V_words)
            c_E = ctypes.c_int32(E_edges)
            c_it = ctypes.c_int32(iters_per_leg)

            # Stage 1: Relay-BP-S + Cesaro Limit-Cycle Rescue
            kargs_relay = (ctypes.c_void_p * 17)(
                ctypes.addressof(c_shots), ctypes.addressof(c_M), ctypes.addressof(c_V),
                ctypes.addressof(c_E), ctypes.addressof(c_it),
                ctypes.addressof(d_syn), ctypes.addressof(d_prior),
                ctypes.addressof(d_v2e), ctypes.addressof(d_e2c), ctypes.addressof(d_slot),
                ctypes.addressof(d_c2v_off), ctypes.addressof(d_c2v_idx),
                ctypes.addressof(d_msg), ctypes.addressof(d_post), ctypes.addressof(d_ces),
                ctypes.addressof(d_hard), ctypes.addressof(d_conv),
            )
            self._chk(
                self.cu.cuLaunchKernel(
                    self.fns["relay"], num_shots, 1, 1, block_x, 1, 1, dyn_bytes, None, kargs_relay, None
                ),
                "launch relay_11584",
            )
            self._chk(self.cu.cuCtxSynchronize(), "sync relay_11584")

            h_conv = np.empty(num_shots, dtype=np.uint8)
            self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(h_conv.ctypes.data), d_conv, num_shots), "DtoH conv")
            n_bp_direct = int(np.sum(h_conv == 1))
            n_cesaro = int(np.sum(h_conv == 2))
            unconv = np.nonzero(h_conv == 0)[0].astype(np.int32)

            n_lsd64_jobs = 0
            n_lsd128_jobs = 0
            needs_cpu = np.zeros(num_shots, dtype=np.uint8)

            # Stage 2: 64-Det Closed-Hull BFS + Warp-LSD-OSD2 Coset-LSE + Atomic Writeback
            if len(unconv) > 0:
                d_unc = upload(unconv)
                d_jobs64 = alloc_raw(cap64 * ctypes.sizeof(ClusterJob64Closed), zero=False)
                d_cnt64 = alloc_raw(4, zero=True)
                d_p2 = alloc_raw(num_shots, zero=True)
                d_null = ctypes.c_uint64(0)
                c_nunc = ctypes.c_int32(len(unconv))
                c_cap64 = ctypes.c_int32(cap64)
                c_es1 = ctypes.c_float(early_stop_llr_p1)
                kargs_e64 = (ctypes.c_void_p * 18)(
                    ctypes.addressof(d_unc), ctypes.addressof(c_nunc), ctypes.addressof(c_M), ctypes.addressof(c_V),
                    ctypes.addressof(d_syn), ctypes.addressof(d_hard), ctypes.addressof(d_post),
                    ctypes.addressof(d_null), ctypes.addressof(d_vlog),
                    ctypes.addressof(d_c2v_off), ctypes.addressof(d_c2v_idx),
                    ctypes.addressof(d_v2e), ctypes.addressof(d_e2c),
                    ctypes.addressof(d_jobs64), ctypes.addressof(d_cnt64), ctypes.addressof(c_cap64),
                    ctypes.addressof(d_p2), ctypes.addressof(c_es1),
                )
                self._chk(
                    self.cu.cuLaunchKernel(
                        self.fns["ext64"], len(unconv), 1, 1, 128, 1, 1, 0, None, kargs_e64, None
                    ),
                    "launch ext64",
                )
                self._chk(self.cu.cuCtxSynchronize(), "sync ext64")
                h_cnt64 = ctypes.c_int32(0)
                self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(h_cnt64), d_cnt64, 4), "DtoH cnt64")
                n_lsd64_jobs = min(int(h_cnt64.value), cap64)
                if n_lsd64_jobs > 0:
                    d_bm64 = alloc_raw(n_lsd64_jobs * 4 * 8, zero=True)
                    d_wc64 = alloc_raw(n_lsd64_jobs * 4, zero=True)
                    d_rd64 = alloc_raw(n_lsd64_jobs, zero=True)
                    c_nj64 = ctypes.c_int32(n_lsd64_jobs)
                    kargs_l64 = (ctypes.c_void_p * 5)(
                        ctypes.addressof(d_jobs64), ctypes.addressof(c_nj64),
                        ctypes.addressof(d_bm64), ctypes.addressof(d_wc64), ctypes.addressof(d_rd64),
                    )
                    grid64 = (n_lsd64_jobs + 7) // 8  # 8 warps per 256-thread block
                    self._chk(
                        self.cu.cuLaunchKernel(self.fns["lsd64"], grid64, 1, 1, 256, 1, 1, 0, None, kargs_l64, None),
                        "launch lsd64",
                    )
                    kargs_a64 = (ctypes.c_void_p * 6)(
                        ctypes.addressof(d_jobs64), ctypes.addressof(d_bm64), ctypes.addressof(d_rd64),
                        ctypes.addressof(c_nj64), ctypes.addressof(c_Vw), ctypes.addressof(d_hard),
                    )
                    self._chk(
                        self.cu.cuLaunchKernel(
                            self.fns["apply"], n_lsd64_jobs, 1, 1, 128, 1, 1, 0, None, kargs_a64, None
                        ),
                        "launch apply64",
                    )
                    self._chk(self.cu.cuCtxSynchronize(), "sync apply64")

                # Escalate EVERY shot that either overflowed cap64 (`h_p2 != 0`) OR still has any
                # nonzero residual syndrome after `apply64` (catches rank-deficient `d_rd64 != 0`,
                # early-stop truncation, and >64-det clusters — fixes Wave 29 blind audit CRIT-1!).
                h_p2 = np.empty(num_shots, dtype=np.uint8)
                self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(h_p2.ctypes.data), d_p2, num_shots), "DtoH p2")
                h_hard_mid = np.empty((num_shots, V_words), dtype=np.uint32)
                self._chk(
                    self.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(h_hard_mid.ctypes.data), d_hard, num_shots * V_words * 4),
                    "DtoH hard_bits(post-64)",
                )
                still_unsat_p1 = residual_unsat_shots_cpu(csr["c2v_off"], csr["c2v_idx"], syndromes_u8, h_hard_mid, unconv)
                if len(still_unsat_p1) > 0:
                    h_p2[still_unsat_p1] = 1
                p2_shots = np.nonzero(h_p2 != 0)[0].astype(np.int32)
                if len(p2_shots) > 0:
                    d_p2s = upload(p2_shots)
                    d_jobs128 = alloc_raw(cap128 * ctypes.sizeof(ClusterJob128Closed), zero=False)
                    d_cnt128 = alloc_raw(4, zero=True)
                    d_fb = alloc_raw(num_shots, zero=True)
                    c_np2 = ctypes.c_int32(len(p2_shots))
                    c_cap128 = ctypes.c_int32(cap128)
                    c_es2 = ctypes.c_float(3.402823466e38)
                    kargs_e128 = (ctypes.c_void_p * 18)(
                        ctypes.addressof(d_p2s), ctypes.addressof(c_np2),
                        ctypes.addressof(c_M), ctypes.addressof(c_V), ctypes.addressof(c_Vw),
                        ctypes.addressof(d_syn), ctypes.addressof(d_hard), ctypes.addressof(d_post),
                        ctypes.addressof(d_vlog),
                        ctypes.addressof(d_c2v_off), ctypes.addressof(d_c2v_idx),
                        ctypes.addressof(d_v2e), ctypes.addressof(d_e2c),
                        ctypes.addressof(d_jobs128), ctypes.addressof(d_cnt128), ctypes.addressof(c_cap128),
                        ctypes.addressof(d_fb), ctypes.addressof(c_es2),
                    )
                    self._chk(
                        self.cu.cuLaunchKernel(
                            self.fns["ext128"], len(p2_shots), 1, 1, 128, 1, 1, 0, None, kargs_e128, None
                        ),
                        "launch ext128",
                    )
                    self._chk(self.cu.cuCtxSynchronize(), "sync ext128")
                    h_cnt128 = ctypes.c_int32(0)
                    self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(h_cnt128), d_cnt128, 4), "DtoH cnt128")
                    n_lsd128_jobs = min(int(h_cnt128.value), cap128)
                    if n_lsd128_jobs > 0:
                        d_bm128 = alloc_raw(n_lsd128_jobs * 6 * 8, zero=True)
                        d_wc128 = alloc_raw(n_lsd128_jobs * 4, zero=True)
                        d_rd128 = alloc_raw(n_lsd128_jobs, zero=True)
                        c_nj128 = ctypes.c_int32(n_lsd128_jobs)
                        kargs_l128 = (ctypes.c_void_p * 5)(
                            ctypes.addressof(d_jobs128), ctypes.addressof(c_nj128),
                            ctypes.addressof(d_bm128), ctypes.addressof(d_wc128), ctypes.addressof(d_rd128),
                        )
                        grid128 = (n_lsd128_jobs + 3) // 4  # 4 warps per 128-thread block
                        self._chk(
                            self.cu.cuLaunchKernel(
                                self.fns["lsd128"], grid128, 1, 1, 128, 1, 1, 0, None, kargs_l128, None
                            ),
                            "launch lsd128",
                        )
                        kargs_a128 = (ctypes.c_void_p * 6)(
                            ctypes.addressof(d_jobs128), ctypes.addressof(d_bm128), ctypes.addressof(d_rd128),
                            ctypes.addressof(c_nj128), ctypes.addressof(c_Vw), ctypes.addressof(d_hard),
                        )
                        self._chk(
                            self.cu.cuLaunchKernel(
                                self.fns["apply128"], n_lsd128_jobs, 1, 1, 128, 1, 1, 0, None, kargs_a128, None
                            ),
                            "launch apply128",
                        )
                        self._chk(self.cu.cuCtxSynchronize(), "sync apply128")
                    self._chk(
                        self.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(needs_cpu.ctypes.data), d_fb, num_shots), "DtoH fb"
                    )

            h_hard = np.empty((num_shots, V_words), dtype=np.uint32)
            self._chk(
                self.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(h_hard.ctypes.data), d_hard, num_shots * V_words * 4),
                "DtoH hard_bits",
            )
            # Final zero-miss residual parity check on all originally unconverged shots ->
            # guarantees EVERY shot with `needs_cpu[shot] == 0` has exact zero residual syndrome!
            if len(unconv) > 0:
                still_unsat_final = residual_unsat_shots_cpu(
                    csr["c2v_off"], csr["c2v_idx"], syndromes_u8, h_hard, unconv
                )
                if len(still_unsat_final) > 0:
                    needs_cpu[still_unsat_final] = 1
            return {
                "num_shots": num_shots,
                "n_bp_direct": n_bp_direct,
                "n_cesaro_rescue": n_cesaro,
                "n_unconv_after_bp": int(len(unconv)),
                "n_lsd64_jobs": n_lsd64_jobs,
                "n_lsd128_jobs": n_lsd128_jobs,
                "n_needs_cpu_fb": int(np.sum(needs_cpu != 0)),
                "hard_bits_u32": h_hard,
                "needs_cpu_fb": needs_cpu,
            }
        finally:
            for p in reversed(ptrs):
                self.cu.cuMemFree_v2(p)

    def close(self) -> None:
        for mod in self.mods.values():
            self.cu.cuModuleUnload(mod)
        self.cu.cuDevicePrimaryCtxRelease_v2(self.dev)


def run_cpu_dry_run() -> Dict[str, Any]:
    """100% CPU-only preflight: verifies all 6 CUBINs, struct ABI sizes, SMEM budgets, and synthetic CSR build."""
    t0 = time.perf_counter()
    cubins = {}
    for key, (fname, sym) in CUBIN_FILES.items():
        p = BASE / fname
        require_ok(p.exists(), f"Missing CUBIN {p}")
        data = p.read_bytes()
        cubins[key] = {
            "file": fname,
            "symbol": sym,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    targets = [
        ("Z127-762-14-w7_12r", 4953, 14, True),
        ("Z127-762-30-w8_12r", 4953, 30, True),
        ("SL2F8-1008-30-w8_12r", 6552, 30, True),
        ("Z127-1778-50-w8_12r", 11557, 50, False),  # Needs uint64_t col_log_mask for k=50 exact Coset-LSE!
    ]
    profiles = []
    for name, m_det, k_log, exact_coset_u32 in targets:
        m_pad, pw, dyn_b, blk = relay_11584_smem_and_block(m_det)
        profiles.append({
            "code": name,
            "M_det": m_det,
            "k": k_log,
            "M_pad32": m_pad,
            "par_words_u32": pw,
            "dyn_smem_bytes": dyn_b,
            "block_x": blk,
            "relay_fits_99kb": dyn_b <= SM86_MAX_DYN_SMEM,
            "coset_lse_u32_mask_exact": exact_coset_u32,
        })

    # Synthetic 12-check, 16-fault, 2-observable CSR roundtrip check
    h_indptr = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], dtype=np.int32)
    h_indices = np.array([i % 16 for i in range(24)], dtype=np.int32)
    prior_p = np.full(16, 0.003, dtype=np.float64)
    l_indptr = np.array([0, 2, 4], dtype=np.int32)
    l_indices = np.array([0, 1, 2, 3], dtype=np.int32)
    csr = build_dem_csr_structures(h_indptr, h_indices, prior_p, l_indptr, l_indices)
    require_ok(csr["M_det"] == 12 and csr["V_faults"] == 16 and csr["max_deg_v"] <= 8, "CSR build mismatch")
    # Also assert k=50 guard fires cleanly!
    caught_k50 = False
    try:
        build_dem_csr_structures(h_indptr, h_indices, prior_p, np.arange(51, dtype=np.int32), np.zeros(50, dtype=np.int32))
    except RuntimeError:
        caught_k50 = True
    require_ok(caught_k50, "Expected n_obs > 32 guard to raise RuntimeError!")
    # Regression test for CRIT-1 (`residual_unsat_shots_cpu` catches nonzero residual parity cleanly!)
    syn_t = np.zeros((2, 12), dtype=np.uint8)
    syn_t[1, 0] = 1  # shot 1 has unresolved check 0
    hb_t = np.zeros((2, 1), dtype=np.uint32)
    unsat_t = residual_unsat_shots_cpu(csr["c2v_off"], csr["c2v_idx"], syn_t, hb_t, np.array([0, 1], dtype=np.int32))
    require_ok(list(unsat_t) == [1], f"CRIT-1 residual check failed: {unsat_t}")

    return {
        "mode": "CPU_DRY_RUN_COSET_LSE_11584",
        "QPU": QPU,
        "clay_proof": CLAY_PROOF,
        "sizeof_ClusterJob64Closed": ctypes.sizeof(ClusterJob64Closed),
        "sizeof_ClusterJob128Closed": ctypes.sizeof(ClusterJob128Closed),
        "cubins_6_of_6": cubins,
        "hero_code_profiles": profiles,
        "k_gt_32_guard_verified": caught_k50,
        "crit1_residual_escalation_verified": True,
        "wall_s": round(time.perf_counter() - t0, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Campaign 36 Unified MAX_M_V4=11584 GPU Coset-LSE Runner")
    ap.add_argument("--cpu-dry-run", action="store_true")
    args = ap.parse_args()
    res = run_cpu_dry_run()
    print(json.dumps(res, indent=2))
    print("C36_GPU_COSET_LSE_11584_RUNNER_CPU_DRY_RUN_PASS")


if __name__ == "__main__":
    main()
