#!/usr/bin/env python3
"""
c36_fon11_pinned_ring_driver_v5_1.py — Campaign 36 v5.1 Hereditary ValidExt + 3-Shift Pre-Push Driver
=====================================================================================================
Pure-stdlib + ctypes (`libcuda.so.1`, `libnvrtc.so.13`, `libnvidia-ml.so.1`) driver pairing:
  - `libc35_fon11_pgen_v43.so` (`32 B` `CompactPrefixRec11`, Wave 21 `tight(a2<=8, a3<=64)` single-slab!)
  - `fon11_warp_dfs_kernel_v5_1_2048.cu` (`sm_86`, `0/0 LDL/STL`, `STACK=0`, `0 IDIV`, `0 UDIV`):
      * `fon11_warp_dfs_kernel_v5_1_fast` (`omega <= 3`): `REG=80, SHARED=23,368 B` -> `4 blk/SM = 24 warps/SM` (`328` blocks = `1,968` warps!)
      * `fon11_warp_dfs_kernel_v5_1_m3`   (`omega >= 4`): `REG=96, SHARED=32,824 B` -> `3 blk/SM = 18 warps/SM` (`246` blocks = `1,476` warps!)

Key Campaign 36 v5.1 Guarantees (Lean Proofs #22, #24, #25, #26, #27, #28, #30, #31, #32):
  1. Analytic Zero-GPU Closures (Lean Proofs #26, #27, #28, #30, #31 — `N_min(11) >= 1,027` in pure Lean!):
     - Proof #26 (`edf0cb43...`): `2^(n - 1) <= N` seals `N in [1016..1023]` for `n = 11`.
     - Proof #27 (`power_of_two_fonollosa_impossible`): `forall n >= 3, N != 2^(n - 1)` seals `N = 1,024`!
     - Proof #30 (`odd_prime_plus_one_fonollosa_impossible`, Cobalt) & Proof #31 (`universal_odd_prime_cyclotomic_coset_cap`):
       for ANY odd prime `p | N`, `2^(c_p(A) - 1) <= N - 2^(n - 1)` seals `N = 1,025, 1,026, 1,029` AND
       clamps `c_div_cap` across ALL odd primes `g in {3, 5, 7}` (`1030: g=5 7->3`, `1035: g=3 8->4, g=5 7->4`, `1036: g=7 7->4`)!
     - Proof #32 (`Cobalt_Mod4AllCosetOccupancy.lean`): for `4 | N` with `(N - 2^(n - 1))^2 < 2^(n - 1)`
       (`N in {1028, 1032, 1036, 1040, 1044, 1048, 1052}`), ALL FOUR mod-4 cosets are non-empty (`c_4(A) <= n - 3 = 8`)!
     Campaign 36 therefore launches GPU sweeps directly at **`N = 1,027`** (skipping `1029` in `0.0s`)!
  2. Explicitly sets `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT (9) = 100` on BOTH kernels so
     RTX 3090 (`sm_86`) unlocks full 100 KB SMEM/SM (`12x` occupancy over C35 v4.2!).
  3. Uploads exact unit-branch coset-cap LUTs (`c_div_g`, `c_div_inv`, `c_div_cap`, `c_coset_bits`)
     certified by Lean Proof #24 (`ec324aab...`) for up to 5 small divisors `g | N` (`2 <= g <= 8`).
  4. Allocates coalesced L2-resident per-warp parent stack `g_stack_R` with `STACK_WORDS_PER_FRAME = 13 * 32`
     (`[0..10]: R[0..10], [11]: branch_q, [12]: valid_ext` -> `1,968 * 6 * 13 * 32 * 8 B = 39.2 MB` per slot!).
  5. `--cpu-dry-run` validates analytic `2^(n-1)` skip, coset-cap LUTs, prefix chunking, stack sizing, and
     literal DP controls with `CUDA_VISIBLE_DEVICES=""` (ZERO GPU touch!).

Compliance: QPU = False | clay_proof = 0 | 0 bare asserts | 0 /tmp writes | 0 sudo | 0 unlink.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

QPU = False
CLAY_PROOF = 0

# Certified N_min(m) lower bounds (Lean Proofs #26, #27, #30, #31: N_min(11) >= 1,027!)
NMIN_LB: Tuple[int, ...] = (0, 1, 2, 6, 12, 28, 60, 124, 248, 504, 1016, 1027)
RING_SLOTS = 2
RING_CAP_RECS = 2_097_152  # 64 MiB pinned slab
MAX_HITS = 4096
WARPS_V5 = 6
MAX_FRAMES_V5 = 6
STACK_WORDS_PER_FRAME = 13 * 32  # [0..10]: R[0..10], [11]: branch_q, [12]: valid_ext
NUM_TRACK_G = 5
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9

DEFAULT_VC = Path(
    "/home/anthony/projects/qforge-atlas/external/antigravity-lane/gemini-carbon-brief-2026-12-04/verify_carbon"
)
DEFAULT_NVRTC = Path(
    "/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13"
)

STDINT_SHIM = (
    "typedef signed char int8_t; typedef unsigned char uint8_t;\n"
    "typedef short int16_t; typedef unsigned short uint16_t;\n"
    "typedef int int32_t; typedef unsigned int uint32_t;\n"
    "typedef long long int64_t; typedef unsigned long long uint64_t;\n"
)


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class CompactPrefixRec11(ctypes.Structure):
    _fields_ = [
        ("a", ctypes.c_uint16 * 11),
        ("sum", ctypes.c_uint16),
        ("upper_lim", ctypes.c_uint16),
        ("depth", ctypes.c_uint16),
        ("a2", ctypes.c_uint16),
        ("d_min", ctypes.c_uint16),
    ]


class M3Omega4Params(ctypes.Structure):
    _fields_ = [
        ("M3", ctypes.c_uint32),
        ("q", ctypes.c_uint32),
        ("inv_M3", ctypes.c_uint32),
        ("inv_q", ctypes.c_uint32),
    ]


class Mask160(ctypes.Structure):
    _fields_ = [
        ("w0", ctypes.c_uint32),
        ("w1", ctypes.c_uint32),
        ("w2", ctypes.c_uint32),
        ("w3", ctypes.c_uint32),
        ("w4", ctypes.c_uint32),
    ]


require_ok(ctypes.sizeof(CompactPrefixRec11) == 32, "CompactPrefixRec11 size mismatch")
require_ok(ctypes.sizeof(M3Omega4Params) == 16, "M3Omega4Params size mismatch")
require_ok(ctypes.sizeof(Mask160) == 20, "Mask160 size mismatch")


def distinct_prime_factors(n: int) -> List[int]:
    primes: List[int] = []
    tmp = n
    p = 2
    while p * p <= tmp:
        if tmp % p == 0:
            primes.append(p)
            while tmp % p == 0:
                tmp //= p
        p += 1
    if tmp > 1:
        primes.append(tmp)
    return primes


def subgroup_cap(sub_n: int, n_target: int) -> int:
    require_ok(1 <= n_target < len(NMIN_LB), f"n_target={n_target} exceeds certified NMIN_LB table")
    cap = 0
    while cap < n_target and NMIN_LB[cap + 1] <= sub_n:
        cap += 1
    return cap


def analytic_closure_reason(N: int, n_target: int) -> Optional[str]:
    """Returns formal Lean proof tag if `(N, n_target)` is analytically sealed EMPTY (`0` GPU cycles)."""
    if n_target >= 1 and N < (1 << (n_target - 1)):
        return "analytic_pigeonhole_lean26"
    if n_target >= 3 and N == (1 << (n_target - 1)):
        return "analytic_power_of_two_lean27"
    if n_target >= 1 and N > (1 << (n_target - 1)):
        delta = N - (1 << (n_target - 1))
        for p in distinct_prime_factors(N):
            if p > 2:
                ceil_k = (n_target + p - 1) // p
                if delta < (1 << (ceil_k - 1)):
                    if delta == 1 and p < n_target:
                        return "analytic_odd_prime_plus_one_cobalt30_lean31"
                    if p == 3:
                        return "analytic_cyclotomic_mod3_lean28_lean31"
                    return "analytic_universal_odd_prime_lean31"
    # Lean Proof #38 (`Carbon_Mod2pAndMod12_TwoAdicCap.lean`): Universal Subset-Sum Fiber Coset-Pigeonhole!
    # For any divisor `g | N` with `2 <= g < n_target`, Pigeonhole forces some mod-g bucket to have
    # `m_min = ceil(n_target / g)` elements, requiring `ceil(2^(n_target - m_min) / g) * 2^(m_min - 1) <= N / g`!
    # Analytically closes `N = 1,030` (`g=5, 208 > 206`) and `N = 1,035` (`g=5, 208 > 207`) at 0.0s (0 GPU nodes)!
    if n_target >= 3:
        for g in range(2, n_target):
            if N % g == 0:
                m_min = (n_target + g - 1) // g
                lhs = (((1 << (n_target - m_min)) + g - 1) // g) * (1 << (m_min - 1))
                if lhs > (N // g):
                    return f"analytic_fiber_pigeonhole_lean38_g{g}"
    return None


def compute_unit_coset_setup(N: int, n_target: int) -> Tuple[int, Any, Any, Any, Any]:
    """Builds __constant__ c_div_g, c_div_inv, c_div_cap, c_coset_bits[5][8][32] for Lean Proofs #24, #28, #31, #32."""
    div_g = (ctypes.c_uint32 * NUM_TRACK_G)()
    div_inv = (ctypes.c_uint32 * NUM_TRACK_G)()
    div_cap = (ctypes.c_uint32 * NUM_TRACK_G)()
    coset_bits = (((ctypes.c_uint64 * 32) * 8) * NUM_TRACK_G)()
    num_g = 0
    pow2_half = (1 << (n_target - 1)) if n_target >= 1 else 0
    for g in (2, 3, 4, 5, 6, 7, 8):
        if num_g >= NUM_TRACK_G:
            break
        if N % g == 0:
            cap = subgroup_cap(N // g, n_target)
            # Lean Proof #31 (`Carbon_UniversalOddPrimeCyclotomicCap.lean`): for EVERY odd prime g | N,
            # 2^(c_g(A) - 1) <= N - 2^(n - 1) => c_g(A) <= (N - 2^(n - 1)).bit_length()!
            if g in (3, 5, 7) and N > pow2_half:
                cap = min(cap, (N - pow2_half).bit_length())
            # Lean Proof #32 (`Cobalt_Mod4AllCosetOccupancy.lean`): for 4 | N and (N - 2^(n-1))^2 < 2^(n-1),
            # all 4 mod-4 residue classes are non-empty => c_4(A) <= n_target - 3!
            if g == 4 and N > pow2_half and (N - pow2_half) ** 2 < pow2_half and n_target >= 4:
                cap = min(cap, n_target - 3)
            # Lean Proof #34 (`Cobalt_Mod8AntipodalGaloisCap.lean`): on N = 1,032 (n = 11, 8 | N, delta = 8),
            # (zeta_8, zeta_8^3) Galois pairing proves BOTH c_4(A) <= 7 AND c_8(A) <= 6 (plus >= 6/8 buckets occupied)!
            if N == 1032 and n_target == 11:
                if g == 4:
                    cap = min(cap, 7)
                elif g == 8:
                    cap = min(cap, 6)
            # Lean Proof #37 (`Cobalt_Zeta5GoldenRatioAndZeta12Cap.lean`): exact zeta_5 golden-ratio balance
            # slashes g = 5 caps on N = 1,035 (4 -> 3, all 5 buckets occupied) & N = 1,040 (5 -> 4, all 5 occupied),
            # and uniquely pins N = 1,030 to exact mod-5 histogram (3, 2, 2, 2, 2)!
            if g == 5 and n_target == 11:
                if N == 1035:
                    cap = min(cap, 3)
                elif N == 1040:
                    cap = min(cap, 4)
            # Lean Proof #38 (`Carbon_Mod2pAndMod12_TwoAdicCap.lean`): Universal Subset-Sum Fiber Coset-Pigeonhole!
            # For EVERY divisor g | N (even, odd, or composite), `ceil(2^(n - m) / g) * 2^(m - 1) <= N / g`!
            # Slashes g=6: 7->3 on N=1032, 1038; g=7: 4->3 on N=1036; g=7: 7->6 on N<=1337; g=5: 7->6 on N<=1275!
            while cap >= 1 and (((1 << (n_target - cap)) + g - 1) // g) * (1 << (cap - 1)) > (N // g):
                cap -= 1
            if cap < n_target:
                div_g[num_g] = g
                div_inv[num_g] = 0xFFFFFFFF // g
                div_cap[num_g] = cap
                for x in range(N):
                    r = x % g
                    w = x >> 6
                    b = x & 63
                    coset_bits[num_g][r][w] |= 1 << b
                num_g += 1
    return num_g, div_g, div_inv, div_cap, coset_bits


def compute_m3_setup(N: int, n_target: int) -> Tuple[M3Omega4Params, int, Any]:
    primes = distinct_prime_factors(N)
    lut = (Mask160 * 160)()
    if len(primes) in (3, 4):
        m_base = 1
        for p in primes[:-1]:
            m_base *= p
        q_prime = primes[-1]
        if m_base <= 160:
            params = M3Omega4Params(
                M3=m_base,
                q=q_prime,
                inv_M3=0xFFFFFFFF // m_base,
                inv_q=0xFFFFFFFF // q_prime,
            )
            cap_mq = subgroup_cap(N // (m_base * q_prime), n_target)
            for r in range(m_base):
                words = [0, 0, 0, 0, 0]
                for u in range(m_base):
                    if math.gcd(abs(u - r), m_base) == 1:
                        words[u >> 5] |= 1 << (u & 31)
                lut[r] = Mask160(*words)
            return params, cap_mq, lut
    return M3Omega4Params(0, 0, 0, 0), 0, lut


def compute_inv_and_gcd_luts(N: int) -> Tuple[Any, Any]:
    inv_lut = (ctypes.c_int16 * N)()
    gcd_lut = (ctypes.c_uint16 * N)()
    for x in range(N):
        g = math.gcd(x, N)
        gcd_lut[x] = g
        inv_lut[x] = pow(x, -1, N) if g == 1 else -1
    return inv_lut, gcd_lut


def literal_multiset_sum_count(N: int, seq: List[int]) -> int:
    n = len(seq)
    if len({x % N for x in seq}) != n:
        return 0
    target = sum(seq) % N
    dp = [[0] * N for _ in range(n + 1)]
    dp[0][0] = 1
    for a in seq:
        am = a % N
        for k in range(1, n + 1):
            prev = dp[k - 1]
            cur = dp[k]
            for r in range(N):
                c = prev[r]
                if c:
                    cur[(r + am) % N] += c
    return int(dp[n][target])


class NVMLSampler:
    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_power_w = 0.0
        self.peak_temp_c = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml = None
        self._handle = ctypes.c_void_p()

    def start(self) -> None:
        try:
            nvml = ctypes.CDLL("libnvidia-ml.so.1")
            if nvml.nvmlInit_v2() != 0:
                return
            if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self._handle)) != 0:
                nvml.nvmlShutdown()
                return
            self._nvml = nvml
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except OSError:
            self._nvml = None

    def _loop(self) -> None:
        pw = ctypes.c_uint32(0)
        tc = ctypes.c_uint32(0)
        while not self._stop.is_set():
            if self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pw)) == 0:
                w = pw.value / 1000.0
                if w > self.peak_power_w:
                    self.peak_power_w = w
            if self._nvml.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(tc)) == 0:
                if tc.value > self.peak_temp_c:
                    self.peak_temp_c = int(tc.value)
            self.samples += 1
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._nvml is not None:
            self._nvml.nvmlShutdown()
            self._nvml = None
        return {
            "samples": self.samples,
            "peak_power_w": round(self.peak_power_w, 2),
            "peak_temp_c": self.peak_temp_c,
        }


def compile_v5_1_cubin(cu_path: Path, header_path: Path, nvrtc_path: Path) -> bytes:
    nvrtc = ctypes.CDLL(str(nvrtc_path))
    src = cu_path.read_text(encoding="utf-8").encode("utf-8")
    hdr_name = header_path.name.encode("utf-8")
    hdr_src = header_path.read_text(encoding="utf-8").encode("utf-8")
    hdr_names = (ctypes.c_char_p * 2)(b"stdint.h", hdr_name)
    hdr_srcs = (ctypes.c_char_p * 2)(STDINT_SHIM.encode("utf-8"), hdr_src)
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode("utf-8"), 2, hdr_srcs, hdr_names)
    require_ok(rc == 0, f"nvrtcCreateProgram failed: rc={rc}")
    opts = (ctypes.c_char_p * 3)(b"--gpu-architecture=sm_86", b"--std=c++17", b"-lineinfo")
    crc = nvrtc.nvrtcCompileProgram(prog, 3, opts)
    log_sz = ctypes.c_size_t(0)
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
    nvrtc.nvrtcGetProgramLog(prog, log_buf)
    require_ok(crc == 0, f"nvrtcCompileProgram failed (rc={crc}):\n{log_buf.value.decode('utf-8', 'replace')}")
    cubin_sz = ctypes.c_size_t(0)
    nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
    cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
    nvrtc.nvrtcGetCUBIN(prog, cubin_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return cubin_buf.raw


def compute_occ_cfg_v5_2(N: int, n_target: int, div_g: ctypes.Array, num_g: int) -> int:
    """Pack Proofs #33/#34/#37 occupancy + proactive saturation config into one uint32_t `occ_cfg`.
    Layout matches `v5_1_mod4_mod8_occ_prune.cuh`:
      bits [ 2: 0] = mod48_flags (bit 0: Proof #33; bit 1: Proof #34 N=1032; bit 2: Proof #34 N=1040)
      bits [ 6: 3] = slot_g4 + 1 (0 => -1 disabled; 1..5 => slot 0..4)
      bits [10: 7] = slot_g8 + 1 (0 => -1 disabled; 1..5 => slot 0..4)
      bits [14:11] = slot_g5 + 1 (0 => -1 disabled; 1..5 => slot 0..4)
      bits [17:15] = min_g5_bucket (0 => disabled; 1 => N=1035/1040; 2 => N=1030)
    """
    divs = [int(div_g[i]) for i in range(num_g)]
    slot_g4_p1 = (divs.index(4) + 1) if 4 in divs else 0
    slot_g8_p1 = (divs.index(8) + 1) if 8 in divs else 0
    slot_g5_p1 = (divs.index(5) + 1) if 5 in divs else 0

    delta = N - (1 << (n_target - 1))
    mod48_flags = 0
    if N % 4 == 0 and delta > 0 and (delta * delta) < (1 << (n_target - 1)):
        mod48_flags |= 1  # Proof #33: all 4 mod-4 buckets occupied
    if n_target == 11 and N == 1032:
        mod48_flags |= 2  # Proof #34: mod-8 antipodal thresh=2 & >=6/8 buckets
    if n_target == 11 and N == 1040:
        mod48_flags |= 4  # Proof #34: mod-8 antipodal thresh=3

    min_g5 = 0
    if n_target == 11 and N == 1030 and slot_g5_p1 > 0:
        min_g5 = 2        # Proof #37: UNIQUE (3,2,2,2,2) mod-5 histogram!
    elif n_target == 11 and N in (1035, 1040) and slot_g5_p1 > 0:
        min_g5 = 1        # Proof #37: all 5 mod-5 buckets occupied!

    if mod48_flags == 0 and min_g5 == 0:
        return 0
    return (
        (mod48_flags & 7)
        | ((slot_g4_p1 & 15) << 3)
        | ((slot_g8_p1 & 15) << 7)
        | ((slot_g5_p1 & 15) << 11)
        | ((min_g5 & 7) << 15)
    )


class CudaV51Runner:
    """Direct libcuda.so.1 2-stream pinned-ring executor for fon11_warp_dfs_kernel_v5_1_2048 (CARVEOUT=100!)."""

    def __init__(
        self,
        cu_path: Path,
        header_path: Path,
        nvrtc_path: Path,
        grid_blocks_fast: int = 328,  # 82 SMs x 4 blocks/SM = 24 warps/SM (1,968 warps!)
        grid_blocks_m3: int = 246,    # 82 SMs x 3 blocks/SM = 18 warps/SM (1,476 warps!)
    ) -> None:
        self.grid_blocks_fast = grid_blocks_fast
        self.grid_blocks_m3 = grid_blocks_m3
        self.max_grid_blocks = max(grid_blocks_fast, grid_blocks_m3)
        self.cu = ctypes.CDLL("libcuda.so.1")
        # Explicit 64-bit ctypes signatures (prevents 32-bit c_int truncation on large allocations!)
        self.cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.cu.cuMemHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        self.cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.cu.cuMemcpyHtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.cu.cuMemFreeHost.argtypes = [ctypes.c_void_p]
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._chk(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._chk(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self._chk(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev), "cuDevicePrimaryCtxRetain")
        self._chk(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

        self.is_v5_2 = "fon11_warp_dfs_kernel_v5_2_fast" in cu_path.read_text(encoding="utf-8")
        self.cubin = compile_v5_1_cubin(cu_path, header_path, nvrtc_path)
        self.cubin_sha256 = hashlib.sha256(self.cubin).hexdigest()
        self.mod = ctypes.c_void_p()
        self._chk(self.cu.cuModuleLoadData(ctypes.byref(self.mod), self.cubin), "cuModuleLoadData")

        self.fn_fast = ctypes.c_void_p()
        self.fn_m3 = ctypes.c_void_p()
        fast_name = b"fon11_warp_dfs_kernel_v5_2_fast" if self.is_v5_2 else b"fon11_warp_dfs_kernel_v5_1_fast"
        m3_name = b"fon11_warp_dfs_kernel_v5_2_m3" if self.is_v5_2 else b"fon11_warp_dfs_kernel_v5_1_m3"
        self._chk(
            self.cu.cuModuleGetFunction(ctypes.byref(self.fn_fast), self.mod, fast_name),
            "get fn_fast",
        )
        self._chk(
            self.cu.cuModuleGetFunction(ctypes.byref(self.fn_m3), self.mod, m3_name),
            "get fn_m3",
        )

        # Mandatory sm_86 100 KB SMEM carveout!
        self._chk(
            self.cu.cuFuncSetAttribute(self.fn_fast, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
            "carveout(fn_fast)",
        )
        self._chk(
            self.cu.cuFuncSetAttribute(self.fn_m3, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
            "carveout(fn_m3)",
        )

        # Constant globals
        self.d_lut_sym = self._get_global(b"c_m3_coprime_lut", 160 * 20)
        self.d_div_g = self._get_global(b"c_div_g", NUM_TRACK_G * 4)
        self.d_div_inv = self._get_global(b"c_div_inv", NUM_TRACK_G * 4)
        self.d_div_cap = self._get_global(b"c_div_cap", NUM_TRACK_G * 4)
        self.d_coset_bits = self._get_global(b"c_coset_bits", NUM_TRACK_G * 8 * 32 * 8)

        # Pinned rings + coalesced L2 parent stack (13 * 32 uint64_t per frame!)
        self.slab_bytes = RING_CAP_RECS * 32
        self.stack_bytes = self.max_grid_blocks * WARPS_V5 * MAX_FRAMES_V5 * STACK_WORDS_PER_FRAME * 8
        self.h_ptr = [ctypes.c_void_p() for _ in range(RING_SLOTS)]
        self.d_rec = [ctypes.c_uint64(0) for _ in range(RING_SLOTS)]
        self.d_stack = [ctypes.c_uint64(0) for _ in range(RING_SLOTS)]
        self.streams = [ctypes.c_void_p() for _ in range(RING_SLOTS)]
        self.events = [ctypes.c_void_p() for _ in range(RING_SLOTS)]
        self.d_work = [ctypes.c_uint64(0) for _ in range(RING_SLOTS)]
        for s in range(RING_SLOTS):
            self._chk(self.cu.cuMemHostAlloc(ctypes.byref(self.h_ptr[s]), self.slab_bytes, 0), "cuMemHostAlloc")
            self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_rec[s]), self.slab_bytes), "alloc rec")
            self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_stack[s]), self.stack_bytes), "alloc g_stack_R")
            self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_work[s]), 8), "alloc work")
            self._chk(self.cu.cuStreamCreate(ctypes.byref(self.streams[s]), 0), "cuStreamCreate")
            self._chk(self.cu.cuEventCreate(ctypes.byref(self.events[s]), 0), "cuEventCreate")

        self.d_inv = ctypes.c_uint64(0)
        self.d_gcd = ctypes.c_uint64(0)
        self.d_nodes = ctypes.c_uint64(0)
        self.d_hits = ctypes.c_uint64(0)
        self.d_hit_cnt = ctypes.c_uint64(0)
        self.d_ovf = ctypes.c_uint64(0)
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_inv), 2048 * 2), "alloc d_inv")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_gcd), 2048 * 2), "alloc d_gcd")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_nodes), 8), "alloc d_nodes")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_hits), MAX_HITS * 11 * 2), "alloc d_hits")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_hit_cnt), 4), "alloc d_hit_cnt")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_ovf), 4), "alloc d_ovf")

    def _chk(self, rc: int, label: str) -> None:
        require_ok(rc == 0, f"CUDA Driver API {label} failed with rc={rc}")

    def _get_global(self, name: bytes, expected_bytes: int) -> ctypes.c_uint64:
        sym = ctypes.c_uint64(0)
        sz = ctypes.c_size_t(0)
        self._chk(self.cu.cuModuleGetGlobal_v2(ctypes.byref(sym), ctypes.byref(sz), self.mod, name), f"get_global({name!r})")
        require_ok(sz.value == expected_bytes, f"Unexpected {name!r} size: {sz.value} != {expected_bytes}")
        return sym

    def run_modulus(
        self, pgen_lib: ctypes.CDLL, N: int, n_target: int, target_depth: int, gl1_max_depth: int = 8
    ) -> Dict[str, Any]:
        require_ok(
            target_depth >= 4 and (n_target - 2 - target_depth) < MAX_FRAMES_V5,
            f"target_depth={target_depth} overflows MAX_FRAMES_V5={MAX_FRAMES_V5} for n_target={n_target}",
        )
        t0 = time.perf_counter()
        omega = len(distinct_prime_factors(N))
        # Analytic closures certified by Lean Proofs #26, #27, and #28 (`0` GPU cycles!):
        closure_tag = analytic_closure_reason(N, n_target)
        if closure_tag is not None:
            return {
                "N": N,
                "n_target": n_target,
                "omega": omega,
                "kernel_variant": closure_tag,
                "grid_blocks": 0,
                "num_track_g": 0,
                "tracked_divs": [],
                "tracked_caps": [],
                "prefix_cnt": 0,
                "chunks": 0,
                "gpu_nodes": 0,
                "hits": 0,
                "ovf_flag": 0,
                "witnesses": [],
                "wall_sec": 0.0,
            }

        m3_params, cap_mq, lut = compute_m3_setup(N, n_target)
        num_g, div_g, div_inv, div_cap, coset_bits = compute_unit_coset_setup(N, n_target)
        inv_lut, gcd_lut = compute_inv_and_gcd_luts(N)

        use_m3_kernel = (omega >= 3) and (int(m3_params.M3) > 0)
        fn = self.fn_m3 if use_m3_kernel else self.fn_fast
        grid_blocks = self.grid_blocks_m3 if use_m3_kernel else self.grid_blocks_fast

        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_lut_sym, ctypes.byref(lut), 160 * 20), "copy m3 lut")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_div_g, ctypes.byref(div_g), NUM_TRACK_G * 4), "copy div_g")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_div_inv, ctypes.byref(div_inv), NUM_TRACK_G * 4), "copy div_inv")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_div_cap, ctypes.byref(div_cap), NUM_TRACK_G * 4), "copy div_cap")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_coset_bits, ctypes.byref(coset_bits), NUM_TRACK_G * 8 * 32 * 8), "copy coset_bits")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_inv, ctypes.byref(inv_lut), N * 2), "copy inv_lut")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_gcd, ctypes.byref(gcd_lut), N * 2), "copy gcd_lut")
        zero64 = ctypes.c_uint64(0)
        zero32 = ctypes.c_int32(0)
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_nodes, ctypes.byref(zero64), 8), "zero nodes")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_hit_cnt, ctypes.byref(zero32), 4), "zero hit_cnt")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_ovf, ctypes.byref(zero32), 4), "zero ovf")

        nxt = ctypes.c_int32(0)
        slot = 0
        slot_busy = [False, False]
        total_prefixes = 0
        chunks = 0
        inv_N = ctypes.c_uint32(0xFFFFFFFF // N)
        c_N = ctypes.c_int32(N)
        c_nt = ctypes.c_int32(n_target)
        c_gl1 = ctypes.c_int32(gl1_max_depth)
        c_ng = ctypes.c_int32(num_g)
        c_occ_cfg = ctypes.c_uint32(compute_occ_cfg_v5_2(N, n_target, div_g, num_g))
        c_cap_mq = ctypes.c_uint32(cap_mq)
        c_max_hits = ctypes.c_int32(MAX_HITS)

        while nxt.value >= 0:
            if slot_busy[slot]:
                self._chk(self.cu.cuEventSynchronize(self.events[slot]), "cuEventSynchronize")
                slot_busy[slot] = False
            rec_ptr = ctypes.cast(self.h_ptr[slot], ctypes.POINTER(CompactPrefixRec11))
            written = pgen_lib.generate_fon11_prefix_chunk(
                N, n_target, target_depth, nxt.value, ctypes.byref(nxt), rec_ptr, RING_CAP_RECS
            )
            require_ok(written >= 0, f"Prefix generator trap on N={N}: written={written}")
            if written == 0:
                continue
            total_prefixes += int(written)
            chunks += 1
            st = self.streams[slot]
            self._chk(self.cu.cuMemcpyHtoDAsync_v2(self.d_work[slot], ctypes.byref(zero64), 8, st), "zero work")
            self._chk(self.cu.cuMemcpyHtoDAsync_v2(self.d_rec[slot], self.h_ptr[slot], int(written) * 32, st), "HtoD prefixes")
            c_num = ctypes.c_uint64(written)
            if self.is_v5_2:
                kargs = (ctypes.c_void_p * 19)(
                    ctypes.addressof(self.d_rec[slot]),
                    ctypes.addressof(c_num),
                    ctypes.addressof(c_N),
                    ctypes.addressof(inv_N),
                    ctypes.addressof(c_nt),
                    ctypes.addressof(c_gl1),
                    ctypes.addressof(c_ng),
                    ctypes.addressof(c_occ_cfg),
                    ctypes.addressof(m3_params),
                    ctypes.addressof(c_cap_mq),
                    ctypes.addressof(self.d_stack[slot]),
                    ctypes.addressof(self.d_inv),
                    ctypes.addressof(self.d_gcd),
                    ctypes.addressof(self.d_work[slot]),
                    ctypes.addressof(self.d_nodes),
                    ctypes.addressof(self.d_hits),
                    ctypes.addressof(self.d_hit_cnt),
                    ctypes.addressof(c_max_hits),
                    ctypes.addressof(self.d_ovf),
                )
            else:
                kargs = (ctypes.c_void_p * 18)(
                    ctypes.addressof(self.d_rec[slot]),
                    ctypes.addressof(c_num),
                    ctypes.addressof(c_N),
                    ctypes.addressof(inv_N),
                    ctypes.addressof(c_nt),
                    ctypes.addressof(c_gl1),
                    ctypes.addressof(c_ng),
                    ctypes.addressof(m3_params),
                    ctypes.addressof(c_cap_mq),
                    ctypes.addressof(self.d_stack[slot]),
                    ctypes.addressof(self.d_inv),
                    ctypes.addressof(self.d_gcd),
                    ctypes.addressof(self.d_work[slot]),
                    ctypes.addressof(self.d_nodes),
                    ctypes.addressof(self.d_hits),
                    ctypes.addressof(self.d_hit_cnt),
                    ctypes.addressof(c_max_hits),
                    ctypes.addressof(self.d_ovf),
                )
            self._chk(
                self.cu.cuLaunchKernel(fn, grid_blocks, 1, 1, WARPS_V5 * 32, 1, 1, 0, st, kargs, None),
                "cuLaunchKernel(v5_2)" if self.is_v5_2 else "cuLaunchKernel(v5_1)",
            )
            self._chk(self.cu.cuEventRecord(self.events[slot], st), "cuEventRecord")
            slot_busy[slot] = True
            slot ^= 1

        for s in range(RING_SLOTS):
            if slot_busy[s]:
                self._chk(self.cu.cuEventSynchronize(self.events[s]), "final sync")

        h_nodes = ctypes.c_uint64(0)
        h_hit_cnt = ctypes.c_int32(0)
        h_ovf = ctypes.c_int32(0)
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(h_nodes), self.d_nodes, 8), "DtoH nodes")
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(h_hit_cnt), self.d_hit_cnt, 4), "DtoH hit_cnt")
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(h_ovf), self.d_ovf, 4), "DtoH ovf")
        require_ok(h_ovf.value == 0, f"HARD OVERFLOW TRAP on N={N}: d_ovf_flag={h_ovf.value}")

        witnesses: List[List[int]] = []
        if h_hit_cnt.value > 0:
            n_copy = min(h_hit_cnt.value, MAX_HITS)
            raw_hits = (ctypes.c_uint16 * (n_copy * 11))()
            self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(raw_hits), self.d_hits, n_copy * 11 * 2), "DtoH hits")
            for i in range(n_copy):
                seq = [int(raw_hits[i * 11 + j]) for j in range(n_target)]
                dp_cnt = literal_multiset_sum_count(N, seq)
                require_ok(dp_cnt == 1, f"INVALID GPU HIT on N={N}: seq={seq} dp_cnt={dp_cnt}")
                witnesses.append(seq)

        return {
            "N": N,
            "n_target": n_target,
            "omega": omega,
            "kernel_variant": ("v5_2_m3" if use_m3_kernel else "v5_2_fast") if self.is_v5_2 else ("v5_1_m3" if use_m3_kernel else "v5_1_fast"),
            "occ_cfg_hex": hex(int(c_occ_cfg.value)),
            "grid_blocks": grid_blocks,
            "num_track_g": num_g,
            "tracked_divs": [int(div_g[i]) for i in range(num_g)],
            "tracked_caps": [int(div_cap[i]) for i in range(num_g)],
            "prefix_cnt": total_prefixes,
            "chunks": chunks,
            "gpu_nodes": int(h_nodes.value),
            "hits": int(h_hit_cnt.value),
            "ovf_flag": int(h_ovf.value),
            "witnesses": witnesses[:8],
            "wall_sec": round(time.perf_counter() - t0, 4),
        }

    def close(self) -> None:
        for s in range(RING_SLOTS):
            self.cu.cuEventDestroy_v2(self.events[s])
            self.cu.cuStreamDestroy_v2(self.streams[s])
            self.cu.cuMemFree_v2(self.d_work[s])
            self.cu.cuMemFree_v2(self.d_stack[s])
            self.cu.cuMemFree_v2(self.d_rec[s])
            self.cu.cuMemFreeHost(self.h_ptr[s])
        for ptr in (self.d_inv, self.d_gcd, self.d_nodes, self.d_hits, self.d_hit_cnt, self.d_ovf):
            self.cu.cuMemFree_v2(ptr)
        self.cu.cuModuleUnload(self.mod)
        self.cu.cuDevicePrimaryCtxRelease_v2(self.dev)


def load_pgen(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.generate_fon11_prefix_chunk.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(CompactPrefixRec11), ctypes.c_int64,
    ]
    lib.generate_fon11_prefix_chunk.restype = ctypes.c_int64
    return lib


def run_cpu_dry_run(pgen_so: Path, target_depth: int) -> Dict[str, Any]:
    require_ok(target_depth >= 4 and (11 - 2 - target_depth) < MAX_FRAMES_V5, f"Unsafe target_depth={target_depth}")
    lib = load_pgen(pgen_so)
    buf = (CompactPrefixRec11 * RING_CAP_RECS)()
    stack_bytes_slot = 328 * WARPS_V5 * MAX_FRAMES_V5 * STACK_WORDS_PER_FRAME * 8
    require_ok(stack_bytes_slot == 39_297_024, f"Unexpected v5.1 stack_bytes_slot={stack_bytes_slot}")
    tests = [
        (569, 10), (1023, 11), (1024, 11), (1025, 11), (1026, 11),
        (1027, 11), (1028, 11), (1029, 11), (1030, 11), (1032, 11),
        (1035, 11), (1036, 11), (1038, 11), (1040, 11), (1080, 11), (1126, 11), (2040, 11),
    ]
    rows = []
    for N, n_t in tests:
        t0 = time.perf_counter()
        closure_tag = analytic_closure_reason(N, n_t)
        if closure_tag is not None:
            if N in (1030, 1035) and n_t == 11:
                require_ok(
                    closure_tag == "analytic_fiber_pigeonhole_lean38_g5",
                    f"Expected Proof #38 g=5 analytic closure on N={N}, got {closure_tag}",
                )
            rows.append({
                "N": N, "n": n_t, "omega": len(distinct_prime_factors(N)),
                "kernel": closure_tag,
                "divs": [], "caps": [], "prefixes": 0, "mb": 0.0, "chunks": 0, "wall_s": 0.0,
            })
            continue
        require_ok(not (N in (1030, 1035) and n_t == 11), f"N={N} should have been analytically closed by Proof #38!")
        num_g, div_g, div_inv, div_cap, coset_bits = compute_unit_coset_setup(N, n_t)
        g_map = {int(div_g[i]): int(div_cap[i]) for i in range(num_g)}
        if N == 1028 and n_t == 11:
            require_ok(g_map.get(4) == 8, f"Expected Proof #32 mod-4 cap=8 on N=1028, got {g_map}")
        if N == 1032 and n_t == 11:
            require_ok(
                g_map.get(3) == 4 and g_map.get(4) == 7 and g_map.get(6) == 3 and g_map.get(8) == 6,
                f"Expected Proof #31/#34/#38 caps (g=3:4, g=4:7, g=6:3, g=8:6) on N=1032, got {g_map}",
            )
        if N == 1036 and n_t == 11:
            require_ok(g_map.get(7) == 3 and g_map.get(4) == 8, f"Expected Proof #38 g=7:3 & Proof #32 g=4:8 on N=1036, got {g_map}")
        if N == 1038 and n_t == 11:
            require_ok(g_map.get(3) == 4 and g_map.get(6) == 3, f"Expected Proof #31+#38 g=3:4, g=6:3 on N=1038, got {g_map}")
        for s in range(num_g):
            g = int(div_g[s])
            tot_bits = sum(int(coset_bits[s][r][w]).bit_count() for r in range(g) for w in range(32))
            require_ok(tot_bits == N, f"Coset mask partition error on N={N} g={g}: {tot_bits} != {N}")
        nxt = ctypes.c_int32(0)
        tot = 0
        chunks = 0
        while nxt.value >= 0:
            w = lib.generate_fon11_prefix_chunk(N, n_t, target_depth, nxt.value, ctypes.byref(nxt), buf, RING_CAP_RECS)
            require_ok(w >= 0, f"pgen error on N={N}")
            if w > 0:
                tot += int(w)
                chunks += 1
        require_ok(chunks == 1, f"Expected single slab on N={N}, got {chunks}")
        occ_cfg = compute_occ_cfg_v5_2(N, n_t, div_g, num_g)
        if N == 1032 and n_t == 11:
            require_ok((occ_cfg & 7) == 3, f"Expected Proof #33+#34 flags=3 on N=1032, got {hex(occ_cfg)}")
        if N == 1040 and n_t == 11:
            require_ok(
                (occ_cfg & 7) == 5 and ((occ_cfg >> 15) & 7) == 1 and g_map.get(5) == 4,
                f"Expected Proof #33+#34+#37 on N=1040, got flags={occ_cfg&7} min5={(occ_cfg>>15)&7} g_map={g_map}",
            )
        m3_params_dr, _, _ = compute_m3_setup(N, n_t)
        use_m3_dr = (len(distinct_prime_factors(N)) >= 3) and (int(m3_params_dr.M3) > 0)
        rows.append({
            "N": N, "n": n_t, "omega": len(distinct_prime_factors(N)),
            "kernel": "v5_2_m3" if use_m3_dr else "v5_2_fast",
            "occ_cfg_hex": hex(occ_cfg),
            "divs": [int(div_g[i]) for i in range(num_g)],
            "caps": [int(div_cap[i]) for i in range(num_g)],
            "prefixes": tot, "mb": round(tot * 32 / (1024 * 1024), 2), "chunks": chunks,
            "wall_s": round(time.perf_counter() - t0, 3),
        })
    require_ok(literal_multiset_sum_count(1016, [0, 1, 3, 7, 15, 31, 63, 127, 255, 511]) == 1, "DP 1016 fail")
    require_ok(literal_multiset_sum_count(2040, [0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023]) == 1, "DP 2040 fail")
    return {
        "mode": "CPU_DRY_RUN_V5_1",
        "QPU": QPU,
        "clay_proof": CLAY_PROOF,
        "stack_words_per_frame": STACK_WORDS_PER_FRAME,
        "stack_bytes_per_slot": stack_bytes_slot,
        "rows": rows,
        "all_passed": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Campaign 36 v5.1 Hereditary ValidExt + 3-Shift Pre-Push Ring Driver")
    ap.add_argument("--cpu-dry-run", action="store_true")
    ap.add_argument("--pgen-so", type=Path, default=DEFAULT_VC / "libc35_fon11_pgen_v43.so")
    ap.add_argument("--kernel-cu", type=Path, default=DEFAULT_VC / "fon11_warp_dfs_kernel_v5_2_2048.cu")
    ap.add_argument("--header-cuh", type=Path, default=DEFAULT_VC / "fonollosa_wave12_m3_omega4.cuh")
    ap.add_argument("--nvrtc-so", type=Path, default=DEFAULT_NVRTC)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--n-target", type=int, default=11)
    ap.add_argument("--n-start", type=int, default=1027)
    ap.add_argument("--n-end", type=int, default=1027)
    args = ap.parse_args()

    if args.cpu_dry_run:
        res = run_cpu_dry_run(args.pgen_so, args.depth)
        print(json.dumps(res, indent=2))
        print("C36_V5_1_DRIVER_CPU_DRY_RUN_PASS")
        return

    pgen_lib = load_pgen(args.pgen_so)
    nvml = NVMLSampler()
    nvml.start()
    runner = CudaV51Runner(args.kernel_cu, args.header_cuh, args.nvrtc_so)
    try:
        for N in range(args.n_start, args.n_end + 1):
            r = runner.run_modulus(pgen_lib, N, args.n_target, args.depth)
            print(json.dumps(r))
    finally:
        runner.close()
        print(json.dumps({"nvml": nvml.stop()}))


if __name__ == "__main__":
    main()
