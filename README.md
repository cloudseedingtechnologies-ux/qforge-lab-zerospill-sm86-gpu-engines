# qforge-lab-zerospill-sm86-gpu-engines

Zero-spill `sm_86` GPU engines for qforge-lab (Campaign 35/36).

## Guardrails
- `QPU = false` | `clay_proof = 0`
- No RSA/AES or supremacy claims
- Aliases: `node-a` / `node-b` / `qforge-lab`

## LIVE SILICON (AK2.1)
`ak2_1_live_silicon/` — sealed RTX 3090 beachhead `N ∈ [1016..1020]` EMPTY (`5/5`), `hits=0`, `ovf=0`, omega in {1,2,4}, 100% CPU spot-parity, 4/4 blind controls. This is the only package tier claiming live silicon execution.

## SASS-AUDITED + CPU-VERIFIED PRE-SILICON
- `v5_2_presilicon/` — Campaign 36 v5.2 high-occupancy Fonollosa kernels (`REG 80/96`, `STACK=0`, `0 LDL/STL/IDIV/UDIV`). **Not** live-silicon certified in this repo.
- `coset_lse_11584_presilicon/` — unified 11,584-det Coset-LSE stack (`STACK=0`, `0 LDL/STL/IDIV/UDIV`). **Not** live-silicon certified in this repo.

Independent E-core `cuobjdump` receipts: `sass/sass_audit.log`.
