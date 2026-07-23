# Laguna Optimization Notes

System under test:

- GPU: RTX 5060 Ti, 16 GiB VRAM
- CPU: i3-8100, 4 cores
- RAM: 16 GiB plus 8 GiB swap
- Model: `Laguna-S-2.1-UD-IQ2_XXS.gguf` (35 GiB)

## Baseline

The stable server configuration is:

```sh
GGML_OP_OFFLOAD_MIN_BATCH=1 TURBO_AUTO_ASYMMETRIC=0 \
build/bin/llama-server -m /home/cyrsia/adisk/models/Laguna/Laguna-S-2.1-UD-IQ2_XXS.gguf \
  -ngl all -ncmoe 32 -c 1024 -b 64 -ub 32 -t 4 -tb 4 \
  -ctk turbo3 -ctv turbo3 -fa on --fit off --no-warmup \
  -cram 0 -ctxcp 0 -np 1 --host 127.0.0.1 --port 8088 --no-ui \
  --log-file /tmp/llama_server.log
```

`-ncmoe` means "first N MoE layers on CPU". It is required for the 35 GiB model to fit, but GPU offload is requested for eligible CPU-resident MoE operations with `GGML_OP_OFFLOAD_MIN_BATCH=1`.

| Configuration | VRAM after load | Prompt throughput | Decode throughput | Outcome |
| --- | ---: | ---: | ---: | --- |
| `-ncmoe 30` | 15.77 GiB | N/A | N/A | Model loads but inference fails creating cuBLAS due to only 72 MiB free. |
| `-ncmoe 31` | 15.08 GiB | 0.47 t/s | 0.18 t/s | Stable on a short test with 762 MiB free. |
| `-ncmoe 32` baseline | 14.39 GiB | 0.42 t/s | 0.188 t/s | Stable. |
| 512 MiB expert-cache experiment | 14.96 GiB | 0.41 t/s | 0.204 t/s | Stable; needs cache-path verification. |
| Corrected cache graph scan | 14.96 GiB | 0.38 t/s | 0.209 t/s | Stable; best observed decode so far. |
| `-ncmoe 30`, `-c 256`, `-b 32`, `-ub 16` | 15.75 GiB | 0.29 t/s | 0.210 t/s | Correct output; current fast stable server. |
| `-ncmoe 30`, contiguous selected-expert copies | 15.75 GiB | 0.28-0.32 t/s | 0.242 t/s | Correct output; best decode result on current PCIe link. |
| `-ncmoe 31`, `-c 256`, `-b 64`, `-ub 64` | 15.07 GiB | 0.691 t/s | 0.178 t/s | Correct output; best encode/prefill result. |
| `-ncmoe 31` direct no-cache control, 16 generated tokens | 15.09 GiB | 0.147 t/s | 0.187 t/s | Correct output. |
| `-ncmoe 31`, 512 MiB predictive VRAM cache, 16 generated tokens | 15.59 GiB | 0.158 t/s | 0.236 t/s | Correct output; 26.1% faster than the direct control. |
| `-ncmoe 31`, 640 MiB predictive VRAM cache, 16 generated tokens | 15.80 GiB | 0.103 t/s | 0.234 t/s | Correct output, but only 48 MiB free VRAM and no gain over 512 MiB. |
| `-ncmoe 30`, `-b 16`, `-ub 8`, 64 MiB predictive VRAM cache | 15.82 GiB | 0.108 t/s | 0.214 t/s | Correct output, but slower than the 0.242 t/s no-cache `-ncmoe 30` configuration and only 10 MiB free VRAM. |

## Findings

- The model's expert tensors are `IQ2_XXS` and `IQ3_XXS`, which CUDA supports for `MUL_MAT_ID`.
- The GPU remains underutilized because expert routing and cross-backend copies serialize work; CPU compute and pageable mmap reads can still occur when offload assignment misses.
- mmap model pages are held in Linux file cache. Process RSS of 4-6 GiB does not include all cached model pages; `free -h` showed about 13 GiB in `buff/cache`. This cache is reclaimable and may shrink under pressure.
- `--mmproj-swap` swaps the KV cache for vision encoding. It does not implement MoE expert swapping.
- The static memory map is 23,155.57 MiB CPU-mapped model weights, 13,907.58 MiB CUDA model weights, 30.72 MiB CUDA KV, and 299.95 MiB CUDA compute staging in the normal `-ncmoe 32` configuration. The shrinking process RSS is Linux reclaiming clean mmap page-cache pages.
- A runtime transfer trace found roughly 600-800 MiB of selected expert H2D traffic per decode graph. A persistent expert cache can replace some of that with D2D copies, but indiscriminate LRU replacement caused GPU synchronizations and degraded throughput.
- Eight decode steps showed layer-specific temporal locality: consecutive tokens reused 3.61 of 10 routed experts on average. The cache now ranks entries by observed per-layer expert frequency and, when full, reuses only a same-sized buffer holding the least-frequent and oldest entry. This avoids GPU allocation/free churn while replacing weaker predictions with stronger ones.
- With a 512 MiB VRAM cache, steady-state decode graphs reduced H2D traffic from about 809 MiB to 534-575 MiB, replacing 291-399 MiB with D2D copies. The direct 16-token A/B improved decode from 0.187 t/s to 0.236 t/s with identical output.
- Once the VRAM cache is trained, batched prompt graphs now probe it read-only: they may use resident high-frequency experts, but never insert broad prompt working sets or evict decode entries. A different-prompt probe reduced one observed prompt graph from 2,948 MiB to 2,352 MiB of H2D traffic and a following decode graph from 809 MiB to about 700 MiB. This needs broader prompt diversity before being treated as a stable throughput number.
- The scheduler normally creates 95 CUDA graph splits: one initial CUDA split, then one split for each CPU-mapped gate/up/down expert tensor in blocks 1-31. This is intentional so one transient staging allocation can be reused.
- The decisive hardware finding is PCIe negotiation: `nvidia-smi` reports current `Gen1 x2`, with maximum `Gen2 x8`. This is the dominant bottleneck for 600-800 MiB expert transfers per decode token. Fix slot seating, riser/adapter, BIOS lane configuration, or link training before expecting software changes to reach their potential.

## Current Work

`ggml-backend.cpp` now contains an opt-in bounded expert cache controlled by:

```sh
GGML_EXPERT_CACHE_MB=512
GGML_EXPERT_CACHE_DEBUG=1
```

The cache retains selected expert matrix slices in VRAM and copies them device-to-device into the existing full-layout staging tensor on hits. The 512 MiB setting is currently the safe optimum for `-ncmoe 31`; 640 MiB leaves too little headroom and does not improve throughput. The warm-RAM tier remains experimental.

## Rejected Experiment

`GGML_SCHED_MOE_GROUP_MB=768` grouped gate/up/down tensors and reduced graph splits from 95 to 33, with a 692.20 MiB CUDA compute buffer. It reached 0.292 t/s once, but generated corrupted text. A 400 MiB gate/up-only grouping also corrupted output. The grouped scheduler path remains disabled by default and must not be used until transient buffer lifetimes and router-ID readiness are made explicit.

The corruption was traced to CUDA's fused `MUL_MAT_ID + MUL_MAT_ID + GLU` path reading a secondary partially staged gate tensor. A narrow padding fix was insufficient. The current code guards fusion for compute-buffer staging tensors while retaining normal resident-weight fusion; grouped scheduling still requires further correctness/performance validation.

The grouped-split investigation found the remaining invariant: transient selected-expert staging tensors are not valid inputs to the fused gate/up path. Grouping must either use a dedicated packed-buffer kernel or explicitly bypass that fusion while preserving all other CUDA fusions.

An opt-in experiment that skipped the scheduler's host-side synchronization before weight staging preserved output but reduced decode from 0.236 to 0.228 t/s, so it was removed. The synchronization is not currently a proven bottleneck on the CUDA stream configuration used here.
