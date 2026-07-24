# Laguna Optimization Notes

## System Under Test

- GPU: RTX 5060 Ti, 16 GiB VRAM
- CPU: Intel i3-8100, 4 cores
- RAM: 16 GiB plus 8 GiB swap
- Storage: SATA SSD, btrfs
- Board: ASUS PRIME H310M-K, BIOS 3204
- Model: `Laguna-S-2.1-UD-IQ2_XXS.gguf` (34.63 GiB)

## Recommended Configuration

```bash
GGML_OP_OFFLOAD_MIN_BATCH=1 \
TURBO_AUTO_ASYMMETRIC=0 \
GGML_SCHED_MOE_GROUP_MB=768 \
GGML_SCHED_MOE_WILLNEED=1 \
GGML_SCHED_MOE_WILLNEED_ASYNC=1 \
GGML_EXPERT_CACHE_MB=512 \
build/bin/llama-server \
  -m /path/to/Laguna-S-2.1-UD-IQ2_XXS.gguf \
  -ngl all -ncmoe 32 \
  -c 1024 -b 64 -ub 32 \
  -t 4 -tb 4 \
  -ctk turbo3 -ctv turbo3 \
  -fa on --fit off --no-warmup \
  -cram 0 -ctxcp 0 -np 1 \
  --host 127.0.0.1 --port 8088 --no-ui
```

`-ncmoe 32` keeps the first 32 MoE layers CPU-resident so this model fits on a 16 GiB GPU. `GGML_OP_OFFLOAD_MIN_BATCH=1` still allows eligible routed MoE operations to execute on CUDA. The first decode tokens train the bounded VRAM expert cache, so the first request is not representative of steady performance.

For prompt-heavy runs, use `-b 128 -ub 128`. The fixed-seed three-prompt aggregate was 2.165 t/s prompt and 1.022 t/s decode. Instruction and creative outputs, plus arithmetic, Python, and JSON probes, were byte-identical to `-ub 32`; one longer code-generation probe differed, so this setting is a throughput preset and not a blanket bitwise-equivalence claim.

## Runtime Controls

| Setting | Description |
|---|---|
| `GGML_SCHED_MOE_GROUP_MB=768` | Groups CPU-mapped gate/up/down weights only when they share the same router tensor and fit the staging budget. |
| `GGML_SCHED_MOE_WILLNEED=1` | Calls Linux `MADV_WILLNEED` for the exact selected mmap ranges before H2D staging. |
| `GGML_SCHED_MOE_WILLNEED_ASYNC=1` | Prefetches grouped gate/up/down ranges concurrently and overlaps remaining prefetch work with current staging. |
| `GGML_EXPERT_CACHE_MB=512` | Keeps frequent expert slices in VRAM and uses D2D copies on hits. |
| `GGML_EXPERT_CACHE_DECAY=0.90` | Optional decay factor for the VRAM cache replacement priority. Must be between `0` and `1`. |
| `GGML_EXPERT_CACHE_DECODE_ONLY=1` | Optional single-token decode-only policy that bypasses cache admission and frequency updates for multi-token routed graphs. |
| `GGML_EXPERT_CACHE_DEBUG=1` | Optional per-graph cache and transfer diagnostics. Do not enable for quiet production runs. |

The `WILLNEED` path is Linux-only. Other platforms retain the existing selected-expert transfer behavior.

## Validated Results

All rows below produced correct output. Page-cache state changes absolute numbers, so comparisons should use the same loaded server whenever possible.

| Configuration | Prompt throughput | Decode throughput | Notes |
|---|---:|---:|---|
| Historical correct direct control, `-ncmoe 31` | 0.147 t/s | 0.187 t/s | 16 generated tokens, no predictive cache. |
| Contiguous selected copies, `-ncmoe 30` | 0.28-0.32 t/s | 0.242 t/s | Previous best correct decode result. |
| Exact synchronous `WILLNEED`, short cold request | 0.307 t/s | 0.462 t/s | Disk amplification removed, but reads and staging remained serialized. |
| Async `WILLNEED`, short cold request | 0.399 t/s | 0.713 t/s | Gate/up/down prefetch overlap enabled. |
| Async `WILLNEED`, no VRAM cache, 32 generated tokens | 1.267 t/s | 0.816 t/s | Repeated prompt on a warmed server. |
| Async `WILLNEED` plus trained 512 MiB cache, 32 tokens | 0.768 t/s | 1.117 t/s | Deterministic `The quick brown fox` test. |
| Different 11-token prompt plus trained cache, 32 tokens | 1.143 t/s | 1.017 t/s | Coherent output on different expert routes. |
| Fixed-seed `-b 128 -ub 128`, three probes | 2.165 t/s | 1.022 t/s | Prompt-oriented batch preset; see the bitwise qualification above. |
| Decode-only cache plus `GGML_EXPERT_CACHE_DECAY=0.90` | 1.946 t/s | 0.981 t/s | Paired baseline was 2.117 / 0.844 t/s; all three outputs matched. |

The 512 MiB cache used about 15.37 GiB total VRAM and left roughly 478 MiB free. Earlier 640 MiB tests left unsafe headroom and did not improve throughput.

## Correctness Fixes

The original grouped experiment reduced scheduler splits from about 95 to 33 but generated corrupted output. The corruption was not a numerical precision issue. CUDA's fused `MUL_MAT_ID + MUL_MAT_ID + GLU` path could read transient gate/up staging buffers after the allocator had reused their visible lifetime.

The corrected path now:

- Groups only gate/up/down inputs that share the exact same router tensor.
- Adds allocator-only dependencies that keep staged fused inputs live through GLU destination allocation.
- Includes transient compute-buffer sources in CUDA fusion overlap validation.
- Keeps one destination-reuse wait per grouped router and relies on disjoint, stream-ordered staging for the remaining weights.
- Preserves the fused CUDA path when its memory ranges are safe.

The deterministic continuation ` jumps over the lazy dog` remained stable across short and long tests after these changes.

## Storage and Transfer Findings

- One correct decode graph selects about 836 MiB of expert data before cache hits.
- The old cold path spent hundreds of milliseconds per layer inside pageable H2D submission while selected mmap pages faulted from disk.
- A 5-token test requested about 5.5 GiB of selected expert H2D data but caused about 25.3 GiB of physical reads under broad sequential readahead.
- Exact `MADV_WILLNEED` reduced the same request to about 5.52 GiB of physical reads.
- Async prefetch reduced the critical prefetch wait further by loading gate/up/down ranges concurrently.
- Once trained, the 512 MiB VRAM cache commonly reduces decode H2D from 836 MiB to about 500-730 MiB and replaces the rest with D2D traffic.
- In the default policy, prompt batches probe the trained cache but do not insert entries because their broad expert union would destroy decode locality.
- With `GGML_EXPERT_CACHE_DECODE_ONLY=1`, multi-token routed graphs use grouped selected copies and do not probe, insert, evict, or update decode frequency counters. Optional replacement priorities still advance by one decay step per routed graph. The validated setup uses `-np 1`; multi-sequence decode is not covered.

## PCIe Limit

The GPU reports a capability of 32.0 GT/s x8 and the CPU root port supports up to x16, but this machine currently trains the link as x2. It idles at 2.5 GT/s x2 and reaches only 5.0 GT/s x2 under inference load.

At PCIe Gen2 x2, theoretical payload bandwidth is roughly 0.93 GiB/s. This explains why a hot short decode can exceed 1 token/s but long generation remains sensitive to any disk misses. The old corrupted 4 t/s result is not achievable on this link with the correct transfer volume. Restoring x8 link width, using faster model storage, or adding enough RAM to retain the CPU-mapped expert working set should raise the ceiling substantially.

## Rejected Experiments

- Approximate next-layer speculative routing raised an aggregate decode benchmark from 0.860 t/s to 0.993 t/s (+15.4%), but changed the actual expert route and output. It is not a correctness-preserving optimization and is not shipped.
- Correct next-layer `MADV_WILLNEED` prefetch reduced throughput: full top-10 decode measured 0.796 t/s versus 0.947 t/s for the paired baseline. The extra synchronization and storage contention outweighed any overlap.
- A CUDA copy-stream experiment measured about 0.787 t/s. Naive scheduler double buffering attempted to allocate 42.8 GiB and failed with CUDA out-of-memory, so neither path is enabled.
- `GGML_TQ_NATIVE=1` produced byte-identical fixed-seed outputs, with aggregate prefill -2.1% and decode +2.9%. The mixed result was not made a new default.

## Operational Notes

- Do not globally evict the filesystem cache between normal runs.
- Do not apply a whole-file random mmap policy. It made cold prompt processing dramatically slower on this btrfs/SATA setup.
- The first request trains the VRAM cache and is expected to be slower.
- `GGML_SCHED_TRACE_FILE` synchronizes traced splits and distorts throughput. Use it only for bounded diagnostics.
- The warm pinned-RAM cache remains experimental and was inferior to exact readahead plus the Linux page cache on this 16 GiB system.
