# Dense Qwen3.6 27B optimization

This document records the validated CUDA configuration for a fully GPU-resident Dense Qwen3.6 27B model on an RTX 5060 Ti 16 GiB. The measurements used a UD-Q3_K_XL target, TurboQuant `turbo3` K/V cache, Flash Attention, one server slot, and batch/ubatch size 70.

## Stable quantized-KV scratch

Quantized-KV Flash Attention scratch is normally allocated lazily. This can make VRAM grow during a long request and defer an allocation failure until the context is already populated.

Set the following opt-in environment variable to reserve the maximum required scratch during context initialization:

```bash
export GGML_CUDA_FA_RESERVE_KV_SCRATCH=1
```

At a 136k target context, startup VRAM increased from 15111 MiB to 15637 MiB. Peak VRAM then remained stable at 15755 MiB at both 20k and 128k prompts. Fixed-seed outputs at both lengths were byte-identical to lazy allocation, and throughput was neutral.

## Quality-first target mode

Use serial target decoding when reproducibility and reasoning consistency are more important than speculative speedup:

```bash
TURBO_AUTO_ASYMMETRIC=0 \
GGML_CUDA_FA_RESERVE_KV_SCRATCH=1 \
llama-server \
  -m /path/to/Qwen3.6-27B-UD-Q3_K_XL.gguf \
  -ngl all -np 1 -b 70 -ub 70 -fa on \
  -c 136000 -ctk turbo3 -ctv turbo3
```

Measured target-only results:

| Prompt length | Prompt throughput | Decode throughput |
|---:|---:|---:|
| 20k | 546.96 t/s | 21.49 t/s |
| 103k | 402.67 t/s | 14.72 t/s |
| 128k | 369.81 t/s | 13.38 t/s |

## Full-context MTP

For contexts up to 60k, full-context MTP with `--spec-draft-n-max 2` provided the best measured short-context decode throughput:

```bash
TURBO_AUTO_ASYMMETRIC=0 \
GGML_CUDA_FA_RESERVE_KV_SCRATCH=1 \
llama-server \
  -m /path/to/combined-mtp-model.gguf \
  -ngl all -np 1 -b 70 -ub 70 -fa on \
  -c 60000 -ctk turbo3 -ctv turbo3 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

At a 20k prompt, target-only decode measured 21.86 t/s and MTP measured 29.36 t/s. `n_max=1` measured 28.82 t/s with lower VRAM use. Values above 2 did not improve throughput on the tested GPU.

## Rolling MTP at 120k

A full 120k MTP context did not fit in 16 GiB. Limiting the MTP draft context to 4096 tokens and using `n_max=1` kept the target at 120k while holding VRAM constant:

```bash
TURBO_AUTO_ASYMMETRIC=0 \
GGML_CUDA_FA_RESERVE_KV_SCRATCH=1 \
llama-server \
  -m /path/to/combined-mtp-model.gguf \
  -ngl all -np 1 -b 70 -ub 70 -fa on \
  -c 120000 -cd 4096 \
  -ctk turbo3 -ctv turbo3 \
  --spec-type draft-mtp --spec-draft-n-max 1
```

| Prompt length | Decode throughput | Draft acceptance | Peak VRAM |
|---:|---:|---:|---:|
| 20k | 27.91 t/s | 71.5% | 15796 MiB |
| 103k | 20.16 t/s | 68.2% | 15796 MiB |
| 116190 | 19.61 t/s | 70.5% | 15796 MiB |

At the same 60k target context, full and rolling MTP produced byte-identical greedy output. Rolling MTP reduced measured peak VRAM from 15043 MiB to 14823 MiB for the 20k comparison prompt.

## MTP output equivalence

MTP output is not guaranteed to be byte-identical to serial target output. The target verifies MTP drafts in a multi-token batch, while non-speculative decoding evaluates one token at a time. Different CUDA batch shapes can slightly change floating-point logits and flip a close argmax decision.

In a 512-token prefix audit using Flash Attention and `turbo3`:

| Mode | Serial target decisions matched | Largest observed logprob gap |
|---|---:|---:|
| MTP `n_max=1` | 498/512 | 0.342 |
| MTP `n_max=2` | 497/512 | 0.342 |

Every differing MTP token remained among the serial target's leading candidates: rank 2 in all but one case, which was rank 3. A control run that kept the MTP context active but forced serial target evaluation was byte-identical to target-only decoding. This isolates the difference to target verification batch shape rather than MTP weights, hidden-state transfer, KV lifecycle, or rolling eviction.

Use target-only decoding for quality-sensitive or reproducibility-sensitive work. Use MTP when the measured decode gain is worth allowing numerically different, but still target-verified, generation paths.
