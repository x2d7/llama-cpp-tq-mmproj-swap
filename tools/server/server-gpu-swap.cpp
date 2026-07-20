#include "server-gpu-swap.h"

#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <chrono>

//
// mmproj GPU-swap manager (KV-cache variant)
//
// The model weights always stay on the GPU. During image encoding we instead
// offload the KV cache (context) buffers to host RAM -- freeing VRAM so the
// vision projector (mmproj) fits on the device -- then restore the KV cache
// once encoding is done. The KV cache is a separate set of backend buffers
// (llama_kv_cache::ctxs_bufs), so it can be freed/relallocated independently
// of the model weights.
//

gpu_swap_state gpu_swap_manager::get_state() const {
    return state;
}

void gpu_swap_manager::print_stats() const {
    fprintf(stderr,
        "gpu_swap: kv_to_cpu=%d mmproj_to_gpu=%d mmproj_to_cpu=%d kv_to_gpu=%d "
        "(kv_to_cpu %.1f ms, mmproj_to_gpu %.1f ms, mmproj_to_cpu %.1f ms, kv_to_gpu %.1f ms)\n",
        swap_stats.n_swap_kv_to_cpu, swap_stats.n_swap_mmproj_to_gpu,
        swap_stats.n_swap_mmproj_to_cpu, swap_stats.n_swap_kv_to_gpu,
        (double)swap_stats.t_swap_kv_to_cpu_us / 1000.0,
        (double)swap_stats.t_swap_mmproj_to_gpu_us / 1000.0,
        (double)swap_stats.t_swap_mmproj_to_cpu_us / 1000.0,
        (double)swap_stats.t_swap_kv_to_gpu_us / 1000.0);
}

bool gpu_swap_manager::swap_to_mmproj_gpu(struct mtmd_context * /*mctx*/,
                                          struct llama_model * /*model*/,
                                          struct llama_context * lctx) {
    std::lock_guard<std::mutex> lock(mtx);

    if (state == gpu_swap_state::ERROR) {
        fprintf(stderr, "%s: swap manager is in ERROR state, refusing operation\n", __func__);
        return false;
    }
    if (state != gpu_swap_state::MODEL_ON_GPU) {
        fprintf(stderr, "%s: wrong state (expected MODEL_ON_GPU)\n", __func__);
        return false;
    }

    state = gpu_swap_state::TRANSITIONING;

    const int64_t t_start = ggml_time_us();

    fprintf(stderr, "%s: offloading KV cache to RAM to free VRAM for mmproj\n", __func__);

    bool ok = llama_kv_cache_offload_to_cpu(lctx);
    if (!ok) {
        fprintf(stderr, "%s: failed to offload KV cache to CPU, entering ERROR state\n", __func__);
        state = gpu_swap_state::ERROR;
        return false;
    }

    // The KV tensors moved to a CPU buffer; reset the scheduler so it rebuilds
    // its graphs against the new tensor backends on the next forward pass.
    if (lctx) {
        ggml_backend_sched_reset(llama_context_get_sched(lctx));
    }

    state = gpu_swap_state::MMPROJ_ON_GPU;

    const int64_t t_end = ggml_time_us();
    swap_stats.n_swap_kv_to_cpu++;
    swap_stats.n_swap_mmproj_to_gpu++;
    swap_stats.t_swap_kv_to_cpu_us   += (t_end - t_start);
    swap_stats.t_swap_mmproj_to_gpu_us += (t_end - t_start);

    fprintf(stderr, "%s: KV cache offloaded to RAM, mmproj can be moved to GPU\n", __func__);

    return true;
}

bool gpu_swap_manager::swap_to_model_gpu(struct mtmd_context * /*mctx*/,
                                         struct llama_model * /*model*/,
                                         struct llama_context * lctx) {
    std::lock_guard<std::mutex> lock(mtx);

    if (state == gpu_swap_state::ERROR) {
        fprintf(stderr, "%s: swap manager is in ERROR state, refusing operation\n", __func__);
        return false;
    }
    if (state != gpu_swap_state::MMPROJ_ON_GPU) {
        fprintf(stderr, "%s: wrong state (expected MMPROJ_ON_GPU)\n", __func__);
        return false;
    }

    state = gpu_swap_state::TRANSITIONING;

    const int64_t t_start = ggml_time_us();

    fprintf(stderr, "%s: restoring KV cache to GPU after mmproj encoding\n", __func__);

    bool ok = llama_kv_cache_restore_to_gpu(lctx);
    if (!ok) {
        fprintf(stderr, "%s: failed to restore KV cache to GPU, entering ERROR state\n", __func__);
        state = gpu_swap_state::ERROR;
        return false;
    }

    if (lctx) {
        ggml_backend_sched_reset(llama_context_get_sched(lctx));
    }

    state = gpu_swap_state::MODEL_ON_GPU;

    const int64_t t_end = ggml_time_us();
    swap_stats.n_swap_mmproj_to_cpu++;
    swap_stats.n_swap_kv_to_gpu++;
    swap_stats.t_swap_mmproj_to_cpu_us += (t_end - t_start);
    swap_stats.t_swap_kv_to_gpu_us    += (t_end - t_start);

    fprintf(stderr, "%s: KV cache restored to GPU, mmproj offloaded\n", __func__);

    return true;
}
