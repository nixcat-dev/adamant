// src/models/qwen4exp/prefill/gdn_chunked.cu - the prompt path's gated delta rule, one instantiation per built shape.
// Flash-Next's copy keeps the widths this file used to bake in.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::prefill {

#define Q4_NS prefill_flash
#define Q4_SHAPE basalt::models::qwen4exp::kFlash
#include "gdn_chunked_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

#define Q4_NS prefill_moe
#define Q4_SHAPE basalt::models::qwen4exp::kMoe
#include "gdn_chunked_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

#define Q4_NS prefill_a3b
#define Q4_SHAPE basalt::models::qwen4exp::kA3b
#include "gdn_chunked_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

static_assert(basalt::models::qwen4exp::kShapeCount == 3, "each built shape needs an instantiation");

uint64_t gdn_work_bytes(int64_t T) {
    switch (basalt::models::qwen4exp::shape_index()) {
    case 0: return prefill_flash::gdn_work_bytes(T);
    case 1: return prefill_moe::gdn_work_bytes(T);
    default: return prefill_a3b::gdn_work_bytes(T);
    }
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, void* work, float* y, uint16_t* y16, int64_t T, void* stream,
                    bool silu) {
    switch (basalt::models::qwen4exp::shape_index()) {
    case 0: return prefill_flash::gdn_recurrence(state, h, gate, beta, z, gamma, eps, work, y, y16, T, stream, silu);
    case 1: return prefill_moe::gdn_recurrence(state, h, gate, beta, z, gamma, eps, work, y, y16, T, stream, silu);
    default: return prefill_a3b::gdn_recurrence(state, h, gate, beta, z, gamma, eps, work, y, y16, T, stream, silu);
    }
}

}  // namespace basalt::prefill
