#include "common.cuh"

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

template <typename T>
__device__ __forceinline__ void silu_mul(T* __restrict__ inout, const T* __restrict__ value, const int dim) {
    const int offset = blockIdx.x * dim;
    inout += offset;
    value += offset;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float g = to_f(inout[i]);
        float v = to_f(value[i]);
        inout[i] = from_f<T>(silu_f(g) * v);
    }
}

#define DEF_SILU_MUL(T, NAME) \
    extern "C" __global__ void NAME(T* __restrict__ inout, const T* __restrict__ value, const int numel) { \
        silu_mul<T>(inout, value, numel); \
    }

DEF_SILU_MUL(float, silu_mul_f32)
DEF_SILU_MUL(__half, silu_mul_f16)
DEF_SILU_MUL(__nv_bfloat16, silu_mul_bf16)
