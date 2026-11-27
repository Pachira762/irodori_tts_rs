#include "common.cuh"

template <typename T, typename S>
__device__ __forceinline__ void rope(T* __restrict__ inout, const S* __restrict__ freqs, int seqlen, const int heads, const int head_dim, const int stride) {
    const int dim = heads * head_dim;
    const int token_id = blockIdx.x;

    inout += token_id * (2 * stride);
    freqs += (token_id % seqlen) * head_dim;

    for(int i = threadIdx.x; i < dim; i += blockDim.x) {
        const int dim_id = i % head_dim;
        const int head_id = i / head_dim;
        const int i1 = head_id * (2 * head_dim) + dim_id;
        const int i2 = i1 + head_dim;
        const float2 x = {to_f(inout[i1]), to_f(inout[i2])};
        const float2 f = to_f2(freqs[dim_id]);
        inout[i1] = from_f<T>(x.x * f.x - x.y * f.y);
        inout[i2] = from_f<T>(x.x * f.y + x.y*f.x);
    }
}

#define DEF_ROPE(T, S, NAME) \
    extern "C" __global__ void NAME(T* __restrict__ inout, const S* __restrict__ freqs, int seqlen, const int heads, const int head_dim, const int stride) { \
        rope<T, S>(inout, freqs, seqlen, heads, head_dim, stride); \
    }

DEF_ROPE(float, float2, rope_f32)
DEF_ROPE(__half, __half2, rope_f16)
DEF_ROPE(__nv_bfloat16, __nv_bfloat162, rope_bf16)

template <typename T>
__device__ __forceinline__ void rope_i(T* __restrict__ inout, const T* __restrict__ freqs, int seqlen, const int heads, const int head_dim, const int stride) {
    const int dim = heads * head_dim;
    const int token_id = blockIdx.x;

    inout += token_id * stride;
    freqs += (token_id % seqlen) * head_dim;

    for(int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float2 x = to_f2(inout[i]);
        const float2 f = to_f2(freqs[i % head_dim]);
        inout[i] = from_f2<T>({x.x * f.x - x.y * f.y, x.x * f.y + x.y*f.x});
    }
}

#define DEF_ROPE_I(T, NAME) \
    extern "C" __global__ void NAME(T* __restrict__ inout, const T* __restrict__ freqs, int seqlen, const int heads, const int head_dim, const int stride) { \
        rope_i<T>(inout, freqs, seqlen, heads, head_dim, stride); \
    }

DEF_ROPE_I(float2, rope_i_f32)
DEF_ROPE_I(__half2, rope_i_f16)
DEF_ROPE_I(__nv_bfloat162, rope_i_bf16)
