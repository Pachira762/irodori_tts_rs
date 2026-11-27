// https://github.com/huggingface/candle/blob/main/candle-kernels/src/reduce.cu

#include "common.cuh"

#define WARP_SIZE 32
#define BLOCK_SIZE 256
#define WARP_NUM (BLOCK_SIZE / WARP_SIZE)
#define HEADS_PER_BLOCK 8

static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, WARP_SIZE);
    }
    return x;
}

// [B, L, D]
template <typename T>
__device__ void rms_norm(T* __restrict__ inout, const T* __restrict__ alpha, const int head_dim, const float eps) {
    const int tid = threadIdx.x;
    const int offset = blockIdx.x * head_dim;

    float tmp = 0.0f;

    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float x = to_f(inout[offset + i]);
        tmp += x * x;
    }
    tmp = warp_reduce_sum(tmp);

    __shared__ float s_sum[WARP_SIZE];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    if (lane_id == 0) {
        s_sum[warp_id] = tmp;
    }
    __syncthreads();

    tmp = lane_id < WARP_NUM ? s_sum[lane_id] : 0.0;
    tmp = warp_reduce_sum(tmp);

    const float mean = tmp / head_dim;
    const float scale = rsqrtf(mean + eps);

    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float x = to_f(inout[offset + i]);
        const float a = to_f(alpha[i]);
        inout[offset + i] = from_f<T>(scale * x * a);
    }
}

#define RMS_NORM_OP(T, NAME) \
  extern "C" __global__ void NAME(                                                                  \
      T* __restrict__ inout, const T* __restrict__ alpha, const int head_dim, const float eps) {   \
    rms_norm<T>(inout, alpha,  head_dim, eps);                                          \
  }                                                                                                 \

RMS_NORM_OP(float, rms_norm_f32)
RMS_NORM_OP(__half, rms_norm_f16)
RMS_NORM_OP(__nv_bfloat16, rms_norm_bf16)

// [B, L, H, HD]
template <typename T>
__device__ void rms_norm_hd(T* __restrict__ inout, const T* __restrict__ alpha, const int heads, const int head_dim, const float eps) {
    const int lane_id = threadIdx.x;
    const int head_id = blockIdx.x;
    const int offset = head_id * head_dim;
    const int alpha_offset = (head_id % heads) * head_dim;

    float tmp = 0.0f;

    for (int i = lane_id; i < head_dim; i += WARP_SIZE) {
        const float x = to_f(inout[offset + i]);
        tmp += x * x;
    }
    tmp = warp_reduce_sum(tmp);

    const float mean = tmp / head_dim;
    const float scale = rsqrtf(mean + eps);

    for (int i = lane_id; i < head_dim; i += WARP_SIZE) {
        const float x = to_f(inout[offset + i]);
        const float a = to_f(alpha[alpha_offset + i]);
        inout[offset + i] = from_f<T>(scale * x * a);
    }
}

#define RMS_NORM_HD_OP(T, NAME) \
  extern "C" __global__ void NAME(                                                                                  \
      T* __restrict__ inout, const T* __restrict__ alpha, const int heads, const int head_dim, const float eps) {  \
    rms_norm_hd<T>(inout, alpha, heads, head_dim, eps);                                                             \
  }                                                                                                                 \

RMS_NORM_HD_OP(float, rms_norm_hd_f32)
RMS_NORM_HD_OP(__half, rms_norm_hd_f16)
RMS_NORM_HD_OP(__nv_bfloat16, rms_norm_hd_bf16)

template <typename T>
__device__ void rms_norm_ng(T* __restrict__ inout, const int head_dim, const float eps) {
    const int tid = threadIdx.x;
    const int offset = blockIdx.x * head_dim;

    float tmp = 0.0f;

    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float x = to_f(inout[offset + i]);
        tmp += x * x;
    }
    tmp = warp_reduce_sum(tmp);

    __shared__ float s_sum[WARP_SIZE];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    if (lane_id == 0) {
        s_sum[warp_id] = tmp;
    }
    __syncthreads();

    tmp = lane_id < WARP_NUM ? s_sum[lane_id] : 0.0;
    tmp = warp_reduce_sum(tmp);

    const float mean = tmp / head_dim;
    const float scale = rsqrtf(mean + eps);

    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float x = to_f(inout[offset + i]);
        inout[offset + i] = from_f<T>(scale * x);
    }
}

#define RMS_NORM_NG_OP(T, NAME) \
  extern "C" __global__ void NAME(                                                                  \
      T* __restrict__ inout, const int head_dim, const float eps) {   \
    rms_norm_ng<T>(inout, head_dim, eps);                                          \
  }                                                                                                 \

RMS_NORM_NG_OP(float, rms_norm_ng_f32)
RMS_NORM_NG_OP(__half, rms_norm_ng_f16)
RMS_NORM_NG_OP(__nv_bfloat16, rms_norm_ng_bf16)

