#include "common.cuh"

// x:     (B, C, T) contiguous
// alpha: (C)       ((1, C, 1) contiguous)
template <typename T>
__device__ __forceinline__ void snake1d(const T*__restrict__ x, const T *__restrict__ alpha, T*__restrict__ y, const int channels, const int time) {
    const int offset = blockIdx.x * time;
    x += offset;
    y += offset;

    const float a = to_f(alpha[blockIdx.x % channels]);
    const float inv_a = 1.0 / (a + 1e-9f);

    for(int i = threadIdx.x; i < time; i += blockDim.x) {
        const float v = to_f(x[i]);
        const float s = sinf(a * v);
        y[i] = from_f<T>(v + s * s * inv_a);
    }
}

#define DEF_SNAKE1D(T, NAME) \
    extern "C" __global__ void NAME(const T*__restrict__ x, const T *__restrict__ alpha, T*__restrict__ y, const size_t channels, const size_t time) { \
        snake1d<T>(x, alpha, y, channels, time); \
    }

DEF_SNAKE1D(float, snake1d_f32)
DEF_SNAKE1D(__half, snake1d_f16)
DEF_SNAKE1D(__nv_bfloat16, snake1d_bf16)
