#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ float2 to_f2(float2 x) { return x; }
__device__ __forceinline__ float2 to_f2(__half2 x) { return __half22float2(x); }
__device__ __forceinline__ float2 to_f2(__nv_bfloat162 x) { return __bfloat1622float2(x); }

template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ float from_f<float>(float x) { return x; }
template <> __device__ __forceinline__ __half from_f<__half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

template <typename T> __device__ __forceinline__ T from_f2(float2 x);
template <> __device__ __forceinline__ float2 from_f2<float2>(float2 x) { return x; }
template <> __device__ __forceinline__ __half2 from_f2<__half2>(float2 x) { return __float22half2_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat162 from_f2<__nv_bfloat162>(float2 x) { return __float22bfloat162_rn(x); }
