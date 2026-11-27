use candle::{
    CpuStorage, CudaStorage, CustomOp2, D, DType, InplaceOp1, InplaceOp2, Layout, Result, Shape,
    Tensor,
    backend::BackendStorage,
    cuda::{
        CudaDType, WrapErr,
        cudarc::driver::{DeviceRepr, LaunchConfig, PushKernelArg},
    },
};
use half::{bf16, f16};

mod ptx {
    include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
}

struct Snake1d;

impl Snake1d {
    fn run<T: CudaDType + DeviceRepr>(
        &self,
        s1: &CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
        kernel_name: &str,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s1.device().clone();

        let (b, c, t) = l1.shape().dims3()?;
        let numel = b * c * t;

        let x = match l1.contiguous_offsets() {
            None => candle::bail!("x has to be contiguous"),
            Some((o1, o2)) => s1.as_cuda_slice::<T>()?.slice(o1..o2),
        };
        let alpha = match l2.contiguous_offsets() {
            None => candle::bail!("alpha has to be contiguous"),
            Some((o1, o2)) => s2.as_cuda_slice::<T>()?.slice(o1..o2),
        };
        let y = unsafe { dev.alloc::<T>(numel) }?;

        let cfg = LaunchConfig {
            grid_dim: ((b * c) as _, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_custom_func(kernel_name, "snake1d", ptx::SNAKE)?;
        let mut builder = func.builder();
        builder.arg(&x);
        builder.arg(&alpha);
        builder.arg(&y);
        candle::builder_arg!(builder, c as i32, t as i32);
        unsafe {
            builder.launch(cfg).w()?;
        }

        Ok((CudaStorage::wrap_cuda_slice(y, dev), l1.shape().clone()))
    }
}

impl CustomOp2 for Snake1d {
    fn name(&self) -> &'static str {
        "snake1d"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle::bail!("snake1d: CUDA only")
    }

    fn cuda_fwd(
        &self,
        s1: &CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        match s1.dtype() {
            DType::F32 => self.run::<f32>(s1, l1, s2, l2, "snake1d_f32"),
            DType::F16 => self.run::<half::f16>(s1, l1, s2, l2, "snake1d_f16"),
            DType::BF16 => self.run::<half::bf16>(s1, l1, s2, l2, "snake1d_bf16"),
            dt => candle::bail!("snake1d: unsupported dtype {dt:?}"),
        }
    }
}

pub fn snake1d(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    x.contiguous()?
        .apply_op2_no_bwd(&alpha.contiguous()?, &Snake1d)
}

struct SiluMul;

impl SiluMul {
    fn run<T: CudaDType + DeviceRepr>(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
        kernel_name: &str,
    ) -> Result<()> {
        let dev = s2.device();

        if l1.shape() != l2.shape() {
            candle::bail!("shape mismatch {:?}, {:?}", l1.shape(), l2.shape());
        }

        let inout = match l1.contiguous_offsets() {
            None => candle::bail!("gate has to be contiguous"),
            Some((o1, o2)) => s1.as_cuda_slice_mut::<T>()?.slice(o1..o2),
        };
        let value = match l2.contiguous_offsets() {
            None => candle::bail!("value has to be contiguous"),
            Some((o1, o2)) => s2.as_cuda_slice::<T>()?.slice(o1..o2),
        };

        let numel = l1.shape().elem_count();
        let dim = l1.dim(D::Minus1)?;
        let seqlen = numel / dim;

        let cfg = LaunchConfig {
            grid_dim: (seqlen as _, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_custom_func(kernel_name, "swiglu", ptx::SWIGLU)?;
        let mut builder = func.builder();
        builder.arg(&inout);
        builder.arg(&value);
        candle::builder_arg!(builder, dim as i32);
        unsafe {
            builder.launch(cfg).w()?;
        }

        Ok(())
    }
}

impl InplaceOp2 for SiluMul {
    fn name(&self) -> &'static str {
        "silu_mul"
    }

    fn cpu_fwd(
        &self,
        _s1: &mut CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<()> {
        candle::bail!("silu_mul: CPU is not supported (use silu_mul_fused fallback)")
    }

    fn cuda_fwd(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<()> {
        match s1.dtype() {
            DType::F32 => self.run::<f32>(s1, l1, s2, l2, "silu_mul_f32"),
            DType::F16 => self.run::<half::f16>(s1, l1, s2, l2, "silu_mul_f16"),
            DType::BF16 => self.run::<half::bf16>(s1, l1, s2, l2, "silu_mul_bf16"),
            dt => candle::bail!("silu_mul: unsupported dtype {dt:?}"),
        }
    }
}

pub fn silu_mul(gate: Tensor, value: &Tensor) -> Result<Tensor> {
    gate.inplace_op2(value, &SiluMul)?;
    Ok(gate)
}

struct RmsNorm {
    eps: f32,
}

impl RmsNorm {
    fn run_1d<T: CudaDType + DeviceRepr>(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
        kernel_name: &str,
    ) -> Result<()> {
        let dev = s1.device.clone();

        if l1.dim(D::Minus1)? != l2.dim(D::Minus1)? {
            candle::bail!("last dim not match");
        }

        let inout = match l1.contiguous_offsets() {
            None => candle::bail!("input has to be contiguous"),
            Some((o1, o2)) => s1.as_cuda_slice_mut::<T>()?.slice(o1..o2),
        };
        let alpha = match l2.contiguous_offsets() {
            None => candle::bail!("alpha has to be contiguous"),
            Some((o1, o2)) => s2.as_cuda_slice::<T>()?.slice(o1..o2),
        };

        let numel = l1.shape().elem_count();
        let head_dim = l2.shape().dims1()?;
        let seqlen = numel / head_dim;

        let cfg = LaunchConfig {
            grid_dim: (seqlen as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_custom_func(kernel_name, "rms_norm", ptx::RMS_NORM)?;

        let mut builder = func.builder();
        builder.arg(&inout);
        builder.arg(&alpha);
        candle::builder_arg!(builder, head_dim as i32, self.eps);
        unsafe { builder.launch(cfg) }.w()?;

        Ok(())
    }

    fn run_2d<T: CudaDType + DeviceRepr>(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
        kernel_name: &str,
    ) -> Result<()> {
        let dev = s1.device.clone();

        if l1.dim(D::Minus1)? != l2.dim(D::Minus1)? {
            candle::bail!("last dim not match");
        }
        if l1.dim(D::Minus2)? != l2.dim(D::Minus2)? {
            candle::bail!("num heads not match");
        }

        let inout = match l1.contiguous_offsets() {
            None => candle::bail!("input has to be contiguous"),
            Some((o1, o2)) => s1.as_cuda_slice_mut::<T>()?.slice(o1..o2),
        };
        let alpha = match l2.contiguous_offsets() {
            None => candle::bail!("alpha has to be contiguous"),
            Some((o1, o2)) => s2.as_cuda_slice::<T>()?.slice(o1..o2),
        };

        let numel = l1.shape().elem_count();
        let (heads, head_dim) = l2.shape().dims2()?;
        let seqlen = numel / head_dim;

        let cfg = LaunchConfig {
            grid_dim: (seqlen as _, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_custom_func(kernel_name, "rms_norm", ptx::RMS_NORM)?;

        let mut builder = func.builder();
        builder.arg(&inout);
        builder.arg(&alpha);
        candle::builder_arg!(builder, heads as i32, head_dim as i32, self.eps);
        unsafe { builder.launch(cfg) }.w()?;

        Ok(())
    }

    fn run_no_gain<T: CudaDType + DeviceRepr>(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        kernel_name: &str,
    ) -> Result<()> {
        let dev = s1.device.clone();

        let inout = match l1.contiguous_offsets() {
            None => candle::bail!("input has to be contiguous"),
            Some((o1, o2)) => s1.as_cuda_slice_mut::<T>()?.slice(o1..o2),
        };

        let numel = l1.shape().elem_count();
        let head_dim = l1.dim(D::Minus1)?;
        let seqlen = numel / head_dim;

        let cfg = LaunchConfig {
            grid_dim: (seqlen as _, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_custom_func(kernel_name, "rms_norm", ptx::RMS_NORM)?;

        let mut builder = func.builder();
        builder.arg(&inout);
        candle::builder_arg!(builder, head_dim as i32, self.eps);
        unsafe { builder.launch(cfg) }.w()?;

        Ok(())
    }
}

impl InplaceOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms_norm"
    }

    fn cpu_fwd(
        &self,
        _s1: &mut CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<()> {
        candle::bail!("rms_norm: CUDA only")
    }

    fn cuda_fwd(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<()> {
        match l2.shape().rank() {
            1 => match s1.dtype() {
                DType::F32 => self.run_1d::<f32>(s1, l1, s2, l2, "rms_norm_f32"),
                DType::F16 => self.run_1d::<f16>(s1, l1, s2, l2, "rms_norm_f16"),
                DType::BF16 => self.run_1d::<bf16>(s1, l1, s2, l2, "rms_norm_bf16"),
                dt => candle::bail!("rms_norm: unsupported dtype {dt:?}"),
            },
            2 => match s1.dtype() {
                DType::F32 => self.run_2d::<f32>(s1, l1, s2, l2, "rms_norm_hd_f32"),
                DType::F16 => self.run_2d::<f16>(s1, l1, s2, l2, "rms_norm_hd_f16"),
                DType::BF16 => self.run_2d::<bf16>(s1, l1, s2, l2, "rms_norm_hd_bf16"),
                dt => candle::bail!("rms_norm: unsupported dtype {dt:?}"),
            },
            rank => candle::bail!("rms_norm: unsupported alpha rank {rank}"),
        }
    }
}

impl InplaceOp1 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms_norm"
    }

    fn cpu_fwd(&self, _storage: &mut CpuStorage, _layout: &Layout) -> Result<()> {
        candle::bail!("rms_norm: CUDA only")
    }

    fn cuda_fwd(&self, storage: &mut CudaStorage, layout: &Layout) -> Result<()> {
        match storage.dtype() {
            DType::F32 => self.run_no_gain::<f32>(storage, layout, "rms_norm_ng_f32"),
            DType::F16 => self.run_no_gain::<f16>(storage, layout, "rms_norm_ng_f16"),
            DType::BF16 => self.run_no_gain::<bf16>(storage, layout, "rms_norm_ng_bf16"),
            dt => candle::bail!("rms_norm: unsupported dtype {dt:?}"),
        }
    }
}

pub fn rms_norm(xs: Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    xs.inplace_op2(alpha, &RmsNorm { eps })?;
    Ok(xs)
}

pub fn rms_norm_no_gain(xs: Tensor, eps: f32) -> Result<Tensor> {
    xs.inplace_op1(&RmsNorm { eps })?;
    Ok(xs)
}

struct Rope {
    is_interleaved: bool,
    is_half: bool,
}

impl Rope {
    fn run<T: CudaDType + DeviceRepr>(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
        kernel_name: &str,
    ) -> Result<()> {
        let device = s1.device.clone();

        if l1.dim(D::Minus1)? != l2.dim(D::Minus1)? {
            candle::bail!(
                "src and freqs head_dim mismatch {:?}, {:?}",
                l1.shape(),
                l2.shape()
            );
        }
        if l1.dim(D::Minus(3))? > l2.dim(D::Minus2)? {
            candle::bail!(
                "freqs seqlen must long than inout {:?}, {:?}",
                l1.shape(),
                l2.shape()
            );
        }

        let inout = match l1.contiguous_offsets() {
            None => candle::bail!("inout has to be contiguous"),
            Some((o1, o2)) => s1.as_cuda_slice::<T>()?.slice(o1..o2),
        };
        let freqs = match l2.contiguous_offsets() {
            None => candle::bail!("freqs has to be contiguous"),
            Some((o1, o2)) => s2.as_cuda_slice::<T>()?.slice(o1..o2),
        };

        let (batch, seqlen, mut heads, mut head_dim) = l1.shape().dims4()?;
        head_dim /= 2;
        // [B, L, H, D, 2]

        let stride = heads * head_dim;

        if self.is_half {
            heads /= 2;
        }

        let cfg = LaunchConfig {
            grid_dim: ((batch * seqlen) as _, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = device.get_or_load_custom_func(kernel_name, "rope", ptx::ROPE)?;
        let mut builder = func.builder();
        builder.arg(&inout);
        builder.arg(&freqs);
        candle::builder_arg!(
            builder,
            seqlen as i32,
            heads as i32,
            head_dim as i32,
            stride as i32
        );
        unsafe { builder.launch(cfg) }.w()?;

        Ok(())
    }
}

impl InplaceOp2 for Rope {
    fn name(&self) -> &'static str {
        "rope"
    }

    fn cpu_fwd(
        &self,
        _s1: &mut CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<()> {
        candle::bail!("rope: CUDA only")
    }

    fn cuda_fwd(
        &self,
        s1: &mut CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<()> {
        if self.is_interleaved {
            match s1.dtype() {
                DType::F32 => self.run::<f32>(s1, l1, s2, l2, "rope_i_f32"),
                DType::F16 => self.run::<f16>(s1, l1, s2, l2, "rope_i_f16"),
                DType::BF16 => self.run::<bf16>(s1, l1, s2, l2, "rope_i_bf16"),
                dt => candle::bail!("rope: unsupported dtype {dt:?}"),
            }
        } else {
            match s1.dtype() {
                DType::F32 => self.run::<f32>(s1, l1, s2, l2, "rope_f32"),
                DType::F16 => self.run::<f16>(s1, l1, s2, l2, "rope_f16"),
                DType::BF16 => self.run::<bf16>(s1, l1, s2, l2, "rope_bf16"),
                dt => candle::bail!("rope: unsupported dtype {dt:?}"),
            }
        }
    }
}

pub fn rope(xs: Tensor, freqs: &Tensor) -> Result<Tensor> {
    xs.inplace_op2(
        freqs,
        &Rope {
            is_interleaved: false,
            is_half: false,
        },
    )?;
    Ok(xs)
}

pub fn rope_i(xs: Tensor, freqs: &Tensor) -> Result<Tensor> {
    xs.inplace_op2(
        freqs,
        &Rope {
            is_interleaved: true,
            is_half: false,
        },
    )?;
    Ok(xs)
}

pub fn rope_i_half(xs: Tensor, freqs: &Tensor) -> Result<Tensor> {
    xs.inplace_op2(
        freqs,
        &Rope {
            is_interleaved: true,
            is_half: true,
        },
    )?;
    Ok(xs)
}
