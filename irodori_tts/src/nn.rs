use std::cell::Cell;

use candle::{D, Module, Result, Shape, Tensor};
use candle_nn::VarBuilder;

#[derive(Clone, Debug)]
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }
}

impl Module for Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.broadcast_matmul(&self.weight)?;
        match &self.bias {
            Some(bias) => xs.broadcast_add(bias),
            None => Ok(xs),
        }
    }
}

pub fn linear(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let weight = vb.get((out_dim, in_dim), "weight")?.t()?.contiguous()?;
    let bias = vb.get(out_dim, "bias")?;
    Ok(Linear::new(weight, Some(bias)))
}

pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let weight = vb.get((out_dim, in_dim), "weight")?.t()?.contiguous()?;
    Ok(Linear::new(weight, None))
}

#[allow(unused)]
pub fn linear_fused(
    in_dim: usize,
    out_dim: usize,
    names: &[&str],
    vb: &VarBuilder,
) -> Result<Linear> {
    let weights: Vec<_> = names
        .iter()
        .map(|name| vb.pp(name).get((out_dim, in_dim), "weight"))
        .collect::<Result<_>>()?;
    let weight = Tensor::cat(&weights, 0)?.t()?.contiguous()?;
    Ok(Linear::new(weight, None))
}

#[derive(Clone, Debug)]
pub struct RmsNorm {
    alpha: Tensor,
    eps: f32,
}

impl RmsNorm {
    pub fn new(alpha: Tensor, eps: f32) -> Self {
        Self { alpha, eps }
    }

    pub fn apply(&self, x: Tensor) -> Result<Tensor> {
        irodori_tts_kernels::rms_norm(x, &self.alpha, self.eps)
    }
}

pub fn rms_norm<S: Into<Shape>>(s: S, eps: f32, vb: VarBuilder) -> Result<RmsNorm> {
    let alpha = vb.get(s, "weight")?;
    Ok(RmsNorm::new(alpha, eps))
}

#[allow(unused)]
pub fn rms_norm_fused<S: Into<Shape>>(
    s: S,
    eps: f32,
    names: &[&str],
    vb: &VarBuilder,
) -> Result<RmsNorm> {
    let s = s.into();
    let weights: Vec<_> = names
        .iter()
        .map(|name| vb.pp(name).get(s.clone(), "weight"))
        .collect::<Result<_>>()?;
    let alpha = Tensor::cat(&weights, 0)?;
    Ok(RmsNorm::new(alpha, eps))
}

#[derive(Clone, Debug)]
pub struct SwiGLU {
    w1: Tensor,
    w2: Tensor,
    w3: Tensor,
}

impl SwiGLU {
    pub fn new(w1: Tensor, w2: Tensor, w3: Tensor) -> Self {
        Self { w1, w2, w3 }
    }
}

impl candle::Module for SwiGLU {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        let gate = xs.broadcast_matmul(&self.w1)?;
        let value = xs.broadcast_matmul(&self.w3)?;
        let out = irodori_tts_kernels::silu_mul(gate, &value)?;
        out.broadcast_matmul(&self.w2)
    }
}

pub fn swi_glu(dim: usize, hidden: usize, vb: VarBuilder) -> Result<SwiGLU> {
    let w1 = vb
        .pp("w1")
        .get((hidden, dim), "weight")?
        .t()?
        .contiguous()?;
    let w2 = vb
        .pp("w2")
        .get((dim, hidden), "weight")?
        .t()?
        .contiguous()?;
    let w3 = vb
        .pp("w3")
        .get((hidden, dim), "weight")?
        .t()?
        .contiguous()?;
    Ok(SwiGLU::new(w1, w2, w3))
}

pub struct RotaryEmbedding {
    theta: f32,
    freqs: Cell<Option<Tensor>>,
}

impl RotaryEmbedding {
    pub fn new(theta: f32) -> Self {
        Self {
            theta,
            freqs: Cell::new(None),
        }
    }

    pub fn rope(&self, x: Tensor) -> Result<Tensor> {
        let freqs = self.rope_freqs(&x)?;
        irodori_tts_kernels::rope(x, &freqs)
    }

    pub fn rope_i(&self, x: Tensor) -> Result<Tensor> {
        let freqs = self.rope_freqs(&x)?;
        irodori_tts_kernels::rope_i(x, &freqs)
    }

    pub fn rope_i_half(&self, x: Tensor) -> Result<Tensor> {
        let freqs = self.rope_freqs(&x)?;
        irodori_tts_kernels::rope_i_half(x, &freqs)
    }

    fn rope_freqs(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let (_batch, seqlen, _heads, head_dim) = x.dims4()?;

        if let Some(freqs) = self.freqs.take()
            && dtype == freqs.dtype()
            && seqlen <= freqs.dim(0)?
        {
            return Ok(freqs);
        }

        let device = x.device();
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / self.theta.powf(i as f32 / head_dim as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (1, head_dim / 2), device)?;

        let t: Vec<f32> = (0..seqlen).map(|i| i as f32).collect();
        let t = Tensor::from_vec(t, (seqlen, 1), device)?;
        let t = t.broadcast_mul(&inv_freq)?;

        let cos = t.cos()?.unsqueeze(D::Minus1)?.to_dtype(dtype)?;
        let sin = t.sin()?.unsqueeze(D::Minus1)?.to_dtype(dtype)?;
        let freqs = Tensor::cat(&[&cos, &sin], D::Minus1)?
            .reshape((seqlen, head_dim))?
            .contiguous()?;

        self.freqs.set(Some(freqs.clone()));
        Ok(freqs)
    }
}

pub trait TensorExt: Sized {
    fn rms_norm(self, norm: &RmsNorm) -> Result<Self>;
    fn rope(self, rotary_emb: &RotaryEmbedding) -> Result<Self>;
    fn rope_i(self, rotary_emb: &RotaryEmbedding) -> Result<Self>;
    fn rope_i_half(self, rotary_emb: &RotaryEmbedding) -> Result<Self>;
}

impl TensorExt for Tensor {
    fn rms_norm(self, norm: &RmsNorm) -> Result<Self> {
        norm.apply(self)
    }

    fn rope(self, rotary_emb: &RotaryEmbedding) -> Result<Self> {
        rotary_emb.rope(self)
    }

    fn rope_i(self, rotary_emb: &RotaryEmbedding) -> Result<Self> {
        rotary_emb.rope_i(self)
    }

    fn rope_i_half(self, rotary_emb: &RotaryEmbedding) -> Result<Self> {
        rotary_emb.rope_i_half(self)
    }
}
