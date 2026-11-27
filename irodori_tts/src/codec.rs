#![allow(clippy::too_many_arguments)]

use candle::{D, DType, Module, Shape, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Sequential, VarBuilder};

use crate::stats;

#[derive(Clone, Debug)]
pub struct CodecConfig {
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub latent_dim: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub sample_rate: usize,
}

impl CodecConfig {
    pub fn new_semantic_dacvae_japanese_32dim() -> Self {
        Self {
            encoder_dim: 64,
            encoder_rates: vec![2, 8, 10, 12],
            latent_dim: 1024,
            decoder_dim: 1536,
            decoder_rates: vec![12, 10, 8, 2],
            codebook_size: 1024,
            codebook_dim: 32,
            sample_rate: 48000,
        }
    }
}

fn remove_weight_norm(weight_g: &Tensor, weight_v: &Tensor) -> candle::Result<Tensor> {
    let norm = weight_v.sqr()?.sum_keepdim((1, 2))?.sqrt()?;
    weight_g.broadcast_mul(&(weight_v.broadcast_mul(&norm.recip()?)?))
}

fn get_norm_weight<S: Into<Shape>>(s: S, name: &str, vb: &VarBuilder) -> candle::Result<Tensor> {
    let shape = s.into();
    if let Ok(weight) = vb.get(shape.clone(), name) {
        Ok(weight)
    } else {
        let weight_g = vb.get((shape.dim(0)?, 1, 1), &format!("{name}_g"))?;
        let weight_v = vb.get(shape, &format!("{name}_v"))?;
        remove_weight_norm(&weight_g, &weight_v)
    }
}

struct NormConv1d {
    conv: Conv1d,
}

impl NormConv1d {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        vb: VarBuilder,
    ) -> candle::Result<Self> {
        let padding = (kernel_size - stride) * dilation / 2;
        let cfg = Conv1dConfig {
            padding,
            stride,
            dilation,
            groups: 1,
            cudnn_fwd_algo: Some(candle::conv::CudnnFwdAlgo::ImplicitGemm),
        };
        let weight = get_norm_weight(
            (out_channels, in_channels / cfg.groups, kernel_size),
            "weight",
            &vb,
        )?
        .contiguous()?;
        let bias = vb.get(out_channels, "bias")?.contiguous()?;
        let conv = Conv1d::new(weight, Some(bias), cfg);

        Ok(Self { conv })
    }
}

impl candle::Module for NormConv1d {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        stats::scope!("NormConv1d");
        self.conv.forward(xs)
    }
}

struct NormConvTranspose1d {
    padding: usize,
    output_padding: usize,
    stride: usize,
    dilation: usize,
    kernel_size: usize,
    conv: Conv1d,
}

impl NormConvTranspose1d {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        vb: VarBuilder,
    ) -> candle::Result<Self> {
        let padding = stride.div_ceil(2);
        let output_padding = if stride % 2 == 1 { 1 } else { 0 };
        let groups = 1;

        let weight = get_norm_weight(
            (in_channels, out_channels / groups, kernel_size),
            "weight",
            &vb,
        )?
        .transpose(0, 1)?
        .contiguous()?;

        let rev: Vec<u32> = (0..kernel_size as u32).rev().collect();
        let rev = Tensor::from_vec(rev, kernel_size, weight.device())?.contiguous()?;
        let weight = weight.index_select(&rev, 2)?.contiguous()?;
        let bias = vb.get(out_channels, "bias")?.contiguous()?;

        let cfg = Conv1dConfig {
            padding: 0,
            stride: 1,
            dilation,
            groups,
            cudnn_fwd_algo: Some(candle::conv::CudnnFwdAlgo::ImplicitGemm),
        };
        let conv = Conv1d::new(weight, Some(bias), cfg);

        Ok(Self {
            stride,
            padding,
            output_padding,
            dilation,
            kernel_size,
            conv,
        })
    }
}

impl candle::Module for NormConvTranspose1d {
    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        stats::scope!("NormConvTranspose1d");
        let (b, c, l) = x.dims3()?;
        let s = self.stride;

        // 1) ゼロ挿入: (B,C,L) -> (B,C,(L-1)*s+1)
        let x = if s > 1 {
            let z = Tensor::zeros((b, c, l, s - 1), x.dtype(), x.device())?;
            Tensor::cat(&[&x.unsqueeze(3)?, &z], 3)?
                .reshape((b, c, l * s))?
                .narrow(2, 0, (l - 1) * s + 1)?
        } else {
            x.clone()
        };

        // 2) パディング
        let edge = self.dilation * (self.kernel_size - 1) - self.padding;
        let x = x.pad_with_zeros(2, edge, edge + self.output_padding)?;

        // 3) 通常のconv1d(stride=1, padding=0)
        self.conv.forward(&x)
    }
}

struct Snake1d {
    alpha: Tensor,
}

impl Snake1d {
    pub fn new(channels: usize, vb: VarBuilder) -> candle::Result<Self> {
        let alpha = vb.get((1, channels, 1), "alpha")?;
        Ok(Self { alpha })
    }
}

impl candle::Module for Snake1d {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        stats::scope!("Snake1d");
        irodori_tts_kernels::snake1d(xs, &self.alpha)
    }
}

enum ResidualUnitAct {
    Snake,
    #[allow(unused)]
    Elu,
}

enum ResidualUnitActivation {
    Snake(Snake1d),
    Elu(f64),
}

impl ResidualUnitActivation {
    fn new_snake(channels: usize, vb: VarBuilder) -> candle::Result<Self> {
        let snake = Snake1d::new(channels, vb)?;
        Ok(Self::Snake(snake))
    }

    fn new_elu(alpha: f32) -> candle::Result<Self> {
        Ok(Self::Elu(alpha as _))
    }
}

impl candle::Module for ResidualUnitActivation {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        match self {
            ResidualUnitActivation::Snake(snake1d) => snake1d.forward(xs),
            ResidualUnitActivation::Elu(alpha) => candle_nn::Activation::Elu(*alpha).forward(xs),
        }
    }
}

struct ResidualUnit {
    block: candle_nn::Sequential,
    true_skip: bool,
}

impl ResidualUnit {
    fn new(
        dim: usize,
        kernel: usize,
        dilation: usize,
        act: ResidualUnitAct,
        stride: usize,
        compress: usize,
        true_skip: bool,
        vb: VarBuilder,
    ) -> candle::Result<Self> {
        let kernel_dilations = [(kernel, dilation), (1, 1)];
        let hidden = dim / compress;

        let mut block = candle_nn::seq();
        for (i, &(kernel_size, dilation)) in kernel_dilations.iter().enumerate() {
            let in_channels = if i == 0 { dim } else { hidden };
            let out_channels = if i == kernel_dilations.len() - 1 {
                dim
            } else {
                hidden
            };

            let layer = match act {
                ResidualUnitAct::Snake => {
                    ResidualUnitActivation::new_snake(dim, vb.pp(format!("block.{}", block.len())))?
                }
                ResidualUnitAct::Elu => ResidualUnitActivation::new_elu(1.0)?,
            };
            block = block.add(layer);

            let layer = NormConv1d::new(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                dilation,
                vb.pp(format!("block.{}", block.len())),
            )?;

            block = block.add(layer);
        }

        Ok(Self { block, true_skip })
    }

    fn shortcut(&self, x: &Tensor, y: &Tensor) -> candle::Result<Tensor> {
        if self.true_skip {
            Ok(x.clone())
        } else {
            let x_len = x.dims().last().unwrap();
            let y_len = y.dims().last().unwrap();
            let pad = (x_len - y_len) / 2;
            if pad == 0 {
                Ok(x.clone())
            } else {
                let len = x_len - 2 * pad;
                x.narrow(D::Minus1, pad, len)
            }
        }
    }
}

impl candle::Module for ResidualUnit {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        let y = self.block.forward(xs)?;
        &y + self.shortcut(xs, &y)?
    }
}

struct EncoderBlock {
    block: Sequential,
}

impl EncoderBlock {
    fn new(dim: usize, stride: usize, vb: VarBuilder) -> candle::Result<Self> {
        let mut block = candle_nn::seq();
        block = block.add(ResidualUnit::new(
            dim / 2,
            7,
            1,
            ResidualUnitAct::Snake,
            1,
            1,
            false,
            vb.pp("block.0"),
        )?);
        block = block.add(ResidualUnit::new(
            dim / 2,
            7,
            3,
            ResidualUnitAct::Snake,
            1,
            1,
            false,
            vb.pp("block.1"),
        )?);
        block = block.add(ResidualUnit::new(
            dim / 2,
            7,
            9,
            ResidualUnitAct::Snake,
            1,
            1,
            false,
            vb.pp("block.2"),
        )?);
        block = block.add(Snake1d::new(dim / 2, vb.pp("block.3"))?);
        block = block.add(NormConv1d::new(
            dim / 2,
            dim,
            2 * stride,
            stride,
            1,
            vb.pp("block.4"),
        )?);
        Ok(Self { block })
    }
}

impl candle::Module for EncoderBlock {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        self.block.forward(xs)
    }
}

struct Encoder {
    block: Sequential,
}

impl Encoder {
    fn new(
        d_model: usize,
        strides: &[usize],
        d_latent: usize,
        vb: VarBuilder,
    ) -> candle::Result<Self> {
        let mut block = candle_nn::seq();

        let index = block.len();
        block = block.add(NormConv1d::new(
            1,
            d_model,
            7,
            1,
            1,
            vb.pp(format!("block.{index}")),
        )?);

        let mut d_model = d_model;
        for &stride in strides {
            d_model *= 2;
            let index = block.len();
            block = block.add(EncoderBlock::new(
                d_model,
                stride,
                vb.pp(format!("block.{index}")),
            )?);
        }

        let index = block.len();
        block = block.add(Snake1d::new(d_model, vb.pp(format!("block.{index}")))?);

        let index = block.len();
        block = block.add(NormConv1d::new(
            d_model,
            d_latent,
            3,
            1,
            1,
            vb.pp(format!("block.{index}")),
        )?);

        Ok(Self { block })
    }
}

impl candle::Module for Encoder {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        self.block.forward(xs)
    }
}

struct DecoderBlock {
    block: Sequential,
}

impl DecoderBlock {
    fn new(
        input_dim: usize,
        output_dim: usize,
        stride: usize,
        vb: VarBuilder,
    ) -> candle::Result<Self> {
        let conv_stride = stride;
        let conv_in_dim = input_dim;
        let conv_out_dim = output_dim;
        let residual_kernel = 7;

        let mut block = candle_nn::seq();

        // layer 0, 1
        let layer = ResidualUnitActivation::new_snake(input_dim, vb.pp("block.0"))?;
        block = block.add(layer);

        let layer = NormConvTranspose1d::new(
            conv_in_dim,
            conv_out_dim,
            2 * conv_stride,
            conv_stride,
            1,
            vb.pp("block.1"),
        )?;
        block = block.add(layer);

        // layer 4, 5, 8
        let layer = ResidualUnit::new(
            output_dim,
            residual_kernel,
            1,
            ResidualUnitAct::Snake,
            1,
            1,
            false,
            vb.pp("block.4"),
        )?;
        block = block.add(layer);

        let layer = ResidualUnit::new(
            output_dim,
            residual_kernel,
            3,
            ResidualUnitAct::Snake,
            1,
            1,
            false,
            vb.pp("block.5"),
        )?;
        block = block.add(layer);

        let layer = ResidualUnit::new(
            output_dim,
            residual_kernel,
            9,
            ResidualUnitAct::Snake,
            1,
            1,
            false,
            vb.pp("block.8"),
        )?;
        block = block.add(layer);

        Ok(Self { block })
    }
}

impl candle::Module for DecoderBlock {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        self.block.forward(xs)
    }
}

struct WatermarkEncoderBlock {
    pre: Sequential,
}

impl WatermarkEncoderBlock {
    fn new(in_dim: usize, vb: VarBuilder) -> candle::Result<Self> {
        let mut pre = candle_nn::seq();

        let layer = ResidualUnitActivation::new_snake(in_dim, vb.pp("pre.0"))?;
        pre = pre.add(layer);

        let layer = NormConv1d::new(in_dim, 1, 7, 1, 1, vb.pp("pre.1"))?;
        pre = pre.add(layer);

        Ok(Self { pre })
    }
}

impl candle::Module for WatermarkEncoderBlock {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        self.pre.forward(xs)?.tanh()
    }
}

struct Decoder {
    model: Sequential,
    watermark: WatermarkEncoderBlock,
}

impl Decoder {
    fn new(
        input_channels: usize,
        channels: usize,
        rates: &[usize],
        vb: VarBuilder,
    ) -> candle::Result<Self> {
        let mut model = candle_nn::seq();

        let layer = NormConv1d::new(input_channels, channels, 7, 1, 1, vb.pp("model.0"))?;
        model = model.add(layer);

        let mut input_dim;
        let mut output_dim = 0;
        for (i, &stride) in rates.iter().enumerate() {
            input_dim = channels / (1 << i);
            output_dim = channels / (1 << (i + 1));
            let layer = DecoderBlock::new(
                input_dim,
                output_dim,
                stride,
                vb.pp(format!("model.{}", i + 1)),
            )?;
            model = model.add(layer);
        }

        let watermark = WatermarkEncoderBlock::new(output_dim, vb.pp("wm_model.encoder_block"))?;

        Ok(Self { model, watermark })
    }
}

impl candle::Module for Decoder {
    fn forward(&self, xs: &Tensor) -> candle::Result<Tensor> {
        let x = self.model.forward(xs)?;
        self.watermark.forward(&x)
    }
}

struct VAEBottleneck {
    in_proj: NormConv1d,
    out_proj: NormConv1d,
}

impl VAEBottleneck {
    fn new(
        input_dim: usize,
        _codebook_size: usize,
        codebook_dim: usize,
        vb: VarBuilder,
    ) -> candle::Result<Self> {
        let in_proj = NormConv1d::new(input_dim, codebook_dim * 2, 1, 1, 1, vb.pp("in_proj"))?;
        let out_proj = NormConv1d::new(codebook_dim, input_dim, 1, 1, 1, vb.pp("out_proj"))?;
        Ok(Self { in_proj, out_proj })
    }

    fn in_proj(&self, xs: &Tensor) -> candle::Result<Tensor> {
        self.in_proj.forward(xs)
    }

    fn out_proj(&self, xs: &Tensor) -> candle::Result<Tensor> {
        self.out_proj.forward(xs)
    }
}

pub struct DACVAECodec {
    sample_rate: usize,
    hop_length: usize,
    dtype: DType,
    encoder: Encoder,
    decoder: Decoder,
    quantizer: VAEBottleneck,
}

impl DACVAECodec {
    pub fn new(config: &CodecConfig, vb: VarBuilder) -> candle::Result<Self> {
        let dtype = vb.dtype();
        let hop_length = config.encoder_rates.iter().product();
        let encoder = Encoder::new(
            config.encoder_dim,
            &config.encoder_rates,
            config.latent_dim,
            vb.pp("encoder"),
        )?;
        let decoder = Decoder::new(
            config.latent_dim,
            config.decoder_dim,
            &config.decoder_rates,
            vb.pp("decoder"),
        )?;
        let quantizer = VAEBottleneck::new(
            config.latent_dim,
            config.codebook_size,
            config.codebook_dim,
            vb.pp("quantizer"),
        )?;
        Ok(Self {
            sample_rate: config.sample_rate,
            hop_length,
            dtype,
            encoder,
            decoder,
            quantizer,
        })
    }

    fn pad(&self, wavs: &Tensor) -> candle::Result<Tensor> {
        let length = wavs.dim(D::Minus1)?;
        let hop_length = self.hop_length;
        let leftover = length % hop_length;
        if leftover > 0 {
            let pad = hop_length - leftover;
            let idx: Vec<u32> = (0..pad).map(|i| (length - 2 - i) as u32).collect();
            let idx = Tensor::from_vec(idx, pad, wavs.device())?;
            let right = wavs.index_select(&idx, D::Minus1)?;
            Tensor::cat(&[wavs, &right], D::Minus1)
        } else {
            Ok(wavs.clone())
        }
    }

    pub fn encode(&self, audio_data: &Tensor) -> candle::Result<Tensor> {
        let x = self.pad(audio_data)?.to_dtype(self.dtype)?;
        let z = self.encoder.forward(&x)?;
        let chunks = self.quantizer.in_proj(&z)?.chunk(2, 1)?;
        chunks[0].transpose(1, 2)?.contiguous()
    }

    pub fn decode(&self, encoded_frames: &Tensor) -> candle::Result<Tensor> {
        let z = encoded_frames.transpose(1, 2)?.contiguous()?;
        let emb = self.quantizer.out_proj(&z)?;
        self.decoder.forward(&emb)
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn hop_length(&self) -> usize {
        self.hop_length
    }
}
