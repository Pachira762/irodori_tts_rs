//! ModernBERT
//!
//! ModernBERT is a modernized bidirectional encoder-only Transformer model.
//! - [Arxiv](https://arxiv.org/abs/2412.13663) "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference"
//! - Upstream [GitHub repo](https://github.com/AnswerDotAI/ModernBERT).
//! - See modernbert in [candle-examples](https://github.com/huggingface/candle/tree/main/candle-examples/) for runnable code
//!

use candle::{D, DType, Result, Tensor};
use candle_nn::{Embedding, LayerNorm, Module, VarBuilder, embedding};

use crate::{
    nn::{self, Linear, RotaryEmbedding, TensorExt},
    stats,
};

#[derive(Debug, Clone, PartialEq)]
pub struct ModernBertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f32,
    pub local_attention: usize,
    pub local_rope_theta: f32,
    pub attn_dtype: DType,
}

impl ModernBertConfig {
    pub fn ja_310m(attn_dtype: DType) -> Self {
        Self {
            vocab_size: 102400,
            hidden_size: 768,
            num_hidden_layers: 25,
            num_attention_heads: 12,
            intermediate_size: 3072,
            max_position_embeddings: 8192,
            layer_norm_eps: 1e-05,
            global_attn_every_n_layers: 3,
            global_rope_theta: 160000.0,
            local_attention: 128,
            local_rope_theta: 10000.0,
            attn_dtype,
        }
    }
}

#[derive(Clone)]
struct ModernBertAttention {
    wqkv: Linear,
    wo: Linear,
    heads: usize,
    head_dim: usize,
    attn_dtype: DType,
}

impl ModernBertAttention {
    fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let dim = config.hidden_size;
        let heads = config.num_attention_heads;
        let head_dim = dim / heads;

        let wqkv = nn::linear_no_bias(dim, 3 * dim, vb.pp("Wqkv"))?;
        let wo = nn::linear_no_bias(dim, dim, vb.pp("Wo"))?;

        let attn_dtype = if vb.dtype() == DType::F32 {
            config.attn_dtype
        } else {
            vb.dtype()
        };

        Ok(Self {
            heads,
            head_dim,
            wqkv,
            wo,
            attn_dtype,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        window_size: Option<usize>,
        rotary_emb: &RotaryEmbedding,
    ) -> Result<Tensor> {
        stats::scope!("Attention");
        let dtype = xs.dtype();
        let (batch, seqlen, dim) = xs.dims3()?;
        let (heads, head_dim) = (self.heads, self.head_dim);
        let scale = (self.head_dim as f32).powf(-0.5);

        let qkv = self
            .wqkv
            .forward(xs)?
            .to_dtype(self.attn_dtype)?
            .reshape((batch, seqlen, 3, heads, head_dim))?
            .permute((2, 0, 1, 3, 4))?
            .contiguous()?;

        let q = qkv.get(0)?.rope(rotary_emb)?;
        let k = qkv.get(1)?.rope(rotary_emb)?;
        let v = qkv.get(2)?;

        let x = if window_size.is_some() {
            candle_flash_attn::flash_attn_windowed(&q, &k, &v, scale, window_size, window_size)?
        } else {
            candle_flash_attn::flash_attn(&q, &k, &v, scale, false)?
        }
        .reshape((batch, seqlen, dim))?
        .to_dtype(dtype)?;

        self.wo.forward(&x)
    }
}

#[derive(Clone)]
pub struct ModernBertMLP {
    wi: Linear,
    wo: Linear,
}

impl ModernBertMLP {
    fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let wi = nn::linear_no_bias(
            config.hidden_size,
            config.intermediate_size * 2,
            vb.pp("Wi"),
        )?;
        let wo = nn::linear_no_bias(config.intermediate_size, config.hidden_size, vb.pp("Wo"))?;
        Ok(Self { wi, wo })
    }
}

impl Module for ModernBertMLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        stats::scope!("MLP");
        let xs = xs.apply(&self.wi)?;
        let xs = xs.chunk(2, D::Minus1)?;
        let xs = (&xs[0].gelu_erf()? * &xs[1])?.apply(&self.wo)?; // GeGLU
        Ok(xs)
    }
}

#[derive(Clone)]
pub struct ModernBertLayer {
    attn: ModernBertAttention,
    mlp: ModernBertMLP,
    attn_norm: Option<LayerNorm>,
    mlp_norm: LayerNorm,
}

impl ModernBertLayer {
    fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let attn = ModernBertAttention::load(vb.pp("attn"), config)?;
        let mlp = ModernBertMLP::load(vb.pp("mlp"), config)?;
        let attn_norm = candle_nn::layer_norm_no_bias(
            config.hidden_size,
            config.layer_norm_eps as _,
            vb.pp("attn_norm"),
        )
        .ok();
        let mlp_norm = candle_nn::layer_norm_no_bias(
            config.hidden_size,
            config.layer_norm_eps as _,
            vb.pp("mlp_norm"),
        )?;
        Ok(Self {
            attn,
            mlp,
            attn_norm,
            mlp_norm,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        window_size: Option<usize>,
        rotary_emb: &RotaryEmbedding,
    ) -> Result<Tensor> {
        stats::scope!("Layer");
        let residual = xs.copy()?;
        let xs = if let Some(norm) = &self.attn_norm {
            xs.apply(norm)?
        } else {
            xs.clone()
        };
        let xs = self.attn.forward(&xs, window_size, rotary_emb)?;
        let xs = (xs + residual)?;

        let residual = xs.copy()?;
        let xs = xs.apply(&self.mlp_norm)?.apply(&self.mlp)?;
        let xs = (residual + xs)?;

        Ok(xs)
    }
}

pub struct ModernBert {
    config: ModernBertConfig,
    word_embeddings: Embedding,
    norm: LayerNorm,
    layers: Vec<ModernBertLayer>,
    final_norm: LayerNorm,
    global_rope: RotaryEmbedding,
    local_rope: RotaryEmbedding,
    window_size: usize,
}

impl ModernBert {
    pub fn load(vb: VarBuilder, config: ModernBertConfig) -> Result<Self> {
        let word_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("embeddings.tok_embeddings"),
        )?;

        let norm = candle_nn::layer_norm_no_bias(
            config.hidden_size,
            config.layer_norm_eps as _,
            vb.pp("embeddings.norm"),
        )?;

        let global_rope = RotaryEmbedding::new(config.global_rope_theta);
        let local_rope = RotaryEmbedding::new(config.local_rope_theta);

        let layers: Vec<_> = (0..config.num_hidden_layers)
            .map(|i| ModernBertLayer::load(vb.pp(format!("layers.{i}")), &config))
            .collect::<Result<_>>()?;

        let final_norm = candle_nn::layer_norm_no_bias(
            config.hidden_size,
            config.layer_norm_eps as _,
            vb.pp("final_norm"),
        )?;

        let window_size = config.local_attention / 2;

        Ok(Self {
            config,
            word_embeddings,
            norm,
            layers,
            final_norm,
            global_rope,
            local_rope,
            window_size,
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        stats::scope!("ModernBert");
        let mut xs = xs.apply(&self.word_embeddings)?.apply(&self.norm)?;

        for (i, layer) in self.layers.iter().enumerate() {
            let uses_local_attention = i % self.config.global_attn_every_n_layers != 0;
            let rotary_emb = if uses_local_attention {
                &self.local_rope
            } else {
                &self.global_rope
            };
            let window_size = if uses_local_attention {
                Some(self.window_size)
            } else {
                None
            };
            xs = layer.forward(&xs, window_size, rotary_emb)?;
        }

        xs.apply(&self.final_norm)
    }

    pub fn config(&self) -> &ModernBertConfig {
        &self.config
    }
}
