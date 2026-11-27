#![allow(clippy::too_many_arguments)]

use candle::{D, DType, IndexOp, Module, Result, Tensor};
use candle_nn::{Sequential, VarBuilder};

use crate::{
    modernbert::{ModernBert, ModernBertConfig},
    nn::{self, Linear, RmsNorm, RotaryEmbedding, SwiGLU, TensorExt},
    stats,
};

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub latent_dim: usize,
    pub latent_patch_size: usize,
    pub patched_latent_dim: usize,
    pub model_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_ratio: f32,
    pub speaker_mlp_ratio: f32,
    pub pretrained_projector_hidden_ratio: f32,
    pub text_dim: usize,
    pub caption_dim: usize,
    pub speaker_dim: usize,
    pub speaker_layers: usize,
    pub speaker_heads: usize,
    pub speaker_patch_size: usize,
    pub speaker_patched_latent_dim: usize,
    pub timestep_embed_dim: usize,
    pub adaln_rank: usize,
    pub norm_eps: f32,
    pub duration_hidden_dim: usize,
    pub duration_layers: usize,
    pub attn_dtype: DType,
}

impl ModelConfig {
    pub fn new_v4_1_small(attn_dtype: DType) -> Self {
        Self {
            latent_dim: 32,
            latent_patch_size: 1,
            patched_latent_dim: 32,
            model_dim: 1280,
            num_layers: 12,
            num_heads: 20,
            mlp_ratio: 2.875,
            speaker_mlp_ratio: 2.6,
            pretrained_projector_hidden_ratio: 2.0,
            text_dim: 512,
            caption_dim: 512,
            speaker_dim: 768,
            speaker_layers: 8,
            speaker_heads: 12,
            speaker_patch_size: 4,
            speaker_patched_latent_dim: 32 * 4,
            timestep_embed_dim: 512,
            adaln_rank: 192,
            norm_eps: 1e-05,
            duration_hidden_dim: 1024,
            duration_layers: 3,
            attn_dtype,
        }
    }
}

struct LowRankAdaLN {
    eps: f32,
    shift_down: Linear,
    scale_down: Linear,
    gate_down: Linear,
    shift_up: Linear,
    scale_up: Linear,
    gate_up: Linear,
}

impl LowRankAdaLN {
    fn new(dim: usize, rank: usize, eps: f32, vb: VarBuilder) -> Result<Self> {
        let shift_down = nn::linear_no_bias(dim, rank, vb.pp("shift_down"))?;
        let scale_down = nn::linear_no_bias(dim, rank, vb.pp("scale_down"))?;
        let gate_down = nn::linear_no_bias(dim, rank, vb.pp("gate_down"))?;

        let shift_up = nn::linear(rank, dim, vb.pp("shift_up"))?;
        let scale_up = {
            let vb = vb.pp("scale_up");
            let weight = vb.get((dim, rank), "weight")?.t()?.contiguous()?;
            let bias = vb.get(dim, "bias")?;
            let bias = (1.0 + bias)?;
            nn::Linear::new(weight, Some(bias))
        };
        let gate_up = nn::linear(rank, dim, vb.pp("gate_up"))?;

        Ok(Self {
            eps,
            shift_down,
            scale_down,
            gate_down,
            shift_up,
            scale_up,
            gate_up,
        })
    }

    fn forward(&self, x: Tensor, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        stats::scope!("LowRankAdaLN");
        let c = cond.chunk(3, D::Minus1)?;
        let shift = c[0]
            .silu()?
            .apply(&self.shift_down)?
            .apply(&self.shift_up)?
            .add(&c[0])?;
        let scale = c[1]
            .silu()?
            .apply(&self.scale_down)?
            .apply(&self.scale_up)?
            .add(&c[1])?;
        let gate = c[2]
            .silu()?
            .apply(&self.gate_down)?
            .apply(&self.gate_up)?
            .add(&c[2])?
            .tanh()?;

        let x = irodori_tts_kernels::rms_norm_no_gain(x, self.eps)?;
        let x = x.broadcast_mul(&scale)?.broadcast_add(&shift)?;
        Ok((x, gate))
    }
}

struct SelfAttention {
    dim: usize,
    heads: usize,
    head_dim: usize,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wg: Linear,
    wo: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    attn_dtype: DType,
}

impl SelfAttention {
    fn new(
        dim: usize,
        heads: usize,
        norm_eps: f32,
        attn_dtype: DType,
        vb: VarBuilder,
    ) -> Result<Self> {
        let head_dim = dim / heads;

        let wq = nn::linear_no_bias(dim, dim, vb.pp("wq"))?;
        let wk = nn::linear_no_bias(dim, dim, vb.pp("wk"))?;
        let wv = nn::linear_no_bias(dim, dim, vb.pp("wv"))?;
        let wg = nn::linear_no_bias(dim, dim, vb.pp("gate"))?;
        let wo = nn::linear_no_bias(dim, dim, vb.pp("wo"))?;
        let q_norm = nn::rms_norm((heads, head_dim), norm_eps, vb.pp("q_norm"))?;
        let k_norm = nn::rms_norm((heads, head_dim), norm_eps, vb.pp("k_norm"))?;

        let attn_dtype = if vb.dtype() == DType::F32 {
            attn_dtype
        } else {
            vb.dtype()
        };

        Ok(Self {
            dim,
            heads,
            head_dim,
            wq,
            wk,
            wv,
            wg,
            wo,
            q_norm,
            k_norm,
            attn_dtype,
        })
    }

    fn forward(&self, xs: &Tensor, rotary_emb: &RotaryEmbedding) -> Result<Tensor> {
        stats::scope!("SelfAttention");
        let dtype = xs.dtype();
        let (b, s, _) = xs.dims3()?;
        let (h, d) = (self.heads, self.head_dim);

        let q = self
            .wq
            .forward(xs)?
            .reshape((b, s, h, d))?
            .rms_norm(&self.q_norm)?
            .rope_i(rotary_emb)?
            .to_dtype(self.attn_dtype)?;
        let k = self
            .wk
            .forward(xs)?
            .reshape((b, s, h, d))?
            .rms_norm(&self.k_norm)?
            .rope_i(rotary_emb)?
            .to_dtype(self.attn_dtype)?;
        let v = self
            .wv
            .forward(xs)?
            .reshape((b, s, h, d))?
            .to_dtype(self.attn_dtype)?;
        let gate = self.wg.forward(xs)?;

        let scale = 1.0 / (d as f32).sqrt();
        let x = candle_flash_attn::flash_attn(&q, &k, &v, scale, false)?.to_dtype(dtype)?;

        let x = x.reshape((b, s, self.dim))?;
        let x = (x * candle_nn::ops::sigmoid(&gate)?)?;
        self.wo.forward(&x)
    }
}

pub struct ContextKv {
    k_text: Vec<Tensor>,
    v_text: Vec<Tensor>,
    k_speaker: Vec<Tensor>,
    v_speaker: Vec<Tensor>,
    k_caption: Vec<Tensor>,
    v_caption: Vec<Tensor>,
}

struct JointAttention {
    dim: usize,
    heads: usize,
    head_dim: usize,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wg: Linear,
    wk_text: Linear,
    wv_text: Linear,
    wk_speaker: Linear,
    wv_speaker: Linear,
    wk_caption: Linear,
    wv_caption: Linear,
    wo: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    attn_dtype: DType,
}

impl JointAttention {
    fn new(
        dim: usize,
        heads: usize,
        text_ctx_dim: usize,
        speaker_ctx_dim: usize,
        caption_ctx_dim: usize,
        norm_eps: f32,
        attn_dtype: DType,
        vb: VarBuilder,
    ) -> Result<Self> {
        let head_dim = dim / heads;

        let wq = nn::linear_no_bias(dim, dim, vb.pp("wq"))?;
        let wk = nn::linear_no_bias(dim, dim, vb.pp("wk"))?;
        let wv = nn::linear_no_bias(dim, dim, vb.pp("wv"))?;
        let wg = nn::linear_no_bias(dim, dim, vb.pp("gate"))?;
        let wk_text = nn::linear_no_bias(text_ctx_dim, dim, vb.pp("wk_text"))?;
        let wv_text = nn::linear_no_bias(text_ctx_dim, dim, vb.pp("wv_text"))?;
        let wk_speaker = nn::linear_no_bias(speaker_ctx_dim, dim, vb.pp("wk_speaker"))?;
        let wv_speaker = nn::linear_no_bias(speaker_ctx_dim, dim, vb.pp("wv_speaker"))?;
        let wk_caption = nn::linear_no_bias(caption_ctx_dim, dim, vb.pp("wk_caption"))?;
        let wv_caption = nn::linear_no_bias(caption_ctx_dim, dim, vb.pp("wv_caption"))?;
        let wo = nn::linear_no_bias(dim, dim, vb.pp("wo"))?;
        let q_norm = nn::rms_norm((heads, head_dim), norm_eps, vb.pp("q_norm"))?;
        let k_norm = nn::rms_norm((heads, head_dim), norm_eps, vb.pp("k_norm"))?;

        let attn_dtype = if vb.dtype() == DType::F32 {
            attn_dtype
        } else {
            vb.dtype()
        };

        Ok(Self {
            dim,
            heads,
            head_dim,
            wq,
            wk,
            wv,
            wg,
            wk_text,
            wv_text,
            wk_speaker,
            wv_speaker,
            wk_caption,
            wv_caption,
            wo,
            q_norm,
            k_norm,
            attn_dtype,
        })
    }

    fn forward(
        &self,
        index: usize,
        x: &Tensor,
        rotary_emb: &RotaryEmbedding,
        context_kv: &ContextKv,
    ) -> Result<Tensor> {
        stats::scope!("JointAttention");
        let dtype = x.dtype();
        let (batch, seqlen, _) = x.dims3()?;
        let heads = self.heads;
        let head_dim = self.head_dim;
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        let (q_self, k_self, v_self, gate) = {
            let q = self
                .wq
                .forward(x)?
                .reshape((batch, seqlen, heads, head_dim))?
                .rms_norm(&self.q_norm)?
                .rope_i_half(rotary_emb)?
                .to_dtype(self.attn_dtype)?;
            let k = self
                .wk
                .forward(x)?
                .reshape((batch, seqlen, heads, head_dim))?
                .rms_norm(&self.k_norm)?
                .rope_i_half(rotary_emb)?
                .to_dtype(self.attn_dtype)?;
            let v = self
                .wv
                .forward(x)?
                .reshape((batch, seqlen, heads, head_dim))?
                .to_dtype(self.attn_dtype)?;
            let g = self.wg.forward(x)?;

            (q, k, v, g)
        };

        let k_text = &context_kv.k_text[index];
        let v_text = &context_kv.v_text[index];
        let k_speaker = &context_kv.k_speaker[index];
        let v_speaker = &context_kv.v_speaker[index];
        let k_caption = &context_kv.k_caption[index];
        let v_caption = &context_kv.v_caption[index];

        let x = if batch == 1 {
            let q = q_self;
            let k = Tensor::cat(&[&k_self, k_text, k_speaker, k_caption], 1)?;
            let v = Tensor::cat(&[&v_self, v_text, v_speaker, v_caption], 1)?;
            candle_flash_attn::flash_attn(&q, &k, &v, scale, false)?.to_dtype(dtype)?
        } else {
            let q = q_self.narrow(0, 0, 1)?;
            let k = Tensor::cat(&[&k_self.narrow(0, 0, 1)?, k_text, k_speaker, k_caption], 1)?;
            let v = Tensor::cat(&[&v_self.narrow(0, 0, 1)?, v_text, v_speaker, v_caption], 1)?;
            let x0 = candle_flash_attn::flash_attn(&q, &k, &v, scale, false)?;

            let q = q_self.narrow(0, 1, 1)?;
            let k = Tensor::cat(&[&k_self.narrow(0, 1, 1)?, k_speaker, k_caption], 1)?;
            let v = Tensor::cat(&[&v_self.narrow(0, 1, 1)?, v_speaker, v_caption], 1)?;
            let x1 = candle_flash_attn::flash_attn(&q, &k, &v, scale, false)?;

            let q = q_self.narrow(0, 2, 1)?;
            let k = Tensor::cat(&[&k_self.narrow(0, 2, 1)?, k_text, k_caption], 1)?;
            let v = Tensor::cat(&[&v_self.narrow(0, 2, 1)?, v_text, v_caption], 1)?;
            let x2 = candle_flash_attn::flash_attn(&q, &k, &v, scale, false)?;

            let q = q_self.narrow(0, 3, 1)?;
            let k = Tensor::cat(&[&k_self.narrow(0, 3, 1)?, k_text, k_speaker], 1)?;
            let v = Tensor::cat(&[&v_self.narrow(0, 3, 1)?, v_text, v_speaker], 1)?;
            let x3 = candle_flash_attn::flash_attn(&q, &k, &v, scale, false)?;

            Tensor::cat(&[x0, x1, x2, x3], 0)?.to_dtype(dtype)?
        };

        let x = x.reshape((batch, seqlen, self.dim))?;
        let x = x.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?;

        self.wo.forward(&x)
    }

    fn project_context_kv(
        &self,
        text_context: &Tensor,
        speaker_context: &Tensor,
        caption_context: &Tensor,
    ) -> Result<Vec<Tensor>> {
        let (k_text, v_text) = self.project_kv(text_context, &self.wk_text, &self.wv_text)?;
        let (k_speaker, v_speaker) =
            self.project_kv(speaker_context, &self.wk_speaker, &self.wv_speaker)?;
        let (k_caption, v_caption) =
            self.project_kv(caption_context, &self.wk_caption, &self.wv_caption)?;

        Ok(vec![
            k_text, v_text, k_speaker, v_speaker, k_caption, v_caption,
        ])
    }

    fn project_kv<M: candle::Module>(
        &self,
        x: &Tensor,
        k_proj: &M,
        v_proj: &M,
    ) -> Result<(Tensor, Tensor)> {
        let (batch, len, _) = x.dims3()?;

        let k = k_proj
            .forward(x)?
            .reshape((batch, len, self.heads, self.head_dim))?
            .rms_norm(&self.k_norm)?
            .to_dtype(self.attn_dtype)?;
        let v = v_proj
            .forward(x)?
            .reshape((batch, len, self.heads, self.head_dim))?
            .to_dtype(self.attn_dtype)?;

        Ok((k, v))
    }
}

struct TextBlock {
    attention_norm: RmsNorm,
    attention: SelfAttention,
    mlp_norm: RmsNorm,
    mlp: SwiGLU,
}

impl TextBlock {
    fn new(
        dim: usize,
        heads: usize,
        mlp_ratio: f32,
        norm_eps: f32,
        attn_dtype: DType,
        vb: VarBuilder,
    ) -> Result<Self> {
        let attention_norm = nn::rms_norm(dim, norm_eps, vb.pp("attention_norm"))?;
        let attention = SelfAttention::new(dim, heads, norm_eps, attn_dtype, vb.pp("attention"))?;
        let mlp_norm = nn::rms_norm(dim, norm_eps, vb.pp("mlp_norm"))?;
        let mlp = nn::swi_glu(dim, (dim as f32 * mlp_ratio) as _, vb.pp("mlp"))?;

        Ok(Self {
            attention_norm,
            attention,
            mlp_norm,
            mlp,
        })
    }

    fn forward(&self, xs: &Tensor, rotary_emb: &RotaryEmbedding) -> Result<Tensor> {
        stats::scope!("TextBlock");
        let residual = xs.copy()?;
        let xs = xs.clone().rms_norm(&self.attention_norm)?;
        let xs = self.attention.forward(&xs, rotary_emb)?;
        let xs = (residual + xs)?;

        let residual = xs.copy()?;
        let xs = xs.rms_norm(&self.mlp_norm)?;
        let xs = self.mlp.forward(&xs)?;
        let xs = (residual + xs)?;

        Ok(xs)
    }
}

struct PretrainedTextBackbone {
    backbone: ModernBert,
}

impl PretrainedTextBackbone {
    fn new_ja_310m(attn_dtype: DType, vb: VarBuilder) -> anyhow::Result<Self> {
        let config = ModernBertConfig::ja_310m(attn_dtype);
        let backbone = ModernBert::load(vb.pp("backbone"), config)?;
        Ok(Self { backbone })
    }

    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.backbone.forward(input_ids)
    }

    fn hidden_size(&self) -> usize {
        self.backbone.config().hidden_size
    }
}

struct PretrainedConditionProjector {
    projector: Linear,
    residual_norm: RmsNorm,
    residual_up: Linear,
    residual_down: Linear,
}

impl PretrainedConditionProjector {
    fn new(
        backbone_dim: usize,
        output_dim: usize,
        hidden_ratio: f32,
        norm_eps: f32,
        vb: VarBuilder,
    ) -> anyhow::Result<Self> {
        let projector = nn::linear(backbone_dim, output_dim, vb.pp("projector"))?;
        let hidden_dim = ((output_dim as f32 * hidden_ratio).round() as usize).max(1);
        let residual_norm = nn::rms_norm(backbone_dim, norm_eps, vb.pp("residual_norm"))?;
        let residual_up = nn::linear(backbone_dim, hidden_dim, vb.pp("residual_up"))?;
        let residual_down = nn::linear(hidden_dim, output_dim, vb.pp("residual_down"))?;
        Ok(Self {
            projector,
            residual_norm,
            residual_up,
            residual_down,
        })
    }

    fn forward(&self, input_ids: &Tensor, backbone: &PretrainedTextBackbone) -> Result<Tensor> {
        stats::scope!("ConditionProjector");
        let state = backbone.forward(input_ids)?;
        let projected = self.projector.forward(&state)?;

        let residual = state.rms_norm(&self.residual_norm)?;
        let residual = self.residual_up.forward(&residual)?.silu()?;
        let residual = self.residual_down.forward(&residual)?;

        projected.broadcast_add(&residual)
    }
}

struct ReferenceLatentEncoder {
    in_proj: Linear,
    blocks: Vec<TextBlock>,
    rotary_emb: RotaryEmbedding,
}

impl ReferenceLatentEncoder {
    fn new(config: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let in_proj = nn::linear(
            config.speaker_patched_latent_dim,
            config.speaker_dim,
            vb.pp("in_proj"),
        )?;

        let blocks: Vec<_> = (0..config.speaker_layers)
            .map(|i| {
                TextBlock::new(
                    config.speaker_dim,
                    config.speaker_heads,
                    config.speaker_mlp_ratio,
                    config.norm_eps,
                    config.attn_dtype,
                    vb.pp(format!("blocks.{i}")),
                )
            })
            .collect::<Result<_>>()?;

        let rotary_emb = RotaryEmbedding::new(10000.0);

        Ok(Self {
            in_proj,
            blocks,
            rotary_emb,
        })
    }

    fn forward(&self, latent: &Tensor) -> Result<Tensor> {
        stats::scope!("ReferenceLatentEncoder");
        let xs = self.in_proj.forward(latent)?;
        let mut xs = (xs * (1.0 / 6.0))?;

        for block in &self.blocks {
            xs = block.forward(&xs, &self.rotary_emb)?;
        }

        Ok(xs)
    }
}

struct DiffusionBlock {
    attention: JointAttention,
    mlp: SwiGLU,
    attention_adaln: LowRankAdaLN,
    mlp_adaln: LowRankAdaLN,
}

impl DiffusionBlock {
    fn new(config: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let attention = JointAttention::new(
            config.model_dim,
            config.num_heads,
            config.text_dim,
            config.speaker_dim,
            config.caption_dim,
            config.norm_eps,
            config.attn_dtype,
            vb.pp("attention"),
        )?;
        let mlp = nn::swi_glu(
            config.model_dim,
            (config.model_dim as f32 * config.mlp_ratio) as _,
            vb.pp("mlp"),
        )?;
        let adaln_rank = 1.max(config.adaln_rank.min(config.model_dim));
        let attention_adaln = LowRankAdaLN::new(
            config.model_dim,
            adaln_rank,
            config.norm_eps,
            vb.pp("attention_adaln"),
        )?;
        let mlp_adaln = LowRankAdaLN::new(
            config.model_dim,
            adaln_rank,
            config.norm_eps,
            vb.pp("mlp_adaln"),
        )?;

        Ok(Self {
            attention,
            mlp,
            attention_adaln,
            mlp_adaln,
        })
    }

    fn forward(
        &self,
        index: usize,
        x: Tensor,
        cond_embed: &Tensor,
        rotary_emb: &RotaryEmbedding,
        context_kv: &ContextKv,
    ) -> Result<Tensor> {
        stats::scope!("DiffusionBlock");
        let residual = x.copy()?;
        let (x, gate) = self.attention_adaln.forward(x, cond_embed)?;
        let x = self.attention.forward(index, &x, rotary_emb, context_kv)?;
        let x = (residual + gate.broadcast_mul(&x)?)?;

        let residual = x.copy()?;
        let (x, gate) = self.mlp_adaln.forward(x, cond_embed)?;
        let x = self.mlp.forward(&x)?;
        residual + gate.broadcast_mul(&x)?
    }
}

struct DurationSwiGLUBlock {
    norm: RmsNorm,
    mlp: SwiGLU,
    modulation: Linear,
    caption_modulation: Linear,
}

impl DurationSwiGLUBlock {
    fn new(
        dim: usize,
        hidden_dim: usize,
        norm_eps: f32,
        cond_dim: usize,
        caption_cond_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let norm = nn::rms_norm(dim, norm_eps, vb.pp("norm"))?;
        let mlp = nn::swi_glu(dim, hidden_dim, vb.pp("mlp"))?;
        let modulation = nn::linear(cond_dim, dim * 3, vb.pp("modulation"))?;
        let caption_modulation =
            nn::linear(caption_cond_dim, dim * 3, vb.pp("caption_modulation"))?;
        Ok(Self {
            norm,
            mlp,
            modulation,
            caption_modulation,
        })
    }

    fn forward(&self, x: Tensor, cond: &Tensor, caption_cond: &Tensor) -> Result<Tensor> {
        stats::scope!("DurationSwiGLUBlock");
        let residual = x.copy()?;

        let speaker_mod = self.modulation.forward(&cond.silu()?)?;
        let caption_mod = self.caption_modulation.forward(&caption_cond.silu()?)?;
        let chunks = (speaker_mod + caption_mod)?
            .unsqueeze(1)?
            .chunk(3, D::Minus1)?;

        let shift = &chunks[0];
        let scale = (&chunks[1] + 1.0)?;
        let gate = chunks[2].tanh()?;

        let x = x.rms_norm(&self.norm)?;
        let x = x.broadcast_mul(&scale)?.broadcast_add(shift)?;
        let x = x.apply(&self.mlp)?.broadcast_mul(&gate)?;

        residual.broadcast_add(&x)
    }
}

struct DurationPredictor {
    token_input_proj: Linear,
    token_blocks: Vec<DurationSwiGLUBlock>,
    token_out_norm: RmsNorm,
    token_out_proj: Linear,
}

impl DurationPredictor {
    fn new(
        text_dim: usize,
        hidden_dim: usize,
        layers: usize,
        speaker_dim: usize,
        caption_dim: usize,
        norm_eps: f32,
        vb: VarBuilder,
    ) -> Result<Self> {
        let token_input_proj = nn::linear(text_dim, hidden_dim, vb.pp("token_input_proj"))?;
        let token_blocks = (0..layers)
            .map(|i| {
                DurationSwiGLUBlock::new(
                    hidden_dim,
                    hidden_dim,
                    norm_eps,
                    speaker_dim,
                    caption_dim,
                    vb.pp(format!("token_blocks.{i}")),
                )
            })
            .collect::<Result<_>>()?;

        let token_out_norm = nn::rms_norm(hidden_dim, norm_eps, vb.pp("token_out_norm"))?;
        let token_out_proj = nn::linear(hidden_dim, 1, vb.pp("token_out_proj"))?;

        Ok(Self {
            token_input_proj,
            token_blocks,
            token_out_norm,
            token_out_proj,
        })
    }

    fn forward(
        &self,
        text_state: &Tensor,
        speaker_state: &Tensor,
        caption_state: &Tensor,
    ) -> Result<Tensor> {
        stats::scope!("DurationPredictor");
        let speaker_vec = self.speaker_vec(speaker_state)?;
        let caption_vec = self.caption_vec(caption_state)?;

        let mut h = self.token_input_proj.forward(text_state)?;
        for block in &self.token_blocks {
            h = block.forward(h, &speaker_vec, &caption_vec)?;
        }
        h = h.rms_norm(&self.token_out_norm)?;

        let token_logits = self
            .token_out_proj
            .forward(&h)?
            .squeeze(D::Minus1)?
            .to_dtype(DType::F32)?;
        // use F32 not F16
        let token_frames = (token_logits.exp()? + 1.0)?.log()?;
        let total_frames = token_frames.sum(1)?;
        let x = (total_frames.maximum(0.0)? + 1.0)?.log()?;
        Ok(x)
    }

    fn speaker_vec(&self, speaker_state: &Tensor) -> Result<Tensor> {
        speaker_state.i((.., 0))
    }

    fn caption_vec(&self, caption_state: &Tensor) -> Result<Tensor> {
        let denom = 1.0f64 / caption_state.dim(1)? as f64;
        denom * caption_state.sum(1)?
    }
}

fn patch_sequence_width_mask(seq: &Tensor, patch_size: usize) -> Result<Tensor> {
    let (batch, seq_len, dim) = seq.dims3()?;
    let usable = (seq_len / patch_size) * patch_size;
    let new_len = usable / patch_size;
    seq.i((.., ..usable))?
        .reshape((batch, new_len, dim * patch_size))
}

fn prepend_masked_mean_token(state: &Tensor) -> Result<Tensor> {
    let denom = 1.0f64 / state.dim(1)? as f64;
    let mean_token = (denom * state.sum_keepdim(1)?)?;
    Tensor::cat(&[&mean_token, state], 1)
}

fn get_timestep_embedding(timestep: &Tensor, dim: usize) -> Result<Tensor> {
    let half = dim / 2;

    let freqs = (1000.0
        * Tensor::exp(
            &((-(10000.0_f64.ln()) / half as f64)
                * Tensor::arange(0.0, half as f32, timestep.device())?)?,
        )?)?;

    let args = timestep.unsqueeze(1)?.broadcast_mul(&freqs.unsqueeze(0)?)?;
    let cos = args.cos()?;
    let sin = args.sin()?;

    Tensor::cat(&[&cos, &sin], D::Minus1)
}

pub struct TextToLatentRFDiT {
    config: ModelConfig,
    pretrained_text_backbone: PretrainedTextBackbone,
    text_encoder: PretrainedConditionProjector,
    text_norm: RmsNorm,
    speaker_encoder: ReferenceLatentEncoder,
    speaker_norm: RmsNorm,
    caption_encoder: PretrainedConditionProjector,
    caption_norm: RmsNorm,
    duration_predictor: DurationPredictor,
    cond_module: Sequential,
    in_proj: Linear,
    blocks: Vec<DiffusionBlock>,
    out_norm: RmsNorm,
    out_proj: Linear,
    rotary_emb: RotaryEmbedding,
}

impl TextToLatentRFDiT {
    pub fn new(config: ModelConfig, vb: VarBuilder) -> anyhow::Result<Self> {
        let pretrained_text_backbone = PretrainedTextBackbone::new_ja_310m(
            config.attn_dtype,
            vb.pp("pretrained_text_backbone"),
        )?;

        let text_encoder = PretrainedConditionProjector::new(
            pretrained_text_backbone.hidden_size(),
            config.text_dim,
            config.pretrained_projector_hidden_ratio,
            config.norm_eps,
            vb.pp("text_encoder"),
        )?;
        let text_norm = nn::rms_norm(config.text_dim, config.norm_eps, vb.pp("text_norm"))?;

        let speaker_encoder = ReferenceLatentEncoder::new(&config, vb.pp("speaker_encoder"))?;
        let speaker_norm =
            nn::rms_norm(config.speaker_dim, config.norm_eps, vb.pp("speaker_norm"))?;

        let caption_encoder = PretrainedConditionProjector::new(
            pretrained_text_backbone.hidden_size(),
            config.caption_dim,
            config.pretrained_projector_hidden_ratio,
            config.norm_eps,
            vb.pp("caption_encoder"),
        )?;
        let caption_norm =
            nn::rms_norm(config.caption_dim, config.norm_eps, vb.pp("caption_norm"))?;

        let duration_predictor = DurationPredictor::new(
            config.text_dim,
            config.duration_hidden_dim,
            config.duration_layers,
            config.speaker_dim,
            config.caption_dim,
            config.norm_eps,
            vb.pp("duration_predictor"),
        )?;

        let mut cond_module = candle_nn::seq();
        cond_module = cond_module.add(nn::linear_no_bias(
            config.timestep_embed_dim,
            config.model_dim,
            vb.pp("cond_module.0"),
        )?);
        cond_module = cond_module.add(candle_nn::Activation::Silu);
        cond_module = cond_module.add(nn::linear_no_bias(
            config.model_dim,
            config.model_dim,
            vb.pp("cond_module.2"),
        )?);
        cond_module = cond_module.add(candle_nn::Activation::Silu);
        cond_module = cond_module.add(nn::linear_no_bias(
            config.model_dim,
            config.model_dim * 3,
            vb.pp("cond_module.4"),
        )?);

        let in_proj = nn::linear(
            config.patched_latent_dim,
            config.model_dim,
            vb.pp("in_proj"),
        )?;

        let blocks: Vec<_> = (0..config.num_layers)
            .map(|i| DiffusionBlock::new(&config, vb.pp(format!("blocks.{i}"))))
            .collect::<Result<_>>()?;

        let out_norm = nn::rms_norm(config.model_dim, config.norm_eps, vb.pp("out_norm"))?;
        let out_proj = nn::linear(
            config.model_dim,
            config.patched_latent_dim,
            vb.pp("out_proj"),
        )?;

        let rotary_emb = RotaryEmbedding::new(10000.0);

        Ok(Self {
            config,
            pretrained_text_backbone,
            text_encoder,
            text_norm,
            speaker_encoder,
            speaker_norm,
            caption_encoder,
            caption_norm,
            duration_predictor,
            cond_module,
            in_proj,
            blocks,
            out_norm,
            out_proj,
            rotary_emb,
        })
    }

    pub fn encode_conditions(
        &self,
        text_input_ids: &Tensor,
        ref_latent: &Tensor,
        caption_input_ids: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        stats::scope!("encode");
        let text_state = self
            .text_encoder
            .forward(text_input_ids, &self.pretrained_text_backbone)?
            .rms_norm(&self.text_norm)?;

        let ref_state = {
            let ref_latent = patch_sequence_width_mask(ref_latent, self.config.speaker_patch_size)?;
            let ref_state = self.speaker_encoder.forward(&ref_latent)?;
            prepend_masked_mean_token(&ref_state.rms_norm(&self.speaker_norm)?)?
        };

        let caption_state = self
            .caption_encoder
            .forward(caption_input_ids, &self.pretrained_text_backbone)?
            .rms_norm(&self.caption_norm)?;

        Ok((text_state, ref_state, caption_state))
    }

    pub fn forward_with_context_kv(
        &self,
        x_t: &Tensor,
        t: &Tensor,
        context_kv: &ContextKv,
    ) -> Result<Tensor> {
        stats::scope!("forward");
        let cond_embed = {
            stats::scope!("cond_module");
            let t_embed =
                get_timestep_embedding(t, self.config.timestep_embed_dim)?.to_dtype(x_t.dtype())?;
            self.cond_module.forward(&t_embed)?.unsqueeze(1)?
        };

        let mut x = self.in_proj.forward(x_t)?;
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(i, x, &cond_embed, &self.rotary_emb, context_kv)?;
        }

        let x = x.rms_norm(&self.out_norm)?;
        self.out_proj.forward(&x)
    }

    pub fn build_context_kv(
        &self,
        text_state: &Tensor,
        speaker_state: &Tensor,
        caption_state: &Tensor,
    ) -> Result<ContextKv> {
        stats::scope!("build_context_kv");
        let n_blocks = self.blocks.len();
        let mut k_text = Vec::with_capacity(n_blocks);
        let mut v_text = Vec::with_capacity(n_blocks);
        let mut k_speaker = Vec::with_capacity(n_blocks);
        let mut v_speaker = Vec::with_capacity(n_blocks);
        let mut k_caption = Vec::with_capacity(n_blocks);
        let mut v_caption = Vec::with_capacity(n_blocks);

        for block in &self.blocks {
            let kv =
                block
                    .attention
                    .project_context_kv(text_state, speaker_state, caption_state)?;
            k_text.push(kv[0].clone());
            v_text.push(kv[1].clone());
            k_speaker.push(kv[2].clone());
            v_speaker.push(kv[3].clone());
            k_caption.push(kv[4].clone());
            v_caption.push(kv[5].clone());
        }

        Ok(ContextKv {
            k_text,
            v_text,
            k_speaker,
            v_speaker,
            k_caption,
            v_caption,
        })
    }

    pub fn predict_duration_log_frames(
        &self,
        text_state: &Tensor,
        speaker_state: &Tensor,
        caption_state: &Tensor,
    ) -> Result<Tensor> {
        self.duration_predictor
            .forward(text_state, speaker_state, caption_state)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
}
