mod codec;
mod hub;
mod model;
mod modernbert;
mod nn;
mod rf;
mod stats;
mod tokenizer;

use std::path::Path;

use anyhow::Result;
use candle::{D, DType, Device, Tensor};
use candle_nn::VarBuilder;
use hound::SampleFormat;
use rubato::{Resampler, audioadapter_buffers::direct::InterleavedSlice};

use crate::{
    codec::{CodecConfig, DACVAECodec},
    hub::Api,
    model::{ModelConfig, TextToLatentRFDiT},
    tokenizer::Tokenizer,
};

fn dtype_from_str(s: &str) -> candle::Result<DType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(DType::F32),
        "f16" | "float16" => Ok(DType::F16),
        "bf16" | "bfloat16" => Ok(DType::BF16),
        other => Err(candle::Error::Msg(format!(
            "unsupported dtype: {other} (expected f32, f16 or bf16)"
        ))),
    }
}

pub struct RuntimeConfig {
    pub max_text_len: usize,
    pub max_caption_len: usize,
    pub dtype: String,
    pub attn_dtype: String,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_text_len: 256,
            max_caption_len: 512,
            dtype: "f32".to_string(),
            attn_dtype: "bf16".to_string(),
        }
    }
}

pub struct SamplingRequest {
    pub text: String,
    pub caption: String,
    pub ref_wavs: Vec<String>,
    pub min_second: f32,
    pub max_second: f32,
    pub num_steps: usize,
    pub cfg_scale_text: f32,
    pub cfg_scale_caption: f32,
    pub cfg_scale_speaker: f32,
    pub cfg_min_t: f32,
    pub cfg_max_t: f32,
}

impl Default for SamplingRequest {
    fn default() -> Self {
        Self {
            text: Default::default(),
            caption: Default::default(),
            ref_wavs: Default::default(),
            min_second: 0.5,
            max_second: 30.0,
            num_steps: 40,
            cfg_scale_text: 3.0,
            cfg_scale_caption: 3.0,
            cfg_scale_speaker: 5.0,
            cfg_min_t: 0.5,
            cfg_max_t: 1.0,
        }
    }
}

pub struct Runtime {
    dtype: DType,
    config: RuntimeConfig,
    model_config: ModelConfig,
    device: Device,
    tokenizer: Tokenizer,
    model: TextToLatentRFDiT,
    codec: DACVAECodec,
}

impl Runtime {
    pub fn new<P: AsRef<Path>>(
        config: RuntimeConfig,
        model_config: ModelConfig,
        model_paths: &[P],
        tokenizer_path: P,
        tokenizer_config_path: P,
        codec_config: CodecConfig,
        codec_paths: P,
    ) -> Result<Self> {
        let device = Device::new_cuda(0)?;
        candle::cuda::set_gemm_reduced_precision_f32(true);
        candle::cuda::set_gemm_reduced_precision_f16(true);
        candle::cuda::set_gemm_reduced_precision_bf16(true);
        stats::init(&device);

        let dtype = dtype_from_str(&config.dtype)?;

        let model = {
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(model_paths, dtype, &device)? };
            TextToLatentRFDiT::new(model_config.clone(), vb)?
        };

        let tokenizer = Tokenizer::new(tokenizer_path, tokenizer_config_path, &device)?;

        let codec = {
            let vb =
                { VarBuilder::from_pth_with_state(codec_paths, dtype, "state_dict", &device)? };
            DACVAECodec::new(&codec_config, vb)?
        };

        Ok(Self {
            dtype,
            config,
            model_config,
            device,
            tokenizer,
            model,
            codec,
        })
    }

    pub fn new_irodori_tts_v4_1_small(config: RuntimeConfig) -> Result<Self> {
        let attn_dtype = dtype_from_str(&config.attn_dtype)?;
        let model_config = ModelConfig::new_v4_1_small(attn_dtype);
        let (model_path, tokenizer_path, tokenizer_config_path) = {
            let repo: crate::hub::Repo<hf_hub::RepoTypeModel> =
                Api::new()?.model(r"Aratako/Irodori-TTS-v4.1-Small");
            (
                repo.get("model.safetensors")?,
                repo.get(r"/tokenizer/tokenizer.json")?,
                repo.get(r"/tokenizer/tokenizer_config.json")?,
            )
        };
        let codec_config = CodecConfig::new_semantic_dacvae_japanese_32dim();
        let codec_path = {
            let repo: crate::hub::Repo<hf_hub::RepoTypeModel> =
                Api::new()?.model(r"Aratako/Semantic-DACVAE-Japanese-32dim");
            repo.get("weights.pth")?
        };

        Self::new(
            config,
            model_config,
            &[&model_path],
            &tokenizer_path,
            &tokenizer_config_path,
            codec_config,
            &codec_path,
        )
    }

    pub fn synthesize(&self, request: &SamplingRequest) -> Result<Vec<f32>> {
        stats::start("synthesize");
        let (text_ids, caption_ids) = self.tokenize(request)?;
        let ref_latent = self.load_latent(request)?;
        let (text_state, speaker_state, caption_state) =
            self.encode_conditions(&text_ids, &ref_latent, &caption_ids)?;
        let (latent_steps, sequence_length) =
            self.predict_duration(request, &text_state, &speaker_state, &caption_state)?;

        let z_patched = rf::sample_euler_rf_cfg(
            &self.model,
            &text_state,
            &speaker_state,
            &caption_state,
            sequence_length,
            request.num_steps,
            request.cfg_scale_text,
            request.cfg_scale_speaker,
            request.cfg_scale_caption,
            request.cfg_min_t,
            request.cfg_max_t,
        )?;

        let audio = self.decode_latent(&z_patched, latent_steps)?;
        let audio = audio.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        stats::stop();
        stats::dump();

        Ok(audio)
    }

    fn tokenize(&self, request: &SamplingRequest) -> Result<(Tensor, Tensor)> {
        stats::scope!("tokenize");
        let text_ids = self
            .tokenizer
            .encode(&request.text, self.config.max_text_len)?;
        let caption_ids = self
            .tokenizer
            .encode(&request.caption, self.config.max_caption_len)?;
        Ok((text_ids, caption_ids))
    }

    fn load_latent(&self, request: &SamplingRequest) -> Result<Tensor> {
        stats::scope!("load_latent");
        if request.ref_wavs.is_empty() {
            let ref_len = self.model_config.speaker_patch_size.max(1);
            let dim = self.model_config.latent_dim * self.model_config.latent_patch_size;
            let ref_latent = Tensor::zeros((1, ref_len, dim), self.dtype, &self.device)?;
            return Ok(ref_latent);
        }

        let mut latent_pieces = vec![];
        for wav_path in &request.ref_wavs {
            let wav = self.load_audio(wav_path)?;
            let piece = self.codec.encode(&wav)?;
            latent_pieces.push(piece);
        }

        let mut ref_latent = Tensor::cat(&latent_pieces, 1)?;
        if self.model_config.latent_patch_size > 1 {
            let patch_size: usize = self.model_config.latent_patch_size;
            let (batch, seq_len, dim) = ref_latent.dims3()?;
            let usable = (seq_len / patch_size) * patch_size;
            ref_latent = ref_latent.narrow(1, 0, usable)?.reshape((
                batch,
                usable / patch_size,
                dim * patch_size,
            ))?;
        }
        Ok(ref_latent)
    }

    fn encode_conditions(
        &self,
        text_ids: &Tensor,
        ref_latent: &Tensor,
        caption_ids: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        self.model
            .encode_conditions(text_ids, ref_latent, caption_ids)
            .map_err(anyhow::Error::msg)
    }

    fn predict_duration(
        &self,
        request: &SamplingRequest,
        text_state: &Tensor,
        speaker_state: &Tensor,
        caption_state: &Tensor,
    ) -> Result<(usize, usize)> {
        stats::scope!("predict_duration");
        let sample_rate = self.codec.sample_rate();
        let hop_length = self.codec.hop_length();
        let min_second = request.min_second;
        let max_second = request.max_second;
        let latent_patch_size = self.model_config.latent_patch_size;
        let pred_log_frames =
            self.model
                .predict_duration_log_frames(text_state, speaker_state, caption_state)?;
        let pred_frames: f32 = (pred_log_frames.exp()? - 1.0)?
            .mean(D::Minus1)?
            .to_scalar()?;
        let min_frames =
            ((min_second * sample_rate as f32 / hop_length as f32).ceil() as i32).max(1);
        let max_frames =
            ((max_second * sample_rate as f32 / hop_length as f32).floor() as i32).max(1);
        let latent_steps = (pred_frames.round() as i32).clamp(min_frames, max_frames) as usize;
        let patched_steps = latent_steps / latent_patch_size;
        Ok((latent_steps, patched_steps))
    }

    fn decode_latent(&self, z_patched: &Tensor, latent_steps: usize) -> Result<Tensor> {
        stats::scope!("decode_latent");
        let z = {
            let patch_size = self.model_config.latent_patch_size;
            let latent_dim = self.model_config.latent_dim;
            if patch_size == 1 {
                z_patched.clone()
            } else {
                let (batch, len, _) = z_patched.dims3()?;
                z_patched.reshape((batch, len * patch_size, latent_dim))?
            }
        };
        let z = z.narrow(1, 0, latent_steps)?;
        self.codec.decode(&z).map_err(anyhow::Error::msg)
    }

    fn load_audio<P: AsRef<Path>>(&self, path: P) -> Result<Tensor> {
        let mut reader = hound::WavReader::open(path)?;

        let ch = reader.spec().channels as usize;
        let sr = reader.spec().sample_rate as usize;
        let format = reader.spec().sample_format;
        let len = reader.len() as usize / ch;
        let mut wav = vec![0.0; len];
        match format {
            SampleFormat::Float => {
                for (i, sample) in reader.samples::<i16>().enumerate() {
                    wav[i / ch] += sample? as f32 / i16::MAX as f32;
                }
            }
            SampleFormat::Int => {
                for (i, sample) in reader.samples::<i16>().enumerate() {
                    wav[i / ch] += sample? as f32 / i16::MAX as f32;
                }
            }
        }

        let mut peak = 1e-5f32;
        for frame in &wav {
            if peak < frame.abs() {
                peak = frame.abs();
            }
        }
        let inv_peak = 0.95 / peak;
        for frame in &mut wav {
            *frame *= inv_peak;
        }

        if sr != self.codec.sample_rate() {
            let mut resampler = rubato::Fft::<f32>::new(
                sr,
                self.codec.sample_rate(),
                1024,
                1,
                rubato::FixedSync::Both,
            )?;
            let input = InterleavedSlice::new(&wav, 1, wav.len())?;
            let output = resampler.process_all(&input, wav.len(), None)?;
            wav = output.take_data();
        }

        Ok(Tensor::from_vec(wav, (1, 1, len), &self.device)?)
    }
}
