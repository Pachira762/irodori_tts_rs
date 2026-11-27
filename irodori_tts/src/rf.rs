use candle::Tensor;

use crate::{model::TextToLatentRFDiT, stats};

const N_CFG: usize = 4;

#[allow(clippy::too_many_arguments)]
pub fn sample_euler_rf_cfg(
    model: &TextToLatentRFDiT,
    text_state: &Tensor,
    speaker_state: &Tensor,
    caption_state: &Tensor,
    sequence_length: usize,
    num_steps: usize,
    cfg_scale_text: f32,
    cfg_scale_speaker: f32,
    cfg_scale_caption: f32,
    cfg_min_t: f32,
    cfg_max_t: f32,
) -> candle::Result<Tensor> {
    stats::scope!("rf");
    let device = text_state.device();
    let dtype = text_state.dtype();

    let latent_dim = model.config().patched_latent_dim;
    let mut x_t =
        Tensor::randn(0.0f32, 1.0, (1, sequence_length, latent_dim), device)?.to_dtype(dtype)?;

    let t_schedule: Vec<_> = (0..num_steps + 1)
        .map(|i| {
            let u = i as f32 / (num_steps as f32);
            0.999 * (1.0 - u)
        })
        .collect();

    let cfg_scales = [
        cfg_scale_text as f64,
        cfg_scale_speaker as _,
        cfg_scale_caption as _,
    ];

    let context_kv = model.build_context_kv(text_state, speaker_state, caption_state)?;

    for i in 0..num_steps {
        let t = t_schedule[i];
        let tt = Tensor::from_slice(&[t], 1, device)?;
        let t_next = t_schedule[i + 1];
        let use_cfg = cfg_min_t <= t && t <= cfg_max_t;

        let v = if use_cfg {
            let v_out = model.forward_with_context_kv(
                &x_t.expand((N_CFG, sequence_length, latent_dim))?,
                &tt.expand(N_CFG)?,
                &context_kv,
            )?;
            let chunks = v_out.chunk(N_CFG, 0)?;
            let mut v = chunks[0].clone();
            for (&scale, chunk) in cfg_scales.iter().zip(&chunks[1..]) {
                v = (v + (scale * (&chunks[0] - chunk)?)?)?;
            }
            v
        } else {
            model.forward_with_context_kv(&x_t, &tt, &context_kv)?
        };

        x_t = (x_t + ((t_next - t) as f64 * v)?)?;
    }

    Ok(x_t)
}
