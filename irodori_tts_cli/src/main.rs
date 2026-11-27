use std::path::Path;

use anyhow::Result;
use clap::Parser;

use irodori_tts::{Runtime, RuntimeConfig, SamplingRequest};

#[derive(Parser, Debug)]
#[command(about = "Irodori-TTS CLI")]
struct Args {
    #[arg(long)]
    text: String,

    /// 参照音声ファイル(複数指定可)
    #[arg(long, num_args = 1..)]
    ref_wavs: Vec<String>,

    /// キャプション
    #[arg(long, default_value = "")]
    caption: String,

    /// 出力WAVファイルのパス
    #[arg(long, default_value = "outputs\\output.wav")]
    output_wav: String,
}

fn main() -> Result<()> {
    let Args {
        text,
        ref_wavs,
        caption,
        output_wav,
    } = Args::parse();

    if text.is_empty() {
        return Ok(());
    }

    let config = RuntimeConfig {
        dtype: "bf16".to_string(),
        ..Default::default()
    };
    let runtime = Runtime::new_irodori_tts_v4_1_small(config)?;

    let request = SamplingRequest {
        text,
        caption,
        ref_wavs,
        ..Default::default()
    };
    let wav = runtime.synthesize(&request)?;
    save_wave(&wav, &output_wav)?;
    println!("saved to: {}", output_wav);
    Ok(())
}

#[allow(unused)]
pub fn save_wave<P: AsRef<Path>>(wav: &[f32], filename: P) -> anyhow::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };

    let mut writer = hound::WavWriter::create(filename, spec).unwrap();
    for &sample in wav {
        writer.write_sample(sample).unwrap();
    }

    Ok(())
}
