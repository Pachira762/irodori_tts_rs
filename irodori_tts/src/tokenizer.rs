use std::{fs, path::Path};

use anyhow::Error;
use candle::Tensor;

pub struct Tokenizer {
    device: candle::Device,
    tokenizer: tokenizers::Tokenizer,
    bos_id: Option<u32>,
}

impl Tokenizer {
    pub fn new<P: AsRef<Path>>(
        path: P,
        config_path: P,
        device: &candle::Device,
    ) -> anyhow::Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(path).map_err(Error::msg)?;

        let config = fs::read_to_string(config_path)?;
        let config: Option<serde_json::Value> = serde_json::from_str(&config)?;

        let bos_id = if let Some(config) = &config {
            config["bos_token"]
                .as_str()
                .and_then(|token| tokenizer.token_to_id(token))
        } else {
            None
        };

        Ok(Self {
            device: device.clone(),
            tokenizer,
            bos_id,
        })
    }

    pub fn encode(&self, text: &str, max_length: usize) -> anyhow::Result<Tensor> {
        let encoded = self.tokenizer.encode(text, false).map_err(Error::msg)?;

        let mut ids: Vec<_> = if let Some(bos_id) = self.bos_id {
            [bos_id].iter().chain(encoded.get_ids()).cloned().collect()
        } else {
            encoded.get_ids().to_vec()
        };

        if ids.len() > max_length {
            ids.truncate(max_length);
        }

        Tensor::from_slice(&ids, (1, ids.len()), &self.device).map_err(anyhow::Error::msg)
    }
}
