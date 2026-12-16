use uzu_engine_macros::uzu_config;

use crate::{config::decoder::DecoderConfig, engine::language_model::GenerationConfig};

#[uzu_config(super::ModelConfig)]
pub struct DecisionModelConfig {
    pub decoder_config: DecoderConfig,
    pub generation_config: GenerationConfig,
    pub decision: DecisionConfig,
}

#[uzu_config]
pub struct DecisionConfig {
    pub codes: Box<[String]>,
    pub temperature: f32,
    /// Number of consecutive readout rows per answer, including alternative spellings.
    #[serde(default)]
    pub rows_per_code: Option<Box<[usize]>>,
}

impl DecisionConfig {
    pub fn readout_rows(&self) -> usize {
        self.rows_per_code.as_ref().map_or(self.codes.len(), |widths| widths.iter().sum())
    }

    pub fn pool_logits(
        &self,
        logits: &mut [f32],
    ) {
        if let Some(widths) = &self.rows_per_code {
            let mut offset = 0;
            for (i, &width) in widths.iter().enumerate() {
                let group = &logits[offset..offset + width];
                logits[i] = if group.iter().all(|x| x.is_finite()) {
                    group.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                } else {
                    f32::NAN
                };
                offset += width;
            }
        }
    }
}
