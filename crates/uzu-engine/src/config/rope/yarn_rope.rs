use uzu_engine_macros::uzu_config;

#[uzu_config(super::RoPEConfig)]
pub struct YARNRoPEConfig {
    pub scaling_factor: f32,
    pub original_context_length: u32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub truncate: bool,
    /// Override the default YaRN multiplier when the checkpoint normalizes it.
    #[serde(default)]
    pub attention_factor: Option<f32>,
}
