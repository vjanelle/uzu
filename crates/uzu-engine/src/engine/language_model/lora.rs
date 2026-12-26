use std::{
    collections::BTreeMap,
    fmt, fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use half::bf16;
use serde::{
    Deserialize, Deserializer,
    de::{DeserializeSeed, Error, MapAccess, Visitor},
};
use serde_json::{Value, json};
use thiserror::Error;

use super::LanguageModel;
use crate::{
    backends::common::Backend,
    config::{
        decoder::DecoderConfig, mlp::AnyMLPConfig, residual::AnyResidualConfig, token_mixer::AnyTokenMixerConfig,
    },
    encodable_block::mixer::attention::LoRALayer,
};

const TARGETS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
const MODULES: [(&str, usize, usize); 4] =
    [("q_proj", 2048, 8192), ("k_proj", 2048, 512), ("v_proj", 2048, 512), ("o_proj", 4096, 2048)];
type LayerWeights = [[Vec<bf16>; 2]; 4];

/// Immutable corrections for the ten sparse attention layers of Qwen4-35B-A3B.
pub struct LoRA<B: Backend> {
    pub(super) owner: std::sync::Weak<tokenizers::Tokenizer>,
    layers: Vec<Arc<LoRALayer<B>>>,
    digest: [u8; 32],
}

impl<B: Backend> LoRA<B> {
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    pub(crate) fn layer(
        &self,
        index: usize,
    ) -> Option<&Arc<LoRALayer<B>>> {
        TARGETS.binary_search(&index).ok().map(|i| &self.layers[i])
    }
}

#[derive(Debug, Error)]
#[error("{}: {reason}", path.display())]
pub struct LoRALoadError {
    path: PathBuf,
    reason: String,
}

pub(super) fn check_model(decoder: &DecoderConfig) -> Result<(), String> {
    let config = &decoder.transformer_config;
    if decoder.vocab_size != 248320
        || config.model_dim != 2048
        || config.hidden_dim != 512
        || config.layer_configs.len() != 40
        || config.layer_order.is_some()
        || !matches!(&config.residual_config,AnyResidualConfig::GatedResidualConfig(g) if g.stream_count==4 && g.low_rank_dim==256)
    {
        return Err("Expected the Qwen4-35B-A3B-M decoder configuration".into());
    }
    for (i, layer) in config.layer_configs.iter().enumerate() {
        if !matches!(&layer.mlp.body_config, AnyMLPConfig::MixtureOfExpertsConfig(m)
            if m.num_routed_total_experts == 256 && m.num_routed_active_experts == 8 && m.expert_hidden_dim == 512)
        {
            return Err(format!("Incompatible MoE configuration in layer {i}"));
        }
        let valid = match &layer.mixer.body_config {
            AnyTokenMixerConfig::SparseAttentionConfig(sparse) if TARGETS.contains(&i) => {
                let a = &sparse.attention_config;
                (a.num_heads, a.num_groups, a.head_dim) == (16, 2, 256)
                    && a.has_gate
                    && !a.is_kv_sharing
                    && a.stacked_projection_config.is_none()
                    && layer.kv_source_layer_index.is_none()
                    && layer.mixer.common.pre_norm_config.is_none()
                    && layer.mixer.common.conv_config.is_none()
                    && (sparse.indexer_config.num_heads, sparse.indexer_config.head_dim) == (4, 128)
            },
            AnyTokenMixerConfig::DeltaNetConfig(_) => !TARGETS.contains(&i),
            _ => false,
        };
        if !valid {
            return Err(format!("Incompatible mixer configuration in layer {i}"));
        }
    }
    Ok(())
}

impl<B: Backend> LanguageModel<B> {
    pub fn load_lora(
        &self,
        path: &Path,
    ) -> Result<Arc<LoRA<B>>, LoRALoadError> {
        let config_path = path.join("adapter_config.json");
        let weights_path = path.join("adapter_model.safetensors");
        let config_error = |reason| LoRALoadError {
            path: config_path.clone(),
            reason,
        };
        let weights_error = |reason| LoRALoadError {
            path: weights_path.clone(),
            reason,
        };
        if !cfg!(all(backend = "metal", target_os = "macos", target_arch = "aarch64")) || B::NAME != "metal" {
            return Err(config_error("Qwen4 LoRA requires Metal on Apple silicon".into()));
        }
        self.lora_compatibility.clone().map_err(config_error)?;
        let config = read_file(&config_path, 64 * 1024).map_err(config_error)?;
        validate_config(&config).map_err(config_error)?;
        let weights = read_file(&weights_path, 28 * 1024 * 1024).map_err(weights_error)?;
        let tensors = read_tensors(&weights).map_err(weights_error)?;
        let mut hash = blake3::Hasher::new();
        hash.update(&(config.len() as u64).to_le_bytes());
        hash.update(&config);
        hash.update(&weights);
        let layers = tensors
            .iter()
            .enumerate()
            .map(|(i, w)| {
                LoRALayer::<B>::new(&self.engine.context, w.each_ref().map(|pair| pair.each_ref().map(Vec::as_slice)))
                    .map(Arc::new)
                    .map_err(|e| weights_error(format!("Layer {}: {e}", TARGETS[i])))
            })
            .collect::<Result<_, _>>()?;
        Ok(Arc::new(LoRA {
            owner: Arc::downgrade(&self.tokenizer),
            layers,
            digest: *hash.finalize().as_bytes(),
        }))
    }
}

fn read_file(
    path: &Path,
    limit: u64,
) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    fs::File::open(path).and_then(|f| f.take(limit + 1).read_to_end(&mut bytes)).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err(format!("File exceeds {limit} bytes"));
    }
    Ok(bytes)
}

// Reject repeated tensor names and configuration keys. Value alone keeps the last occurrence.
fn object(
    bytes: &[u8],
    header: bool,
) -> Result<serde_json::Map<String, Value>, String> {
    struct Unique {
        header: bool,
    }
    impl<'de> DeserializeSeed<'de> for Unique {
        type Value = serde_json::Map<String, Value>;
        fn deserialize<D: Deserializer<'de>>(
            self,
            parser: D,
        ) -> Result<Self::Value, D::Error> {
            parser.deserialize_map(self)
        }
    }
    impl<'de> Visitor<'de> for Unique {
        type Value = serde_json::Map<String, Value>;
        fn expecting(
            &self,
            f: &mut fmt::Formatter<'_>,
        ) -> fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut result = serde_json::Map::new();
            while let Some(name) = map.next_key::<String>()? {
                let value = if self.header {
                    // Every header entry is an object. Check keys before Value can discard duplicates.
                    let fields = map
                        .next_value_seed(Unique {
                            header: false,
                        })
                        .map_err(|e| A::Error::custom(format!("{name}: {e}")))?;
                    Value::Object(fields)
                } else {
                    map.next_value()?
                };
                if result.insert(name.clone(), value).is_some() {
                    return Err(A::Error::custom(format!("Duplicate key {name}")));
                }
            }
            Ok(result)
        }
    }
    let mut parser = serde_json::Deserializer::from_slice(bytes);
    let values = parser
        .deserialize_map(Unique {
            header,
        })
        .map_err(|e| e.to_string())?;
    parser.end().map_err(|e| e.to_string())?;
    Ok(values)
}

fn validate_config(bytes: &[u8]) -> Result<(), String> {
    let mut fields = object(bytes, false)?;
    for (name, expected) in [
        ("base_model_name_or_path", json!("Qwen/Qwen4-35B-A3B")),
        ("peft_type", json!("LORA")),
        ("task_type", json!("CAUSAL_LM")),
        ("r", json!(32)),
        ("lora_alpha", json!(64)),
        ("bias", json!("none")),
    ] {
        if fields.remove(name).as_ref() != Some(&expected) {
            return Err(format!("Expected {name} = {expected}"));
        }
    }
    if !matches!(fields.remove("target_modules"), Some(Value::Array(a)) if a.len()==4 && MODULES.iter().all(|(name,_,_)|a.iter().any(|v|v==name)))
    {
        return Err("Expected q_proj, k_proj, v_proj and o_proj in target_modules".into());
    }
    for (key, v) in fields {
        let supported = match key.as_str() {
            "fan_in_fan_out" | "use_dora" | "use_qalora" | "use_rslora" | "lora_bias" | "ensure_weight_tying" => {
                v == false
            },
            "inference_mode" | "init_lora_weights" => v == true,
            "rank_pattern" | "alpha_pattern" | "loftq_config" => v == json!({}),
            "lora_dropout" => v.as_f64() == Some(0.0),
            "peft_version" => v.is_string(),
            "qalora_group_size" => v == 16,
            "megatron_core" => v == "megatron.core",
            "alora_invocation_tokens"
            | "arrow_config"
            | "astra_config"
            | "auto_mapping"
            | "corda_config"
            | "eva_config"
            | "exclude_modules"
            | "kasa_config"
            | "layer_replication"
            | "layers_pattern"
            | "layers_to_transform"
            | "lora_ga_config"
            | "megatron_config"
            | "modules_to_save"
            | "monteclora_config"
            | "revision"
            | "target_parameters"
            | "trainable_token_indices"
            | "use_bdlora"
            | "velora_config" => v.is_null(),
            _ => false,
        };
        if !supported {
            return Err(format!("Unsupported value for {key}"));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    shape: [usize; 2],
    dtype: String,
    data_offsets: [usize; 2],
}

// Metal uses BF16. Fold alpha/rank (64/32) into B before upload.
fn bf16_weights(
    weights: impl Iterator<Item = f32>,
    side: &str,
) -> Vec<bf16> {
    let scale = if side == "B" {
        2.0
    } else {
        1.0
    };
    weights.map(|weight| bf16::from_f32(weight * scale)).collect()
}

fn read_tensors(bytes: &[u8]) -> Result<Vec<LayerWeights>, String> {
    let (size, contents) = bytes.split_first_chunk::<8>().ok_or("Missing safetensors header")?;
    let length = usize::try_from(u64::from_le_bytes(*size)).map_err(|_| "Invalid header length")?;
    let (header, data) = contents.split_at_checked(length).ok_or("Invalid header length")?;
    let mut tensors = object(header, true)?;
    if let Some(meta) = tensors.remove("__metadata__") {
        serde_json::from_value::<BTreeMap<String, String>>(meta).map_err(|e| format!("Invalid __metadata__: {e}"))?;
    }
    let mut spans = Vec::new();
    let mut layers = Vec::new();
    for i in TARGETS {
        let mut layer = LayerWeights::default();
        for ((module, input, output), pair) in MODULES.into_iter().zip(&mut layer) {
            for ((side, shape), values) in [("A", [32, input]), ("B", [output, 32])].into_iter().zip(pair) {
                let name =
                    format!("base_model.model.model.language_model.layers.{i}.self_attn.{module}.lora_{side}.weight");
                let value = tensors.remove(&name).ok_or_else(|| format!("Missing tensor {name}"))?;
                let tensor: Tensor = serde_json::from_value(value).map_err(|e| format!("{name}: {e}"))?;
                if tensor.dtype != "F32" || tensor.shape != shape {
                    return Err(format!("Expected {name} to be F32 with shape {shape:?}"));
                }
                let [start, end] = tensor.data_offsets;
                let slice = data
                    .get(start..end)
                    .filter(|s| s.len() == shape[0] * shape[1] * 4)
                    .ok_or_else(|| format!("Invalid data_offsets for {name}"))?;
                let weights = slice.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes));
                *values = bf16_weights(weights, side);
                if !values.iter().all(|x| x.is_finite()) {
                    return Err(format!("Nonfinite BF16 weight in {name}"));
                }
                spans.push((start, end, name));
            }
        }
        layers.push(layer);
    }
    if let Some(name) = tensors.keys().next() {
        return Err(format!("Unexpected tensor {name}"));
    }
    spans.sort_unstable();
    let mut offset = 0;
    for (start, end, name) in spans {
        if start != offset {
            return Err(format!("Overlapping or missing data before {name}"));
        }
        offset = end;
    }
    if offset != data.len() {
        return Err("Unexpected trailing data".into());
    }
    Ok(layers)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/lora_test.rs"]
mod lora_test;
