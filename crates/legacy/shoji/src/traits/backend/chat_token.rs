use std::{path::Path, pin::Pin, sync::Arc};

use tokenizers::Tokenizer;

use crate::{
    traits::backend::{Error, Instance as InstanceTrait},
    types::{
        basic::{SamplingParameters, ToolNamespace},
        session::chat::{ChatConfig, ChatReplyConfig},
    },
};

pub enum TokenStreamOutput {
    LimitReached, // This should be just end of stream
    Token(u64),
}

#[derive(Debug, Clone, Default)]
pub struct TokenStreamMetrics {
    pub num_prefill_forward_passes: usize,
    pub num_decode_forward_passes: usize,
    pub num_tokens_prefilled: usize,
    pub num_tokens_proposed: usize,
    pub num_tokens_accepted: usize,
    pub num_tokens_returned: usize,
}

/// Keep shared tool and instruction frames aligned with checkpoint blocks.
pub const PREFILL_BLOCK: usize = 512;

pub struct StreamConfig {
    pub priority: bool,
    /// Ends of the tool and instruction frames in the remaining text. Zero means absent.
    pub prefill_boundaries: [usize; 2],
    pub reply: ChatReplyConfig,
    /// Generated marker after which grammar constraints apply; absent means immediate enforcement.
    pub grammar_trigger: Option<String>,
    /// Active declarations for Qwen4 XML calls, including any cached prompt prefix.
    pub qwen4_tools: Vec<ToolNamespace>,
}

pub struct StreamImage {
    pub bytes: Vec<u8>,
}

#[derive(Default)]
pub struct StreamInput {
    pub tokens: Vec<u64>,
    pub images: Vec<StreamImage>,
}
pub type StreamOutput = TokenStreamOutput;
pub type StreamMetrics = Option<TokenStreamMetrics>;

pub trait Backend: Send + Sync {
    fn instance<'a>(
        &'a self,
        reference: String,
        config: ChatConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn Instance>, Error>> + Send + 'a>>;
}

pub trait Instance:
    InstanceTrait<
        StreamConfig = StreamConfig,
        StreamInput = StreamInput,
        StreamOutput = StreamOutput,
        StreamMetrics = StreamMetrics,
    >
{
    /// Stable identity of the active snapshot layout. Unsupported backends opt out.
    fn snapshot_layout(&self) -> Option<Vec<u8>> {
        None
    }

    fn with_lora(
        &self,
        path: &Path,
    ) -> Result<Box<dyn Instance>, Error> {
        Err(format!("This backend does not support the LoRA adapter at {}", path.display()).into())
    }

    fn with_qwen4_loop(
        &self,
        path: &Path,
        _fixed_passes: Option<usize>,
    ) -> Result<Box<dyn Instance>, Error> {
        Err(format!("This backend does not support the Qwen4 loop adapter at {}", path.display()).into())
    }

    fn adapter_digest(&self) -> Option<[u8; 32]> {
        self.lora_digest()
    }

    fn lora_digest(&self) -> Option<[u8; 32]> {
        None
    }

    fn with_config(
        &self,
        config: ChatConfig,
    ) -> Box<dyn Instance>;

    fn with_image_pad_token_id(
        &self,
        image_pad_token_id: u64,
    ) -> Result<Box<dyn Instance>, Error> {
        Err(format!("Backend does not support image pad token {image_pad_token_id}").into())
    }

    fn tokenizer(&self) -> Arc<Tokenizer>;

    fn max_context_length(&self) -> Option<usize>;

    fn stop_token_ids(&self) -> Option<Box<[u64]>>;

    fn sampling_defaults(&self) -> SamplingParameters;
}
