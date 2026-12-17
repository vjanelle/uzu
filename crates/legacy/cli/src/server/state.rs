use std::sync::Arc;

use tokio::sync::{Mutex, OnceCell};
use uzu::session::chat::{ChatInstance, ChatSession, ChatSessionError};

pub struct ServerState {
    pub model_name: String,
}

// ChatInstance shares the weights. Each slot creates its own contexts on first use.
// A search request can occupy a slot without allocating either context.
pub(super) struct ChatSlot {
    instance: ChatInstance,
    measure_energy: bool,
    chat: OnceCell<ChatSession>,
    pub review: Arc<Mutex<OnceCell<ChatSession>>>,
}

impl ChatSlot {
    pub fn new(
        instance: ChatInstance,
        measure_energy: bool,
    ) -> Self {
        Self {
            instance,
            measure_energy,
            chat: OnceCell::new(),
            review: Arc::default(),
        }
    }

    pub async fn session(&self) -> Result<&ChatSession, ChatSessionError> {
        self.chat.get_or_try_init(|| ChatSession::with_instance_and_energy(&self.instance, self.measure_energy)).await
    }
}

// Rocket observes a disconnected client on a socket write. Send JSON whitespace
// or SSE comments while the request waits for a slot or for inference.
pub(super) fn response_bytes(
    receiver: tokio::sync::mpsc::UnboundedReceiver<Vec<u8>>,
    sse: bool,
) -> impl futures_util::Stream<Item = Vec<u8>> {
    let keepalive = tokio::time::interval(std::time::Duration::from_secs(3));
    futures_util::stream::unfold((receiver, keepalive), move |(mut receiver, mut keepalive)| async move {
        let bytes = tokio::select! {
            biased;
            chunk = receiver.recv() => chunk?,
            _ = keepalive.tick() => if sse { b": keepalive\n\n".to_vec() } else { b"\n".to_vec() },
        };
        Some((bytes, (receiver, keepalive)))
    })
}
