use std::sync::{Arc, Mutex as StdMutex};

use tokio::sync::{Mutex, OnceCell};
use uzu::{
    session::chat::{ChatInstance, ChatSession, ChatSessionError},
    types::session::chat::ChatMessage,
};

use super::{
    chat_completions::{extends_history, prepare_input},
    dashboard::CacheStatus,
    pool::{Admission, Lease},
};

pub struct ServerState {
    pub model_name: String,
}

// ChatInstance shares the weights. Each slot creates its own contexts on first use.
pub(super) struct ChatSlot {
    instance: ChatInstance,
    measure_energy: bool,
    chat: OnceCell<ChatSession>,
    session_id: StdMutex<Option<String>>,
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
            session_id: StdMutex::default(),
            review: Arc::default(),
        }
    }

    pub fn prepare_for_cache(&self) -> Option<usize> {
        // The permission model resets on every call. Do not retain its prompt or
        // allocate a separate idle review cache for every conversation.
        self.review.try_lock().ok()?.take();
        let Some(chat) = self.chat.get() else {
            return Some(0);
        };
        if chat.try_with_messages(|history| history.is_empty())? {
            return Some(0);
        }
        chat.try_cache_bytes()
    }

    pub async fn session(&self) -> Result<&ChatSession, ChatSessionError> {
        self.chat.get_or_try_init(|| ChatSession::with_instance_and_energy(&self.instance, self.measure_energy)).await
    }

    pub async fn prepare_chat(
        &self,
        messages: Vec<ChatMessage>,
        session_id: Option<&str>,
        prefix_cache: bool,
    ) -> Result<(&ChatSession, Vec<ChatMessage>), ChatSessionError> {
        let fresh = self.chat.get().is_none();
        let session = self.session().await?;
        // Recheck identity and history before restoring omitted reasoning.
        // A new slot already has empty model state.
        let same_session = self.session_id.lock().unwrap().as_deref() == session_id;
        let input = if fresh {
            messages
        } else {
            prepare_input(session, messages, prefix_cache && same_session).await?
        };
        if !same_session {
            *self.session_id.lock().unwrap() = session_id.map(str::to_owned);
        }
        Ok((session, input))
    }
}

impl Admission<ChatSlot> {
    pub fn chat(
        self,
        messages: &[ChatMessage],
        session_id: Option<&str>,
        prefix_cache: bool,
    ) -> (Lease<ChatSlot>, CacheStatus) {
        if !prefix_cache {
            return (self.any(), CacheStatus::Disabled);
        }
        // A session ID is a routing hint. Multiple branches can share one ID.
        // Only a complete prefix may consume an existing conversation.
        let mut status = CacheStatus::NoIdleMatch;
        let slot = self.lease(|slot| {
            if slot.session_id.lock().unwrap().as_deref() != session_id {
                return None;
            }
            slot.chat.get()?.try_with_messages(|history| {
                if extends_history(messages, history) {
                    status = CacheStatus::Matched;
                    Some(history.len())
                } else {
                    if !history.is_empty() && session_id.is_some() && status != CacheStatus::Matched {
                        status = CacheStatus::HistoryChanged;
                    }
                    None
                }
            })?
        });
        (slot, status)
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
