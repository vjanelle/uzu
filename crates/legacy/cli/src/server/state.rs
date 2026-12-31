use std::sync::{Arc, Mutex as StdMutex};

use tokio::sync::{Mutex, OnceCell};
use uzu::{
    session::chat::{ChatInstance, ChatSession, ChatSessionError},
    types::{
        basic::ToolCall,
        session::chat::{ChatContentBlock, ChatMessage, ChatReplyFinishReason},
    },
};

#[cfg(any(target_os = "macos", target_os = "linux"))]
use super::disk_cache::worker::DiskCache;
use super::{
    ReasoningHistory,
    chat_completions::{extends_history, prepare_input},
    dashboard::{Api, CacheStatus},
    disk_cache::identity::{Candidates, History, HistoryKey, Routing},
    pool::{Admission, Lease},
};

pub(super) struct Adapter {
    pub id: &'static str,
    pub instance: ChatInstance,
    pub digest: [u8; 32],
}

pub struct ServerState {
    pub model_name: String,
    pub(super) adapters: Vec<Arc<Adapter>>,
}

impl ServerState {
    pub(super) fn resolve(
        &self,
        model: &str,
    ) -> Result<Option<Arc<Adapter>>, String> {
        if self.adapters.is_empty() || model == self.model_name {
            return Ok(None);
        }
        self.adapters
            .iter()
            .find(|adapter| adapter.id == model)
            .cloned()
            .map(Some)
            .ok_or_else(|| "Unknown model ID. Select a model from /v1/models.".into())
    }
}

// Keep existing base entries valid. Both conversation and instruction keys
// already identify the API. Add the adapter even when disk caching is off.
pub(super) fn adapter_namespace(
    base: [u8; 32],
    digest: Option<[u8; 32]>,
) -> [u8; 32] {
    digest.map_or(base, |digest| *blake3::keyed_hash(&base, &digest).as_bytes())
}

struct Route {
    namespace: [u8; 32],
    history: History,
    // None from preparation until a successful response completes.
    ready: Option<HistoryKey>,
    disk_candidate: Option<[u8; 32]>,
    restored_prefix: Option<usize>,
}

// ChatInstance shares the weights. Each slot creates its own contexts on first use.
pub(super) struct ChatSlot {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    disk: Option<DiskCache>,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pending: Option<super::disk_cache::Pending>,
    instance: ChatInstance,
    pub(super) preserve_thinking: ReasoningHistory,
    digest: Option<[u8; 32]>,
    measure_energy: bool,
    chat: OnceCell<ChatSession>,
    session_id: StdMutex<Option<String>>,
    route: StdMutex<Option<Route>>,
    pub review: Arc<Mutex<OnceCell<ChatSession>>>,
}

impl ChatSlot {
    pub fn new(
        instance: ChatInstance,
        measure_energy: bool,
    ) -> Self {
        Self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            disk: None,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            pending: None,
            digest: instance.adapter_digest(),
            preserve_thinking: ReasoningHistory::On,
            instance,
            measure_energy,
            chat: OnceCell::new(),
            session_id: StdMutex::default(),
            route: StdMutex::default(),
            review: Arc::default(),
        }
    }

    pub fn with_reasoning_history(
        mut self,
        policy: ReasoningHistory,
    ) -> Self {
        self.preserve_thinking = policy;
        self
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn with_disk(
        mut self,
        disk: DiskCache,
    ) -> Self {
        self.disk = Some(disk);
        self
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn track_eviction(&mut self) {
        if let Some(disk) = &self.disk
            && let Some(key) = self.route.get_mut().unwrap().as_ref().and_then(|r| r.ready)
        {
            self.pending = Some(disk.track(key));
        }
    }

    pub fn digest(&self) -> Option<[u8; 32]> {
        self.digest
    }

    // The pool calls this only on a miss, before the first session exists.
    pub fn bind(
        &mut self,
        adapter: Option<&Adapter>,
    ) {
        if let Some(adapter) = adapter {
            self.instance = adapter.instance.clone();
            self.digest = Some(adapter.digest);
        }
    }

    pub fn ready_key(&self) -> Option<HistoryKey> {
        self.route.lock().unwrap().as_ref()?.ready
    }

    pub fn eligible(&self) -> bool {
        self.ready_key().is_some()
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn private_copy(
        &self,
        session_id: Option<&str>,
    ) -> Self {
        let mut fresh =
            Self::new(self.instance.clone(), self.measure_energy).with_reasoning_history(self.preserve_thinking);
        fresh.disk = self.disk.clone();
        fresh.digest = self.digest;
        let (namespace, id) = self.disk_candidate().unwrap();
        *fresh.route.lock().unwrap() = Some(Route {
            namespace,
            history: History::new(session_id),
            ready: None,
            disk_candidate: Some(id),
            restored_prefix: None,
        });
        fresh
    }

    pub fn prepare_for_cache(&self) -> Option<usize> {
        // The permission model resets on every call. Do not retain its prompt or
        // allocate a separate idle review cache for every conversation.
        self.review.try_lock().ok()?.take();
        if self.route.lock().unwrap().as_ref().is_some_and(|route| route.ready.is_none()) {
            return Some(0);
        }
        let Some(chat) = self.chat.get() else {
            return Some(0);
        };
        // Off can never reuse a state that contains generated reasoning. Drop
        // it before charging the idle budget or exporting a disk snapshot.
        if chat.try_with_messages(|history| history.is_empty() || !self.preserve_thinking.permits(history, history))? {
            return Some(0);
        }
        chat.try_cache_bytes()
    }

    pub async fn session(&self) -> Result<&ChatSession, ChatSessionError> {
        self.chat.get_or_try_init(|| self.fresh_session()).await
    }

    pub async fn fresh_session(&self) -> Result<ChatSession, ChatSessionError> {
        ChatSession::with_instance_and_energy(&self.instance, self.measure_energy).await
    }

    pub fn snapshot_session(&self) -> Option<&ChatSession> {
        self.chat.get()
    }

    pub fn disk_candidate(&self) -> Option<([u8; 32], [u8; 32])> {
        let guard = self.route.lock().unwrap();
        let route = guard.as_ref()?;
        Some((route.namespace, route.disk_candidate?))
    }

    // The worker must verify the record and check the history before allocation.
    // Publish only a session that accepted the rendered continuation.
    pub fn install_restored(
        &self,
        session: ChatSession,
        history: History,
        key: HistoryKey,
        incoming: Vec<ChatMessage>,
        session_id: Option<&str>,
    ) -> Result<Vec<ChatMessage>, Vec<ChatMessage>> {
        let mut guard = self.route.lock().unwrap();
        let Some(route) = guard.as_mut() else {
            return Err(incoming);
        };
        if route.disk_candidate.take().is_none()
            || route.namespace != key.namespace
            || self.chat.get().is_some()
            || !history.matches_accepted(&session, &key.namespace)
        {
            return Err(incoming);
        }
        let suffix = session.validate_continuation(incoming, |messages, saved| {
            self.preserve_thinking.permits(messages, saved)
                && history.matches_candidate(messages, session_id, saved, key)
        })?;
        // An admitted request owns this fresh slot until generation and review finish.
        assert!(self.chat.set(session).is_ok());
        route.history = history;
        route.restored_prefix = Some(key.message_count as usize);
        Ok(suffix)
    }

    pub fn saved_history(&self) -> Option<(HistoryKey, History)> {
        let guard = self.route.lock().unwrap();
        let route = guard.as_ref()?;
        Some((route.ready?, route.history.clone()))
    }

    pub fn capturing(&self) -> bool {
        self.route.lock().unwrap().is_some()
    }

    pub fn complete(
        &self,
        reason: Option<&ChatReplyFinishReason>,
        calls: Option<Vec<ToolCall>>,
    ) {
        let Some(calls) = calls else {
            return;
        };
        if !matches!(reason, Some(ChatReplyFinishReason::Stop | ChatReplyFinishReason::ToolCalls))
            || (matches!(reason, Some(ChatReplyFinishReason::ToolCalls)) && calls.is_empty())
        {
            return;
        }
        let mut guard = self.route.lock().unwrap();
        let Some(route) = guard.as_mut() else {
            return;
        };
        if let Some(chat) = self.chat.get() {
            route.disk_candidate = None;
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            if self.disk.is_some() && route.history.bind_accepted(chat, &route.namespace).is_none() {
                route.ready = None;
                return;
            }
            route.ready = chat
                .try_with_messages(|saved| {
                    if !route.history.record(saved, calls) {
                        return None;
                    }
                    route.history.key(saved, &route.namespace)
                })
                .flatten();
        }
    }

    pub async fn prepare_chat(
        &self,
        messages: Vec<ChatMessage>,
        session_id: Option<&str>,
        prefix_cache: bool,
    ) -> Result<(&ChatSession, Vec<ChatMessage>), ChatSessionError> {
        let fresh = self.chat.get().is_none();
        let session = self.session().await?;
        if self.capturing() {
            if fresh {
                return Ok((session, messages));
            }
            // Run the full comparison and Hanashi check outside the pool lock.
            let result = {
                let mut guard = self.route.lock().unwrap();
                let route = guard.as_mut().unwrap();
                if let Some(count) = route.restored_prefix.take() {
                    return Ok((session, messages.into_iter().skip(count).collect()));
                }
                let key = route.ready.take();
                session.validate_continuation(messages, |incoming, saved| {
                    key.is_some()
                        && self.preserve_thinking.permits(incoming, saved)
                        && route.history.matches_history(incoming, session_id, saved)
                })
            };
            return match result {
                Ok(suffix) => Ok((session, suffix)),
                Err(original) => {
                    self.route.lock().unwrap().as_mut().unwrap().history = History::new(session_id);
                    session.reset().await?;
                    Ok((session, original))
                },
            };
        }
        // Recheck identity and history before restoring omitted reasoning.
        // A new slot already has empty model state.
        let same_session = self.session_id.lock().unwrap().as_deref() == session_id;
        let input = if fresh {
            messages
        } else {
            prepare_input(session, messages, prefix_cache && same_session, self.preserve_thinking).await?
        };
        if !same_session {
            *self.session_id.lock().unwrap() = session_id.map(str::to_owned);
        }
        Ok((session, input))
    }
}

impl Lease<ChatSlot> {
    pub async fn restore(
        &mut self,
        messages: &[ChatMessage],
        session_id: Option<&str>,
    ) -> std::io::Result<bool> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let Some(disk) = self.disk.clone() {
            if self.eligible() || !self.capturing() {
                return Ok(false);
            }
            if let Some(restored) = disk.read(self, messages, session_id).await? {
                self.replace(restored);
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl Admission<ChatSlot> {
    pub fn route(
        self,
        messages: &[ChatMessage],
        session_id: Option<&str>,
        prefix_cache: bool,
        api: Api,
        routing: Option<&Routing>,
        adapter: Option<&Adapter>,
    ) -> (Lease<ChatSlot>, CacheStatus) {
        let Some(routing) = routing.filter(|_| prefix_cache) else {
            return self.chat(messages, session_id, prefix_cache, adapter);
        };
        if messages
            .iter()
            .flat_map(|m| &m.content)
            .any(|b| matches!(b, ChatContentBlock::Image { .. } | ChatContentBlock::Audio { .. }))
        {
            return self.chat(messages, session_id, prefix_cache, adapter);
        }
        let namespace = adapter_namespace(routing.namespace(api), adapter.map(|a| a.digest));
        let mut candidates = Candidates::new(messages, session_id, &namespace);
        let mut status = CacheStatus::NoIdleMatch;
        let slot = self.select(
            |idle| {
                // Only fixed-size keys are inspected while the idle pool is locked.
                routing.include_disk(&mut candidates);
                for (slot, _) in idle {
                    if let Some(key) = slot.ready_key() {
                        candidates.ram(key);
                    }
                }
                idle.iter()
                    .enumerate()
                    .filter_map(|(i, (slot, _))| {
                        let key = slot.ready_key()?;
                        candidates.accepts(key).then_some((key.message_count, i))
                    })
                    .max()
                    .map(|(_, i)| i)
            },
            |slot| slot.bind(adapter),
        );
        if slot.capturing() {
            status = CacheStatus::Matched;
        } else {
            *slot.route.lock().unwrap() = Some(Route {
                namespace,
                history: History::new(session_id),
                ready: None,
                disk_candidate: candidates.longest(),
                restored_prefix: None,
            });
        }
        (slot, status)
    }

    pub fn any_chat(
        self,
        adapter: Option<&Adapter>,
    ) -> Lease<ChatSlot> {
        let digest = adapter.map(|a| a.digest);
        self.lease(|slot| (slot.digest == digest).then_some(()), |slot| slot.bind(adapter))
    }

    pub fn chat(
        self,
        messages: &[ChatMessage],
        session_id: Option<&str>,
        prefix_cache: bool,
        adapter: Option<&Adapter>,
    ) -> (Lease<ChatSlot>, CacheStatus) {
        if !prefix_cache {
            return (self.any_chat(adapter), CacheStatus::Disabled);
        }
        // A session ID is a routing hint. Multiple branches can share one ID.
        // Only a complete prefix may consume an existing conversation.
        let mut status = CacheStatus::NoIdleMatch;
        let slot = self.lease(
            |slot| {
                if slot.digest != adapter.map(|a| a.digest)
                    || slot.capturing()
                    || slot.session_id.lock().unwrap().as_deref() != session_id
                {
                    return None;
                }
                slot.chat.get()?.try_with_messages(|history| {
                    if extends_history(messages, history) && slot.preserve_thinking.permits(messages, history) {
                        status = CacheStatus::Matched;
                        Some(history.len())
                    } else {
                        if !history.is_empty() && session_id.is_some() && status != CacheStatus::Matched {
                            status = CacheStatus::HistoryChanged;
                        }
                        None
                    }
                })?
            },
            |slot| slot.bind(adapter),
        );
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
