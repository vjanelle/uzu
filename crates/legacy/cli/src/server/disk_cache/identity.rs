//! Scope a conversation to a local model, a credential and one API.
//! A digest selects candidates. Only the complete conversation can authorize reuse.
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io,
    net::IpAddr,
    path::Path,
    sync::Arc,
};

use blake3::Hasher;
use hanashi::chat::{EncodingConfig, hanashi::config::HanashiConfig};
use serde::{Deserialize, Serialize};
use shoji::types::{
    basic::ToolCall,
    session::chat::{ChatContentBlock, ChatMessage, ChatRole},
};
use uzu::session::chat::{ChatInstance, ChatInstanceKind, ChatSession};

use crate::server::{chat_completions::extends_history, dashboard::Api, request_info::ServerKey};

type Digest = [u8; 32];

fn layout(instance: &ChatInstance) -> Option<Vec<u8>> {
    let model = instance.model();
    if !model.is_on_device() || model.identifier.rsplit('/').next()? != "Qwen4-35B-A3B-M" {
        return None;
    }
    let ChatInstanceKind::Token(backend) = instance.kind() else {
        return None;
    };
    let encoding = &model.encoding?.json;
    let EncodingConfig::Hanashi {
        config: HanashiConfig::Qwen4,
    } = serde_json::from_str(encoding).ok()?
    else {
        return None;
    };
    let mut config = serde_json::to_value(HanashiConfig::Qwen4.resolve().ok()?).ok()?;
    config.sort_all_objects();
    serde_json::to_vec(&(uzu_engine::TOOLCHAIN_VERSION, backend.snapshot_layout()?, encoding, config)).ok()
}

/// Check this before opening the store or requesting a key.
pub fn eligible(
    instance: &ChatInstance,
    server_key: &ServerKey,
    address: IpAddr,
) -> bool {
    server_key.permits_disk(address) && layout(instance).is_some()
}

fn field(
    hash: &mut Hasher,
    bytes: &[u8],
) {
    hash.update(&(bytes.len() as u64).to_le_bytes()).update(bytes);
}

const ARTIFACTS: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "encoding.json",
    "model.safetensors",
    "speculator/config.json",
    "speculator/model.safetensors",
    "speculator/shapes.json",
];

// Check both file identity and Unix change time. Length and modification
// time alone cannot detect a replacement that preserves timestamps.
#[cfg(unix)]
#[derive(PartialEq, Eq)]
struct Stamp {
    device: u64,
    inode: u64,
    length: u64,
    changed: (i64, i64),
    modified: (i64, i64),
}

#[cfg(unix)]
impl From<std::fs::Metadata> for Stamp {
    fn from(meta: std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self {
            device: meta.dev(),
            inode: meta.ino(),
            length: meta.len(),
            changed: (meta.ctime(), meta.ctime_nsec()),
            modified: (meta.mtime(), meta.mtime_nsec()),
        }
    }
}

#[cfg(unix)]
#[derive(PartialEq, Eq)]
pub struct ArtifactGuard(BTreeMap<&'static str, Option<Stamp>>);

#[cfg(unix)]
impl ArtifactGuard {
    /// Capture before loading the instance. Directory changes also invalidate
    /// the guard if a file is replaced and put back during the load.
    pub fn capture(root: &Path) -> io::Result<Self> {
        let mut stamps = BTreeMap::new();
        for name in ["", "speculator"].into_iter().chain(ARTIFACTS.iter().copied()) {
            let stamp = match std::fs::metadata(root.join(name)) {
                Ok(meta) => Some(meta.into()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            stamps.insert(name, stamp);
        }
        Ok(Self(stamps))
    }

    fn check(
        &self,
        root: &Path,
    ) -> io::Result<()> {
        if Self::capture(root)? != *self {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    }

    pub(super) fn fingerprint(
        &self,
        root: &Path,
        layout: &[u8],
    ) -> io::Result<Digest> {
        self.check(root)?;
        // A checkout record verifies only file lengths. Hash the contents.
        let mut hash = Hasher::new_derive_key("uzu prefix UZUPFX02 UZUC-1 UZUM-1 history-2");
        field(&mut hash, layout);
        for &name in ARTIFACTS {
            let file = match File::open(root.join(name)) {
                Ok(file) => file,
                // Registry models can supply encoding in the resolved model. An
                // explicit draft shape can replace shapes.json. Both are in layout.
                Err(e)
                    if e.kind() == io::ErrorKind::NotFound
                        && self.0[name].is_none()
                        && matches!(name, "encoding.json" | "speculator/shapes.json") =>
                {
                    continue;
                },
                Err(e) => return Err(e),
            };
            let before = file.metadata()?;
            if !before.is_file() || Some(Stamp::from(before.clone())) != self.0[name] {
                return Err(io::ErrorKind::InvalidData.into());
            }
            field(&mut hash, name.as_bytes());
            hash.update(&before.len().to_le_bytes());
            hash.update_reader(&file)?;
            if Some(Stamp::from(file.metadata()?)) != self.0[name] {
                return Err(io::ErrorKind::InvalidData.into());
            }
        }
        self.check(root)?;
        Ok(*hash.finalize().as_bytes())
    }

    fn model_key(
        &self,
        instance: &ChatInstance,
    ) -> io::Result<Digest> {
        let layout = layout(instance).ok_or(io::ErrorKind::Unsupported)?;
        self.fingerprint(Path::new(&instance.reference()), &layout)
    }
}

pub(super) fn scope(
    model_key: &Digest,
    server_key: &ServerKey,
    api: Api,
) -> Digest {
    let label: &[u8] = match api {
        Api::Anthropic => b"uzu/anthropic/v1",
        Api::OpenAI => b"uzu/openai/v1",
    };
    *blake3::keyed_hash(&server_key.cache_domain(model_key), label).as_bytes()
}

// Single-API fixtures have no model load. Production must use Routing::new
// with the pre-load guard for both namespaces.
#[cfg(all(test, unix))]
pub fn namespace(
    instance: &ChatInstance,
    server_key: &ServerKey,
    api: Api,
) -> io::Result<[u8; 32]> {
    let guard = ArtifactGuard::capture(Path::new(&instance.reference()))?;
    Ok(scope(&guard.model_key(instance)?, server_key, api))
}

pub struct Routing {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub store: Arc<super::DiskStore>,
    openai: Digest,
    anthropic: Digest,
}

impl Routing {
    #[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
    pub fn for_test(
        store: Arc<super::DiskStore>,
        openai: Digest,
        anthropic: Digest,
    ) -> Self {
        Self {
            store,
            openai,
            anthropic,
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn new(
        instance: &ChatInstance,
        server_key: &ServerKey,
        address: IpAddr,
        store: Arc<super::DiskStore>,
        before_load: &ArtifactGuard,
        preserve_thinking: crate::server::ReasoningHistory,
    ) -> io::Result<Self> {
        if !server_key.permits_disk(address) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        // The two APIs share a single pass over the weights.
        let key = preserve_thinking.namespace(before_load.model_key(instance)?);
        Ok(Self {
            store,
            openai: scope(&key, server_key, Api::OpenAI),
            anthropic: scope(&key, server_key, Api::Anthropic),
        })
    }

    pub fn namespace(
        &self,
        api: Api,
    ) -> Digest {
        match api {
            Api::OpenAI => self.openai,
            Api::Anthropic => self.anthropic,
        }
    }

    pub fn include_disk(
        &self,
        candidates: &mut Candidates,
    ) {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            // The pool lock prevents new transfers. Read pending keys first:
            // they disappear only after the new header is visible or the job ends.
            for key in self.store.pending() {
                candidates.ram(key);
            }
            for (id, header) in self.store.headers() {
                candidates.disk(id, HistoryKey::from(header));
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct HistoryKey {
    pub namespace: Digest,
    pub visible: Digest,
    pub complete: Digest,
    pub message_count: u64,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl From<super::Header> for HistoryKey {
    fn from(h: super::Header) -> Self {
        Self {
            namespace: h.namespace,
            visible: h.visible,
            complete: h.complete,
            message_count: h.message_count,
        }
    }
}

// Bind the visible conversation to the accepted IDs and both seeds. The
// writer computes a separate digest over the full snapshot for deduplication.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct History {
    accepted: Digest,
    session: Option<String>,
    calls: BTreeMap<usize, Vec<ToolCall>>,
}

fn linked_calls(calls: &[ToolCall]) -> Option<HashMap<&str, &str>> {
    let mut ids = HashMap::new();
    for call in calls {
        let id = call.identifier.as_deref()?;
        if id.is_empty() || call.name.is_empty() || ids.insert(id, call.name.as_str()).is_some() {
            return None;
        }
    }
    Some(ids)
}

impl History {
    pub fn new(session: Option<&str>) -> Self {
        Self {
            accepted: [0; 32],
            session: session.map(str::to_owned),
            calls: BTreeMap::new(),
        }
    }

    fn accepted(
        chat: &ChatSession,
        namespace: &Digest,
    ) -> Option<Digest> {
        chat.snapshot_identity(|tokens, (backend, effective)| {
            let mut hash = Hasher::new_keyed(namespace);
            hash.update(b"uzu/branch/v1").update(&backend.to_le_bytes()).update(&effective.to_le_bytes());
            for token in tokens {
                hash.update(&token.id.to_le_bytes());
            }
            *hash.finalize().as_bytes()
        })
        .ok()
    }

    pub fn bind_accepted(
        &mut self,
        chat: &ChatSession,
        namespace: &Digest,
    ) -> Option<()> {
        self.accepted = Self::accepted(chat, namespace)?;
        Some(())
    }

    pub fn matches_accepted(
        &self,
        chat: &ChatSession,
        namespace: &Digest,
    ) -> bool {
        Self::accepted(chat, namespace) == Some(self.accepted)
    }

    pub fn record(
        &mut self,
        saved: &[ChatMessage],
        calls: Vec<ToolCall>,
    ) -> bool {
        let Some(last) = saved.last() else {
            return false;
        };
        if !matches!(last.role, ChatRole::Assistant {})
            || last.tool_calls().len() != calls.len()
            || linked_calls(&calls).is_none()
            || last.content.iter().any(|b| matches!(b, ChatContentBlock::ToolCallCandidate { .. }))
        {
            return false;
        }
        if !calls.is_empty() {
            self.calls.insert(saved.len() - 1, calls);
        }
        true
    }

    fn emitted(
        &self,
        i: usize,
        message: &ChatMessage,
    ) -> Option<ChatMessage> {
        let mut emitted = message.clone();
        if let Some(calls) = self.calls.get(&i) {
            if !matches!(message.role, ChatRole::Assistant {}) || calls.is_empty() {
                return None;
            }
            let mut iter = calls.iter();
            for block in &mut emitted.content {
                if let ChatContentBlock::ToolCall {
                    value,
                } = block
                {
                    let wire = iter.next()?;
                    if value.name != wire.name
                        || wire.identifier.as_deref().is_none_or(str::is_empty)
                        || !serde_json::from_str::<serde_json::Value>(&wire.arguments.json).ok()?.is_object()
                    {
                        return None;
                    }
                    *value = wire.clone();
                }
            }
            if iter.next().is_some() {
                return None;
            }
        }
        Some(emitted)
    }

    pub fn matches_candidate(
        &self,
        incoming: &[ChatMessage],
        session: Option<&str>,
        saved: &[ChatMessage],
        key: HistoryKey,
    ) -> bool {
        self.key(saved, &key.namespace) == Some(key) && self.matches_history(incoming, session, saved)
    }

    pub fn matches_history(
        &self,
        incoming: &[ChatMessage],
        session: Option<&str>,
        saved: &[ChatMessage],
    ) -> bool {
        if self.session.as_deref() != session
            || saved.is_empty()
            || incoming.len() <= saved.len()
            || self.calls.last_key_value().is_some_and(|(&i, _)| i >= saved.len())
        {
            return false;
        }
        if session.is_some() {
            return extends_history(incoming, saved);
        }
        for (i, (original, echoed)) in saved.iter().zip(incoming).enumerate() {
            let Some(emitted) = self.emitted(i, original) else {
                return false;
            };
            if emitted == *echoed {
                continue;
            }
            // Only JSON argument spelling can change. All other blocks,
            // roles, metadata, call names and result links must match exactly.
            if emitted.role != echoed.role
                || emitted.metadata != echoed.metadata
                || emitted.content.len() != echoed.content.len()
                || !emitted.content.iter().zip(&echoed.content).all(|(left, right)| match (left, right) {
                    (
                        ChatContentBlock::ToolCall {
                            value: a,
                        },
                        ChatContentBlock::ToolCall {
                            value: b,
                        },
                    ) => {
                        a.identifier == b.identifier
                            && a.name == b.name
                            && matches!((serde_json::from_str::<serde_json::Value>(&a.arguments.json),
                                serde_json::from_str::<serde_json::Value>(&b.arguments.json)),(Ok(a),Ok(b)) if a==b)
                    },
                    _ => left == right,
                })
            {
                return false;
            }
        }
        // A tool result that starts the suffix must refer to a call in the
        // last echoed assistant message, including IDs assigned during SSE.
        let calls = incoming[saved.len() - 1].tool_calls();
        let Some(mut pending) = linked_calls(&calls) else {
            return false;
        };
        for message in &incoming[saved.len()..] {
            if !matches!(message.role, ChatRole::Tool {}) {
                break;
            }
            for (id, name, _) in message.tool_call_results() {
                let Some(expected) = id.and_then(|id| pending.remove(id.as_str())) else {
                    return false;
                };
                if name.is_some_and(|name| expected != name) {
                    return false;
                }
            }
        }
        pending.is_empty()
    }

    pub fn key(
        &self,
        saved: &[ChatMessage],
        namespace: &Digest,
    ) -> Option<HistoryKey> {
        if self.calls.last_key_value().is_some_and(|(&i, _)| i >= saved.len()) {
            return None;
        }
        let mut digests = Digests::new(namespace, self.session.as_deref());
        for (i, message) in saved.iter().enumerate() {
            digests.push(message, self.emitted(i, message)?)?;
        }
        field(&mut digests.complete, &self.accepted);
        (!saved.is_empty()).then(|| digests.boundary(saved.len()))
    }
}

fn canonical(message: &ChatMessage) -> Option<Vec<u8>> {
    let mut json = serde_json::to_value(message).ok()?;
    json.sort_all_objects();
    serde_json::to_vec(&json).ok()
}

struct Digests {
    namespace: Digest,
    identified: bool,
    visible: Hasher,
    complete: Hasher,
}

impl Digests {
    fn new(
        namespace: &Digest,
        session: Option<&str>,
    ) -> Self {
        let mut base = Hasher::new_keyed(namespace);
        match session {
            Some(id) => {
                base.update(b"identified");
                field(&mut base, id.as_bytes());
            },
            None => {
                base.update(b"anonymous");
            },
        }
        // Ignore pre-escaping Qwen4 snapshots during lookup. An old branch
        // must not shadow a valid conversation or count as a failed restore.
        let mut visible = base.clone();
        visible.update(b"visible/v2");
        base.update(b"complete/v2");
        Self {
            namespace: *namespace,
            identified: session.is_some(),
            visible,
            complete: base,
        }
    }

    fn push(
        &mut self,
        original: &ChatMessage,
        mut visible: ChatMessage,
    ) -> Option<()> {
        field(&mut self.complete, &canonical(original)?);
        if self.identified {
            if matches!(visible.role, ChatRole::Assistant {}) {
                visible.content.retain(|b| !matches!(b, ChatContentBlock::Reasoning { .. }));
            }
            for block in &mut visible.content {
                if let ChatContentBlock::ToolCall {
                    value,
                } = block
                {
                    value.identifier = None;
                    value.arguments.json = "{}".to_owned();
                }
            }
        }
        field(&mut self.visible, &canonical(&visible)?);
        Some(())
    }

    fn boundary(
        &self,
        count: usize,
    ) -> HistoryKey {
        HistoryKey {
            namespace: self.namespace,
            message_count: count as u64,
            visible: *self.visible.finalize().as_bytes(),
            complete: *self.complete.finalize().as_bytes(),
        }
    }
}

impl HistoryKey {
    pub(super) fn conflicts(
        self,
        other: Self,
    ) -> bool {
        other.namespace == self.namespace
            && other.message_count == self.message_count
            && other.visible == self.visible
            && other.complete != self.complete
    }

    pub fn prefixes(
        messages: &[ChatMessage],
        session: Option<&str>,
        namespace: &[u8; 32],
    ) -> Vec<HistoryKey> {
        let mut digests = Digests::new(namespace, session);
        messages
            .iter()
            .enumerate()
            .map_while(|(i, message)| {
                digests.push(message, message.clone())?;
                Some(digests.boundary(i + 1))
            })
            .collect()
    }
}

struct Branch {
    complete: Digest,
    ambiguous: bool,
    disk: Option<Digest>,
}

pub struct Candidates {
    prefixes: Vec<HistoryKey>,
    branches: BTreeMap<u64, Branch>,
}

impl Candidates {
    pub fn new(
        messages: &[ChatMessage],
        session: Option<&str>,
        namespace: &Digest,
    ) -> Self {
        // Exclude the last boundary. A continuation requires at least one new message.
        Self {
            prefixes: HistoryKey::prefixes(&messages[..messages.len().saturating_sub(1)], session, namespace),
            branches: BTreeMap::new(),
        }
    }

    fn prefix(
        &self,
        key: HistoryKey,
    ) -> bool {
        let Some(index) = usize::try_from(key.message_count).ok().and_then(|n| n.checked_sub(1)) else {
            return false;
        };
        self.prefixes.get(index).is_some_and(|p| p.namespace == key.namespace && p.visible == key.visible)
    }

    pub fn ram(
        &mut self,
        key: HistoryKey,
    ) {
        if self.prefix(key) {
            let branch = self.branches.entry(key.message_count).or_insert(Branch {
                complete: key.complete,
                ambiguous: false,
                disk: None,
            });
            branch.ambiguous |= key.complete != branch.complete;
        }
    }

    pub fn disk(
        &mut self,
        id: Digest,
        key: HistoryKey,
    ) {
        if self.prefix(key) {
            self.ram(key);
            self.branches.get_mut(&key.message_count).unwrap().disk = Some(id);
        }
    }

    pub fn accepts(
        &self,
        key: HistoryKey,
    ) -> bool {
        self.prefix(key)
            && self.branches.get(&key.message_count).is_some_and(|b| !b.ambiguous && b.complete == key.complete)
    }

    pub fn longest(&self) -> Option<Digest> {
        self.branches.values().rev().filter(|b| !b.ambiguous).find_map(|b| b.disk)
    }
}
