//! The caller must authenticate the stream and bind it to the installed model.
//! A snapshot consists of bounded chat metadata, sampled IDs, then the backend
//! stream through EOF. Only the backend transfers model state.
use std::{
    io::{self, Read, Write},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use hanashi::Encoding as _;
use shoji::types::session::chat::{ChatContentBlock, ChatMessage, ChatRole};
use tokio_util::sync::CancellationToken;

use super::{Session, StreamInput};
use crate::chat::{ChatSession, ChatSessionState, Instance, normalize_tool_call_arguments};

// Version 1 could contain Qwen4 control IDs from literal message text.
// Restoring sampled IDs bypasses prompt tokenization.
const MAGIC: &[u8; 8] = b"UZUC\x02\0\0\0";
const MAX_HISTORY: usize = 8 << 20;

#[derive(Default)]
pub(super) enum Turn {
    #[default]
    Unavailable,
    Finished {
        drained: Arc<AtomicBool>,
        cancel: CancellationToken,
    },
    Restored(Vec<ChatMessage>),
    Prepared {
        suffix: Vec<ChatMessage>,
        cached: usize,
    },
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "Invalid or incomplete chat snapshot")
}

fn check(valid: bool) -> io::Result<()> {
    if valid {
        Ok(())
    } else {
        Err(invalid())
    }
}

fn supported(messages: &[ChatMessage]) -> bool {
    messages.iter().all(|message| {
        !matches!(message.role, ChatRole::Custom { .. })
            && message.content.iter().all(|block| {
                matches!(
                    block,
                    ChatContentBlock::Text { .. }
                        | ChatContentBlock::Reasoning { .. }
                        | ChatContentBlock::Tools { .. }
                        | ChatContentBlock::ToolCall { .. }
                        | ChatContentBlock::ToolCallResult { .. }
                        | ChatContentBlock::ReasoningEffort { .. }
                        | ChatContentBlock::Identity { .. }
                        | ChatContentBlock::ConversationStartDate { .. }
                        | ChatContentBlock::KnowledgeCutoff { .. }
                        | ChatContentBlock::BuiltinTools { .. }
                )
            })
    })
}

fn history_valid(messages: &[ChatMessage]) -> bool {
    messages.last().is_some_and(|message| matches!(message.role, ChatRole::Assistant {})) && supported(messages)
}

fn read_count(input: &mut dyn Read) -> io::Result<usize> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

// Keep the checked messages and their stream together. Never replay the
// serialized history into a second buffer during backend restore.
pub struct CheckedSnapshot<R> {
    history: Vec<ChatMessage>,
    input: R,
}

fn read_history(input: &mut dyn Read) -> io::Result<Vec<ChatMessage>> {
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    check(&magic == MAGIC)?;
    let len = read_count(input)?;
    check(len <= MAX_HISTORY)?;
    let mut bytes = vec![0; len];
    input.read_exact(&mut bytes)?;
    let history: Vec<ChatMessage> = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    check(history_valid(&history))?;
    Ok(history)
}

// Count the same representation that write_snapshot streams. Never allocate a
// second serialized conversation just to calculate a reservation.
#[derive(Default)]
struct Length(usize);

impl Write for Length {
    fn write(
        &mut self,
        bytes: &[u8],
    ) -> io::Result<usize> {
        check(bytes.len() <= MAX_HISTORY - self.0)?;
        self.0 += bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Session {
    pub(in crate::chat) fn complete_turn(
        &mut self,
        drained: Arc<AtomicBool>,
        cancel: CancellationToken,
    ) {
        self.snapshot = Turn::Finished {
            drained,
            cancel,
        };
    }

    fn discard_candidate(&mut self) {
        self.snapshot = Turn::Unavailable;
        self.prefix_valid = false;
        self.input = StreamInput::default();
    }

    pub(in crate::chat) fn reject_changed_suffix(
        &mut self,
        input: &[ChatMessage],
    ) -> bool {
        match &self.snapshot {
            Turn::Restored(_) => {},
            Turn::Prepared {
                suffix,
                ..
            } if suffix != input => {},
            _ => return false,
        }
        self.discard_candidate();
        true
    }

    fn check_boundary(
        &self,
        history: &[ChatMessage],
    ) -> io::Result<()> {
        let encoded = self.encoding.state();
        check(
            self.qwen4
                && self.prefix_valid
                && self.image_extra_tokens == 0
                && self.cached_image_ids.is_empty()
                && history_valid(history)
                && encoded.messages.len() == history.len()
                && self.encoding.has_completed_boundary()
                && encoded.tokens.last().is_some_and(|token| self.stop_token_ids.contains(&u64::from(token.id)))
                && self.state.snapshot_tokens_match(&encoded.tokens),
        )?;
        let parsed = encoded.messages.last().ok_or_else(invalid)?;
        let saved = history.last().ok_or_else(invalid)?;
        check(
            parsed.text() == saved.text()
                && parsed.reasoning() == saved.reasoning()
                && supported(std::slice::from_ref(parsed)),
        )?;
        // Nagare assigns public tool IDs after parsing. Compare the model fields
        // and retain the assigned IDs for ordered results on the next turn.
        let calls = parsed.tool_calls();
        let normalized = saved.tool_calls();
        check(
            calls.len() == normalized.len()
                && calls.into_iter().zip(normalized).all(|(raw, saved)| {
                    raw.name == saved.name && normalize_tool_call_arguments(raw.arguments) == saved.arguments
                }),
        )
    }

    fn check_finished(
        &self,
        history: &[ChatMessage],
    ) -> io::Result<u64> {
        let Turn::Finished {
            drained,
            cancel,
        } = &self.snapshot
        else {
            return Err(invalid());
        };
        check(drained.load(Ordering::Acquire) && !cancel.is_cancelled())?;
        self.check_boundary(history)?;
        self.state.snapshot_len()
    }

    fn lengths(
        &self,
        history: &[ChatMessage],
    ) -> io::Result<(u32, u64)> {
        let backend_len = self.check_finished(history)?;
        let mut length = Length::default();
        serde_json::to_writer(&mut length, history).map_err(|_| invalid())?;
        let count = u32::try_from(self.encoding.state().tokens.len()).map_err(|_| invalid())?;
        let total = backend_len.checked_add(16 + length.0 as u64 + 4 * u64::from(count)).ok_or_else(invalid)?;
        Ok((length.0 as u32, total))
    }

    fn prepare_continuation(
        &mut self,
        history: &[ChatMessage],
        suffix: &[ChatMessage],
    ) -> io::Result<()> {
        check(!suffix.is_empty() && supported(suffix))?;
        let cached = self.encoding.state().tokens.len();
        let messages = [history, suffix].concat();
        // The parser attaches token text to tracing spans. Never emit saved content.
        let ids = tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
            self.encoding.try_append(&messages)
        })
        .map_err(|_| invalid())?
        .ok_or_else(invalid)?;
        check(self.instance.max_context_length().is_some_and(|capacity| cached + ids.len() < capacity))?;
        self.input = Self::attach_images(
            self.encoding.image_pad_token_id().map(u64::from),
            std::iter::empty(),
            ids.into_iter().map(u64::from).collect(),
        )
        .map_err(|_| invalid())?;
        self.snapshot = Turn::Prepared {
            suffix: suffix.to_vec(),
            cached,
        };
        Ok(())
    }
}

impl ChatSession {
    fn with_idle<R>(
        &self,
        f: impl FnOnce(&mut Session, &mut Vec<ChatMessage>) -> io::Result<R>,
    ) -> io::Result<R> {
        let busy = |_| io::Error::from(io::ErrorKind::WouldBlock);
        let status = self.state.try_lock().map_err(busy)?;
        check(*status == ChatSessionState::Idle && Arc::strong_count(&self.instance) == 1)?;
        let mut instance = self.instance.try_lock().map_err(busy)?;
        let Instance::Token(session) = &mut *instance else {
            return Err(io::ErrorKind::Unsupported.into());
        };
        if let Some(registry) = &self.tool_registry {
            check(registry.try_lock().map_err(busy)?.get_namespaces().is_empty())?;
        }
        let mut history = self.messages.try_lock().map_err(busy)?;
        f(session, &mut history)
    }

    /// Install a one-shot handler on a fresh Qwen4 session. The handler receives
    /// verified instruction tokens and returns (processed rows, reused rows).
    pub fn on_fresh_prompt(
        &self,
        prepare: impl FnOnce(&mut dyn shoji::traits::State, &[u64], usize, &CancellationToken) -> io::Result<(usize, usize)>
        + Send
        + Sync
        + 'static,
    ) -> io::Result<()> {
        self.with_idle(|session, history| {
            check(session.qwen4 && history.is_empty() && session.encoding.state().tokens.is_empty())?;
            session.prepare_prompt = Some(Box::new(prepare));
            Ok(())
        })
    }

    /// Inspect accepted IDs and both seeds without copying model buffers.
    /// The session can be a completed RAM turn or a private restore.
    pub fn snapshot_identity<R>(
        &self,
        inspect: impl FnOnce(&[super::Token], (u64, u64)) -> R,
    ) -> io::Result<R> {
        self.with_idle(|session, _| {
            let tokens = &session.encoding.state().tokens;
            check(session.state.snapshot_tokens_match(tokens))?;
            Ok(inspect(tokens, session.state.snapshot_seeds().ok_or_else(invalid)?))
        })
    }

    /// Return the exact snapshot size. Call on a blocking worker with one idle owner.
    pub fn snapshot_len(&self) -> io::Result<u64> {
        self.with_idle(|session, history| Ok(session.lengths(history)?.1))
    }

    /// Write the accepted turn to an authenticated writer on a blocking worker.
    pub fn write_snapshot(
        &self,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        self.with_idle(|session, history| {
            let (length, _) = session.lengths(history)?;
            out.write_all(MAGIC)?;
            out.write_all(&length.to_le_bytes())?;
            serde_json::to_writer(&mut *out, history).map_err(|_| invalid())?;
            let tokens = &session.encoding.state().tokens;
            out.write_all(&(tokens.len() as u32).to_le_bytes())?;
            for token in tokens {
                out.write_all(&token.id.to_le_bytes())?;
            }
            session.state.write_snapshot(out)
        })
    }

    /// Check the authenticated history before allocating a session. Pass the
    /// checked snapshot to read_checked_snapshot without decoding history again.
    pub fn check_snapshot_history<R: Read>(
        mut input: R,
        matches: impl FnOnce(&[ChatMessage]) -> bool,
    ) -> io::Result<CheckedSnapshot<R>> {
        let history = read_history(&mut input)?;
        check(matches(&history))?;
        Ok(CheckedSnapshot {
            history,
            input,
        })
    }

    /// Restore into a fresh, private session. Discard it on error. The caller
    /// must validate the continuation before it can use the restored history.
    pub fn read_snapshot(
        &self,
        input: &mut dyn Read,
    ) -> io::Result<()> {
        self.read_checked_snapshot(Self::check_snapshot_history(input, |_| true)?)
    }

    /// Consume the previously checked messages and the remaining backend stream.
    pub fn read_checked_snapshot<R: Read>(
        &self,
        checked: CheckedSnapshot<R>,
    ) -> io::Result<()> {
        let CheckedSnapshot {
            history,
            mut input,
        } = checked;
        let input = &mut input;
        self.with_idle(|session, messages| {
            check(session.qwen4 && messages.is_empty() && session.encoding.state().tokens.is_empty())?;
            let count = read_count(input)?;
            check(count > 0 && session.instance.max_context_length().is_some_and(|limit| count <= limit))?;
            let mut ids = Vec::with_capacity(count);
            for _ in 0..count {
                ids.push(read_count(input)? as u32);
            }
            let encoding = tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
                session.encoding.rebuild_continuation(&history, &ids)
            })
            .map_err(|_| invalid())?;
            session.prefix_valid = false;
            session.state.read_snapshot(input)?;
            check(input.read(&mut [0])? == 0)?;
            session.encoding = encoding;
            session.prefix_valid = true;
            if let Err(error) = session.check_boundary(&history) {
                session.discard_candidate();
                return Err(error);
            }
            session.snapshot = Turn::Restored(history);
            Ok(())
        })
    }

    /// Check the request against a completed RAM turn or a private restore.
    /// The server supplies its identity and history comparison (incoming, saved).
    /// On success pass the suffix to reply. On failure use the original request
    /// with a fresh session. Never retry after generation starts.
    pub fn validate_continuation(
        &self,
        mut incoming: Vec<ChatMessage>,
        matches: impl FnOnce(&[ChatMessage], &[ChatMessage]) -> bool,
    ) -> Result<Vec<ChatMessage>, Vec<ChatMessage>> {
        let result = self.with_idle(|session, history| {
            let saved = match &mut session.snapshot {
                Turn::Restored(saved) => std::mem::take(saved),
                _ => std::mem::take(history),
            };
            let accepted = (|| {
                if !matches!(session.snapshot, Turn::Restored(_)) {
                    session.check_finished(&saved)?;
                }
                check(incoming.len() > saved.len() && matches(&incoming, &saved))?;
                session.prepare_continuation(&saved, &incoming[saved.len()..])?;
                Ok(saved.len())
            })();
            if accepted.is_ok() {
                *history = saved;
            } else {
                session.discard_candidate();
            }
            accepted
        });
        match result {
            Ok(count) => Ok(incoming.split_off(count)),
            Err(_) => Err(incoming),
        }
    }
}
