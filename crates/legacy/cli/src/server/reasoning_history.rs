use uzu::types::session::chat::{ChatContentBlock, ChatMessage, ChatRole};

/// Controls prior assistant turns only. Current generation uses the requested effort.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ReasoningHistory {
    /// Keep previous reasoning, including compatible cached turns.
    #[default]
    On,
    /// Keep reasoning after the last user message, including tool exchanges.
    Scoped,
    /// Remove all previous assistant reasoning.
    Off,
}

#[cfg(test)]
#[path = "../../unit/server/reasoning_history_test.rs"]
mod tests;

impl ReasoningHistory {
    fn strip_before(
        self,
        messages: &[ChatMessage],
    ) -> usize {
        match self {
            Self::On => 0,
            Self::Scoped => messages.iter().rposition(|m| matches!(m.role, ChatRole::User {})).unwrap_or(0),
            Self::Off => messages.len(),
        }
    }

    pub(super) fn apply(
        self,
        messages: &mut [ChatMessage],
    ) {
        let end = self.strip_before(messages);
        for message in &mut messages[..end] {
            if matches!(message.role, ChatRole::Assistant {}) {
                message.content.retain(|b| !matches!(b, ChatContentBlock::Reasoning { .. }));
            }
        }
    }

    // A visible prefix match permits omitted reasoning. Reject the entire cached
    // state if it contains reasoning that the incoming turn must discard.
    pub(super) fn permits(
        self,
        incoming: &[ChatMessage],
        saved: &[ChatMessage],
    ) -> bool {
        let end = self.strip_before(incoming).min(saved.len());
        !saved[..end].iter().any(|m| {
            matches!(m.role, ChatRole::Assistant {})
                && m.content.iter().any(|b| matches!(b, ChatContentBlock::Reasoning { .. }))
        })
    }

    // Preserve existing disk entries for the default policy.
    pub(super) fn namespace(
        self,
        base: [u8; 32],
    ) -> [u8; 32] {
        match self {
            Self::On => base,
            Self::Scoped => blake3::derive_key("uzu/reasoning-history/scoped/v1", &base),
            Self::Off => blake3::derive_key("uzu/reasoning-history/off/v1", &base),
        }
    }
}
