use std::borrow::Cow;

use shoji::types::{
    basic::TokenId,
    session::chat::{ChatContentBlock, ChatMessage, ChatRole},
};
use token_stream_parser::{
    Parser as _, ParserState as _, reduction::ReductionParserSection, token_stream::TokenStreamParser,
};

use super::{Error, HanashiEncodingImpl, config::HanashiConfig};

impl HanashiEncodingImpl {
    /// Append a rendered continuation without replacing any sampled prefix token IDs.
    /// Returns None without changing state when the history or message boundary is incompatible.
    pub fn try_append(
        &mut self,
        messages: &[ChatMessage],
    ) -> Result<Option<Vec<TokenId>>, Error> {
        let previous_len = self.state.messages.len();
        if messages.len() <= previous_len
            || !messages.last().is_some_and(|message| matches!(message.role, ChatRole::User {} | ChatRole::Tool {}))
            || !self.state.messages.last().is_some_and(|message| {
                matches!(message.role, ChatRole::Assistant {})
                    && !message.content.iter().any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. }))
            })
        {
            return Ok(None);
        }

        let has_preamble = self.config.rendering.jinja.preamble_control_key.is_some();
        let Some(last) = self.state.tokens.last().filter(|token| token.is_special) else {
            return Ok(None);
        };
        let boundary = if has_preamble {
            let Some((group, close)) = Self::completed_boundary(&self.parser) else {
                return Ok(None);
            };
            if last.id != close.id || last.value != close.value {
                return Ok(None);
            }
            Some((group.to_string(), close.value.clone()))
        } else if Some(last.id) == self.config.tokens.eos_token_id {
            None
        } else {
            return Ok(None);
        };
        let close = last.value.clone();
        let previous = self.fill_default_content(&self.state.messages)?;
        let messages = self.fill_default_content(messages)?;
        let (next_text, sentinel) = self.render_messages(&messages, true, None)?;
        let (mut previous_text, _) = self.render_messages(&previous, false, sentinel.as_deref())?;
        if let Some(boundary) = boundary {
            let Some(prefix_end) = self.rendered_boundary(&previous_text, &boundary, sentinel.as_deref())? else {
                return Ok(None);
            };
            previous_text.truncate(prefix_end);
        } else if !previous_text.ends_with(&close) {
            return Ok(None);
        }

        let Some(suffix) = next_text.strip_prefix(&previous_text) else {
            return Ok(None);
        };

        let suffix_ids = self.tokenize_rendered(suffix, sentinel.as_deref())?;
        if suffix_ids.is_empty() {
            return Ok(None);
        }

        // Build the candidate separately: parsing/validation errors must not damage the
        // encoding that still describes the live backend. Qwen4 starts a new
        // root frame after the verified close, including after tool results.
        let mut candidate = self.continuation_candidate(messages)?;
        if !has_preamble {
            candidate.validator.validate_next(&ChatRole::Assistant {})?;
            candidate.state.messages.push(ChatMessage::assistant());
        } else if !self.qwen4 {
            for token in &self.state.tokens {
                candidate.push_token_to_parser(token, true)?;
            }
        }
        candidate.tokenizer_decode_ids = self.tokenizer_decode_ids.clone();
        candidate.tokenizer_decode_prefix = self.tokenizer_decode_prefix.clone();
        candidate.tokenizer_decode_prefix_index = self.tokenizer_decode_prefix_index;
        for id in &suffix_ids {
            let token = candidate.resolve_token(*id, true)?;
            if has_preamble {
                candidate.push_token_to_parser(&token, true)?;
            }
            candidate.state.tokens.push(token);
        }
        if self.qwen4 {
            candidate.start_reply()?;
        }
        candidate.set_tool_context();
        candidate.parser.flush_extraction();
        candidate.update_messages_from_parser_state()?;
        // Commit only after all fallible work. Preserve the exact sampled IDs.
        self.state.tokens.append(&mut candidate.state.tokens);
        candidate.state.tokens = std::mem::take(&mut self.state.tokens);
        *self = candidate;

        Ok(Some(suffix_ids))
    }

    /// Reconstruct the validator, framing parser and streaming decoder without
    /// re-tokenizing model output. The sampled IDs can differ from a fresh render.
    pub(crate) fn rebuild_continuation(
        &self,
        messages: &[ChatMessage],
        ids: &[TokenId],
    ) -> Result<Self, Error> {
        let mut candidate = self.continuation_candidate(self.fill_default_content(messages)?)?;
        for &id in ids {
            if candidate.tokenizer.id_to_token(id).is_none() {
                return Err(Error::UnableToDecodeToken);
            }
            let token = candidate.resolve_token(id, true)?;
            candidate.push_token_to_parser(&token, true)?;
            candidate.state.tokens.push(token);
        }
        candidate.set_tool_context();
        candidate.parser.flush_extraction();
        candidate.update_messages_from_parser_state()?;
        if !candidate.has_completed_boundary() || candidate.state.messages.len() != messages.len() {
            return Err(Error::InvalidStreamedContent);
        }
        Ok(candidate)
    }

    pub(crate) fn has_completed_boundary(&self) -> bool {
        // The reduction parser marks nested groups finished on an ancestor
        // close, even when the model omitted the group's closing token.
        fn complete(section: &ReductionParserSection) -> bool {
            let ReductionParserSection::Group {
                name,
                open,
                close,
                sections,
                ..
            } = section
            else {
                return true;
            };
            if open.is_some() && close.is_none() {
                return false;
            }
            if name == "tool_call" {
                // Qwen4 extracts only complete parameters. Reject a partial
                // parameter instead of saving the remaining subset.
                let body: String =
                    sections.iter().flat_map(|part| part.tokens()).map(|token| token.value.as_str()).collect();
                let Some(call) = body.trim().strip_suffix("</function>") else {
                    return false;
                };
                let Some((_, mut rest)) = call.strip_prefix("<function=").and_then(|text| text.split_once('>')) else {
                    return false;
                };
                while !rest.trim().is_empty() {
                    let Some((_, after)) = rest
                        .trim_start()
                        .strip_prefix("<parameter=")
                        .and_then(|text| text.split_once('>'))
                        .filter(|(name, _)| !name.is_empty() && !name.contains('\n'))
                        .and_then(|(_, text)| text.split_once("</parameter>"))
                    else {
                        return false;
                    };
                    rest = after;
                }
            }
            sections.iter().all(complete)
        }

        self.pending_framing_tokens.is_empty()
            && self.config.rendering.jinja.preamble_control_key.is_some()
            && self.parser.reduction().state().sections.last().is_some_and(complete)
            && Self::completed_boundary(&self.parser).is_some_and(|(_, close)| {
                self.state
                    .tokens
                    .last()
                    .is_some_and(|last| last.is_special && last.id == close.id && last.value == close.value)
            })
    }

    fn continuation_candidate(
        &self,
        messages: Vec<ChatMessage>,
    ) -> Result<Self, Error> {
        let mut candidate = self.empty_copy()?;
        for message in &messages {
            candidate.validator.validate_next(&message.role)?;
        }
        candidate.state.messages = messages;
        Ok(candidate)
    }

    fn empty_copy(&self) -> Result<Self, Error> {
        let mut copy = Self::new(
            HanashiConfig::Custom {
                config: self.config.clone(),
            },
            self.tokenizer.clone(),
        )?;
        copy.qwen4 = self.qwen4;
        Ok(copy)
    }

    /// Locate the canonical counterpart of the sampled message's closing marker.
    /// Template-owned whitespace after that marker belongs to the new suffix.
    fn rendered_boundary(
        &self,
        text: &str,
        boundary: &(String, String),
        sentinel: Option<&str>,
    ) -> Result<Option<usize>, Error> {
        let mut rendered = self.empty_copy()?;
        let mut decoded = String::new();
        let mut end = None;
        for id in self.tokenize_rendered(text, sentinel)? {
            let token = rendered.resolve_token(id, true)?;
            decoded.push_str(&token.value);
            rendered.push_token_to_parser(&token, true)?;
            if let Some((group, close)) = Self::completed_boundary(&rendered.parser)
                && group == boundary.0
                && close.value == boundary.1
                && token.is_special
                && token.id == close.id
                && token.value == close.value
            {
                end = Some(decoded.len());
            }
        }
        let plain_text = match (sentinel, self.config.tokens.image_pad_token.as_deref()) {
            (Some(sentinel), Some(pad)) if text.contains(sentinel) => Cow::Owned(text.replace(sentinel, pad)),
            _ => Cow::Borrowed(text),
        };
        // A normalizing tokenizer or a template without the corresponding completed
        // message cannot supply a safe byte boundary for splicing.
        Ok(end
            .filter(|&plain_end| decoded == plain_text && plain_text[plain_end..].chars().all(char::is_whitespace))
            .map(|plain_end| text.len() - (plain_text.len() - plain_end)))
    }

    /// A closed root group, not merely a completed section inside an open message.
    fn completed_boundary(parser: &TokenStreamParser) -> Option<(&str, &token_stream_parser::types::Token)> {
        match parser.reduction().state().sections.last()? {
            ReductionParserSection::Group {
                name,
                close: Some(close),
                finished: true,
                ..
            } => Some((name, close)),
            _ => None,
        }
    }
}
