//! The Qwen4 parser recognizes tool calls by special token ID. Keep free text
//! and reasoning unrestricted, then bind each function to its own XML arguments.
use std::sync::OnceLock;

use serde_json::{Value, json};
use shoji::types::basic::{ToolDescription, ToolNamespace};
use tokenizers::Tokenizer;
use uzu_engine::engine::language_model::grammar::{Grammar, StructuralTagCompiler};

#[derive(Default)]
pub(super) struct Qwen4ToolGrammars {
    compiler: OnceLock<Result<StructuralTagCompiler, String>>,
}

impl Qwen4ToolGrammars {
    pub(super) fn for_request(
        &self,
        tokenizer: &Tokenizer,
        stop_ids: &[i32],
        namespaces: &[ToolNamespace],
    ) -> Result<Option<Grammar>, String> {
        if namespaces.iter().all(|ns| ns.tools.is_empty()) {
            return Ok(None);
        }
        let marker = |tag: &str| tokenizer.token_to_id(tag).ok_or_else(|| format!("Missing Qwen4 token {tag}"));
        let open = marker("<tool_call>")?;
        let close = marker("</tool_call>")?;
        let mut tags = Vec::new();
        for ToolDescription::Function {
            tool_function: function,
        } in namespaces.iter().flat_map(|ns| &ns.tools)
        {
            let schema = match &function.parameters {
                Some(parameters) => serde_json::from_str::<Value>(&parameters.json)
                    .map_err(|error| format!("Invalid parameters for {}: {error}", function.name))?,
                None => json!({"type":"object","properties":{},"additionalProperties":false}),
            };
            tags.push(json!({
                "type":"tag",
                "begin":{"type":"token","token":open},
                "end":{"type":"token","token":close},
                "content":{
                    "type":"tag",
                    "begin":format!("\n<function={}>\n", function.name),
                    "content":{"type":"json_schema","style":"qwen_xml","json_schema":schema},
                    "end":"</function>\n"
                }
            }));
        }
        // XGrammar keys the compiled grammar by this entire document. Tool
        // selection and schema changes must never reuse a previous call's mask.
        let document = json!({"format":{
            "type":"token_triggered_tags","trigger_tokens":[open],"tags":tags
        }});
        let compiler = self
            .compiler
            .get_or_init(|| StructuralTagCompiler::new(tokenizer, stop_ids).map_err(|error| error.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        compiler.compile(&document.to_string()).map(Some).map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use tokenizers::models::wordlevel::WordLevel;

    use super::*;

    const EOS: &str = "<|im_end|>";
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    const ANSWER: &str = "answer";
    const THINK_END: &str = "</think>";
    const READ: &str = "\n<function=read_file>\n";
    const GREP: &str = "\n<function=grep_search>\n";
    const OTHER: &str = "\n<function=other>\n";
    const FILE_PATH: &str = "<parameter=file_path>\na\n</parameter>\n";
    const PATH: &str = "<parameter=path>\na\n</parameter>\n";
    const OFFSET: &str = "<parameter=offset>\n355\n</parameter>\n";
    const INVALID_OFFSET: &str = "<parameter=offset>\nwrong\n</parameter>\n";
    const END: &str = "</function>\n";
    const PING: &str = "\n<function=ping>\n";
    const TOKENS: &[&str] =
        &[EOS, OPEN, CLOSE, ANSWER, THINK_END, READ, GREP, OTHER, FILE_PATH, PATH, OFFSET, INVALID_OFFSET, END, PING];

    fn tokenizer() -> Tokenizer {
        let vocab = TOKENS.iter().enumerate().map(|(id, text)| (text.to_string(), id as u32)).collect();
        Tokenizer::new(WordLevel::builder().vocab(vocab).build().unwrap())
    }

    fn tools(key: &str) -> ToolNamespace {
        serde_json::from_value(json!({"name":"functions","tools":[
            {"type":"function","function":{"name":"read_file","description":"","parameters":{
                "type":"object","properties":{(key):{"type":"string"},"offset":{"type":"integer"}},"required":[key]
            }}},
            {"type":"function","function":{"name":"grep_search","description":"","parameters":{
                "type":"object","properties":{"path":{"type":"string"}},"required":["path"]
            }}},
            {"type":"function","function":{"name":"ping","description":""}}
        ]}))
        .unwrap()
    }

    fn id(token: &str) -> u64 {
        TOKENS.iter().position(|&text| text == token).unwrap() as u64
    }

    fn allowed(
        grammar: &mut Grammar,
        token: &str,
    ) -> bool {
        let mut mask = [0];
        !grammar.next_bitmask(&mut mask) || mask[0] & (1 << id(token)) != 0
    }

    fn accept(
        grammar: &mut Grammar,
        tokens: &[&str],
    ) {
        for &token in tokens {
            assert!(allowed(grammar, token), "masked {token:?}");
            grammar.accept_token(id(token)).unwrap();
        }
    }

    #[test]
    fn qwen4_tools_only_constrain_calls_and_respect_each_schema() {
        let cache = Qwen4ToolGrammars::default();
        let t = tokenizer();
        assert!(cache.for_request(&t, &[0], &[]).unwrap().is_none());
        assert!(cache.compiler.get().is_none());
        let mut grammar = cache.for_request(&t, &[0], &[tools("file_path")]).unwrap().unwrap();
        accept(&mut grammar, &[ANSWER, THINK_END, ANSWER]);
        assert!(allowed(&mut grammar, EOS));
        accept(&mut grammar, &[OPEN]);
        assert!(!allowed(&mut grammar, OTHER));
        assert!(!allowed(&mut grammar, EOS));
        accept(&mut grammar, &[READ]);
        assert!(!allowed(&mut grammar, PATH));
        assert!(!allowed(&mut grammar, END));
        assert!(grammar.accept_token(id(PATH)).is_err());
        accept(&mut grammar, &[FILE_PATH]);
        assert!(!allowed(&mut grammar, INVALID_OFFSET));
        accept(&mut grammar, &[OFFSET, END, CLOSE, ANSWER, OPEN, GREP]);
        assert!(!allowed(&mut grammar, FILE_PATH));
        accept(&mut grammar, &[PATH, END, CLOSE, OPEN, PING, END, CLOSE, EOS]);
        assert!(grammar.is_terminated());
    }

    #[test]
    fn qwen4_tools_do_not_restore_removed_functions_from_the_cache() {
        let cache = Qwen4ToolGrammars::default();
        let t = tokenizer();
        let mut active = [tools("file_path")];
        let mut initial = cache.for_request(&t, &[0], &active).unwrap().unwrap();
        accept(&mut initial, &[OPEN, READ, FILE_PATH, END, CLOSE, EOS]);
        active[0].tools.remove(0);
        let mut reduced = cache.for_request(&t, &[0], &active).unwrap().unwrap();
        accept(&mut reduced, &[OPEN]);
        assert!(!allowed(&mut reduced, READ));
        accept(&mut reduced, &[GREP, PATH, END, CLOSE, EOS]);
        assert!(cache.for_request(&t, &[0], &[]).unwrap().is_none());
    }

    #[test]
    fn qwen4_tools_reset_on_schema_change_and_rollback_across_the_trigger() {
        let cache = Qwen4ToolGrammars::default();
        let t = tokenizer();
        let mut first = cache.for_request(&t, &[0], &[tools("file_path")]).unwrap().unwrap();
        accept(&mut first, &[OPEN, READ, FILE_PATH]);
        first.rollback(3);
        accept(&mut first, &[ANSWER, OPEN, READ]);
        assert!(!allowed(&mut first, PATH));

        let mut changed = cache.for_request(&t, &[0], &[tools("path")]).unwrap().unwrap();
        accept(&mut changed, &[OPEN, READ, PATH, END, CLOSE, EOS]);
        let mut again = cache.for_request(&t, &[0], &[tools("file_path")]).unwrap().unwrap();
        accept(&mut again, &[OPEN, READ]);
        assert!(!allowed(&mut again, PATH));
        accept(&mut again, &[FILE_PATH, END, CLOSE, EOS]);
        accept(&mut first, &[FILE_PATH, END, CLOSE, EOS]);
    }
}
