use clap::Parser;
use shoji::types::basic::ReasoningEffort;

use super::*;
use crate::{Cli, Commands};

#[test]
fn history_policy_defaults_to_on_and_partitions_snapshots() {
    let parse = |args: &[&str]| {
        let cli = Cli::try_parse_from(["cli", "server", "--model", "local"].into_iter().chain(args.iter().copied()))?;
        let Some(Commands::Server {
            preserve_thinking,
            ..
        }) = cli.command
        else {
            unreachable!()
        };
        Ok::<_, clap::Error>(preserve_thinking)
    };
    let base = [7; 32];
    assert_eq!(parse(&[]).unwrap(), ReasoningHistory::On);
    assert_eq!(parse(&["--preserve-thinking", "on"]).unwrap().namespace(base), base);
    let scoped = parse(&["--preserve-thinking=scoped"]).unwrap().namespace(base);
    let off = parse(&["--preserve-thinking", "off"]).unwrap().namespace(base);
    assert!(base != scoped && base != off && scoped != off);
    assert!(parse(&["--preserve-thinking", "unknown"]).is_err());
}

#[test]
fn only_assistant_reasoning_changes_across_a_tool_round() {
    use crate::server::chat_tool_calls::tool_call_result_block;
    let answer = ChatMessage::assistant().with_text("<think>literal text</think>".into());
    let call = ChatMessage::assistant().with_tool_call(shoji::types::basic::ToolCall {
        identifier: Some("id".into()),
        name: "read".into(),
        arguments: serde_json::json!({"path":"foo"}).into(),
    });
    let visible = vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::High),
        ChatMessage::user().with_text("first".into()),
        answer,
        ChatMessage::user().with_text("next".into()),
        call,
        ChatMessage::tool().with_block(tool_call_result_block("id", "result".into())),
    ];
    let mut original = visible.clone();
    original[2] = original[2].clone().with_reasoning("previous".into());
    original[4] = original[4].clone().with_reasoning("active".into());
    for policy in [ReasoningHistory::On, ReasoningHistory::Scoped, ReasoningHistory::Off] {
        let mut filtered = original.clone();
        policy.apply(&mut filtered);
        policy.apply(&mut filtered);
        let mut expected = visible.clone();
        if policy == ReasoningHistory::On {
            expected[2] = original[2].clone();
        }
        if policy != ReasoningHistory::Off {
            expected[4] = original[4].clone();
        }
        assert_eq!(filtered, expected);
        assert!(policy.permits(&filtered, &filtered));
        assert_eq!(policy.permits(&filtered, &original), policy == ReasoningHistory::On);
    }
    let mut active = original.clone();
    ReasoningHistory::Scoped.apply(&mut active);
    assert!(ReasoningHistory::Scoped.permits(&visible, &active));
    let mut next = visible;
    next.push(ChatMessage::user().with_text("new round".into()));
    assert!(!ReasoningHistory::Scoped.permits(&next, &active));
}
