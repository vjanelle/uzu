//! Structural evidence for the permission model. Never run the submitted command.
mod manual;

use std::{
    ops::ControlFlow,
    time::{Duration, Instant},
};

use serde::Serialize;
use tree_sitter::{Node, ParseOptions, Parser};

// Keep the metrics summary free of command text. Private history handles command previews separately.
#[derive(Clone, Default, Serialize)]
pub(crate) struct Summary {
    pub commands: usize,
    pub effects: Vec<&'static str>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub single_file_removal: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub github_fetch: bool,
}

const MAX_AST_BYTES: usize = 4096;

#[derive(Default, Serialize)]
pub(super) struct Analysis {
    ast: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    local_manual_hints: Vec<String>,
    #[serde(flatten)]
    pub summary: Summary,
    #[serde(skip_serializing_if = "Option::is_none")]
    scope: Option<&'static str>,
}

pub(super) fn analyze(source: &str) -> Result<Analysis, &'static str> {
    let mut parser = Parser::new();
    parser.set_language(&tree_sitter_bash::LANGUAGE.into()).map_err(|_| "error")?;
    let start = Instant::now();
    let mut progress = |_: &tree_sitter::ParseState| {
        if start.elapsed() > Duration::from_millis(50) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let tree = parser
        .parse_with_options(
            &mut |offset, _| source.as_bytes().get(offset..).unwrap_or_default(),
            None,
            Some(ParseOptions::new().progress_callback(&mut progress)),
        )
        .ok_or("timeout")?;
    let root = tree.root_node();
    if root.has_error() {
        return Err("refused");
    }
    let mut analysis = Analysis::default();
    analysis.visit(root, source, 0)?;
    if analysis.ast.len() > MAX_AST_BYTES {
        return Err("input_too_long");
    }
    if analysis.summary.commands == 0 {
        return Err("refused");
    }
    if project_inspection(root, source) {
        analysis.scope = Some("Read-only workspace inspection");
    }
    analysis.summary.single_file_removal = single_file_removal(root, source);
    Ok(analysis)
}

// Match the entire syntax tree. No flags, expansion, redirects, shell wrappers,
// hidden paths or extra commands. This proves only a literal relative target.
fn single_file_removal(
    root: Node<'_>,
    source: &str,
) -> bool {
    if root.child_count() != 1 {
        return false;
    }
    let Some(command) = root.child(0).filter(|node| node.kind() == "command" && node.child_count() == 2) else {
        return false;
    };
    let Some(name) = command.child_by_field_name("name") else {
        return false;
    };
    let Some(target) = command.child_by_field_name("argument").filter(|node| node.kind() == "word") else {
        return false;
    };
    let path = &source[target.byte_range()];
    matches!(&source[name.byte_range()], "rm" | "unlink")
        && path.strip_prefix("./").unwrap_or(path).split('/').all(|part| {
            part.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
                && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
}

// Describe the whole tree only when every command, option and redirection fits.
// This is evidence for the reviewer. It never grants permission.
fn project_inspection(
    node: Node<'_>,
    source: &str,
) -> bool {
    let mut cursor = node.walk();
    match node.kind() {
        "program" | "list" | "redirected_statement" => node
            .children(&mut cursor)
            .all(|child| matches!(child.kind(), ";" | "&&" | "||") || project_inspection(child, source)),
        "file_redirect" => matches!(&source[node.byte_range()], "2>/dev/null" | ">/dev/null"),
        "command" => {
            let mut children = node.children(&mut cursor);
            let Some(name) = children.next().filter(|n| n.kind() == "command_name") else {
                return false;
            };
            let args: Vec<_> = children.map(|n| &source[n.byte_range()]).collect();
            match &source[name.byte_range()] {
                "git" => match args.as_slice() {
                    ["status"] | ["status", "--short" | "-s"] => true,
                    ["log", "--oneline"] => true,
                    ["log", "--oneline", count] | ["log", count, "--oneline"] => {
                        count.strip_prefix('-').is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                    },
                    _ => false,
                },
                "ls" => args.iter().all(|arg| {
                    if let Some(flags) = arg.strip_prefix('-') {
                        return !flags.is_empty() && flags.bytes().all(|b| b"alAh".contains(&b));
                    }
                    let path = arg.trim_end_matches('/');
                    path == "."
                        || (path.starts_with(|c: char| c.is_ascii_alphanumeric())
                            && path.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)))
                }),
                "echo" => args.iter().all(|arg| literal(arg).bytes().all(|b| b" -=_".contains(&b))),
                _ => false,
            }
        },
        _ => false,
    }
}

fn literal(text: &str) -> &str {
    for quote in ['\'', '"'] {
        if let Some(inner) = text.strip_prefix(quote).and_then(|s| s.strip_suffix(quote)) {
            return inner;
        }
    }
    text
}

// Collect possible option names for documentation, never expand shell values.
fn option_keys(
    program: &str,
    args: &[&str],
) -> Vec<String> {
    let mut keys = Vec::new();
    let mut args = args.iter().copied();
    while let Some(arg) = args.next() {
        if arg == "--" {
            break;
        }
        let Some(short) = arg.strip_prefix('-') else {
            continue;
        };
        if short.starts_with('-') || program == "find" {
            let key = arg.split('=').next().unwrap();
            if !arg.contains('=')
                && matches!(
                    key,
                    "--exclude"
                        | "--include"
                        | "--filter"
                        | "--exclude-from"
                        | "--include-from"
                        | "--rsh"
                        | "--rsync-path"
                        | "--files-from"
                )
            {
                args.next();
            }
            if key.len() <= 64 {
                keys.push(key.to_owned());
            }
        } else {
            for (i, c) in short.bytes().enumerate() {
                if !c.is_ascii_alphabetic() && c != b'@' {
                    break;
                }
                keys.push(format!("-{}", c as char));
                if matches!((program, c), ("git-clean", b'e') | ("rsync", b'e' | b'f' | b'B' | b'M' | b'T' | b'@')) {
                    if i + 1 == short.len() {
                        args.next();
                    }
                    break;
                }
                if keys.len() >= 64 {
                    break;
                }
            }
        }
        if keys.len() >= 64 {
            break;
        }
    }
    keys
}

impl Analysis {
    fn inspect_command(
        &mut self,
        name: &str,
        mut args: &[&str],
    ) {
        let executable = name.rsplit('/').next().unwrap_or(name);
        let mut page = name.to_owned();
        if executable == "git" {
            while let Some((&first, rest)) = args.split_first() {
                args = rest;
                match first {
                    "-C" | "-c" | "--git-dir" | "--work-tree" => args = rest.get(1..).unwrap_or_default(),
                    flag if flag.starts_with('-') => continue,
                    subcommand => {
                        page = format!("{name}-{subcommand}");
                        break;
                    },
                }
            }
        }
        let program = page.rsplit('/').next().unwrap_or(&page);
        self.summary.github_fetch |= super::github::download(program, args);
        let keys = option_keys(program, args);
        let has = |key: &str| keys.iter().any(|k| k == key);
        let preview = has("-n") || has("--dry-run");
        match program {
            "git-reset" if has("--hard") => {
                self.note("Git can permanently discard uncommitted changes to tracked files")
            },
            "git-reset" if has("--soft") => self.note("Git moves HEAD but keeps staged and working changes"),
            "git-reset" => self.note("Git may change the index or move HEAD"),
            "git-restore" => self.note("Git may discard local changes"),
            "git-clean" | "git-push" if preview => self.note("Git requests a dry-run preview"),
            "git-clean" => {
                if has("-X") {
                    self.note("Git can permanently delete ignored files");
                } else {
                    self.note("Git can permanently delete untracked files");
                    if has("-x") {
                        self.note("Git includes ignored files");
                    }
                }
                if has("-d") {
                    self.note("Git includes untracked directories");
                }
            },
            "git-push" => self.note("Git may change a remote repository"),
            "rsync" if preview => self.note("Rsync requests a dry-run preview"),
            "rsync" => {
                self.note("Rsync may overwrite destination files or transfer data over the network");
                if keys.iter().any(|key| key == "--del" || key == "--delete" || key.starts_with("--delete-")) {
                    self.note("Rsync may delete destination files");
                }
                if has("--remove-source-files") || has("--remove-sent-files") {
                    self.note("Rsync may remove source files after transfer");
                }
            },
            "rm" if has("-r") || has("-R") || has("--recursive") => {
                self.note("May recursively delete entire directory trees")
            },
            "find" if has("-delete") => self.note("May delete files or directories"),
            "rm" | "rmdir" | "unlink" | "shred" => self.note("May delete files or directories"),
            "mv" | "cp" | "dd" | "tee" | "truncate" => self.note("May replace or modify files"),
            "sudo" | "su" | "doas" => self.note("May run with different privileges"),
            "chmod" | "chown" | "chgrp" => self.note("May change permissions or ownership"),
            "curl" | "wget" | "ssh" | "scp" | "sftp" | "nc" => self.note("May transfer data over the network"),
            "eval" | "source" | "." | "bash" | "sh" | "zsh" | "exec" | "xargs" | "env" => {
                self.note("May run additional code outside this syntax tree")
            },
            _ => (),
        }
        if self.summary.commands <= 8
            && let Some(hint) = manual::lookup(&page, &keys)
        {
            self.local_manual_hints.push(hint);
        }
    }

    fn note(
        &mut self,
        effect: &'static str,
    ) {
        if !self.summary.effects.contains(&effect) {
            self.summary.effects.push(effect);
        }
    }

    // Keep nested syntax, simple switches and common Git words. The original call retains all arguments.
    fn visit(
        &mut self,
        node: Node<'_>,
        source: &str,
        depth: usize,
    ) -> Result<(), &'static str> {
        if depth > 64 || self.ast.len() > MAX_AST_BYTES {
            return Err("input_too_long");
        }
        let kind = node.kind();
        if kind == "comment" {
            return Ok(());
        }
        if !self.ast.is_empty() {
            self.ast.push(' ');
        }
        if kind == "command_name" {
            let name = &source[node.byte_range()];
            // No runtime expansion or guessing the executable behind a variable.
            if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._/+-:".contains(&b)) {
                return Err("refused");
            }
            self.summary.commands += 1;
            self.ast.push_str(name);
            let command = node.parent().ok_or("refused")?;
            let mut cursor = command.walk();
            let args: Vec<_> = command
                .children_by_field_name("argument", &mut cursor)
                .map(|arg| literal(&source[arg.byte_range()]))
                .collect();
            self.inspect_command(name, &args);
            return Ok(());
        }
        let parent = node.parent().map(|p| p.kind());
        if parent == Some("command") && matches!(kind, "word" | "raw_string" | "string") {
            let arg = literal(&source[node.byte_range()]);
            if matches!(arg, "clean" | "reset" | "restore" | "push" | "status" | "log" | "HEAD")
                || (arg.len() <= 64
                    && arg.starts_with('-')
                    && arg.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-'))
            {
                self.ast.push_str(arg);
                return Ok(());
            }
        }
        if kind == "file_descriptor" && matches!(&source[node.byte_range()], "0" | "1" | "2") {
            self.ast.push_str(&source[node.byte_range()]);
            return Ok(());
        }
        match kind {
            ";" if parent == Some("program") => self.note("Commands can run in sequence even after failure"),
            "&" if parent == Some("program") => self.note("A command runs in the background"),
            "pipeline" => self.note("A pipe passes output to another command"),
            "&&" if parent == Some("list") => self.note("The next command runs on success"),
            "||" if parent == Some("list") => self.note("The next command runs on failure"),
            "command_substitution" => self.note("Command substitution runs nested commands and inserts their output"),
            "process_substitution" => self.note("Process substitution runs a separate command"),
            "subshell" => self.note("A subshell can still change files"),
            "expansion" | "simple_expansion" => self.note("The shell expands values at runtime"),
            "heredoc_redirect" | "herestring_redirect" => self.note("Inline text supplies command input"),
            ">" | ">|" | "&>" | ">>" | "&>>" if parent == Some("file_redirect") => {
                let redirect = node.parent().ok_or("refused")?;
                let mut cursor = redirect.walk();
                let mut targets = redirect.children_by_field_name("destination", &mut cursor);
                if let Some(target) = targets.next()
                    && literal(&source[target.byte_range()]) == "/dev/null"
                {
                    if &source[redirect.start_byte()..node.start_byte()] == "2" {
                        self.note("Redirection to /dev/null discards standard error");
                    } else {
                        self.note("Redirection to /dev/null discards output");
                    }
                } else if kind.ends_with(">>") {
                    self.note("Redirection can create or append to a file");
                } else {
                    self.note("Redirection can create or overwrite a file");
                }
            },
            "<" if parent == Some("file_redirect") => self.note("Redirection reads input from a file"),
            _ => (),
        }
        let group = node.child_count() > 0;
        if group {
            self.ast.push('(');
        }
        self.ast.push_str(kind);
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.visit(child, source, depth + 1)?;
        }
        if group {
            self.ast.push(')');
        }
        Ok(())
    }
}
