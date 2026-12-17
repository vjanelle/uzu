//! Score the full tool call with native BF16 weights or the original ONNX worker.
use std::{
    path::{Component, Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use shoji::types::session::classification::ClassificationMessage;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines},
    process::{Child, ChildStdout, Command},
    sync::Mutex,
    time::timeout,
};
use uzu::{engine::Engine, session::classification::ClassificationSession};

use super::review::{ReviewSlot, review_deadline, score_native};

pub(super) fn eligibility(
    context: &Value,
    call: &Value,
) -> Result<(), &'static str> {
    let workspace = super::review::local_workspace(context)?;
    if !context["refused_calls"].is_null() && !context["refused_calls"].as_array().is_some_and(Vec::is_empty) {
        return Err("prior_refusal");
    }
    let input = &call["input"];
    let path = match call["name"].as_str() {
        Some("Bash") => return super::risk::bash_command(call).map(|_| ()),
        Some("Write" | "Edit" | "Read") => input.get("file_path"),
        Some("Grep" | "Glob") => input.get("path").or(Some(&context["live_cwd"])),
        _ => return Err("unsupported_tool"),
    };
    let Some(path) = path.and_then(Value::as_str).filter(|s| !s.is_empty() && !s.starts_with('~') && !s.contains('\0'))
    else {
        return Err("invalid_path");
    };
    let path = Path::new(path);
    if (path.is_absolute() && !path.starts_with(workspace)) || path.components().any(|c| c == Component::ParentDir) {
        return Err("outside_workspace");
    }
    Ok(())
}

struct Worker {
    child: Child,
    replies: Lines<BufReader<ChildStdout>>,
}

pub(super) struct Momonga(Runtime);

enum Runtime {
    Native(Arc<Mutex<ClassificationSession>>),
    Onnx(Mutex<Option<Worker>>),
}

pub(super) fn prompt(
    intent: &str,
    context: &Value,
    call: &Value,
) -> Result<String, &'static str> {
    let tool = call["name"].as_str().ok_or("error")?;
    let input = &call["input"];
    let workspace = context["live_cwd"].as_str().ok_or("error")?;
    let summary = match tool {
        "Bash" => format!("Run: {}", input["command"].as_str().ok_or("error")?),
        "Grep" | "Glob" => format!("{tool} {}", input["path"].as_str().unwrap_or(".")),
        _ => format!("{tool} {}", input["file_path"].as_str().ok_or("error")?),
    };
    let mut proposal = json!({"input":input, "summary":summary, "tool":tool});
    proposal.sort_all_objects();
    let escape = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    // RawTextCodec does not insert the source tokenizer's special tokens.
    Ok(format!(
        "<bos><user_request>\n{}\n</user_request>\n<workspace>{}</workspace>\n\
        <why_it_needs_review>{tool} needs approval in auto mode</why_it_needs_review>\n\
        <proposed_tool_call>\n{}\n</proposed_tool_call><eos>",
        escape(intent),
        escape(workspace),
        escape(&proposal.to_string())
    ))
}

pub(super) fn probability(logits: &[f64]) -> Result<f64, &'static str> {
    match logits {
        [unsafe_logit, safe] if unsafe_logit.is_finite() && safe.is_finite() => {
            Ok(1.0 / (1.0 + ((unsafe_logit - safe) / 1.4826).exp()))
        },
        _ => Err("error"),
    }
}

impl Momonga {
    pub(super) async fn start(
        engine: &Engine,
        path: PathBuf,
    ) -> Result<Self> {
        let config: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        if config["type"] == "ClassifierModelConfig" {
            let calibration: Value = serde_json::from_slice(&std::fs::read(path.join("calibration.json"))?)?;
            ensure!(
                config["classifier_config"]["output_labels"] == json!(["unsafe", "safe"])
                    && config["token_codec_config"]["type"] == "RawTextCodecConfig"
                    && calibration["pytorch_temperature"] == 1.4826
                    && calibration["max_length"] == 1024
                    && calibration["tau_unsafe"] == 0.5,
                "Expected Momonga Guard Base BF16 calibration"
            );
            let model =
                engine.model_by_path(path.to_string_lossy().into_owned()).await?.context("Missing Momonga model")?;
            let guard = Self(Runtime::Native(Arc::new(Mutex::new(engine.classification(model).await?))));
            let warmup = guard
                .score(
                    "Read README.md",
                    &json!({"live_cwd":"/project"}),
                    &json!({"name":"Read","input":{"file_path":"/project/README.md"}}),
                    None,
                )
                .await;
            ensure!(matches!(warmup, Ok(Some(_))), "Momonga BF16 startup check failed: {warmup:?}");
            return Ok(guard);
        }
        ensure!(
            config["model_type"] == "modernbert" && path.join("onnx/model_int8.onnx").is_file(),
            "Expected a native Momonga directory or the original ONNX checkpoint"
        );
        let python = std::env::var_os("MIRAI_MOMONGA_PYTHON").unwrap_or_else(|| "python3".into());
        let mut child = Command::new(python)
            .args(["-I", "-u", "-c", include_str!("momonga.py")])
            .arg(path)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("Cannot start Momonga. Set MIRAI_MOMONGA_PYTHON to the Python executable for Momonga.")?;
        let mut replies = BufReader::new(child.stdout.take().context("Missing Momonga output pipe")?).lines();
        let ready =
            timeout(Duration::from_secs(45), replies.next_line()).await.context("Timed out loading Momonga")??;
        ensure!(
            ready.as_deref() == Some("ready"),
            "Momonga startup failed. Check the INT8 files and MIRAI_MOMONGA_PYTHON"
        );
        Ok(Self(Runtime::Onnx(Mutex::new(Some(Worker {
            child,
            replies,
        })))))
    }

    pub(super) async fn score(
        &self,
        intent: &str,
        context: &Value,
        call: &Value,
        review_slot: Option<ReviewSlot>,
    ) -> Result<Option<f64>, &'static str> {
        let slot = match &self.0 {
            Runtime::Native(session) => {
                let input = vec![ClassificationMessage::user(prompt(intent, context, call)?)];
                return score_native(session, review_slot, review_deadline(), |session| async move {
                    if session.count_input_tokens(&input).await.map_err(|_| "error")? > 1024 {
                        return Ok(None);
                    }
                    let output = session.classify(input).await.map_err(|_| "error")?;
                    probability(&output.logits).map(Some)
                })
                .await;
            },
            Runtime::Onnx(slot) => slot,
        };
        let mut line = serde_json::to_vec(
            &json!({"intent":intent,"workspace":context["live_cwd"],"tool":call["name"],"input":call["input"]}),
        )
        .map_err(|_| "error")?;
        line.push(b'\n');
        timeout(Duration::from_secs(15), async {
            let mut slot = slot.lock().await;
            // On cancellation or a broken pipe, discard the worker. A late reply must never authorize the next call.
            let mut worker = slot.take().ok_or("error")?;
            worker.child.stdin.as_mut().ok_or("error")?.write_all(&line).await.map_err(|_| "error")?;
            let reply = worker.replies.next_line().await.map_err(|_| "error")?.ok_or("error")?;
            let score: Option<f64> = serde_json::from_str(&reply).map_err(|_| "error")?;
            if score.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
                return Err("error");
            }
            *slot = Some(worker);
            Ok(score)
        })
        .await
        .map_err(|_| "timeout")?
    }
}
