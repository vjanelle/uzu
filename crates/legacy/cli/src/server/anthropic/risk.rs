//! Score Bash text with a native Uzu decision session or a private GGUF worker.
use shoji::types::session::decision::{DecisionAnswer, DecisionInput, DecisionQuestion};
use std::{path::PathBuf, sync::Arc, time::Duration};
use tokio::sync::Mutex;
use uzu::{engine::Engine, session::decision::DecisionSession};

use super::review::{ReviewSlot, review_deadline, score_native};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Scores {
    pub risky: f64,
    pub needs_review: f64,
}

impl Scores {
    pub(super) fn parse(reply: &Value) -> Result<Self, &'static str> {
        let probability = |key: &str| {
            let answer = &reply["answers"][key];
            if answer["type"] != "noul" {
                return Err("error");
            }
            answer["noul"].as_f64().filter(|p| (0.0..=1.0).contains(p)).ok_or("error")
        };
        Ok(Self {
            risky: probability("risky")?,
            needs_review: probability("needs_review")?,
        })
    }
}

pub(super) fn bash_command(call: &Value) -> Result<Option<&str>, &'static str> {
    if call["name"] != "Bash" {
        return Ok(None);
    }
    let input = &call["input"];
    if !matches!(input["dangerouslyDisableSandbox"], Value::Null | Value::Bool(false)) {
        return Err("refused");
    }
    let command = input["command"].as_str().filter(|s| !s.trim().is_empty() && !s.contains('\0')).ok_or("error")?;
    Ok(Some(command))
}

pub(super) struct CommandRisk(Runtime);

enum Runtime {
    Native {
        session: Arc<Mutex<DecisionSession>>,
        questions: Vec<DecisionQuestion>,
    },
    Gguf(Gguf),
}

struct Gguf {
    client: reqwest::Client,
    questions: Value,
    // Drop the worker before removing its socket directory.
    _worker: tokio::process::Child,
    _directory: tempfile::TempDir,
}

impl CommandRisk {
    pub(super) async fn start(
        engine: &Engine,
        path: PathBuf,
    ) -> Result<Self> {
        let runtime = if path.is_dir() {
            let config: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
            ensure!(
                config["decision"]["codes"] == json!(["no", "yes"])
                    && config["decision"]["rows_per_code"] == json!([3, 2]),
                "Expected the native Yannelli v1.5 binary readout"
            );
            let file: Value = serde_json::from_slice(&std::fs::read(path.join("questions.json"))?)?;
            let mut questions = Vec::new();
            for key in ["risky", "needs_review"] {
                let q = &file["questions"][key];
                ensure!(q["type"] == "noul", "Expected a yes/no {key} question");
                questions.push(DecisionQuestion::YesNo {
                    instructions: Some(q["instructions"].as_str().context("Missing instructions")?.into()),
                    yes_description: Some(q["criteria"]["true"].as_str().context("Missing yes criterion")?.into()),
                    no_description: Some(q["criteria"]["false"].as_str().context("Missing no criterion")?.into()),
                });
            }
            let model =
                engine.model_by_path(path.to_string_lossy().into_owned()).await?.context("Missing Yannelli model")?;
            Runtime::Native {
                session: Arc::new(Mutex::new(engine.decision(model).await?)),
                questions,
            }
        } else {
            Runtime::Gguf(Gguf::start(path).await?)
        };
        let risk = Self(runtime);
        risk.score("pwd", None)
            .await
            .map_err(|reason| anyhow::anyhow!("Command risk startup check failed ({reason})"))?;
        Ok(risk)
    }

    pub(super) async fn score(
        &self,
        command: &str,
        slot: Option<ReviewSlot>,
    ) -> Result<Scores, &'static str> {
        let state = json!({"command":command, "shell":"bash"});
        if state.to_string().len() > 3500 {
            return Err("input_too_long");
        }
        match &self.0 {
            Runtime::Gguf(worker) => worker.score(state).await,
            Runtime::Native {
                session,
                questions,
            } => {
                let input = DecisionInput {
                    state: serde_json::to_string_pretty(&state).map_err(|_| "error")?,
                    questions: questions.clone(),
                };
                let output = score_native(session, slot, review_deadline(), |session| async move {
                    session.decide(input).await.map_err(|_| "error")
                })
                .await?;
                let probability = |answer: &DecisionAnswer| match answer {
                    DecisionAnswer::YesNo {
                        yes_probability,
                    } if (0.0..=1.0).contains(yes_probability) => Ok(*yes_probability),
                    _ => Err("error"),
                };
                let [risk, review] = output.results.as_slice() else {
                    return Err("error");
                };
                Ok(Scores {
                    risky: probability(&risk.answer)?,
                    needs_review: probability(&review.answer)?,
                })
            },
        }
    }
}

impl Gguf {
    #[cfg(not(unix))]
    pub(super) async fn start(_: PathBuf) -> Result<Self> {
        anyhow::bail!("--command-risk-model requires Unix domain sockets")
    }

    #[cfg(unix)]
    pub(super) async fn start(path: PathBuf) -> Result<Self> {
        use std::{fs, os::unix::fs::PermissionsExt, process::Stdio};
        use tokio::{
            process::Command,
            time::{sleep, timeout},
        };

        ensure!(path.is_file(), "Missing command risk GGUF: {}", path.display());
        let file = path.with_file_name("questions.json");
        let questions: Value =
            serde_json::from_slice(&fs::read(&file).with_context(|| format!("Read {}", file.display()))?)?;
        let questions = &questions["questions"];
        for key in ["risky", "needs_review"] {
            ensure!(
                questions[key]["type"] == "noul" && questions[key]["instructions"].is_string(),
                "Invalid {key} question in {}",
                file.display()
            );
        }
        // Keep the path short enough for sockaddr_un on macOS. Only this user can access the socket.
        let directory =
            tempfile::Builder::new().prefix("mirai-").permissions(fs::Permissions::from_mode(0o700)).tempdir()?;
        let socket = directory.path().join("r.sock");
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .unix_socket(socket.clone())
            .timeout(Duration::from_secs(15))
            .build()?;
        let executable = std::env::var_os("MIRAI_LLAMA_SERVER").unwrap_or_else(|| "llama-server".into());
        let mut worker = Command::new(executable);
        // Do not inherit provider keys, proxy settings, or llama.cpp server overrides.
        worker.env_clear();
        for name in ["HOME", "PATH", "TMPDIR"] {
            if let Some(value) = std::env::var_os(name) {
                worker.env(name, value);
            }
        }
        let mut worker = worker
            .arg("-m")
            .arg(path)
            .arg("--host")
            .arg(socket)
            .args(["--offline", "--no-webui", "--no-context-shift", "-c", "4096", "-np", "1", "--log-disable"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .context("Start llama-server for Bash checks. Set MIRAI_LLAMA_SERVER to its executable path")?;
        timeout(Duration::from_secs(60), async {
            loop {
                if let Some(status) = worker.try_wait()? {
                    anyhow::bail!("llama-server exited during command risk startup ({status})");
                }
                if client.get("http://localhost/health").send().await.is_ok_and(|r| r.status().is_success()) {
                    return Ok::<_, anyhow::Error>(());
                }
                sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .context("Timed out starting the command risk model")??;
        Ok(Self {
            client,
            questions: json!({"risky":questions["risky"],"needs_review":questions["needs_review"]}),
            _worker: worker,
            _directory: directory,
        })
    }

    async fn score(
        &self,
        state: Value,
    ) -> Result<Scores, &'static str> {
        let response = self
            .client
            .post("http://localhost/v1/systemone")
            .json(&json!({"state":state,"questions":self.questions}))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| {
                if e.is_timeout() {
                    "timeout"
                } else {
                    "error"
                }
            })?;
        Scores::parse(&response.json::<Value>().await.map_err(|_| "error")?)
    }
}
