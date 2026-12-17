use std::{net::IpAddr, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressStyle};
use rocket::{Config, config::LogLevel, routes};
use tokio::sync::Mutex;
use uzu::{
    engine::{Engine, EngineConfig},
    session::chat::ChatInstanceKind,
    storage::DownloadPhase,
    types::{basic::SamplingSeed, model::ModelSpecialization, session::chat::ChatConfig},
};

use crate::{
    common::thinking::ThinkingSupport,
    server::{
        ChatState, DecisionState, ServerState, anthropic,
        dashboard::{self, Dashboard},
        handle_chat_completions, handle_decisions, handle_models, handle_system_one,
        log::{self, FileLogger, RequestLoggingFairing},
        pool::Pool,
        request_info::{ServerKey, unauthorized},
        state::ChatSlot,
        web_search,
    },
};

pub async fn run_server(
    model: String,
    host: String,
    port: u16,
    max_parallel: usize,
    queue_depth: usize,
    prefix_cache_mib: usize,
    prefix_cache: bool,
    verbose_file_logs: bool,
    seed: Option<i64>,
    permission_model: Option<String>,
    command_risk_model: Option<PathBuf>,
    momonga_model: Option<PathBuf>,
    measure_energy: bool,
) -> Result<()> {
    let key = match std::env::var("MIRAI_SERVER_API_KEY") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    let server_key = ServerKey::new(key)?;
    let file_logger = if verbose_file_logs {
        let cache_dir = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .or_else(|| dirs::home_dir().map(|path| path.join(".cache")))
            .context("Failed to resolve cache directory")?;
        let logs_dir_path = cache_dir.join("mirai").join("server").join("logs");
        Some(FileLogger::new(logs_dir_path)?)
    } else {
        None
    };
    log::init(tracing::Level::INFO, file_logger.clone(), tracing::Level::DEBUG)?;

    let engine_config = EngineConfig::from_env().with_measure_energy(measure_energy);
    let engine = Engine::new(engine_config).await.context("Failed to create engine")?;

    let resolved = engine.resolve_model(model.clone()).await?.with_context(|| format!("Model not found: {model}"))?;

    if permission_model.is_some() && !resolved.is_chat_capable() {
        bail!("--permission-model requires a chat server");
    }

    let spinner = ProgressBar::new_spinner();
    spinner.enable_steady_tick(Duration::from_millis(100));
    spinner.set_style(ProgressStyle::default_spinner().template("{spinner:.green} {msg}").unwrap());
    spinner.set_message(format!("Preparing model: {}", resolved.identifier));
    let downloader = engine.download(&resolved).await.context("Failed to start model download")?;
    while let Some(update) = downloader.next().await {
        spinner.set_message(format!("Downloading {}: {:.0}%", resolved.identifier, update.progress() * 100.0));
        if let DownloadPhase::Error {
            message,
        } = update.phase
        {
            bail!("Failed to download {}: {message}", resolved.identifier);
        }
    }
    spinner.finish_with_message(format!("Loaded: {}", resolved.identifier));

    let model_name = resolved.identifier.clone();
    let address: IpAddr = host.parse().with_context(|| format!("Invalid host: {host}"))?;
    let config = Config {
        port,
        address,
        log_level: LogLevel::Off,
        ..Config::default()
    };

    let rocket = rocket::custom(config)
        .manage(server_key)
        .register("/", rocket::catchers![unauthorized])
        .manage(ServerState {
            model_name: model_name.clone(),
        })
        .attach(RequestLoggingFairing);

    let (rocket, title, details) = if resolved.specializations.contains(&ModelSpecialization::Decision {}) {
        let session = engine.decision(resolved).await.context("Failed to create decision session")?;
        let state = DecisionState {
            session: Arc::new(Mutex::new(session)),
        };
        let rocket = rocket
            .manage(state)
            .mount("/", routes![handle_system_one, handle_decisions, handle_models])
            .mount("/v1", routes![handle_system_one, handle_decisions, handle_models]);
        let details = concat!(
            "📝 Endpoints:\n",
            "   POST /v1/systemone        (or /v1/decisions, /systemone, /decisions)\n",
            "        Docs: https://github.com/trymirai/uzu#decision-models\n",
        );
        (rocket, "System One server", details.to_string())
    } else {
        let search_provider = web_search::from_env()?;
        let thinking_support = ThinkingSupport::for_model(&resolved);
        let chat_config = seed.map_or_else(ChatConfig::default, |seed| {
            ChatConfig::default().with_sampling_seed(SamplingSeed::Custom {
                seed,
            })
        });
        let instance =
            engine.chat_instance(resolved.clone(), chat_config).await.context("Failed to load chat model")?;
        let mut reviewer_name = None;
        let reviewer = if let Some(reference) = permission_model {
            let judge = if reference == model {
                resolved.clone()
            } else {
                engine
                    .resolve_model(reference.clone())
                    .await?
                    .with_context(|| format!("Permission model not found: {reference}"))?
            };
            if judge.is_remote() {
                bail!("--permission-model must run on device");
            }
            let mut name = judge.identifier.clone();
            if momonga_model.is_some() {
                name.push_str(" + Momonga");
            }
            if command_risk_model.is_some() {
                name.push_str(" + Yannelli v1.5");
            }
            reviewer_name = Some(name);
            let authorizer = if judge == resolved {
                // A separate context protects both the conversation cache and the review prompt.
                anthropic::Authorizer::chat(instance.clone(), thinking_support, measure_energy)?
            } else {
                if judge.is_downloadable() {
                    engine.downloader(&judge)?.download().await?;
                }
                if judge.specializations.contains(&ModelSpecialization::Decision {}) {
                    engine.decision(judge).await?.into()
                } else if judge.is_chat_capable() {
                    let support = ThinkingSupport::for_model(&judge);
                    anthropic::Authorizer::chat(
                        engine.chat_instance(judge, ChatConfig::default()).await?,
                        support,
                        measure_energy,
                    )?
                } else {
                    bail!("--permission-model requires an on-device decision or chat model");
                }
            };
            Some(
                anthropic::Reviewer::new(&engine, authorizer, command_risk_model, momonga_model)
                    .await?
                    .with_refusal_log(),
            )
        } else {
            None
        };
        let supports_token_count = matches!(instance.kind(), ChatInstanceKind::Token(_));
        let create = move || ChatSlot::new(instance.clone(), measure_energy);
        let pool = if supports_token_count {
            let budget = if prefix_cache {
                prefix_cache_mib.checked_mul(1 << 20).context("--prefix-cache-mib is too large")?
            } else {
                0
            };
            Pool::with_cache(max_parallel, queue_depth, budget, ChatSlot::prepare_for_cache, create)?
        } else {
            Pool::new(max_parallel, queue_depth, create)?
        };
        let state = ChatState {
            routing: None,
            supports_token_count,
            pool,
            thinking_support,
            prefix_cache,
        };
        let rocket = rocket
            .manage(Dashboard::new(model_name.clone(), reviewer_name, prefix_cache, measure_energy))
            .manage(reviewer)
            .manage(search_provider)
            .manage(state)
            .mount(
                "/",
                routes![
                    handle_chat_completions,
                    handle_models,
                    dashboard::page,
                    dashboard::metrics,
                    dashboard::approvals
                ],
            )
            .mount(
                "/v1",
                routes![handle_chat_completions, handle_models, anthropic::messages, anthropic::count_tokens],
            );
        let prefix_cache_enabled = if !prefix_cache {
            "disabled".to_string()
        } else if supports_token_count {
            format!("enabled, {prefix_cache_mib} MiB for idle sessions")
        } else {
            "enabled".to_string()
        };
        let details = format!(
            concat!(
                "Dashboard: http://{host}:{port}/dashboard\n",
                "Chat capacity: {max_parallel} active, {queue_depth} waiting\n",
                "🗄️  Prefix cache: {prefix_cache_enabled}\n",
                "📝 Endpoints:\n",
                "   POST /v1/messages and /v1/messages/count_tokens\n",
                "   POST /v1/chat/completions (or /chat/completions)\n",
            ),
            host = host,
            port = port,
            max_parallel = max_parallel,
            queue_depth = queue_depth,
            prefix_cache_enabled = prefix_cache_enabled,
        );
        (rocket, "OpenAI and Anthropic-compatible server", details)
    };

    if let Some(ref file_logger) = file_logger {
        tracing::info!("🗃️  Logs will be written to file: {}", file_logger.file_path().display())
    }
    tracing::info!(
        concat!(
            "🚀 {title} v{version} for model: {model_name}\n",
            "🌐 Available at: http://{host}:{port}\n",
            "{details}",
            "   GET  /v1/models           (or /models)\n",
        ),
        title = title,
        version = Engine::version(),
        model_name = model_name,
        host = host,
        port = port,
        details = details,
    );

    if let Err(error) = rocket.launch().await {
        bail!("Server error: {error}");
    }

    Ok(())
}
