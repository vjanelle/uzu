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

#[cfg(any(target_os = "macos", target_os = "linux"))]
use super::disk_cache::{
    DiskStore,
    identity::{self, ArtifactGuard, Routing},
    worker::DiskCache,
};
use crate::{
    common::thinking::ThinkingSupport,
    server::{
        ChatState, DecisionState, ReasoningHistory, ServerState, anthropic,
        chat_completions::handle_responses,
        dashboard::{self, Dashboard},
        handle_chat_completions, handle_decisions, handle_models, handle_system_one,
        log::{self, FileLogger, RequestLoggingFairing},
        pool::Pool,
        request_info::{ServerKey, unauthorized},
        state::{Adapter, ChatSlot},
        web_search,
    },
};

pub(super) fn budgets(
    enabled: bool,
    ram_mib: usize,
    disk_gib: u64,
) -> Result<(usize, u64)> {
    if !enabled || ram_mib == 0 {
        return Ok((0, 0));
    }
    Ok((
        ram_mib.checked_mul(1 << 20).context("--prefix-cache-mib is too large")?,
        disk_gib.checked_mul(1 << 30).context("--prefix-cache-disk-gib is too large")?,
    ))
}

pub async fn run_server(
    model: String,
    pi_lora: Option<PathBuf>,
    hermes_lora: Option<PathBuf>,
    loops: crate::LoopOptions,
    host: String,
    port: u16,
    max_parallel: usize,
    queue_depth: usize,
    prefix_cache_mib: usize,
    shared_prefix_mib: Option<usize>,
    tool_midpoint: bool,
    prefix_cache_disk_gib: u64,
    preserve_thinking: ReasoningHistory,
    prefix_cache: bool,
    verbose_file_logs: bool,
    seed: Option<i64>,
    permission_model: Option<String>,
    command_risk_model: Option<PathBuf>,
    momonga_model: Option<PathBuf>,
    measure_energy: bool,
) -> Result<()> {
    let (budget, disk_limit) = budgets(prefix_cache, prefix_cache_mib, prefix_cache_disk_gib)?;
    let prefix_cache = budget != 0;
    let key = match std::env::var("MIRAI_SERVER_API_KEY") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    let server_key = ServerKey::new(key)?;
    let capture_commands = server_key.configured();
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

    if (pi_lora.is_some() || hermes_lora.is_some() || loops.selected().next().is_some())
        && (!resolved.is_on_device()
            || !resolved.is_chat_capable()
            || resolved.identifier.rsplit('/').next() != Some("Qwen4-35B-A3B-M"))
    {
        bail!("LoRA and loop adapters require a local Qwen4-35B-A3B-M chat model");
    }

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
        .attach(RequestLoggingFairing);
    let mut models = ServerState {
        model_name: model_name.clone(),
        adapters: Vec::new(),
    };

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
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let guarded = if cfg!(target_os = "macos")
            && disk_limit > 0
            && resolved.is_on_device()
            && resolved.identifier.rsplit('/').next() == Some("Qwen4-35B-A3B-M")
            && rocket.state::<ServerKey>().unwrap().permits_disk(address)
        {
            engine.checkpoint(&resolved).await.ok().and_then(|checkpoint| {
                let guard = ArtifactGuard::capture(checkpoint.path()).ok()?;
                Some((checkpoint, guard))
            })
        } else {
            None
        };
        let instance =
            engine.chat_instance(resolved.clone(), chat_config).await.context("Failed to load chat model")?;
        for (id, path) in [("qwen4-pi", pi_lora), ("qwen4-hermes", hermes_lora)] {
            if let Some(path) = path {
                let adapted = instance
                    .with_lora(&path)
                    .with_context(|| format!("Failed to load {id} from {}", path.display()))?;
                let digest = adapted.lora_digest().context("The backend did not identify the LoRA adapter")?;
                models.adapters.push(Arc::new(Adapter {
                    id,
                    instance: adapted,
                    digest,
                }));
            }
        }
        for (id, path, passes) in loops.selected() {
            let adapted = instance
                .with_qwen4_loop(path, passes)
                .with_context(|| format!("Failed to load {id} from {}", path.display()))?;
            let digest = adapted.adapter_digest().context("The backend did not identify the loop adapter")?;
            models.adapters.push(Arc::new(Adapter {
                id,
                instance: adapted,
                digest,
            }));
        }
        let mut disk_metrics = dashboard::DiskMetrics {
            limit: disk_limit,
            disabled_reason: Some(if !prefix_cache {
                "prefix_cache_disabled"
            } else if disk_limit == 0 {
                "off"
            } else if !rocket.state::<ServerKey>().unwrap().permits_disk(address) {
                "authentication_required"
            } else {
                "unsupported_model_or_checkpoint"
            }),
            ..Default::default()
        };
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let routing = if disk_limit == 0 {
            None
        } else if let Some((checkpoint, guard)) = guarded
            && identity::eligible(&instance, rocket.state::<ServerKey>().unwrap(), address)
        {
            let instance = instance.clone();
            let key = rocket.state::<ServerKey>().unwrap().clone();
            let start = std::time::Instant::now();
            let result = tokio::task::spawn_blocking(move || {
                let _checkpoint = checkpoint;
                let root = dirs::home_dir().ok_or(std::io::ErrorKind::NotFound)?.join(".cache/uzu/prefix-cache");
                let store = DiskStore::open(&root, disk_limit)?;
                let hash = std::time::Instant::now();
                let routing = Routing::new(&instance, &key, address, Arc::new(store), &guard, preserve_thinking)?;
                Ok::<_, std::io::Error>((routing, hash.elapsed()))
            })
            .await;
            disk_metrics.startup_ms = Some(start.elapsed().as_secs_f64() * 1000.);
            match result {
                Ok(Ok((routing, elapsed))) => {
                    disk_metrics.disabled_reason = None;
                    disk_metrics.fingerprint_ms = Some(elapsed.as_secs_f64() * 1000.);
                    tracing::info!(startup_ms = start.elapsed().as_millis(), "Disk prefix cache enabled");
                    Some(Arc::new(routing))
                },
                Ok(Err(e)) => {
                    disk_metrics.disabled_reason = Some(match e.kind() {
                        std::io::ErrorKind::PermissionDenied => "permissions",
                        std::io::ErrorKind::WouldBlock => "cache_locked",
                        std::io::ErrorKind::InvalidData => "invalid_data",
                        _ => "storage_or_fingerprint",
                    });
                    tracing::warn!(reason = ?e.kind(), "Disk prefix cache disabled");
                    None
                },
                Err(_) => {
                    disk_metrics.disabled_reason = Some("startup_worker");
                    tracing::warn!("Disk prefix cache disabled after startup worker failure");
                    None
                },
            }
        } else {
            tracing::warn!("Disk prefix cache disabled for this model, address or checkpoint");
            None
        };
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let routing = None;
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
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let disk = routing.as_ref().map(|r| DiskCache::new(r.store.clone(), budget));
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let worker = disk.clone();
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let shareable = shared_prefix_mib != Some(0)
            && budget > 0
            && identity::eligible(&instance, rocket.state::<ServerKey>().unwrap(), address);
        let create = move || {
            let slot = ChatSlot::new(instance.clone(), measure_energy).with_reasoning_history(preserve_thinking);
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            if let Some(worker) = &worker {
                return slot.with_disk(worker.clone());
            }
            slot
        };
        let mut pool = if supports_token_count {
            Pool::with_cache(max_parallel, queue_depth, budget, ChatSlot::prepare_for_cache, create)?
        } else {
            Pool::new(max_parallel, queue_depth, create)?
        };
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let Some(disk) = &disk {
            disk.attach(&mut pool);
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let shared = if shareable {
            let shared_budget = shared_prefix_mib
                .map_or(Some((budget / 8).min(1 << 30)), |mib| mib.checked_mul(1 << 20))
                .context("--shared-prefix-mib is too large")?;
            anyhow::ensure!(shared_budget < budget, "--shared-prefix-mib must be smaller than --prefix-cache-mib");
            (shared_budget > 0).then(|| {
                Arc::new(super::shared_prefix::SharedPrefixes::new(
                    &pool,
                    shared_budget,
                    routing.as_deref(),
                    disk.clone(),
                    tool_midpoint,
                ))
            })
        } else {
            None
        };
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let shared = None;
        let state = ChatState {
            preserve_thinking,
            shared,
            routing,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            disk,
            supports_token_count,
            supports_system_text: resolved.is_remote()
                || resolved.encoding.as_ref().is_some_and(|value| ChatState::supports_system_text(&value.json)),
            pool,
            thinking_support,
            prefix_cache,
        };
        let rocket = rocket
            .manage(
                Dashboard::new(model_name.clone(), reviewer_name, prefix_cache, measure_energy)
                    .with_disk(disk_metrics)
                    .with_history(capture_commands, reviewer.as_ref().and_then(|r| r.refusals.clone())),
            )
            .manage(reviewer)
            .manage(search_provider)
            .manage(state)
            .mount(
                "/",
                routes![
                    handle_chat_completions,
                    handle_responses,
                    handle_models,
                    dashboard::page,
                    dashboard::metrics,
                    dashboard::approvals,
                    dashboard::blocked
                ],
            )
            .mount(
                "/v1",
                routes![
                    handle_chat_completions,
                    handle_responses,
                    handle_models,
                    anthropic::messages,
                    anthropic::count_tokens
                ],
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
                "Reasoning history: {preserve_thinking:?}\n",
                "📝 Endpoints:\n",
                "   POST /v1/messages and /v1/messages/count_tokens\n",
                "   POST /v1/responses\n",
                "   POST /v1/chat/completions (or /chat/completions)\n",
            ),
            host = host,
            port = port,
            max_parallel = max_parallel,
            queue_depth = queue_depth,
            prefix_cache_enabled = prefix_cache_enabled,
            preserve_thinking = preserve_thinking,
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

    let server = rocket.manage(models).launch().await.map_err(|error| anyhow::anyhow!("Server error: {error}"))?;
    if let Some(chat) = server.state::<ChatState>() {
        chat.pool.drain().await;
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let Some(disk) = &chat.disk {
            disk.flush(&chat.pool, tokio::time::Instant::now() + Duration::from_secs(30)).await;
            let stats = disk.stats();
            tracing::info!(
                written = stats.written,
                unchanged = stats.unchanged,
                bytes_written = stats.bytes_written,
                write_ms = stats.write_time.as_millis(),
                skipped = stats.skipped,
                "Disk prefix cache stopped"
            );
        }
    }

    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "Run in a temporary HOME with TEST_MODEL and a free loopback port"]
async fn disk_cache_test_server() -> Result<()> {
    let home = dirs::home_dir().context("Set HOME")?.canonicalize()?;
    anyhow::ensure!(
        home.starts_with("/private/tmp/") || home.starts_with(std::env::temp_dir().canonicalize()?),
        "Use a temporary HOME"
    );
    let port: u16 = std::env::var("UZU_TEST_PORT")?.parse()?;
    anyhow::ensure!(port > 0, "Use a dedicated temporary port");
    let value = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.to_string());
    let model = std::env::var("TEST_MODEL")?;
    anyhow::ensure!(std::path::Path::new(&model).is_dir(), "Set TEST_MODEL to a local directory");
    run_server(
        model,
        None,
        None,
        crate::LoopOptions::default(),
        "127.0.0.1".into(),
        port,
        value("UZU_TEST_PARALLEL", "2").parse()?,
        value("UZU_TEST_QUEUE_DEPTH", "32").parse()?,
        value("UZU_TEST_RAM_MIB", "8192").parse()?,
        std::env::var("UZU_TEST_SHARED_MIB").ok().map(|n| n.parse()).transpose()?,
        value("UZU_TEST_TOOL_MIDPOINT", "1") == "1",
        value("UZU_TEST_DISK_GIB", "32").parse()?,
        ReasoningHistory::On,
        true,
        false,
        Some(42),
        None,
        None,
        None,
        false,
    )
    .await
}
