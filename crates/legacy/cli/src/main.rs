use anyhow::Result;
use clap::{Parser, Subcommand};
use shoji::types::basic::ReasoningEffort;

mod common;
mod interactive;
mod server;
mod storage;

#[derive(Parser)]
#[command(name = "cli", bin_name = "cli", version, args_conflicts_with_subcommands = true)]
struct Cli {
    /// Model repository ID, such as trymirai/Qwen3.5-0.8B-M, or local model directory.
    #[arg(long, value_name = "MODEL")]
    model: Option<String>,
    /// Send one chat message, stream the reply, and exit.
    #[arg(short, long, value_name = "TEXT", requires = "model")]
    message: Option<String>,
    /// Reasoning effort: disabled, default, low, medium or high.
    /// Overrides the saved preference for this run only; never persisted.
    #[arg(long, value_name = "EFFORT")]
    reasoning_effort: Option<ReasoningEffort>,
    /// Sampling seed for chat sessions. In server mode, the seed for requests that don't set `seed`.
    #[arg(long, value_name = "SEED", allow_negative_numbers = true, global = true)]
    seed: Option<i64>,
    /// Disable built-in tools in interactive chat sessions.
    #[arg(long)]
    no_tools: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// List the models that `--model` accepts.
    ListModels,
    Server {
        /// Model repository ID, such as trymirai/Qwen3.5-0.8B-M, or local model directory.
        #[arg(long, value_name = "MODEL")]
        model: String,
        /// Load the local Pi adapter for qwen4-pi.
        #[arg(long, value_name = "DIR")]
        pi_lora: Option<std::path::PathBuf>,
        /// Load the local Hermes adapter for qwen4-hermes.
        #[arg(long, value_name = "DIR")]
        hermes_lora: Option<std::path::PathBuf>,
        /// Local chat or decision model for Claude Code auto mode. Repeat --model's value to share weights.
        #[arg(long)]
        permission_model: Option<String>,
        /// Also check Bash risk with a native Yannelli directory or a GGUF with questions.json.
        #[arg(long, requires = "permission_model", value_name = "DIR_OR_GGUF")]
        command_risk_model: Option<std::path::PathBuf>,
        /// Let native or ONNX Momonga Guard Base flag unsafe calls. Only the permission model can approve them.
        #[arg(long, requires = "permission_model", value_name = "DIR")]
        momonga_model: Option<std::path::PathBuf>,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Maximum number of active chat requests, including permission checks.
        #[arg(long, default_value = "8")]
        max_parallel: std::num::NonZeroUsize,
        /// Maximum number of waiting chat requests. Set 0 to reject requests when all slots are busy.
        #[arg(long, default_value_t = 32)]
        queue_depth: usize,
        /// Memory budget in MiB for idle prefix caches. Set 0 to retain no idle sessions.
        #[arg(long, default_value_t = 8192)]
        prefix_cache_mib: usize,
        /// RAM for shared tools and system prefixes, within --prefix-cache-mib. Set 0 to disable sharing.
        #[arg(long)]
        shared_prefix_mib: Option<usize>,
        /// Keep a midpoint checkpoint for long Qwen4 tool lists (enabled by default with sharing).
        #[arg(long, conflicts_with_all = ["no_prefix_cache", "no_tool_midpoint"])]
        tool_midpoint: bool,
        /// Skip the midpoint checkpoint and keep other prefix caching enabled.
        #[arg(long)]
        no_tool_midpoint: bool,
        /// Maximum unencrypted disk cache size in GiB. Set 0 to disable persistence.
        #[arg(long, default_value_t = 0)]
        prefix_cache_disk_gib: u64,
        /// Reuse a slot's state when the new prompt extends its history (enabled by default).
        #[arg(long = "prefix-cache", action = clap::ArgAction::SetTrue, conflicts_with = "no_prefix_cache")]
        prefix_cache: bool,
        /// Reset the session on every request, disabling prefix cache reuse.
        #[arg(long = "no-prefix-cache", action = clap::ArgAction::SetTrue)]
        no_prefix_cache: bool,
        /// Print verbose information into the file log
        #[arg(long)]
        verbose_file_log: bool,
        /// Collect energy readings during requests on macOS and iOS.
        #[arg(long)]
        measure_energy: bool,
    },
    Storage {
        #[arg(long, value_enum, default_value_t = storage::DownloadManagerCliType::default())]
        download_manager: storage::DownloadManagerCliType,
        /// Instead of managing downloads, read every downloaded model and remove the files
        /// that are not what was downloaded.
        #[arg(long)]
        verify: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if !matches!(cli.command, Some(Commands::Server { .. }))
        && std::env::var("MIRAI_FILE_LOG").as_deref() != Ok("0")
        && let Some(path) = uzu::storage::default_base_path()
        && let Ok((dispatch, _guard)) = uzu::logs::file(&path)
    {
        use tracing::instrument::WithSubscriber;
        return run(cli).with_subscriber(dispatch).await;
    }
    run(cli).await
}

async fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Some(Commands::ListModels) => interactive::run_list_models().await?,
        Some(Commands::Server {
            model,
            pi_lora,
            hermes_lora,
            port,
            host,
            max_parallel,
            queue_depth,
            prefix_cache_mib,
            shared_prefix_mib,
            tool_midpoint,
            no_tool_midpoint,
            prefix_cache_disk_gib,
            prefix_cache,
            no_prefix_cache,
            permission_model,
            command_risk_model,
            momonga_model,
            verbose_file_log,
            measure_energy,
        }) => {
            server::run_server(
                model,
                pi_lora,
                hermes_lora,
                host,
                port,
                max_parallel.get(),
                queue_depth,
                prefix_cache_mib,
                shared_prefix_mib,
                tool_midpoint || !no_tool_midpoint,
                prefix_cache_disk_gib,
                (prefix_cache || !no_prefix_cache) && prefix_cache_mib > 0,
                verbose_file_log,
                cli.seed,
                permission_model,
                command_risk_model,
                momonga_model,
                measure_energy,
            )
            .await?
        },
        Some(Commands::Storage {
            verify: true,
            ..
        }) => storage::run_verify().await?,
        Some(Commands::Storage {
            download_manager,
            verify: false,
        }) => storage::run(download_manager).await?,
        None => match cli.message {
            Some(message) => {
                interactive::run_non_interactive(
                    cli.model.expect("--message requires --model"),
                    message,
                    cli.reasoning_effort,
                    cli.seed,
                )
                .await?;
            },
            None => interactive::run_interactive(cli.model, cli.reasoning_effort, cli.seed, cli.no_tools).await?,
        },
    }

    Ok(())
}
