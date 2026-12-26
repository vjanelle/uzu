//! Keep private command details separate from the bounded metrics snapshot.
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use rocket::{
    State, get,
    http::{Header, Status},
    response::{Responder, content::RawHtml},
    serde::json::Json,
};
use rusqlite::Connection;
use serde::Serialize;
use uzu::types::session::chat::ChatReplyStats;

use super::{
    ChatState,
    anthropic::{GuardCheck, RefusalDb, Scores, bash},
    pool::CacheStats,
    request_info::{RequestInfo, ServerKey},
};

const LIMIT: usize = 120;
const OUTPUT_WINDOW: Duration = Duration::from_secs(5);

// Group updates in 10 ms intervals to bound memory even at high concurrency.
#[derive(Default)]
struct OutputWindow {
    buckets: VecDeque<(Instant, u64)>,
}

impl OutputWindow {
    fn expire(
        &mut self,
        at: Instant,
    ) {
        while self.buckets.front().is_some_and(|(start, _)| at.duration_since(*start) >= OUTPUT_WINDOW) {
            self.buckets.pop_front();
        }
    }

    fn add(
        &mut self,
        at: Instant,
        tokens: u32,
    ) {
        self.expire(at);
        if let Some((start, count)) = self.buckets.back_mut()
            && at.duration_since(*start) < Duration::from_millis(10)
        {
            *count += u64::from(tokens);
        } else {
            self.buckets.push_back((at, u64::from(tokens)));
        }
    }

    fn rate(
        &mut self,
        at: Instant,
    ) -> f64 {
        self.expire(at);
        let tokens: u64 = self.buckets.iter().map(|(_, count)| count).sum();
        tokens as f64 / OUTPUT_WINDOW.as_secs_f64()
    }
}

#[get("/dashboard")]
pub fn page() -> RawHtml<&'static str> {
    RawHtml(include_str!("dashboard.html"))
}

#[derive(Responder)]
pub struct Metrics(Json<Snapshot>, Header<'static>);

#[get("/dashboard/metrics")]
pub fn metrics(
    dashboard: &State<Dashboard>,
    _info: &RequestInfo,
    chat: &State<ChatState>,
) -> Metrics {
    let mut snapshot = dashboard.snapshot();
    snapshot.shared_prefix = chat.shared.as_ref().map(|shared| shared.stats());
    if chat.supports_token_count && chat.prefix_cache {
        snapshot.cache = Some(chat.pool.cache_stats());
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let (Some(disk), Some(routing)) = (&chat.disk, &chat.routing) {
        let storage = routing.store.stats();
        let worker = disk.stats();
        snapshot.disk = DiskMetrics {
            bytes: storage.bytes,
            limit: storage.limit,
            entries: storage.entries,
            evictions: storage.evictions,
            hits: worker.hits,
            misses: worker.misses,
            failures: worker.failures,
            skipped: worker.skipped,
            unchanged: worker.unchanged,
            written: worker.written,
            bytes_written: worker.bytes_written,
            outgoing_bytes: worker.outgoing_bytes,
            read_ms: ms(worker.read_time),
            write_ms: ms(worker.write_time),
            ..snapshot.disk
        };
    }
    Metrics(Json(snapshot), Header::new("Cache-Control", "no-store"))
}

#[derive(Clone, Copy, Serialize)]
pub enum Api {
    OpenAI,
    Anthropic,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum CacheStatus {
    Disabled,
    NoIdleMatch,
    HistoryChanged,
    Matched,
    TokenMismatch,
    Hit,
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.
}

#[derive(Clone, Default, Serialize)]
pub(super) struct DiskMetrics {
    pub disabled_reason: Option<&'static str>,
    pub startup_ms: Option<f64>,
    pub fingerprint_ms: Option<f64>,
    pub limit: u64,
    pub bytes: u64,
    pub entries: usize,
    pub evictions: u64,
    pub hits: u64,
    pub misses: u64,
    pub failures: u64,
    pub skipped: u64,
    pub unchanged: u64,
    pub written: u64,
    pub bytes_written: u64,
    pub outgoing_bytes: usize,
    pub read_ms: f64,
    pub write_ms: f64,
}

#[derive(Clone, Serialize)]
struct Sample {
    cache_source: Option<&'static str>,
    queue_ms: f64,
    restore_ms: Option<f64>,
    arrival_to_first_token_ms: Option<f64>,
    cache: Option<CacheStatus>,
    id: usize,
    api: Api,
    at: u64,
    seconds: f64,
    input: Option<u64>,
    cached: Option<u32>,
    output: Option<u32>,
    prefill: Option<f64>,
    decode: Option<f64>,
    ttft: Option<f64>,
    accepted: Option<f64>,
    memory: Option<i64>,
    joules: Option<f64>,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

#[derive(Clone, Serialize)]
pub(super) struct Review {
    pub(super) request: usize,
    pub(super) at: u64,
    pub(super) tool: &'static str,
    pub(super) outcome: &'static str,
    pub(super) reason: &'static str,
    pub(super) score: Option<f64>,
    pub(super) momonga: GuardCheck,
    pub(super) bash: Option<bash::Summary>,
    pub(super) command_risk: Option<Scores>,
    pub(super) risk_error: Option<&'static str>,
    pub(super) ms: f64,
}

#[derive(Clone, Serialize)]
struct ToolLoop {
    api: Api,
    at: u64,
    reason: String,
}

#[derive(Clone, Serialize, Default)]
struct Snapshot {
    shared_prefix: Option<super::shared_prefix::Stats>,
    disk: DiskMetrics,
    cache: Option<CacheStats>,
    model: String,
    reviewer: Option<String>,
    prefix_cache: bool,
    measure_energy: bool,
    started: u64,
    #[serde(skip)]
    next_id: usize,
    output_tokens_per_second: f64,
    output_window_seconds: u64,
    queued: usize,
    active: Vec<Sample>,
    completed: usize,
    interrupted: usize,
    tool_loop_rejections: usize,
    last_tool_loop: Option<ToolLoop>,
    history: VecDeque<Sample>,
    reviews: VecDeque<Review>,
}

fn record<T>(
    history: &mut VecDeque<T>,
    item: T,
) {
    if history.len() == LIMIT {
        history.pop_front();
    }
    history.push_back(item);
}

// Only the current server owns this history. SQLite can spill pages to a
// temporary file without keeping an unbounded list in the metrics snapshot.
const APPROVAL_PAGE_SIZE: usize = 50;

#[derive(Default)]
struct ApprovalHistory {
    db: Option<Connection>,
    saved: usize,
    missed: usize,
}

impl ApprovalHistory {
    fn append(
        &mut self,
        review: &Review,
        command: Option<&str>,
    ) -> anyhow::Result<()> {
        let db = if let Some(db) = &self.db {
            db
        } else {
            // An empty filename creates a private database that SQLite deletes on close.
            let db = Connection::open("")?;
            db.execute("CREATE TABLE approvals (id INTEGER PRIMARY KEY, summary TEXT NOT NULL, command TEXT)", [])?;
            self.db.insert(db)
        };
        db.execute("INSERT INTO approvals(summary, command) VALUES (?, ?)", (serde_json::to_string(review)?, command))?;
        self.saved += 1;
        Ok(())
    }

    fn page(
        &self,
        through: usize,
        details: bool,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        let Some(db) = &self.db else {
            return Ok(Vec::new());
        };
        let mut query = db.prepare("SELECT summary, command FROM approvals WHERE id <= ? ORDER BY id DESC LIMIT ?")?;
        let mut rows = query.query([through as i64, APPROVAL_PAGE_SIZE as i64])?;
        let mut page = Vec::new();
        while let Some(row) = rows.next()? {
            let mut item: serde_json::Value = serde_json::from_str(&row.get::<_, String>(0)?)?;
            if details && let Some(command) = row.get::<_, Option<String>>(1)? {
                item["command"] = command.into();
            }
            page.push(item);
        }
        Ok(page)
    }
}

#[derive(Serialize)]
struct ApprovalPage {
    details: bool,
    started: u64,
    reviewer: Option<String>,
    saved: usize,
    missed: usize,
    through: usize,
    page_size: usize,
    approvals: Vec<serde_json::Value>,
}

#[derive(Responder)]
pub struct Approvals(Json<ApprovalPage>, Header<'static>);

#[get("/dashboard/approvals?<through>")]
pub fn approvals(
    dashboard: &State<Dashboard>,
    _info: &RequestInfo,
    through: Option<usize>,
    key: &State<ServerKey>,
) -> Result<Approvals, Status> {
    let details = key.configured();
    let (started, reviewer) = {
        let metrics = dashboard.lock();
        (metrics.started, metrics.reviewer.clone())
    };
    let history = dashboard.approvals.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Anchor older pages by approval number so new calls cannot shift their rows.
    let through = through.filter(|n| *n > 0 && *n <= history.saved).unwrap_or(history.saved);
    let page = ApprovalPage {
        details,
        started,
        reviewer,
        saved: history.saved,
        missed: history.missed,
        through,
        page_size: APPROVAL_PAGE_SIZE,
        approvals: history.page(through, details).map_err(|error| {
            tracing::warn!("Cannot read auto-approvals. {error}");
            Status::InternalServerError
        })?,
    };
    Ok(Approvals(Json(page), Header::new("Cache-Control", "no-store")))
}

pub(super) fn command_preview(text: &str) -> String {
    const LIMIT: usize = 4096;
    if text.len() <= LIMIT {
        text.to_owned()
    } else {
        format!("{}… [truncated]", &text[..text.floor_char_boundary(LIMIT)])
    }
}

#[derive(Responder)]
pub struct Blocked(Json<serde_json::Value>, Header<'static>);

#[get("/dashboard/blocked?<through>")]
pub async fn blocked(
    dashboard: &State<Dashboard>,
    _info: &RequestInfo,
    through: Option<i64>,
    key: &State<ServerKey>,
) -> Result<Blocked, Status> {
    let started = dashboard.lock().started;
    let mut page = if key.configured()
        && let Some(db) = dashboard.refusals.clone()
    {
        tokio::task::spawn_blocking(move || db.page(through, APPROVAL_PAGE_SIZE))
            .await
            .map_err(|_| Status::InternalServerError)?
            .map_err(|error| {
                tracing::warn!("Cannot read blocked calls. {error}");
                Status::InternalServerError
            })?
    } else {
        // Without private history, expose only the summaries already visible in metrics.
        let data = dashboard.lock();
        let rows: Vec<_> = data.reviews.iter().rev().filter(|r| r.outcome != "not_flagged").collect();
        serde_json::json!({"blocked":rows, "saved":rows.len(), "details":false,
                           "log_unavailable":key.configured(), "page_size":LIMIT})
    };
    page["started"] = started.into();
    Ok(Blocked(Json(page), Header::new("Cache-Control", "no-store")))
}

#[derive(Clone)]
pub struct Dashboard {
    metrics: Arc<Mutex<Snapshot>>,
    output: Arc<Mutex<OutputWindow>>,
    approvals: Arc<Mutex<ApprovalHistory>>,
    capture_commands: bool,
    refusals: Option<RefusalDb>,
}

fn display_name(name: String) -> String {
    let path = std::path::Path::new(&name);
    if path.is_absolute() {
        path.file_name().unwrap_or_default().to_string_lossy().into_owned()
    } else {
        name
    }
}

impl Dashboard {
    pub(super) fn with_history(
        mut self,
        capture_commands: bool,
        refusals: Option<RefusalDb>,
    ) -> Self {
        self.capture_commands = capture_commands;
        self.refusals = refusals;
        self
    }

    pub(super) fn with_disk(
        self,
        disk: DiskMetrics,
    ) -> Self {
        self.lock().disk = disk;
        self
    }

    pub fn new(
        model: String,
        reviewer: Option<String>,
        prefix_cache: bool,
        measure_energy: bool,
    ) -> Self {
        Self {
            metrics: Arc::new(Mutex::new(Snapshot {
                disk: DiskMetrics {
                    disabled_reason: Some("off"),
                    ..Default::default()
                },
                model: display_name(model),
                reviewer: reviewer.map(display_name),
                prefix_cache,
                measure_energy,
                started: now(),
                output_window_seconds: OUTPUT_WINDOW.as_secs(),
                ..Default::default()
            })),
            output: Arc::default(),
            approvals: Arc::default(),
            capture_commands: false,
            refusals: None,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Snapshot> {
        self.metrics.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn output(&self) -> MutexGuard<'_, OutputWindow> {
        self.output.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn snapshot(&self) -> Snapshot {
        let mut snapshot = self.lock().clone();
        snapshot.output_tokens_per_second = self.output().rate(Instant::now());
        snapshot
    }

    pub(super) fn record_tool_loop(
        &self,
        api: Api,
        reason: String,
    ) {
        let mut data = self.lock();
        data.tool_loop_rejections += 1;
        data.last_tool_loop = Some(ToolLoop {
            api,
            at: now(),
            reason,
        });
    }

    #[cfg(test)]
    pub fn queue(
        &self,
        api: Api,
    ) -> Turn {
        self.queue_at(api, Instant::now())
    }

    pub fn queue_at(
        &self,
        api: Api,
        started: Instant,
    ) -> Turn {
        let mut data = self.lock();
        data.queued += 1;
        data.next_id += 1;
        Turn {
            shared: None,
            shared_hit: Arc::default(),
            cache: None,
            dashboard: self.clone(),
            id: data.next_id,
            api,
            started,
            queued: Instant::now(),
            queue_ms: 0.,
            restore_ms: None,
            restored: None,
            arrival_to_first_token_ms: None,
            last_update: None,
            counted_output: 0,
            phase: Phase::Queued,
        }
    }
}

enum Phase {
    Queued,
    Active,
    Finished,
}

/// Follows ownership of the generation task, including early returns and disconnected clients.
pub struct Turn {
    shared: Option<Arc<super::shared_prefix::SharedPrefixes>>,
    shared_hit: Arc<std::sync::OnceLock<super::shared_prefix::Hit>>,
    pub(super) cache: Option<CacheStatus>,
    dashboard: Dashboard,
    id: usize,
    api: Api,
    started: Instant,
    queued: Instant,
    queue_ms: f64,
    restore_ms: Option<f64>,
    restored: Option<bool>,
    arrival_to_first_token_ms: Option<f64>,
    last_update: Option<Instant>,
    counted_output: u32,
    phase: Phase,
}

impl Turn {
    pub(super) fn with_shared(
        mut self,
        cache: Option<Arc<super::shared_prefix::SharedPrefixes>>,
    ) -> Self {
        self.shared = cache;
        self
    }

    pub(super) fn share_prompt(
        &self,
        session: &uzu::session::chat::ChatSession,
        digest: Option<[u8; 32]>,
    ) {
        if let Some(cache) = &self.shared {
            cache.attach(session, self.api, digest, self.shared_hit.clone());
        }
    }

    pub fn seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub(super) fn record_restore(
        &mut self,
        result: std::io::Result<bool>,
        elapsed: Duration,
    ) {
        self.restore_ms = Some(ms(elapsed));
        self.restored = match result {
            Ok(true) => Some(true),
            Err(_) => Some(false),
            Ok(false) => None,
        };
    }

    fn sample(
        &self,
        stats: &ChatReplyStats,
    ) -> Sample {
        Sample {
            cache_source: match (self.shared_hit.get(), self.restored, stats.tokens_count_input_cached) {
                (Some(hit), _, Some(n)) if n > 0 => Some(hit.source),
                (_, Some(false), _) | (_, Some(true), Some(0)) => Some("failed_restore"),
                (_, _, Some(0)) => Some("fresh"),
                (_, Some(true), Some(_)) => Some("disk"),
                (_, _, Some(_)) => Some("ram"),
                (_, _, None) => None,
            },
            queue_ms: self.queue_ms,
            restore_ms: self.shared_hit.get().map(|hit| hit.ms).or(self.restore_ms),
            arrival_to_first_token_ms: self.arrival_to_first_token_ms,
            // A matching transcript can still fail token or image validation.
            cache: match (self.cache, stats.tokens_count_input_cached) {
                (_, Some(n)) if n > 0 => Some(CacheStatus::Hit),
                (Some(CacheStatus::Matched), Some(0)) => Some(CacheStatus::TokenMismatch),
                (status, _) => status,
            },
            id: self.id,
            api: self.api,
            at: now(),
            seconds: self.seconds(),
            input: stats
                .tokens_count_input
                .map(|n| u64::from(n) + u64::from(stats.tokens_count_input_cached.unwrap_or_default())),
            cached: stats.tokens_count_input_cached,
            output: stats.tokens_count_output,
            prefill: stats.prefill_tokens_per_second,
            decode: stats.generate_tokens_per_second,
            ttft: stats.time_to_first_token,
            accepted: stats.speculator_stats.as_ref().map(|s| s.tokens_per_forward_pass),
            memory: stats.memory_used_bytes,
            joules: stats.total_joules(),
        }
    }

    pub fn activate(&mut self) {
        self.queue_ms = ms(self.queued.elapsed());
        let mut data = self.dashboard.lock();
        data.queued -= 1;
        data.active.push(self.sample(&ChatReplyStats::default()));
        self.phase = Phase::Active;
    }

    // The stream and its final reply both report cumulative counts.
    fn count_output(
        &mut self,
        stats: &ChatReplyStats,
    ) {
        if let Some(total) = stats.tokens_count_output
            && total > self.counted_output
        {
            let at = Instant::now();
            if self.arrival_to_first_token_ms.is_none() {
                self.arrival_to_first_token_ms = Some(ms(at.duration_since(self.started)));
                self.last_update = None;
            }
            self.dashboard.output().add(at, total - self.counted_output);
            self.counted_output = total;
        }
    }

    pub fn progress(
        &mut self,
        stats: &ChatReplyStats,
    ) {
        self.count_output(stats);
        if self.last_update.is_some_and(|last| last.elapsed() < Duration::from_millis(250)) {
            return;
        }
        self.last_update = Some(Instant::now());
        if let Some(sample) = self.dashboard.lock().active.iter_mut().find(|s| s.id == self.id) {
            *sample = self.sample(stats);
        }
    }

    pub(super) fn review(
        &self,
        call: &serde_json::Value,
        outcome: &'static str,
        reason: &'static str,
        score: Option<f64>,
        momonga: GuardCheck,
        risk: Result<Option<Scores>, &'static str>,
        bash: Option<bash::Summary>,
        elapsed: Duration,
    ) -> Review {
        const TOOLS: [&str; 8] = ["Bash", "Write", "Edit", "Read", "Grep", "Glob", "WebFetch", "WebSearch"];
        let tool = call["name"].as_str().unwrap_or_default();
        let review = Review {
            request: self.id,
            at: now(),
            tool: TOOLS.into_iter().find(|&name| name == tool).unwrap_or("other"),
            outcome,
            reason,
            score: score.filter(|n| (0.0..=1.0).contains(n)),
            momonga,
            bash,
            command_risk: risk.ok().flatten(),
            risk_error: risk.err(),
            ms: elapsed.as_secs_f64() * 1000.0,
        };
        if outcome == "not_flagged" {
            let mut history = self.dashboard.approvals.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let command = if self.dashboard.capture_commands && review.tool == "Bash" {
                call["input"]["command"].as_str().map(command_preview)
            } else {
                None
            };
            if let Err(error) = history.append(&review, command.as_deref()) {
                history.missed += 1;
                tracing::warn!("Cannot record an auto-approval. {error}");
            }
        }
        record(&mut self.dashboard.lock().reviews, review.clone());
        review
    }

    pub fn finish(
        mut self,
        stats: Option<&ChatReplyStats>,
    ) {
        if let Some(stats) = stats {
            self.count_output(stats);
        }
        let mut data = self.dashboard.lock();
        data.active.retain(|s| s.id != self.id);
        data.completed += 1;
        record(&mut data.history, self.sample(stats.unwrap_or(&ChatReplyStats::default())));
        self.phase = Phase::Finished;
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if matches!(self.phase, Phase::Finished) {
            return;
        }
        let mut data = self.dashboard.lock();
        match self.phase {
            Phase::Queued => data.queued -= 1,
            Phase::Active => data.active.retain(|s| s.id != self.id),
            Phase::Finished => return,
        }
        data.interrupted += 1;
    }
}

#[cfg(test)]
#[path = "../../unit/server/dashboard_test.rs"]
mod tests;
