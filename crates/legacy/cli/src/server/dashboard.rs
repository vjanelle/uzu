//! Per-server telemetry. Keep memory and response sizes bounded. Never retain prompts, tool inputs, or error strings.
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
    anthropic::{GuardCheck, Scores, bash},
    pool::CacheStats,
    request_info::RequestInfo,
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
    if chat.supports_token_count && chat.prefix_cache {
        snapshot.cache = Some(chat.pool.cache_stats());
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

#[derive(Clone, Serialize)]
struct Sample {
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

#[derive(Clone, Serialize, Default)]
struct Snapshot {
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
    ) -> anyhow::Result<()> {
        let db = if let Some(db) = &self.db {
            db
        } else {
            // An empty filename creates a private database that SQLite deletes on close.
            let db = Connection::open("")?;
            db.execute("CREATE TABLE approvals (id INTEGER PRIMARY KEY, summary TEXT NOT NULL)", [])?;
            self.db.insert(db)
        };
        db.execute("INSERT INTO approvals(summary) VALUES (?)", [serde_json::to_string(review)?])?;
        self.saved += 1;
        Ok(())
    }

    fn page(
        &self,
        through: usize,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        let Some(db) = &self.db else {
            return Ok(Vec::new());
        };
        let mut query = db.prepare("SELECT summary FROM approvals WHERE id <= ? ORDER BY id DESC LIMIT ?")?;
        let rows = query.query_map([through as i64, APPROVAL_PAGE_SIZE as i64], |row| row.get::<_, String>(0))?;
        rows.map(|row| Ok(serde_json::from_str(&row?)?)).collect()
    }
}

#[derive(Serialize)]
struct ApprovalPage {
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
) -> Result<Approvals, Status> {
    let (started, reviewer) = {
        let metrics = dashboard.lock();
        (metrics.started, metrics.reviewer.clone())
    };
    let history = dashboard.approvals.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Anchor older pages by approval number so new calls cannot shift their rows.
    let through = through.filter(|n| *n > 0 && *n <= history.saved).unwrap_or(history.saved);
    let page = ApprovalPage {
        started,
        reviewer,
        saved: history.saved,
        missed: history.missed,
        through,
        page_size: APPROVAL_PAGE_SIZE,
        approvals: history.page(through).map_err(|error| {
            tracing::warn!("Cannot read auto-approvals. {error}");
            Status::InternalServerError
        })?,
    };
    Ok(Approvals(Json(page), Header::new("Cache-Control", "no-store")))
}

#[derive(Clone)]
pub struct Dashboard {
    metrics: Arc<Mutex<Snapshot>>,
    output: Arc<Mutex<OutputWindow>>,
    approvals: Arc<Mutex<ApprovalHistory>>,
}

impl Dashboard {
    pub fn new(
        model: String,
        reviewer: Option<String>,
        prefix_cache: bool,
        measure_energy: bool,
    ) -> Self {
        Self {
            metrics: Arc::new(Mutex::new(Snapshot {
                model,
                reviewer,
                prefix_cache,
                measure_energy,
                started: now(),
                output_window_seconds: OUTPUT_WINDOW.as_secs(),
                ..Default::default()
            })),
            output: Arc::default(),
            approvals: Arc::default(),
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

    pub fn queue(
        &self,
        api: Api,
    ) -> Turn {
        let mut data = self.lock();
        data.queued += 1;
        data.next_id += 1;
        Turn {
            cache: None,
            dashboard: self.clone(),
            id: data.next_id,
            api,
            started: Instant::now(),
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
    pub(super) cache: Option<CacheStatus>,
    dashboard: Dashboard,
    id: usize,
    api: Api,
    started: Instant,
    last_update: Option<Instant>,
    counted_output: u32,
    phase: Phase,
}

impl Turn {
    pub fn seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn sample(
        &self,
        stats: &ChatReplyStats,
    ) -> Sample {
        Sample {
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
            self.dashboard.output().add(Instant::now(), total - self.counted_output);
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
        tool: &str,
        outcome: &'static str,
        reason: &'static str,
        score: Option<f64>,
        momonga: GuardCheck,
        risk: Result<Option<Scores>, &'static str>,
        bash: Option<bash::Summary>,
        elapsed: Duration,
    ) -> Review {
        const TOOLS: [&str; 8] = ["Bash", "Write", "Edit", "Read", "Grep", "Glob", "WebFetch", "WebSearch"];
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
            if let Err(error) = history.append(&review) {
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
