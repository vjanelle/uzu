//! Bounded, per-server telemetry. Never retain prompts, tool inputs, or error strings.
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use rocket::{
    State, get,
    http::Header,
    response::{Responder, content::RawHtml},
    serde::json::Json,
};
use serde::Serialize;
use uzu::types::session::chat::ChatReplyStats;

use super::{
    anthropic::{GuardCheck, Scores, bash},
    request_info::RequestInfo,
};

const LIMIT: usize = 120;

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
) -> Metrics {
    Metrics(Json(dashboard.snapshot()), Header::new("Cache-Control", "no-store"))
}

#[derive(Clone, Copy, Serialize)]
pub enum Api {
    OpenAI,
    Anthropic,
}

#[derive(Clone, Serialize)]
struct Sample {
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
    model: String,
    reviewer: Option<String>,
    prefix_cache: bool,
    measure_energy: bool,
    started: u64,
    #[serde(skip)]
    next_id: usize,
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

#[derive(Clone)]
pub struct Dashboard(Arc<Mutex<Snapshot>>);

impl Dashboard {
    pub fn new(
        model: String,
        reviewer: Option<String>,
        prefix_cache: bool,
        measure_energy: bool,
    ) -> Self {
        Self(Arc::new(Mutex::new(Snapshot {
            model,
            reviewer,
            prefix_cache,
            measure_energy,
            started: now(),
            ..Default::default()
        })))
    }

    fn lock(&self) -> MutexGuard<'_, Snapshot> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn snapshot(&self) -> Snapshot {
        self.lock().clone()
    }

    pub fn queue(
        &self,
        api: Api,
    ) -> Turn {
        let mut data = self.lock();
        data.queued += 1;
        data.next_id += 1;
        Turn {
            dashboard: self.clone(),
            id: data.next_id,
            api,
            started: Instant::now(),
            last_update: None,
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
    dashboard: Dashboard,
    id: usize,
    api: Api,
    started: Instant,
    last_update: Option<Instant>,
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

    pub fn progress(
        &mut self,
        stats: &ChatReplyStats,
    ) {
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
        outcome: &'static str,
        reason: &'static str,
        score: Option<f64>,
        momonga: GuardCheck,
        risk: Result<Option<Scores>, &'static str>,
        bash: Option<bash::Summary>,
        elapsed: Duration,
    ) -> Review {
        let review = Review {
            request: self.id,
            at: now(),
            outcome,
            reason,
            score: score.filter(|n| (0.0..=1.0).contains(n)),
            momonga,
            bash,
            command_risk: risk.ok().flatten(),
            risk_error: risk.err(),
            ms: elapsed.as_secs_f64() * 1000.0,
        };
        record(&mut self.dashboard.lock().reviews, review.clone());
        review
    }

    pub fn finish(
        mut self,
        stats: Option<&ChatReplyStats>,
    ) {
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
