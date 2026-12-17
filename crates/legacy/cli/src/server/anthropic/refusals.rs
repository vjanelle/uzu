//! Store sensitive request bodies locally. Project only the fields used by private dashboard history.
use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags, TransactionBehavior, params};
use serde_json::Value;

use super::review::{GuardCheck, Intent};
use crate::server::dashboard::Review;

#[derive(Clone)]
pub(in crate::server) struct RefusalDb(Arc<Mutex<Connection>>);

pub(super) fn capture_enabled() -> bool {
    std::env::var("MIRAI_LOG_REFUSAL_PAYLOADS").as_deref() == Ok("1")
}

pub(super) struct Refusal<'a> {
    pub review: Review,
    pub error: Option<&'static str>,
    pub call: &'a Value,
    pub d3_state: Option<String>,
    pub verdict: Value,
}

impl RefusalDb {
    pub fn open_default() -> Result<Self> {
        let dir = dirs::home_dir().context("Cannot find the home directory")?.join(".cache/uzu");
        fs::create_dir_all(&dir)?;
        let path = dir.join("refusals.sqlite3");
        let db = Self::open(&path)?;
        tracing::info!("Permission refusals will be stored in {}", path.display());
        if capture_enabled() {
            tracing::warn!("Full refusal logging is on. Request bodies and tool inputs can contain secrets.");
        }
        Ok(db)
    }

    fn open(path: &Path) -> Result<Self> {
        // Resolve cache mounts and macOS /var, but never follow a database symlink.
        let dir = path.parent().context("Missing database directory")?.canonicalize()?;
        let path = dir.join(path.file_name().context("Missing database name")?);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            match fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path) {
                Ok(_) => {},
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let meta = path.symlink_metadata()?;
                    anyhow::ensure!(
                        meta.is_file() && meta.permissions().mode() & 0o077 == 0,
                        "The refusal database must be a private regular file"
                    );
                },
                Err(e) => return Err(e.into()),
            }
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW;
        #[cfg(not(unix))]
        let flags = flags | OpenFlags::SQLITE_OPEN_CREATE;
        let mut db = Connection::open_with_flags(path, flags)?;
        db.busy_timeout(Duration::from_millis(100))?;
        db.execute_batch("PRAGMA foreign_keys = ON; PRAGMA secure_delete = ON;")?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let version: i64 = tx.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        anyhow::ensure!(version <= 1, "Unsupported refusal database version {version}");
        if version == 0 {
            tx.execute_batch(include_str!("refusals.sql"))?;
            tx.pragma_update(None, "user_version", 1)?;
        }
        tx.commit()?;
        Ok(Self(Arc::new(Mutex::new(db))))
    }

    // Select only display fields. Never join the request body or return arbitrary tool inputs.
    pub(in crate::server) fn page(
        &self,
        through: Option<i64>,
        size: usize,
    ) -> Result<Value> {
        use crate::server::dashboard::command_preview;
        use serde_json::json;

        let mut db = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = db.transaction()?;
        let (saved, newest): (i64, i64) =
            tx.query_row("SELECT count(*), coalesce(max(id), 0) FROM refusals", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?;
        let end = through.filter(|n| *n > 0 && *n <= newest).unwrap_or(newest);
        let mut query = tx.prepare(
            "SELECT r.id, r.at_ms, r.request, r.tool, r.outcome, r.reason, r.d3_safe, r.review_ms,
                    r.bash_commands, r.bash_effects, r.momonga_status, r.momonga_safe, r.momonga_reason,
                    r.yannelli_risky, r.yannelli_needs_review, r.yannelli_error,
                    CASE WHEN r.tool = 'Bash' AND json_type(d.tool_call_json, '$.input.command') = 'text'
                         THEN substr(json_extract(d.tool_call_json, '$.input.command'), 1, 4097) END,
                    substr(json_extract(d.verdict_json, '$.explanation'), 1, 1024)
             FROM refusals r LEFT JOIN refusal_details d ON d.refusal_id = r.id
             WHERE r.id <= ? ORDER BY r.id DESC LIMIT ?",
        )?;
        let rows = query.query_map([end, size as i64 + 1], |r| {
            let text = |i: usize| r.get::<_, Option<String>>(i);
            let number = |i: usize| r.get::<_, Option<f64>>(i);
            let effects = text(9)?.unwrap_or_default();
            let effects: Vec<_> = effects.split(", ").filter(|s| !s.is_empty()).collect();
            let risk = number(13)?;
            let needs_review = number(14)?;
            let commands = r.get::<_, Option<i64>>(8)?;
            Ok(json!({
                "id": r.get::<_, i64>(0)?, "at": r.get::<_, i64>(1)?, "request": r.get::<_, i64>(2)?,
                "tool": text(3)?, "outcome": text(4)?, "reason": text(5)?, "score": number(6)?, "ms": number(7)?,
                "bash": commands.map(|count| json!({"commands":count,"effects":effects})),
                "momonga": {"status":text(10)?, "value":number(11)?.map(Value::from).or(text(12)?.map(Value::from))},
                "command_risk": risk.zip(needs_review).map(|(r,n)| json!({"risky":r,"needs_review":n})),
                "risk_error":text(15)?, "command":text(16)?.as_deref().map(command_preview), "explanation":text(17)?
            }))
        })?;
        let mut blocked = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        let older = blocked.get(size).and_then(|row| row["id"].as_i64());
        blocked.truncate(size);
        let newer: Option<i64> = tx.query_row(
            "SELECT max(id) FROM (SELECT id FROM refusals WHERE id > ? ORDER BY id LIMIT ?)",
            [end, size as i64],
            |r| r.get(0),
        )?;
        Ok(json!({"blocked":blocked, "saved":saved, "newest":newest, "through":end, "page_size":size,
                  "older":older, "newer":newer, "details":true}))
    }

    pub(super) async fn record(
        &self,
        request_json: Option<String>,
        intent: Option<&Intent>,
        context: &Value,
        refusals: Vec<Refusal<'_>>,
    ) {
        if refusals.is_empty() {
            return;
        }
        let intent_bytes = intent.map(|task| task.text.len() as i64);
        let continuations = intent.map(|task| task.continuations as i64);
        let prior_refusals = context["refused_calls"].as_array().map(|calls| calls.len() as i64);
        let mut rows = Vec::new();
        let mut bytes = request_json.as_ref().map_or(0, String::len);
        for refusal in refusals {
            let call = refusal.call;
            let input_bytes = call["input"].to_string().len() as i64;
            let payload = request_json.as_ref().map(|_| {
                let call = call.to_string();
                let verdict = refusal.verdict.to_string();
                bytes += call.len() + verdict.len() + refusal.d3_state.as_ref().map_or(0, String::len);
                (call, refusal.d3_state, verdict)
            });
            rows.push((refusal.review, refusal.error, input_bytes, payload));
        }
        let db = Arc::clone(&self.0);
        let result = tokio::task::spawn_blocking(move || -> rusqlite::Result<()> {
            let mut db = db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let tx = db.transaction()?;
            let request_id = if let Some(body) = request_json {
                tx.execute(
                    "INSERT INTO refusal_requests(request_json, payload_bytes) VALUES (?, ?)",
                    params![body, bytes as i64],
                )?;
                Some(tx.last_insert_rowid())
            } else {
                None
            };
            for (review, error, input_bytes, payload) in rows {
                let (status, safe, detail) = match review.momonga {
                    GuardCheck::Disabled => ("disabled", None, None),
                    GuardCheck::Scored(score) => ("scored", Some(score), None),
                    GuardCheck::Skipped(reason) => ("skipped", None, Some(reason)),
                    GuardCheck::Failed(reason) => ("failed", None, Some(reason)),
                };
                tx.execute(
                    "INSERT INTO refusals (
                        at_ms, request, tool, outcome, reason, d3_safe, review_error,
                        momonga_status, momonga_safe, momonga_reason,
                        yannelli_risky, yannelli_needs_review, yannelli_error,
                        intent_bytes, continuations, input_bytes, prior_refusals,
                        bash_commands, bash_effects, review_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    params![
                        review.at as i64,
                        review.request as i64,
                        review.tool,
                        review.outcome,
                        review.reason,
                        review.score,
                        error,
                        status,
                        safe,
                        detail,
                        review.command_risk.map(|s| s.risky),
                        review.command_risk.map(|s| s.needs_review),
                        review.risk_error,
                        intent_bytes,
                        continuations,
                        input_bytes,
                        prior_refusals,
                        review.bash.as_ref().map(|b| b.commands as i64),
                        review.bash.map(|b| b.effects.join(", ")),
                        review.ms,
                    ],
                )?;
                if let Some((call, state, verdict)) = payload {
                    tx.execute(
                        "INSERT INTO refusal_details
                         (refusal_id, request_id, tool_call_json, d3_state_json, verdict_json) VALUES (?, ?, ?, ?, ?)",
                        params![tx.last_insert_rowid(), request_id, call, state, verdict],
                    )?;
                }
            }
            if let Some(newest) = request_id {
                // Keep whole request groups. Large histories must not fill the cache volume.
                tx.execute(
                    "DELETE FROM refusal_requests WHERE id <> ? AND id IN (
                         SELECT id FROM (SELECT id, sum(payload_bytes) OVER (ORDER BY id DESC) AS total
                                         FROM refusal_requests) WHERE total > 536870912
                     )",
                    [newest],
                )?;
            }
            tx.commit()
        })
        .await;
        match result {
            Ok(Ok(())) => {},
            Ok(Err(error)) => tracing::warn!("Cannot store the permission refusal. {error}"),
            Err(error) => tracing::warn!("The refusal log task failed. {error}"),
        }
    }
}

#[cfg(test)]
#[path = "../../../unit/server/refusals_test.rs"]
mod tests;
