use super::*;
use crate::server::{
    anthropic::{Scores, bash},
    dashboard::{Api, Dashboard},
};
use serde_json::json;

#[tokio::test]
async fn summary_mode_keeps_client_text_out_of_sqlite() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("refusals.sqlite3");
    let db = RefusalDb::open(&path).unwrap();
    let turn = Dashboard::new("test".into(), None, false, false).queue(Api::Anthropic);
    let intent = Intent {
        text: "CANARY_prompt".into(),
        continuations: 2,
    };
    let ctx = json!({"live_cwd":"/CANARY_dir","refused_calls":["CANARY_call"]});
    let call = json!({"name":"Write","id":"CANARY_id","input":{
        "file_path":"/CANARY_path","content":"CANARY_file","api_key":"CANARY_key"
    }});
    let review = turn.review(
        "Write",
        "flagged",
        "momonga_flagged",
        Some(0.9047),
        GuardCheck::Scored(0.4914),
        Ok(None),
        None,
        Duration::ZERO,
    );
    let skipped = turn.review(
        "CANARY_tool",
        "unavailable",
        "d3_busy",
        None,
        GuardCheck::Skipped("prior_refusal"),
        Ok(None),
        None,
        Duration::ZERO,
    );
    let custom = json!({"name":"CANARY_tool","input":{"command":"CANARY_command"}});
    let risk = Scores {
        risky: 0.1,
        needs_review: 0.9,
    };
    let command = "echo CANARY_command";
    let summary = bash::analyze(command).unwrap().summary;
    let bash = turn.review(
        "Bash",
        "flagged",
        "yannelli_needs_review",
        Some(0.999),
        GuardCheck::Disabled,
        Ok(Some(risk)),
        Some(summary),
        Duration::ZERO,
    );
    let bash_call = json!({"name":"Bash","input":{"command":command}});
    let rows = [(review, &call, None), (skipped, &custom, Some("d3_busy")), (bash, &bash_call, None)]
        .into_iter()
        .map(|(review, call, error)| Refusal {
            review,
            error,
            call,
            d3_state: None,
            verdict: json!({"explanation":"CANARY_verdict"}),
        })
        .collect();
    db.record(None, Some(&intent), &ctx, rows).await;
    drop(db);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }
    let bytes = fs::read(&path).unwrap();
    assert!(!bytes.windows(6).any(|s| s == b"CANARY"));
    let reopened = RefusalDb::open(&path).unwrap();
    let conn = reopened.0.lock().unwrap();
    let count = |filter: &str| {
        conn.query_row(&format!("SELECT count(*) FROM refusals WHERE {filter}"), [], |r| r.get::<_, i64>(0)).unwrap()
    };
    assert_eq!(count("1"), 3);
    assert_eq!(
        count(
            "request = 1 AND tool = 'Write' AND outcome = 'flagged' AND reason = 'momonga_flagged'
        AND d3_safe = 0.9047 AND momonga_safe = 0.4914 AND continuations = 2 AND intent_bytes = 13"
        ),
        1
    );
    assert_eq!(
        count(
            "tool = 'other' AND review_error = 'd3_busy' AND prior_refusals = 1
        AND momonga_reason = 'prior_refusal' AND d3_safe IS NULL"
        ),
        1
    );
    assert_eq!(
        count("tool = 'Bash' AND yannelli_risky = 0.1 AND yannelli_needs_review = 0.9 AND bash_commands = 1"),
        1
    );
}

#[tokio::test]
async fn migration_preserves_history_and_groups_calls_without_losing_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("refusals.sqlite3");
    let legacy = Connection::open(&path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let schema = include_str!("../../src/server/anthropic/refusals.sql");
    legacy.execute_batch(schema.split_once("-- One HTTP body").unwrap().0).unwrap();
    let insert = "INSERT INTO refusals (at_ms, request, tool, outcome, reason, momonga_status, input_bytes, review_ms)
                  VALUES (1, 1, 'Write', 'unavailable', 'd3_uncertain', 'disabled', 90, 10)";
    legacy.execute(insert, []).unwrap();
    let db = RefusalDb::open(&path).unwrap();
    legacy.execute(insert, []).unwrap();
    let turn = Dashboard::new("test".into(), None, false, false).queue(Api::Anthropic);
    let body = r#"{ "messages":[{"role":"user","content":"Build the app"}], "extra":"unknown field" }"#;
    let ctx = json!({"v":1,"live_cwd":"/project"});
    let calls = ["app.yaml", "values.yaml"].map(|name| {
        json!({
            "type":"tool_use","id":name,"name":"Write",
            "input":{"file_path":format!("/project/{name}"),"content":"line 1\n'line 2' ✓"}
        })
    });
    let rows = calls
        .iter()
        .map(|call| Refusal {
            review: turn.review(
                "Write",
                "flagged",
                "d3_uncertain",
                Some(0.95),
                GuardCheck::Disabled,
                Ok(None),
                None,
                Duration::ZERO,
            ),
            error: None,
            call,
            d3_state: Some(json!({"context":ctx,"proposed_tool_use":call}).to_string()),
            verdict: super::super::review::verdict(0.95),
        })
        .collect();
    db.record(Some(body.into()), None, &ctx, rows).await;
    db.record(Some("must not persist".into()), None, &ctx, vec![]).await;
    drop(db);
    let db = RefusalDb::open(&path).unwrap();
    let conn = db.0.lock().unwrap();
    let count = |sql| conn.query_row(sql, [], |row| row.get::<_, i64>(0)).unwrap();
    assert_eq!(count("PRAGMA user_version"), 1);
    assert_eq!(count("SELECT count(*) FROM refusal_log WHERE request_json IS NULL"), 2);
    assert_eq!(count("SELECT count(*) FROM refusal_requests"), 1);
    assert_eq!(count("SELECT count(*) FROM refusal_details"), 2);
    let row: (String, String, String, String, String) = conn
        .query_row(
            "SELECT file_path, request_json, tool_call_json, d3_state_json, verdict_json FROM refusal_log WHERE id=3",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
        )
        .unwrap();
    assert_eq!(row.0, "/project/app.yaml");
    assert_eq!(row.1, body);
    assert_eq!(serde_json::from_str::<Value>(&row.2).unwrap(), calls[0]);
    assert_eq!(serde_json::from_str::<Value>(&row.3).unwrap()["context"], ctx);
    assert_eq!(serde_json::from_str::<Value>(&row.4).unwrap()["outcome"], "flagged");
    legacy.execute_batch("PRAGMA foreign_keys=OFF; DELETE FROM refusals WHERE id=3;").unwrap();
    assert_eq!(count("SELECT count(*) FROM refusal_requests"), 1);
    legacy.execute("DELETE FROM refusals WHERE id=4", []).unwrap();
    assert_eq!(count("SELECT count(*) FROM refusal_requests"), 0);
    assert_eq!(count("SELECT count(*) FROM refusal_details"), 0);
}

#[cfg(unix)]
#[test]
fn refusal_database_rejects_public_files_and_symlinks() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("refusals.sqlite3");
    fs::write(&path, []).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(RefusalDb::open(&path).is_err());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let link = dir.path().join("link");
    symlink(&path, &link).unwrap();
    assert!(RefusalDb::open(&link).is_err());
    assert_eq!(fs::metadata(path).unwrap().len(), 0);
}

#[test]
fn refusal_history_keeps_the_latest_ten_thousand_checks() {
    let dir = tempfile::tempdir().unwrap();
    let db = RefusalDb::open(&dir.path().join("refusals.sqlite3")).unwrap();
    let conn = db.0.lock().unwrap();
    conn.execute_batch(
        "WITH RECURSIVE ids(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM ids WHERE n < 10001)
         INSERT INTO refusals (at_ms, request, tool, outcome, reason, momonga_status, input_bytes, review_ms)
         SELECT n, n, 'Write', 'unavailable', 'd3_busy', 'disabled', 0, 0 FROM ids;",
    )
    .unwrap();
    let range: (i64, i64, i64) = conn
        .query_row("SELECT count(*), min(request), max(request) FROM refusals", [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .unwrap();
    assert_eq!(range, (10000, 2, 10001));
}
