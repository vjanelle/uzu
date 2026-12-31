use super::*;
use rocket::{
    http::{Header, Status},
    local::asynchronous::Client,
};
use shoji::types::session::chat::{ChatReplySpeculatorStats, ReplyEnergy};

#[test]
fn server_output_counts_each_token_once_across_concurrent_chats() {
    let dashboard = Dashboard::new("test".into(), None, false, false);
    let mut first = dashboard.queue(Api::Anthropic);
    let mut second = dashboard.queue(Api::OpenAI);
    first.activate();
    second.activate();
    let stats = |count| ChatReplyStats {
        tokens_count_output: Some(count),
        generate_tokens_per_second: Some(100.0),
        ..Default::default()
    };
    first.progress(&stats(4));
    second.progress(&stats(5));
    first.progress(&stats(10));
    first.progress(&stats(10));
    first.progress(&ChatReplyStats::default());
    first.progress(&stats(8));
    assert_eq!(dashboard.snapshot().output_tokens_per_second, 3.0);
    assert_eq!(dashboard.snapshot().output_tokens_per_second, 3.0);

    first.finish(Some(&stats(15)));
    second.progress(&stats(10));
    drop(second);
    let data = dashboard.snapshot();
    assert_eq!(data.output_tokens_per_second, 5.0);
    assert_eq!((data.completed, data.interrupted), (1, 1));
    assert_eq!(data.history[0].decode, Some(100.0));

    let mut short = dashboard.queue(Api::OpenAI);
    short.activate();
    short.finish(Some(&stats(5)));
    assert_eq!(dashboard.snapshot().output_tokens_per_second, 6.0);
}

#[test]
fn server_output_expires_after_five_seconds_without_new_requests() {
    let mut window = OutputWindow::default();
    let start = Instant::now();
    window.add(start, 3);
    window.add(start, 7);
    window.add(start + Duration::from_secs(2), 5);
    assert_eq!(window.buckets.len(), 2);
    assert_eq!(window.rate(start + Duration::from_secs(4)), 3.0);
    assert_eq!(window.rate(start + Duration::from_secs(5)), 1.0);
    assert_eq!(window.rate(start + Duration::from_secs(7)), 0.0);
}

#[test]
fn tracks_queue_progress_and_review_even_when_another_turn_starts() {
    let dashboard = Dashboard::new("Qwen".into(), Some("d3".into()), true, true);
    let mut first = dashboard.queue(Api::Anthropic);
    let second = dashboard.queue(Api::OpenAI);
    assert_eq!(dashboard.snapshot().queued, 2);
    first.activate();
    let stats = ChatReplyStats {
        tokens_count_input: Some(20),
        tokens_count_input_cached: Some(80),
        tokens_count_output: Some(7),
        input_energy: Some(ReplyEnergy::Total {
            total: 2.0,
        }),
        output_energy: Some(ReplyEnergy::Total {
            total: 1.0,
        }),
        memory_used_bytes: Some(4096),
        speculator_stats: Some(ChatReplySpeculatorStats {
            tokens_per_forward_pass: 2.5,
            num_decode_forward_passes: 4,
        }),
        ..Default::default()
    };
    first.progress(&stats);
    assert_eq!(dashboard.snapshot().active[0].output, Some(7));
    drop(second);
    assert_eq!(dashboard.snapshot().queued, 0);
    first.review(
        &serde_json::json!({"name":"Edit"}),
        "flagged",
        "d3_flagged",
        Some(0.01),
        GuardCheck::Disabled,
        Ok(None),
        None,
        Duration::from_millis(32),
    );
    let mut third = dashboard.queue(Api::OpenAI);
    third.activate();
    assert_eq!(dashboard.snapshot().active.len(), 2);
    first.finish(Some(&stats));
    drop(third);
    let data = dashboard.snapshot();
    assert_eq!(data.output_tokens_per_second, 1.4);
    assert_eq!(data.completed, 1);
    assert_eq!(data.interrupted, 2);
    assert!(data.active.is_empty());
    let sample = &data.history[0];
    assert_eq!(
        (sample.input, sample.cached, sample.joules, sample.memory),
        (Some(100), Some(80), Some(3.0), Some(4096))
    );
    assert_eq!(sample.accepted, Some(2.5));
    assert_eq!(data.reviews[0].request, sample.id);
    assert_eq!(data.reviews[0].ms, 32.0);
    assert_eq!(data.reviews[0].score, Some(0.01));
}

#[test]
fn cache_status_reports_actual_reuse_and_backend_fallback() {
    let dashboard = Dashboard::new("test".into(), None, true, false);
    for (status, cached, expected) in [
        (CacheStatus::Matched, 50, "hit"),
        (CacheStatus::Matched, 0, "token_mismatch"),
        (CacheStatus::HistoryChanged, 0, "history_changed"),
        (CacheStatus::NoIdleMatch, 0, "no_idle_match"),
        (CacheStatus::Disabled, 0, "disabled"),
    ] {
        let mut turn = dashboard.queue(Api::Anthropic);
        turn.cache = Some(status);
        turn.activate();
        let stats = ChatReplyStats {
            tokens_count_input: Some(10),
            tokens_count_input_cached: Some(cached),
            ..Default::default()
        };
        turn.progress(&stats);
        assert_eq!(serde_json::json!(dashboard.snapshot().active[0].cache), expected);
        turn.finish(Some(&stats));
        assert_eq!(serde_json::json!(dashboard.snapshot().history.back().unwrap().cache), expected);
    }
}

#[test]
fn history_is_bounded_and_missing_measurements_stay_unknown() {
    let d = Dashboard::new("test".into(), None, false, false);
    for _ in 0..LIMIT + 5 {
        let mut turn = d.queue(Api::OpenAI);
        turn.activate();
        turn.review(
            &serde_json::json!({"name":"Read"}),
            "unavailable",
            "d3_busy",
            None,
            GuardCheck::Disabled,
            Ok(None),
            None,
            Duration::ZERO,
        );
        turn.finish(Some(&ChatReplyStats::default()));
    }
    let data = d.snapshot();
    assert_eq!(data.history.len(), LIMIT);
    assert_eq!(data.reviews.len(), LIMIT);
    assert_eq!(data.history.front().unwrap().id, 6);
    assert!(data.history.back().unwrap().joules.is_none());
    assert_eq!(data.completed, LIMIT + 5);
}

#[rocket::async_test]
async fn dashboard_shell_is_static_and_metrics_require_the_server_key() {
    let client = Client::tracked(
        rocket::build()
            .manage(ServerKey::new(Some("secret".into())).unwrap())
            .manage(Dashboard::new("private-model".into(), None, true, false))
            .manage(ChatState {
                preserve_thinking: Default::default(),
                shared: None,
                #[cfg(any(target_os = "macos", target_os = "linux"))]
                disk: None,
                routing: None,
                pool: crate::server::pool::Pool::with_cache(1, 0, 1024, |_| None, || panic!("unexpected inference"))
                    .unwrap(),
                supports_token_count: true,
                supports_system_text: true,
                thinking_support: crate::common::thinking::ThinkingSupport::Unsupported,
                prefix_cache: true,
            })
            .mount("/", rocket::routes![page, metrics]),
    )
    .await
    .unwrap();
    let html = client.get("/dashboard").dispatch().await.into_string().await.unwrap();
    assert!(!html.contains("private-model"));
    assert_eq!(client.get("/dashboard/metrics").dispatch().await.status(), Status::Unauthorized);
    let response = client.get("/dashboard/metrics").header(Header::new("x-api-key", "secret")).dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    assert_eq!(response.headers().get_one("Cache-Control"), Some("no-store"));
    let body = response.into_json::<serde_json::Value>().await.unwrap();
    assert_eq!(body["model"], "private-model");
    assert_eq!(body["disk"]["disabled_reason"], "off");
    assert_eq!(body["cache"], serde_json::json!({"idle":0,"budget":1024,"bytes":0,"evictions":0}));
    assert!(html.contains("Cache status"));
    assert_eq!(body["output_tokens_per_second"], 0.0);
    assert_eq!(body["output_window_seconds"], 5);
    assert!(body["history"].as_array().unwrap().is_empty());
}

#[rocket::async_test]
async fn approvals_survive_review_eviction_and_keep_one_row_per_approved_call() {
    let dashboard = Dashboard::new("test".into(), Some("Qwen".into()), false, false);
    let client = Client::tracked(
        rocket::build()
            .manage(ServerKey::new(Some("secret".into())).unwrap())
            .manage(dashboard.clone())
            .mount("/", rocket::routes![approvals]),
    )
    .await
    .unwrap();
    let path = "/dashboard/approvals";
    assert_eq!(client.get(path).dispatch().await.status(), Status::Unauthorized);
    let get = |path: String| client.get(path).header(Header::new("x-api-key", "secret")).dispatch();
    let empty = get(path.into()).await.into_json::<serde_json::Value>().await.unwrap();
    assert_eq!(empty["saved"], 0);
    assert_eq!(empty["approvals"], serde_json::json!([]));

    let turn = dashboard.queue(Api::Anthropic);
    turn.review(
        &serde_json::json!({"name":"CANARY_tool"}),
        "not_flagged",
        "approved",
        None,
        GuardCheck::Disabled,
        Ok(None),
        None,
        Duration::ZERO,
    );
    turn.review(
        &serde_json::json!({"name":"Bash"}),
        "not_flagged",
        "gh_status_approved",
        None,
        GuardCheck::Skipped("context"),
        Ok(Some(Scores {
            risky: 0.8,
            needs_review: 0.2,
        })),
        Some(bash::Summary {
            commands: 1,
            effects: vec!["network"],
            ..Default::default()
        }),
        Duration::from_millis(12),
    );
    for _ in 0..LIMIT {
        turn.review(
            &serde_json::json!({"name":"Read"}),
            "flagged",
            "momonga_flagged",
            Some(0.999),
            GuardCheck::Scored(0.1),
            Ok(None),
            None,
            Duration::ZERO,
        );
        turn.review(
            &serde_json::json!({"name":"Read"}),
            "unavailable",
            "d3_busy",
            None,
            GuardCheck::Disabled,
            Ok(None),
            None,
            Duration::ZERO,
        );
    }
    assert!(dashboard.snapshot().reviews.iter().all(|r| r.outcome != "not_flagged"));
    let response = get(path.into()).await;
    assert_eq!(response.status(), Status::Ok);
    assert_eq!(response.headers().get_one("Cache-Control"), Some("no-store"));
    let page = response.into_json::<serde_json::Value>().await.unwrap();
    assert_eq!(page["saved"], 2);
    assert_eq!(page["missed"], 0);
    assert_eq!(page["reviewer"], "Qwen");
    assert!(!page.to_string().contains("CANARY"));
    let rows = page["approvals"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["request"], rows[1]["request"]);
    assert_eq!(rows[0]["tool"], "Bash");
    assert_eq!(rows[0]["ms"], 12.0);
    assert_eq!(rows[0]["reason"], "gh_status_approved");
    assert_eq!(rows[0]["command_risk"]["risky"], 0.8);
    assert_eq!(rows[0]["bash"]["commands"], 1);
    assert_eq!(rows[1]["tool"], "other");
    assert!(rows[1]["score"].is_null());

    for _ in 0..APPROVAL_PAGE_SIZE {
        turn.review(
            &serde_json::json!({"name":"Edit"}),
            "not_flagged",
            "approved",
            Some(0.999),
            GuardCheck::Disabled,
            Ok(None),
            None,
            Duration::ZERO,
        );
    }
    let latest = get(path.into()).await.into_json::<serde_json::Value>().await.unwrap();
    assert_eq!(latest["through"], APPROVAL_PAGE_SIZE + 2);
    assert_eq!(latest["approvals"].as_array().unwrap().len(), APPROVAL_PAGE_SIZE);
    assert_eq!(latest["approvals"][0]["score"], 0.999);
    let older = get(format!("{path}?through=2")).await.into_json::<serde_json::Value>().await.unwrap();
    assert_eq!(older["approvals"], page["approvals"]);
    let fresh = Dashboard::new("test".into(), Some("Qwen".into()), false, false);
    assert_eq!(fresh.approvals.lock().unwrap().saved, 0);
}

#[test]
fn disk_cache_metrics_report_only_confirmed_reuse_and_first_output() {
    let dashboard = Dashboard::new("/CANARY/model".into(), None, true, false);
    for (result, cached, expected) in [
        (Ok(true), 84000, "disk"),
        (Ok(true), 0, "failed_restore"),
        (Err(std::io::Error::other("CANARY")), 0, "failed_restore"),
        (Ok(false), 0, "fresh"),
        (Ok(false), 84000, "ram"),
    ] {
        let mut turn = dashboard.queue(Api::Anthropic);
        turn.started -= Duration::from_millis(10);
        turn.queued = turn.started;
        turn.activate();
        turn.record_restore(result, Duration::from_millis(3));
        let mut stats = ChatReplyStats {
            tokens_count_input: Some(14),
            tokens_count_input_cached: Some(cached),
            tokens_count_output: Some(0),
            time_to_first_token: Some(0.001),
            ..Default::default()
        };
        turn.progress(&stats);
        assert!(dashboard.snapshot().active[0].arrival_to_first_token_ms.is_none());
        turn.started -= Duration::from_millis(7);
        stats.tokens_count_output = Some(1);
        turn.progress(&stats);
        let first = dashboard.snapshot().active[0].arrival_to_first_token_ms.unwrap();
        turn.started -= Duration::from_millis(50);
        stats.tokens_count_output = Some(8);
        turn.progress(&stats);
        turn.finish(Some(&stats));
        let data = dashboard.snapshot();
        let sample = data.history.back().unwrap();
        assert_eq!(serde_json::json!(sample.cache_source), expected);
        assert_eq!(sample.ttft, Some(0.001));
        let arrival_ms = sample.arrival_to_first_token_ms.unwrap();
        let queue_ms = sample.queue_ms;
        let restore_ms = sample.restore_ms.unwrap();
        assert_eq!(arrival_ms, first);
        assert!(queue_ms >= 10.);
        assert_eq!(restore_ms, 3.);
        let metrics_contain_canary = serde_json::to_string(&data).unwrap().contains("CANARY");
        assert!(arrival_ms >= queue_ms + restore_ms && !metrics_contain_canary);
        if expected == "disk" {
            assert_eq!(sample.cached, Some(84000));
            assert_eq!(sample.input, Some(84014));
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[rocket::async_test]
async fn disk_cache_metrics_expose_storage_counts_without_private_data() {
    use crate::server::disk_cache::{self, DiskStore, identity::Routing, worker::DiskCache};

    let temp = tempfile::tempdir().unwrap();
    let store = Arc::new(DiskStore::open(&temp.path().join("CANARY"), 1 << 20).unwrap());
    let routing = Routing::for_test(store.clone(), [3; 32], [4; 32]);
    let dashboard = Dashboard::new("test".into(), None, true, false).with_disk(DiskMetrics {
        startup_ms: Some(24.),
        fingerprint_ms: Some(20.),
        ..Default::default()
    });
    let client = Client::tracked(
        rocket::build()
            .manage(ServerKey::new(Some("CANARY".into())).unwrap())
            .manage(dashboard)
            .manage(ChatState {
                preserve_thinking: Default::default(),
                shared: None,
                disk: Some(DiskCache::new(store.clone(), 1024)),
                routing: Some(Arc::new(routing)),
                pool: crate::server::pool::Pool::with_cache(1, 0, 1024, |_| None, || panic!("unexpected inference"))
                    .unwrap(),
                supports_token_count: true,
                supports_system_text: true,
                thinking_support: crate::common::thinking::ThinkingSupport::Unsupported,
                prefix_cache: true,
            })
            .mount("/", rocket::routes![metrics]),
    )
    .await
    .unwrap();
    // Update the real store after launch so a startup-only snapshot cannot pass.
    let header = disk_cache::Header {
        namespace: [42; 32],
        visible: [43; 32],
        complete: [44; 32],
        state: [45; 32],
        message_count: 2,
        metadata_len: 6,
        state_len: 6,
    };
    store.put(&header, 12, |out| out.write_all(b"CANARYCANARY")).unwrap();
    let path = "/dashboard/metrics";
    assert_eq!(client.get(path).dispatch().await.status(), Status::Unauthorized);
    let response = client.get(path).header(Header::new("x-api-key", "CANARY")).dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    let body = response.into_json::<serde_json::Value>().await.unwrap();
    assert!(!body.to_string().contains("CANARY"));
    let disk = &body["disk"];
    assert!(disk["disabled_reason"].is_null());
    assert_eq!(disk["limit"], 1 << 20);
    assert_eq!(disk["entries"], 1);
    assert!(disk["bytes"].as_u64().unwrap() > 12);
    assert_eq!(disk["startup_ms"], 24.);
    assert_eq!(disk["fingerprint_ms"], 20.);
    assert_eq!(disk["outgoing_bytes"], 0);
    assert_eq!(disk["hits"], 0);
}

#[test]
fn command_previews_are_bounded_private_and_absent_from_metrics() {
    let command = format!("{}🦀CANARY", "a".repeat(4095));
    let preview = command_preview(&command);
    assert_eq!(preview, format!("{}… [truncated]", "a".repeat(4095)));
    let dashboard = Dashboard::new("test".into(), Some("judge".into()), false, false).with_history(true, None);
    let turn = dashboard.queue(Api::Anthropic);
    turn.review(
        &serde_json::json!({"name":"Bash","input":{"command":"echo CANARY"}}),
        "not_flagged",
        "approved",
        None,
        GuardCheck::Disabled,
        Ok(None),
        None,
        Duration::ZERO,
    );
    assert!(!serde_json::to_string(&dashboard.snapshot()).unwrap().contains("CANARY"));
}
