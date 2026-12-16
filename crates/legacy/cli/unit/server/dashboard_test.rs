use super::*;
use crate::server::request_info::ServerKey;
use rocket::{
    http::{Header, Status},
    local::asynchronous::Client,
};
use shoji::types::session::chat::{ChatReplySpeculatorStats, ReplyEnergy};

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
    first.review("flagged", "d3_flagged", Some(0.01), GuardCheck::Disabled, Ok(None), None, Duration::from_millis(32));
    let mut third = dashboard.queue(Api::OpenAI);
    third.activate();
    assert_eq!(dashboard.snapshot().active.len(), 2);
    first.finish(Some(&stats));
    drop(third);
    let data = dashboard.snapshot();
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
fn history_is_bounded_and_missing_measurements_stay_unknown() {
    let d = Dashboard::new("test".into(), None, false, false);
    for _ in 0..LIMIT + 5 {
        let mut turn = d.queue(Api::OpenAI);
        turn.activate();
        turn.review("unavailable", "d3_busy", None, GuardCheck::Disabled, Ok(None), None, Duration::ZERO);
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
            .manage(Dashboard::new("private-model".into(), None, false, false))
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
    assert!(body["history"].as_array().unwrap().is_empty());
}
