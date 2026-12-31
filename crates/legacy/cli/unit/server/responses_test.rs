use super::*;

async fn events(body: Value) -> Vec<Value> {
    let client = client(isolation::pool(1, 0).await, None, false).await;
    let response = client.post("/v1/responses").json(&body).dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    let sse = response.into_string().await.unwrap();
    assert!(!sse.contains("[DONE]"));
    let events: Vec<Value> = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
        assert!(sse.contains(&format!("event:{}", event["type"].as_str().unwrap())));
    }
    assert_eq!(events[0]["type"], "response.created");
    events
}

#[tokio::test]
async fn streams_text_and_returns_the_same_message_in_json() {
    let mut body = json!({"model":"local","input":"hello","stream":true,"store":false});
    let stream = events(body.clone()).await;
    let last = stream.last().unwrap();
    assert_eq!(last["type"], "response.completed");
    let reply = &last["response"];
    assert_eq!(reply["object"], "response");
    assert_eq!(reply["output"][0]["content"][0]["text"], "hello");
    assert!(stream.iter().any(|event| event["type"] == "response.output_text.delta" && event["delta"] == "hello"));
    assert!(reply["usage"]["input_tokens"].is_number());
    body["stream"] = json!(false);
    let client = client(isolation::pool(1, 0).await, None, false).await;
    let result = client.post("/v1/responses").json(&body).dispatch().await.into_json::<Value>().await.unwrap();
    assert_eq!(result["output"][0]["content"], reply["output"][0]["content"]);
    assert_eq!(result["status"], "completed");
}

#[tokio::test]
async fn streams_one_complete_function_call_and_accepts_its_result() {
    let mut body = json!({"model":"local","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"call"}]}],
        "stream":true,"tools":[{"type":"function","name":"read","parameters":{"type":"object","properties":{"limit":{"type":"integer"}}}}]});
    let stream = events(body.clone()).await;
    let calls: Vec<_> = stream.iter().filter(|e| e["type"] == "response.output_item.done").collect();
    assert_eq!(calls.len(), 1);
    let item = &calls[0]["item"];
    assert_eq!(item["type"], "function_call");
    assert_eq!(item["name"], "read");
    assert_eq!(serde_json::from_str::<Value>(item["arguments"].as_str().unwrap()).unwrap(), json!({"limit":5}));
    assert_eq!(stream.last().unwrap()["response"]["output"][0], *item);
    let input = body["input"].as_array_mut().unwrap();
    input.push(item.clone());
    input.push(
        json!({"type":"function_call_output","call_id":item["call_id"],"output":[{"type":"input_text","text":"ok"}]}),
    );
    assert_eq!(events(body).await.last().unwrap()["type"], "response.completed");
}

#[tokio::test]
async fn read_file_path_alias_matches_in_streamed_and_buffered_responses() {
    let mut body = json!({"model":"local","input":"call_path","stream":true,"tools":[
        {"type":"function","name":"read_file","parameters":{
            "type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]
        }},
        {"type":"function","name":"grep_search","parameters":{
            "type":"object","properties":{"path":{"type":"string"}}
        }}
    ]});
    let stream = events(body.clone()).await;
    let args: String = stream
        .iter()
        .filter(|event| event["type"] == "response.function_call_arguments.delta")
        .map(|event| event["delta"].as_str().unwrap())
        .collect();
    assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"file_path":"hurd_types.defs"}));
    assert_eq!(stream.last().unwrap()["response"]["output"][0]["arguments"], args);

    body["stream"] = json!(false);
    let client = client(isolation::pool(1, 0).await, None, false).await;
    let reply = client.post("/v1/responses").json(&body).dispatch().await.into_json::<Value>().await.unwrap();
    assert_eq!(reply["output"][0]["arguments"], args);
}

#[tokio::test]
async fn rejects_invalid_or_stateful_input_and_reports_stream_errors() {
    let client = client(isolation::pool(1, 0).await, None, false).await;
    for body in [
        json!({"model":"local","input":"hello","previous_response_id":"r"}),
        json!({"model":"local","input":"hello","store":true}),
        json!({"model":"local","input":[{"type":"item_reference","id":"m"}]}),
        json!({"model":"local","input":"hello","tools":[{"type":"web_search"}]}),
    ] {
        let result = client.post("/v1/responses").json(&body).dispatch().await;
        assert_eq!(result.status(), Status::BadRequest);
    }
    let stream = events(json!({"model":"local","input":"broken","stream":true})).await;
    assert_eq!(stream.last().unwrap()["type"], "response.failed");
    assert!(!stream.iter().any(|e| e["type"] == "response.completed"));
}
