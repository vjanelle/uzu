use super::*;

#[test]
fn brave_sends_only_the_encoded_query_and_uses_a_sensitive_header() {
    let brave = Brave::new(Endpoint::Web, "test-secret").unwrap();
    let search =
        SearchRequest::new("C++ & Rust", Some(vec!["Example.COM".into(), "example.org".into()]), None).unwrap();
    let request = brave.request(&search).build().unwrap();
    assert_eq!(request.method(), reqwest::Method::GET);
    assert_eq!(request.url().host_str(), Some("api.search.brave.com"));
    assert_eq!(request.url().path(), "/res/v1/web/search");
    let key = &request.headers()["X-Subscription-Token"];
    assert!(key.is_sensitive());
    assert_eq!(key, "test-secret");
    assert!(!format!("{request:?}").contains("test-secret"));
    let pairs = request.url().query_pairs().collect::<std::collections::HashMap<_, _>>();
    assert_eq!(pairs["q"], "C++ & Rust site:example.com OR site:example.org");
    assert_eq!(pairs["text_decorations"], "false");
    assert_eq!(pairs.len(), 3);
    assert!(Brave::new(Endpoint::Web, "").is_err());
    assert!(Brave::new(Endpoint::Web, "a\nb").is_err());
}

#[test]
fn brave_maps_web_results_and_ignores_other_sections() {
    let response: WebResponse = serde_json::from_str(
        r#"{"web":{"results":[
        {"title":"Example","url":"https://example.org","description":"a snippet"},
        {"title":"Second","url":"https://example.net"}]},"videos":{"results":[{}]}}"#,
    )
    .unwrap();
    let hits = response.results();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].title, "Example");
    assert_eq!(hits[0].url, "https://example.org");
    assert_eq!(hits[0].snippet, "a snippet");
    assert_eq!(hits[1].snippet, "");
    assert!(serde_json::from_str::<WebResponse>(r#"{"type":"search"}"#).unwrap().results().is_empty());
    assert!(serde_json::from_str::<WebResponse>(r#"{"web":{"results":[{"title":"Missing URL"}]}}"#).is_err());
}

#[test]
fn blocked_domains_include_subdomains_but_not_similar_names() {
    let search = SearchRequest::new("query", None, Some(vec!["example.com".into()])).unwrap();
    assert!(!search.permits("https://example.com"));
    assert!(!search.permits("https://news.Example.Com.:443/test"));
    assert!(search.permits("https://notexample.com"));
    assert!(!search.permits("javascript:alert(1)"));
    assert!(!search.permits("https://example.com@other.org"));
}

#[test]
fn llm_context_uses_the_shared_key_and_filters_with_a_bounded_context() {
    let brave = Brave::new(Endpoint::LlmContext, "test-secret").unwrap();
    let search = SearchRequest::new("C++ & Rust", None, Some(vec!["example.org".into()])).unwrap();
    let request = brave.request(&search).build().unwrap();
    assert_eq!(request.method(), reqwest::Method::GET);
    assert_eq!(request.url().host_str(), Some("api.search.brave.com"));
    assert_eq!(request.url().path(), "/res/v1/llm/context");
    let key = &request.headers()["X-Subscription-Token"];
    assert!(key.is_sensitive());
    assert_eq!(key, "test-secret");
    let pairs = request.url().query_pairs().collect::<std::collections::HashMap<_, _>>();
    assert_eq!(pairs["q"], "C++ & Rust NOT site:example.org");
    assert_eq!(pairs["maximum_number_of_urls"], "8");
    assert_eq!(pairs["maximum_number_of_tokens"], "4096");
    assert_eq!(pairs["maximum_number_of_tokens_per_url"], "1024");
    assert_eq!(pairs.len(), 4);
}

#[test]
fn llm_context_keeps_excerpts_with_their_source_in_rank_order() {
    let response: ContextResponse = serde_json::from_str(
        r#"{
        "grounding":{"generic":[
            {"title":"Rust","url":"https://example.org/rust","snippets":["First","fn main() {}"]},
            {"title":"C++","url":"https://example.net/cpp","snippets":["Second"]}
        ],"map":[]},
        "sources":{"https://example.org/rust":{"snippet":"duplicate"}}
    }"#,
    )
    .unwrap();
    let hits = response.results();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].title, "Rust");
    assert_eq!(hits[0].url, "https://example.org/rust");
    assert_eq!(hits[0].snippet, "First\nfn main() {}");
    assert_eq!(hits[1].snippet, "Second");
    assert!(serde_json::from_str::<ContextResponse>(r#"{"grounding":{"generic":[]}}"#).unwrap().results().is_empty());
    assert!(
        serde_json::from_str::<ContextResponse>(r#"{"grounding":{"generic":[{"snippets":["no source"]}]}}"#).is_err()
    );
}
