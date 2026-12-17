use std::time::Duration;

use anyhow::{Result, ensure};
use reqwest::{Client, StatusCode, header::HeaderValue, redirect::Policy};
use serde::Deserialize;

use super::{SearchError, SearchProvider, SearchRequest, SearchResult};

pub(super) enum Endpoint {
    Web,
    LlmContext,
}

pub(super) struct Brave {
    endpoint: Endpoint,
    client: Client,
    key: HeaderValue,
}

impl Brave {
    pub(super) fn new(
        endpoint: Endpoint,
        key: &str,
    ) -> Result<Self> {
        ensure!(!key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic()), "Invalid BRAVE_SEARCH_API_KEY");
        let mut key = HeaderValue::from_str(key)?;
        key.set_sensitive(true);
        let client = Client::builder().timeout(Duration::from_secs(15)).redirect(Policy::none()).build()?;
        Ok(Self {
            endpoint,
            client,
            key,
        })
    }

    fn request(
        &self,
        request: &SearchRequest,
    ) -> reqwest::RequestBuilder {
        let mut query = request.query.clone();
        if !request.allowed_domains.is_empty() {
            query.push_str(" site:");
            query.push_str(&request.allowed_domains.join(" OR site:"));
        }
        for domain in &request.blocked_domains {
            query.push_str(" NOT site:");
            query.push_str(domain);
        }
        let builder = match self.endpoint {
            Endpoint::Web => self
                .client
                .get("https://api.search.brave.com/res/v1/web/search")
                .query(&[("text_decorations", "false"), ("count", "10")]),
            Endpoint::LlmContext => self.client.get("https://api.search.brave.com/res/v1/llm/context").query(&[
                ("maximum_number_of_urls", 8),
                ("maximum_number_of_tokens", 4096),
                ("maximum_number_of_tokens_per_url", 1024),
            ]),
        };
        builder
            .header("X-Subscription-Token", self.key.clone())
            .header("Accept", "application/json")
            .query(&[("q", query)])
    }
}

#[derive(Deserialize)]
struct WebResponse {
    web: Option<Web>,
}

#[derive(Deserialize)]
struct Web {
    results: Vec<Hit>,
}

#[derive(Deserialize)]
struct Hit {
    title: String,
    url: String,
    #[serde(default)]
    description: String,
}

#[derive(Deserialize)]
struct ContextResponse {
    grounding: Grounding,
}

#[derive(Deserialize)]
struct Grounding {
    generic: Vec<Source>,
}

#[derive(Deserialize)]
struct Source {
    url: String,
    title: String,
    snippets: Vec<String>,
}

#[rocket::async_trait]
impl SearchProvider for Brave {
    async fn search(
        &self,
        request: &SearchRequest,
    ) -> Result<Vec<SearchResult>, SearchError> {
        // Do not expose request URLs, provider errors or credentials to clients.
        let response = self.request(request).send().await.map_err(|_| SearchError::Unavailable)?;
        match response.status() {
            StatusCode::OK => {},
            StatusCode::TOO_MANY_REQUESTS => return Err(SearchError::RateLimited),
            StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => return Err(SearchError::InvalidQuery),
            _ => return Err(SearchError::Unavailable),
        }
        match self.endpoint {
            Endpoint::Web => response.json::<WebResponse>().await.map(WebResponse::results),
            Endpoint::LlmContext => response.json::<ContextResponse>().await.map(ContextResponse::results),
        }
        .map_err(|_| SearchError::Unavailable)
    }
}

impl WebResponse {
    fn results(self) -> Vec<SearchResult> {
        self.web
            .into_iter()
            .flat_map(|web| web.results)
            .map(|hit| SearchResult {
                title: hit.title,
                url: hit.url,
                snippet: hit.description,
            })
            .collect()
    }
}

impl ContextResponse {
    fn results(self) -> Vec<SearchResult> {
        self.grounding
            .generic
            .into_iter()
            .map(|source| SearchResult {
                title: source.title,
                url: source.url,
                snippet: source.snippets.join("\n"),
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "../../../unit/server/web_search_test.rs"]
mod tests;
