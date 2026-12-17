mod brave;

use std::{env, sync::Arc};

use anyhow::{Context, Result, bail};
use reqwest::Url;

pub struct SearchRequest {
    pub query: String,
    pub allowed_domains: Vec<String>,
    pub blocked_domains: Vec<String>,
}

pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

pub enum SearchError {
    RateLimited,
    Unavailable,
    InvalidQuery,
}

#[rocket::async_trait]
pub trait SearchProvider: Send + Sync {
    async fn search(
        &self,
        request: &SearchRequest,
    ) -> Result<Vec<SearchResult>, SearchError>;
}

pub fn from_env() -> Result<Option<Arc<dyn SearchProvider>>> {
    let endpoint = match env::var("MIRAI_WEB_SEARCH_PROVIDER").as_deref() {
        Err(env::VarError::NotPresent) | Ok("") => return Ok(None),
        Ok("brave") => brave::Endpoint::Web,
        Ok("brave-llm") => brave::Endpoint::LlmContext,
        _ => bail!("MIRAI_WEB_SEARCH_PROVIDER must be brave, brave-llm or unset"),
    };
    let key = env::var("BRAVE_SEARCH_API_KEY").ok().context("Brave Search requires BRAVE_SEARCH_API_KEY")?;
    Ok(Some(Arc::new(brave::Brave::new(endpoint, &key)?)))
}

impl SearchRequest {
    pub fn new(
        query: &str,
        allowed: Option<Vec<String>>,
        blocked: Option<Vec<String>>,
    ) -> Result<Self, String> {
        if query.trim().is_empty() {
            return Err("empty web search query".into());
        }
        if allowed.is_some() && blocked.is_some() {
            return Err("specify only one of allowed_domains or blocked_domains".into());
        }
        if allowed.as_ref().is_some_and(Vec::is_empty) {
            return Err("allowed_domains must not be empty".into());
        }
        let mut request = Self {
            query: query.trim().to_owned(),
            allowed_domains: allowed.unwrap_or_default(),
            blocked_domains: blocked.unwrap_or_default(),
        };
        for domain in request.allowed_domains.iter_mut().chain(&mut request.blocked_domains) {
            domain.make_ascii_lowercase();
            if domain.len() > 253
                || domain.split('.').any(|label| {
                    label.is_empty()
                        || label.len() > 63
                        || label.starts_with('-')
                        || label.ends_with('-')
                        || !label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                })
            {
                return Err("web search filters require bare domain names".into());
            }
        }
        Ok(request)
    }

    // Enforce the filters even when the provider ignores search operators.
    pub fn permits(
        &self,
        url: &str,
    ) -> bool {
        let Ok(url) = Url::parse(url) else {
            return false;
        };
        let Some(host) = url.host_str() else {
            return false;
        };
        let host = host.trim_end_matches('.');
        let matches =
            |domain: &String| host == domain || host.strip_suffix(domain).is_some_and(|prefix| prefix.ends_with('.'));
        matches!(url.scheme(), "http" | "https")
            && url.username().is_empty()
            && url.password().is_none()
            && (self.allowed_domains.is_empty() || self.allowed_domains.iter().any(matches))
            && !self.blocked_domains.iter().any(matches)
    }
}
