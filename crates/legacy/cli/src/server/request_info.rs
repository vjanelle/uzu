use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rocket::{
    Request,
    http::{Method, Status},
    request::{FromRequest, Outcome},
};
use uuid::Uuid;

/// Incoming server credential, separate from all provider and registry credentials.
#[derive(Clone)]
pub struct ServerKey(Option<String>);

impl ServerKey {
    pub fn new(key: Option<String>) -> anyhow::Result<Self> {
        if key.as_ref().is_some_and(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_graphic())) {
            anyhow::bail!("MIRAI_SERVER_API_KEY must contain visible ASCII characters without spaces");
        }
        Ok(Self(key))
    }

    pub(super) fn configured(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn permits_disk(
        &self,
        address: std::net::IpAddr,
    ) -> bool {
        self.0.is_some() || address.is_loopback()
    }

    pub(super) fn cache_domain(
        &self,
        key: &[u8; 32],
    ) -> [u8; 32] {
        let mut hash = blake3::Hasher::new_keyed(key);
        match &self.0 {
            Some(credential) => hash.update(b"uzu/credential/v1").update(credential.as_bytes()),
            None => hash.update(b"uzu/loopback/v1"),
        };
        *hash.finalize().as_bytes()
    }

    fn accepts(
        &self,
        request: &Request<'_>,
    ) -> bool {
        let Some(key) = &self.0 else {
            return true;
        };
        let headers = request.headers();
        let mut credentials = headers.get("x-api-key").chain(headers.get("authorization").filter_map(|s| {
            let (scheme, token) = s.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then_some(token)
        }));
        credentials.next().is_some_and(|s| constant_time_eq::constant_time_eq(s.as_bytes(), key.as_bytes()))
            && credentials.next().is_none()
    }
}

#[rocket::catch(401)]
pub fn unauthorized() -> rocket::serde::json::Json<serde_json::Value> {
    rocket::serde::json::Json(
        serde_json::json!({"type":"error","error":{"type":"authentication_error","message":"Missing or invalid server API key"}}),
    )
}

pub struct RequestInfo {
    pub arrived: Instant,
    pub method: Method,
    pub uri: String,
    pub id: String,
    pub created_at: i64,
    pub span: tracing::Span,
}

impl RequestInfo {
    pub fn new(
        method: Method,
        uri: String,
    ) -> Self {
        let arrived = Instant::now();
        let id = Uuid::new_v4().simple().to_string();
        let span = tracing::info_span!(parent: None, "request", request_id = &id[..8]);
        Self {
            arrived,
            method,
            uri,
            id,
            span,
            created_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_secs() as i64)
                .unwrap_or(0),
        }
    }
}

#[rocket::async_trait]
impl<'a> FromRequest<'a> for &'a RequestInfo {
    type Error = ();

    async fn from_request(request: &'a Request<'_>) -> Outcome<Self, Self::Error> {
        if request.rocket().state::<ServerKey>().is_some_and(|key| !key.accepts(request)) {
            return Outcome::Error((Status::Unauthorized, ()));
        }
        Outcome::Success(request.local_cache(|| RequestInfo::new(request.method(), request.uri().to_string())))
    }
}
