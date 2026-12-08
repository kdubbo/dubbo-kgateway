use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Context;
use hyper::client::HttpConnector;
use hyper::header::{AUTHORIZATION, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST, HeaderName, HeaderValue, TRANSFER_ENCODING};
use hyper::{Body, Client, Method, Request, Response, StatusCode, Uri};
use hyper_rustls::HttpsConnector;
use serde_json::{Value, json};
use tracing::{debug, warn};

use crate::management::DrainWatcher;
use crate::management::hyper_helpers::Server;
use crate::{Address, AiProviderConfig, LlmConfig, RouteConfig};

type HttpClient = Client<HttpsConnector<HttpConnector>, Body>;

#[derive(Debug, Clone)]
struct ResolvedProvider {
    name: String,
    provider: String,
    base_url: String,
    api_key: Option<String>,
}

#[derive(Debug)]
struct ModelRoute {
    pattern: String,
    strip_prefix: Option<String>,
    providers: Vec<Arc<ResolvedProvider>>,
    next: AtomicUsize,
}

impl ModelRoute {
    fn matches(&self, model: &str) -> bool {
        if self.pattern == "*" {
            return true;
        }
        if let Some(prefix) = self.pattern.strip_suffix('*') {
            return model.starts_with(prefix);
        }
        self.pattern == model
    }

    fn select_provider(&self) -> Option<Arc<ResolvedProvider>> {
        if self.providers.is_empty() {
            return None;
        }
        let idx = self.next.fetch_add(1, Ordering::Relaxed) % self.providers.len();
        Some(Arc::clone(&self.providers[idx]))
    }

    fn rewrite_model<'a>(&self, model: &'a str) -> &'a str {
        match &self.strip_prefix {
            Some(prefix) => model.strip_prefix(prefix).unwrap_or(model),
            None => model,
        }
    }
}

#[derive(Debug)]
pub struct LlmRouter {
    routes: Vec<ModelRoute>,
}

impl LlmRouter {
    pub fn from_config(config: &LlmConfig) -> anyhow::Result<Self> {
        let mut providers: HashMap<String, Arc<ResolvedProvider>> = HashMap::new();
        for ai in &config.ai {
            let resolved = resolve_provider(ai)?;
            providers.insert(ai.name.clone(), Arc::new(resolved));
        }

        let mut routes = Vec::new();
        for ai in &config.ai {
            for mapping in &ai.models {
                let mut target_providers = Vec::new();
                if mapping.providers.is_empty() {
                    if let Some(p) = providers.get(&ai.name) {
                        target_providers.push(Arc::clone(p));
                    }
                } else {
                    for pref in &mapping.providers {
                        let p = providers.get(&pref.name).ok_or_else(|| {
                            anyhow::anyhow!(
                                "llm model '{}' references unknown provider '{}'",
                                mapping.name,
                                pref.name
                            )
                        })?;
                        target_providers.push(Arc::clone(p));
                    }
                }

                let strip_prefix = mapping
                    .name
                    .strip_suffix("/*")
                    .map(|prefix| format!("{prefix}/"));

                routes.push(ModelRoute {
                    pattern: mapping.name.clone(),
                    strip_prefix,
                    providers: target_providers,
                    next: AtomicUsize::new(0),
                });
            }
        }

        Ok(Self { routes })
    }

    fn match_model<'a>(&self, model: &'a str) -> Option<(Arc<ResolvedProvider>, &'a str)> {
        for route in &self.routes {
            if route.matches(model) {
                if let Some(provider) = route.select_provider() {
                    let upstream_model = route.rewrite_model(model);
                    return Some((provider, upstream_model));
                }
            }
        }
        None
    }

    fn list_models(&self) -> Value {
        let data: Vec<Value> = self
            .routes
            .iter()
            .map(|r| {
                let owner = r
                    .providers
                    .first()
                    .map(|p| p.provider.as_str())
                    .unwrap_or("dubgateway");
                json!({
                    "id": r.pattern,
                    "object": "model",
                    "owned_by": owner,
                })
            })
            .collect();
        json!({
            "object": "list",
            "data": data,
        })
    }
}

fn resolve_provider(ai: &AiProviderConfig) -> anyhow::Result<ResolvedProvider> {
    let provider_lower = ai.provider.to_ascii_lowercase();
    let base_url = match &ai.base_url {
        Some(url) if !url.trim().is_empty() => url.trim_end_matches('/').to_string(),
        _ => default_base_url(&provider_lower).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown llm provider '{}' for '{}'; specify baseUrl",
                ai.provider,
                ai.name
            )
        })?,
    };

    let api_key = resolve_api_key(ai.api_key.as_deref(), &provider_lower);

    Ok(ResolvedProvider {
        name: ai.name.clone(),
        provider: provider_lower,
        base_url,
        api_key,
    })
}

fn default_base_url(provider: &str) -> Option<String> {
    match provider {
        "openai" => Some("https://api.openai.com".to_string()),
        "anthropic" => Some("https://api.anthropic.com".to_string()),
        "gemini" | "google" => Some("https://generativelanguage.googleapis.com".to_string()),
        "deepseek" => Some("https://api.deepseek.com".to_string()),
        "ollama" => Some("http://127.0.0.1:11434".to_string()),
        _ => None,
    }
}

fn resolve_api_key(configured: Option<&str>, provider: &str) -> Option<String> {
    if let Some(raw) = configured {
        let trimmed = raw.trim();
        if let Some(env_name) = trimmed
            .strip_prefix("${")
            .and_then(|s| s.strip_suffix('}'))
            .or_else(|| trimmed.strip_prefix('$'))
        {
            return std::env::var(env_name).ok().filter(|v| !v.is_empty());
        }
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    let env_var = match provider {
        "openai" => Some("OPENAI_API_KEY"),
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "gemini" | "google" => Some("GEMINI_API_KEY"),
        "deepseek" => Some("DEEPSEEK_API_KEY"),
        _ => None,
    }?;
    std::env::var(env_var).ok().filter(|v| !v.is_empty())
}

fn build_http_client() -> HttpClient {
    let https = hyper_rustls::HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_or_http()
        .enable_http1()
        .enable_http2()
        .build();
    Client::builder().build(https)
}

pub async fn start(
    llm_config: LlmConfig,
    routes: &[RouteConfig],
    drain: DrainWatcher,
) -> anyhow::Result<tokio::task::JoinHandle<()>> {
    let port = llm_config.resolve_port(routes);
    let router = Arc::new(LlmRouter::from_config(&llm_config)?);
    let client = build_http_client();
    let addr = Address::SocketAddr(SocketAddr::from(([0, 0, 0, 0], port)));

    let server = Server::bind("llm", addr, drain, move |req| {
        let router = Arc::clone(&router);
        let client = client.clone();
        async move { Ok::<_, Infallible>(handle_request(req, router, client).await) }
    })
    .await?;

    Ok(server.spawn())
}

async fn handle_request(
    req: Request<Body>,
    router: Arc<LlmRouter>,
    client: HttpClient,
) -> Response<Body> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if method == Method::GET && (path == "/v1/models" || path == "/models") {
        return json_response(StatusCode::OK, &router.list_models());
    }

    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let headers = req.headers().clone();

    let body_bytes = match hyper::body::to_bytes(req.into_body()).await {
        Ok(bytes) => bytes,
        Err(err) => {
            warn!(%err, "Failed to read LLM request body");
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("failed to read request body: {err}"),
            );
        }
    };

    let mut payload: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("request body must be valid JSON: {err}"),
            );
        }
    };

    let model = match payload.get("model").and_then(Value::as_str) {
        Some(m) if !m.is_empty() => m.to_string(),
        _ => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "missing required 'model' field in request body".to_string(),
            );
        }
    };

    let (provider, upstream_model) = match router.match_model(&model) {
        Some((p, m)) => (p, m.to_string()),
        None => {
            return error_response(
                StatusCode::NOT_FOUND,
                "model_not_found",
                format!("no provider configured for model '{model}'"),
            );
        }
    };

    let forward_body = if upstream_model != model {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("model".to_string(), Value::String(upstream_model.clone()));
        }
        match serde_json::to_vec(&payload) {
            Ok(bytes) => bytes,
            Err(err) => {
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    format!("failed to serialize rewritten request body: {err}"),
                );
            }
        }
    } else {
        body_bytes.to_vec()
    };

    let upstream_uri_str = format!("{}{}", provider.base_url, path_and_query);
    let upstream_uri: Uri = match upstream_uri_str.parse() {
        Ok(u) => u,
        Err(err) => {
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!("invalid upstream URI '{upstream_uri_str}': {err}"),
            );
        }
    };

    debug!(
        provider = %provider.name,
        model = %model,
        upstream_model = %upstream_model,
        uri = %upstream_uri,
        "Forwarding LLM request"
    );

    let mut upstream_req = match build_upstream_request(
        method,
        upstream_uri,
        &headers,
        &provider,
        forward_body,
    ) {
        Ok(r) => r,
        Err(err) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("failed to build upstream request: {err}"),
            );
        }
    };

    // Ensure content-type is present for JSON requests
    if !upstream_req.headers().contains_key(CONTENT_TYPE) {
        upstream_req
            .headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }

    match client.request(upstream_req).await {
        Ok(resp) => filter_response_headers(resp),
        Err(err) => {
            warn!(provider = %provider.name, %err, "Upstream LLM request failed");
            error_response(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!("upstream request failed: {err}"),
            )
        }
    }
}

fn build_upstream_request(
    method: Method,
    uri: Uri,
    incoming_headers: &hyper::HeaderMap,
    provider: &ResolvedProvider,
    body: Vec<u8>,
) -> anyhow::Result<Request<Body>> {
    let mut builder = Request::builder().method(method).uri(uri);
    let req_headers = builder
        .headers_mut()
        .context("failed to access request headers")?;

    let has_configured_key = provider.api_key.is_some();
    for (name, value) in incoming_headers {
        if is_hop_by_hop_header(name) || *name == HOST || *name == CONTENT_LENGTH {
            continue;
        }
        if has_configured_key && (*name == AUTHORIZATION || name.as_str().eq_ignore_ascii_case("x-api-key")) {
            continue;
        }
        req_headers.append(name.clone(), value.clone());
    }

    if let Some(key) = &provider.api_key {
        if provider.provider == "anthropic" {
            let val = HeaderValue::from_str(key).context("invalid api key header value")?;
            req_headers.insert(HeaderName::from_static("x-api-key"), val);
        } else {
            let val = HeaderValue::from_str(&format!("Bearer {key}"))
                .context("invalid bearer token header value")?;
            req_headers.insert(AUTHORIZATION, val);
        }
    }

    builder
        .body(Body::from(body))
        .context("failed to build upstream request body")
}

fn filter_response_headers(mut resp: Response<Body>) -> Response<Body> {
    let headers = resp.headers_mut();
    headers.remove(CONNECTION);
    headers.remove(TRANSFER_ENCODING);
    resp
}

fn is_hop_by_hop_header(name: &HeaderName) -> bool {
    *name == CONNECTION
        || *name == TRANSFER_ENCODING
        || name.as_str().eq_ignore_ascii_case("keep-alive")
        || name.as_str().eq_ignore_ascii_case("proxy-authenticate")
        || name.as_str().eq_ignore_ascii_case("proxy-authorization")
        || name.as_str().eq_ignore_ascii_case("te")
        || name.as_str().eq_ignore_ascii_case("trailers")
        || name.as_str().eq_ignore_ascii_case("upgrade")
}

fn json_response(status: StatusCode, body: &Value) -> Response<Body> {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(bytes))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn error_response(status: StatusCode, error_type: &str, message: String) -> Response<Body> {
    json_response(
        status,
        &json!({
            "error": {
                "message": message,
                "type": error_type,
            }
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AiModelMapping, AiModelProviderRef, LlmPort};
    use hyper::service::{make_service_fn, service_fn};
    use tokio::sync::oneshot;

    #[test]
    fn parse_example_llm_config() {
        let example_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/llm/config.yaml"
        );
        let contents = std::fs::read_to_string(example_path).expect("read example config");
        let cfg = crate::config::parse_config(contents, None).expect("parse example config");
        let llm = cfg.llm.expect("llm section present");
        assert_eq!(llm.resolve_port(&cfg.routes), 6010);
        assert_eq!(llm.ai.len(), 1);
        assert_eq!(llm.ai[0].name, "openai-project-apikey-1");
        assert_eq!(llm.ai[0].provider, "openai");
        assert_eq!(llm.ai[0].models.len(), 1);
        assert_eq!(llm.ai[0].models[0].name, "openai/*");
        assert_eq!(llm.ai[0].models[0].providers.len(), 1);
        assert_eq!(
            llm.ai[0].models[0].providers[0].name,
            "openai-project-apikey-1"
        );

        let router = LlmRouter::from_config(&llm).expect("build router");
        let (provider, upstream_model) = router
            .match_model("openai/gpt-4o")
            .expect("match openai/*");
        assert_eq!(provider.name, "openai-project-apikey-1");
        assert_eq!(provider.base_url, "https://api.openai.com");
        assert_eq!(upstream_model, "gpt-4o");
        assert!(router.match_model("anthropic/claude-3").is_none());
    }

    #[test]
    fn round_robin_and_unknown_provider() {
        let cfg = LlmConfig {
            port: LlmPort::Port(6010),
            ai: vec![
                AiProviderConfig {
                    name: "p1".to_string(),
                    provider: "openai".to_string(),
                    api_key: Some("k1".to_string()),
                    base_url: None,
                    models: vec![AiModelMapping {
                        name: "openai/*".to_string(),
                        providers: vec![
                            AiModelProviderRef {
                                name: "p1".to_string(),
                            },
                            AiModelProviderRef {
                                name: "p2".to_string(),
                            },
                        ],
                    }],
                },
                AiProviderConfig {
                    name: "p2".to_string(),
                    provider: "openai".to_string(),
                    api_key: Some("k2".to_string()),
                    base_url: None,
                    models: vec![],
                },
            ],
        };
        let router = LlmRouter::from_config(&cfg).expect("build router");
        assert_eq!(router.match_model("openai/gpt-4").unwrap().0.name, "p1");
        assert_eq!(router.match_model("openai/gpt-4").unwrap().0.name, "p2");
        assert_eq!(router.match_model("openai/gpt-4").unwrap().0.name, "p1");

        let bad_cfg = LlmConfig {
            port: LlmPort::Port(6010),
            ai: vec![AiProviderConfig {
                name: "p1".to_string(),
                provider: "openai".to_string(),
                api_key: None,
                base_url: None,
                models: vec![AiModelMapping {
                    name: "openai/*".to_string(),
                    providers: vec![AiModelProviderRef {
                        name: "missing".to_string(),
                    }],
                }],
            }],
        };
        assert!(LlmRouter::from_config(&bad_cfg).is_err());
    }

    #[tokio::test]
    async fn end_to_end_proxy_rewrites_model_and_injects_auth() {
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let make_svc = make_service_fn(|_| async {
            Ok::<_, Infallible>(service_fn(|req: Request<Body>| async move {
                let auth = req
                    .headers()
                    .get(AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let path = req.uri().path().to_string();
                let bytes = hyper::body::to_bytes(req.into_body()).await.unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                let resp = json!({
                    "echo_path": path,
                    "echo_auth": auth,
                    "echo_model": body.get("model").cloned().unwrap_or(Value::Null),
                });
                Ok::<_, Infallible>(json_response(StatusCode::OK, &resp))
            }))
        });

        let upstream = hyper::Server::bind(&SocketAddr::from(([127, 0, 0, 1], 0))).serve(make_svc);
        let upstream_addr = upstream.local_addr();
        let upstream_task = tokio::spawn(async move {
            let _ = upstream
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        let llm_cfg = LlmConfig {
            port: LlmPort::Port(0),
            ai: vec![AiProviderConfig {
                name: "openai-project-apikey-1".to_string(),
                provider: "openai".to_string(),
                api_key: Some("sk-test-123".to_string()),
                base_url: Some(format!("http://{upstream_addr}")),
                models: vec![AiModelMapping {
                    name: "openai/*".to_string(),
                    providers: vec![AiModelProviderRef {
                        name: "openai-project-apikey-1".to_string(),
                    }],
                }],
            }],
        };

        let router = Arc::new(LlmRouter::from_config(&llm_cfg).unwrap());
        let client = build_http_client();

        // 1. GET /v1/models
        let models_req = Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let models_resp = handle_request(models_req, Arc::clone(&router), client.clone()).await;
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models_body: Value =
            serde_json::from_slice(&hyper::body::to_bytes(models_resp.into_body()).await.unwrap())
                .unwrap();
        assert_eq!(models_body["data"][0]["id"], "openai/*");

        // 2. POST /v1/chat/completions
        let chat_req = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::to_vec(&json!({
                    "model": "openai/gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}]
                }))
                .unwrap(),
            ))
            .unwrap();
        let chat_resp = handle_request(chat_req, Arc::clone(&router), client.clone()).await;
        assert_eq!(chat_resp.status(), StatusCode::OK);
        let chat_body: Value =
            serde_json::from_slice(&hyper::body::to_bytes(chat_resp.into_body()).await.unwrap())
                .unwrap();
        assert_eq!(chat_body["echo_path"], "/v1/chat/completions");
        assert_eq!(chat_body["echo_auth"], "Bearer sk-test-123");
        assert_eq!(chat_body["echo_model"], "gpt-4o");

        // 3. Unmatched model returns 404
        let miss_req = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                serde_json::to_vec(&json!({ "model": "unknown/foo" })).unwrap(),
            ))
            .unwrap();
        let miss_resp = handle_request(miss_req, Arc::clone(&router), client).await;
        assert_eq!(miss_resp.status(), StatusCode::NOT_FOUND);

        let _ = shutdown_tx.send(());
        let _ = upstream_task.await;
    }
}
