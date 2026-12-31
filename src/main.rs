use std::{env, net::SocketAddr, sync::Arc, time::Duration};

use futures_util::StreamExt;

use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::{FromRef, Path, Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use hmmly_auth_axum::Admitted;
use hmmly_auth_core::{
    Limit, Limits, MemoryAttempts, StaticToken, Throttle, TrustedProxies, bearer,
};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const PUBLISHED_TOKENS: &[&str] = &[
    "SET_A_UNIQUE_PRIVATE_RANDOM_SECRET_32_PLUS_CHARS",
    "REPLACE_WITH_A_RANDOM_SECRET_AT_LEAST_32_CHARACTERS",
    "SET_A_UNIQUE_RANDOM_SECRET_32_PLUS_CHARS",
    "a-valid-test-token-that-is-long-enough-123456",
];
const CHAT_BODY_LIMIT: usize = 2 * 1024 * 1024;
const RESPONSES_BODY_LIMIT: usize = 2 * 1024 * 1024;
const BATCH_BODY_LIMIT: usize = 16 * 1024 * 1024;
const DEFAULT_MAX_BATCH_PROMPTS: usize = 1024;
const DEFAULT_MAX_INFLIGHT_REQUESTS: usize = 8;
const DEFAULT_UPSTREAM_TIMEOUT_SECS: u64 = 600;

#[derive(Clone)]
struct AppState {
    token: Arc<StaticToken>,
    throttle: Arc<Throttle<MemoryAttempts>>,
    inflight: Arc<Semaphore>,
    client: reqwest::Client,
    upstream_url: String,
    upstream_batch_url: String,
    upstream_responses_url: String,
    max_batch_prompts: usize,
}

impl FromRef<AppState> for Arc<Throttle<MemoryAttempts>> {
    fn from_ref(state: &AppState) -> Self {
        Arc::clone(&state.throttle)
    }
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("gateway startup/runtime error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let token_value = env::var("GATEWAY_API_TOKEN").map_err(|_| "GATEWAY_API_TOKEN must be set")?;
    let token = StaticToken::new(Some(token_value), PUBLISHED_TOKENS)?;
    let bind = env::var("GATEWAY_BIND").unwrap_or_else(|_| "0.0.0.0:8080".into());
    let upstream_base_url = env::var("UPSTREAM_BASE_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8000".into());
    let upstream_url = upstream_endpoint(&upstream_base_url, "/v1/chat/completions")?;
    let upstream_batch_url =
        upstream_endpoint(&upstream_base_url, "/v1/chat/completions/batch")?;
    let upstream_responses_url = upstream_endpoint(&upstream_base_url, "/v1/responses")?;
    let max_batch_prompts = env_usize("GATEWAY_MAX_BATCH_PROMPTS", DEFAULT_MAX_BATCH_PROMPTS)?;
    let max_inflight_requests = env_usize(
        "GATEWAY_MAX_INFLIGHT_REQUESTS",
        DEFAULT_MAX_INFLIGHT_REQUESTS,
    )?;
    let upstream_timeout_secs = env_u64(
        "GATEWAY_UPSTREAM_TIMEOUT_SECS",
        DEFAULT_UPSTREAM_TIMEOUT_SECS,
    )?;
    if max_batch_prompts == 0 {
        return Err("GATEWAY_MAX_BATCH_PROMPTS must be greater than zero".into());
    }
    if max_inflight_requests == 0 {
        return Err("GATEWAY_MAX_INFLIGHT_REQUESTS must be greater than zero".into());
    }
    if upstream_timeout_secs == 0 {
        return Err("GATEWAY_UPSTREAM_TIMEOUT_SECS must be greater than zero".into());
    }

    let rate_window_secs = env_u64("GATEWAY_RATE_LIMIT_WINDOW_SECS", 60)?;
    if rate_window_secs == 0 {
        return Err("GATEWAY_RATE_LIMIT_WINDOW_SECS must be greater than zero".into());
    }
    let rate_window = Duration::from_secs(rate_window_secs);
    let per_ip = env_u32("GATEWAY_RATE_LIMIT_PER_IP", 30)?;
    let global = env_u32("GATEWAY_RATE_LIMIT_GLOBAL", 300)?;
    let throttle = Throttle::new(
        MemoryAttempts::new(100_000),
        Limits {
            per_ip: (per_ip > 0).then_some(Limit {
                max: per_ip,
                window: rate_window,
            }),
            global: (global > 0).then_some(Limit {
                max: global,
                window: rate_window,
            }),
            per_account: None,
        },
        // Vast.ai connects directly to this container. Do not trust caller-supplied
        // X-Forwarded-For unless a trusted proxy is deliberately placed in front.
        TrustedProxies::none(),
    );

    let state = AppState {
        token: Arc::new(token),
        throttle: Arc::new(throttle),
        inflight: Arc::new(Semaphore::new(max_inflight_requests)),
        client: reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(upstream_timeout_secs))
            .build()?,
        upstream_url,
        upstream_batch_url,
        upstream_responses_url,
        max_batch_prompts,
    };

    let app = build_app(state);

    let listener = tokio::net::TcpListener::bind(&bind).await?;
    println!("gateway listening on {bind}");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

fn build_app(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/chat/completions/batch", post(batch_chat_completions))
        .route("/v1/responses", post(create_response))
        .route("/v1/responses/{response_id}", get(retrieve_response))
        .route("/v1/responses/{response_id}/cancel", post(cancel_response))
        .with_state(state)
}

fn upstream_endpoint(
    base: &str,
    path: &str,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let mut url = reqwest::Url::parse(base)?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || (url.path() != "" && url.path() != "/")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "UPSTREAM_BASE_URL must be an HTTP(S) origin without a path, query, or fragment",
        )
        .into());
    }
    url.set_path(path);
    Ok(url.to_string())
}

fn env_u32(
    name: &'static str,
    default: u32,
) -> Result<u32, Box<dyn std::error::Error + Send + Sync>> {
    match env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_u64(
    name: &'static str,
    default: u64,
) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {
    match env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_usize(
    name: &'static str,
    default: usize,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    match env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

async fn health() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({"status": "ok"})))
}

async fn chat_completions(
    _admitted: Admitted<MemoryAttempts>,
    State(state): State<AppState>,
    request: Request,
) -> Response {
    forward_request(&state, request, &state.upstream_url, CHAT_BODY_LIMIT, None).await
}

async fn create_response(
    _admitted: Admitted<MemoryAttempts>,
    State(state): State<AppState>,
    request: Request,
) -> Response {
    forward_request(
        &state,
        request,
        &state.upstream_responses_url,
        RESPONSES_BODY_LIMIT,
        None,
    )
    .await
}

async fn retrieve_response(
    _admitted: Admitted<MemoryAttempts>,
    Path(response_id): Path<String>,
    State(state): State<AppState>,
    request: Request,
) -> Response {
    let headers = request.headers().clone();
    if !authorized(&state.token, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "unauthorized", "type": "authentication_error"}})),
        )
            .into_response();
    }

    let mut upstream_url = match response_url(&state.upstream_responses_url, &response_id) {
        Ok(url) => url,
        Err(()) => return gateway_error(StatusCode::BAD_REQUEST, "invalid response ID"),
    };
    if let Some(query) = request.uri().query() {
        upstream_url.set_query(Some(query));
    }

    let permit = match acquire_inflight(&state.inflight) {
        Ok(permit) => permit,
        Err(response) => return response,
    };
    let mut upstream_request = state.client.get(upstream_url);
    if let Some(request_id) = headers.get("x-request-id") {
        upstream_request = upstream_request.header("x-request-id", request_id);
    }

    forward_upstream_response(upstream_request.send().await, permit).await
}

async fn cancel_response(
    _admitted: Admitted<MemoryAttempts>,
    Path(response_id): Path<String>,
    State(state): State<AppState>,
    request: Request,
) -> Response {
    let headers = request.headers().clone();
    if !authorized(&state.token, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "unauthorized", "type": "authentication_error"}})),
        )
            .into_response();
    }

    let mut upstream_url =
        match response_action_url(&state.upstream_responses_url, &response_id, "cancel") {
            Ok(url) => url,
            Err(()) => return gateway_error(StatusCode::BAD_REQUEST, "invalid response ID"),
        };
    if let Some(query) = request.uri().query() {
        upstream_url.set_query(Some(query));
    }

    let permit = match acquire_inflight(&state.inflight) {
        Ok(permit) => permit,
        Err(response) => return response,
    };
    let mut upstream_request = state.client.post(upstream_url);
    if let Some(request_id) = headers.get("x-request-id") {
        upstream_request = upstream_request.header("x-request-id", request_id);
    }

    forward_upstream_response(upstream_request.send().await, permit).await
}

async fn batch_chat_completions(
    _admitted: Admitted<MemoryAttempts>,
    State(state): State<AppState>,
    request: Request,
) -> Response {
    forward_request(
        &state,
        request,
        &state.upstream_batch_url,
        BATCH_BODY_LIMIT,
        Some(state.max_batch_prompts),
    )
    .await
}

async fn forward_request(
    state: &AppState,
    request: Request,
    upstream_url: &str,
    body_limit: usize,
    max_batch_prompts: Option<usize>,
) -> Response {
    let headers = request.headers().clone();
    if !authorized(&state.token, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "unauthorized", "type": "authentication_error"}})),
        )
            .into_response();
    }

    // Authenticate and reserve capacity before reading/parsing the request body.
    let permit = match acquire_inflight(&state.inflight) {
        Ok(permit) => permit,
        Err(response) => return response,
    };
    let body = match to_bytes(request.into_body(), body_limit).await {
        Ok(body) => body,
        Err(_) => return gateway_error(StatusCode::PAYLOAD_TOO_LARGE, "request body is too large"),
    };
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(payload) => payload,
        Err(_) => return gateway_error(StatusCode::BAD_REQUEST, "request body must be valid JSON"),
    };

    if let Some(max_prompts) = max_batch_prompts
        && let Err(message) = validate_batch_prompt_count(&payload, max_prompts)
    {
        return gateway_error(StatusCode::BAD_REQUEST, message);
    }

    let mut upstream_request = state.client.post(upstream_url).json(&payload);
    if let Some(request_id) = headers.get("x-request-id") {
        upstream_request = upstream_request.header("x-request-id", request_id);
    }

    forward_upstream_response(upstream_request.send().await, permit).await
}

fn acquire_inflight(inflight: &Arc<Semaphore>) -> Result<OwnedSemaphorePermit, Response> {
    Arc::clone(inflight).try_acquire_owned().map_err(|_| {
        gateway_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "gateway is at its inference concurrency limit",
        )
    })
}

async fn forward_upstream_response(
    result: Result<reqwest::Response, reqwest::Error>,
    permit: OwnedSemaphorePermit,
) -> Response {
    match result {
        Ok(upstream) => {
            let status =
                StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
            let retry_after = upstream.headers().get(header::RETRY_AFTER).cloned();
            let request_id = upstream.headers().get("x-request-id").cloned();

            // Stream backend payloads without buffering them in the gateway.
            // Keep the concurrency permit until the streamed response body finishes.
            let stream = upstream.bytes_stream().map(move |chunk| {
                let _permit = &permit;
                chunk
            });
            let mut response = Response::new(Body::from_stream(stream));
            *response.status_mut() = status;
            if let Some(value) = content_type {
                response.headers_mut().insert(header::CONTENT_TYPE, value);
            }
            if let Some(value) = retry_after {
                response.headers_mut().insert(header::RETRY_AFTER, value);
            }
            if let Some(value) = request_id {
                response.headers_mut().insert("x-request-id", value);
            }
            response
        }
        Err(_) => gateway_error(StatusCode::BAD_GATEWAY, "inference backend unavailable"),
    }
}

fn response_url(base: &str, response_id: &str) -> Result<reqwest::Url, ()> {
    if response_id.is_empty()
        || response_id.len() > 256
        || !response_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    {
        return Err(());
    }

    let mut url = reqwest::Url::parse(base).map_err(|_| ())?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err(());
    }
    url.path_segments_mut()
        .map_err(|_| ())?
        .pop_if_empty()
        .push(response_id);
    Ok(url)
}

fn response_action_url(base: &str, response_id: &str, action: &str) -> Result<reqwest::Url, ()> {
    let mut url = response_url(base, response_id)?;
    url.path_segments_mut().map_err(|_| ())?.push(action);
    Ok(url)
}

fn validate_batch_prompt_count(payload: &Value, max_prompts: usize) -> Result<(), &'static str> {
    let Some(messages) = payload.get("messages").and_then(Value::as_array) else {
        return Err("batch request must contain messages as an array of conversations");
    };
    if messages.is_empty() || messages.len() > max_prompts {
        return Err("batch prompt count is outside the configured limit");
    }
    Ok(())
}

fn authorized(token: &StaticToken, headers: &HeaderMap) -> bool {
    let Some(value) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    token.matches(bearer(value))
}

fn gateway_error(status: StatusCode, message: &'static str) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": "gateway_error"}})),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    use super::*;

    fn test_state(inflight_limit: usize) -> AppState {
        let throttle = Throttle::new(
            MemoryAttempts::new(100),
            Limits::default(),
            TrustedProxies::none(),
        );
        AppState {
            token: Arc::new(
                StaticToken::new(Some(test_token()), PUBLISHED_TOKENS)
                    .expect("generated test token should be valid"),
            ),
            throttle: Arc::new(throttle),
            inflight: Arc::new(Semaphore::new(inflight_limit)),
            client: reqwest::Client::new(),
            upstream_url: "http://127.0.0.1:1/v1/chat/completions".to_owned(),
            upstream_batch_url: "http://127.0.0.1:1/v1/chat/completions/batch".to_owned(),
            upstream_responses_url: "http://127.0.0.1:1/v1/responses".to_owned(),
            max_batch_prompts: 4,
        }
    }

    async fn call_route(
        app: &Router,
        method: &str,
        uri: &str,
        token: Option<&str>,
        body: &str,
    ) -> StatusCode {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(token) = token {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        let request = builder
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .expect("valid test request");
        app.clone()
            .oneshot(request)
            .await
            .expect("router should handle request")
            .status()
    }

    #[tokio::test]
    async fn every_inference_route_requires_bearer_authentication() {
        let token = test_token();
        let app = build_app(test_state(4));
        for (method, uri) in [
            ("POST", "/v1/chat/completions"),
            ("POST", "/v1/chat/completions/batch"),
            ("POST", "/v1/responses"),
            ("GET", "/v1/responses/resp_test"),
            ("POST", "/v1/responses/resp_test/cancel"),
        ] {
            assert_eq!(
                call_route(&app, method, uri, None, "not-json").await,
                StatusCode::UNAUTHORIZED,
                "{method} {uri} must reject missing auth before parsing/forwarding"
            );
            assert_eq!(
                call_route(&app, method, uri, Some("wrong-token"), "not-json").await,
                StatusCode::UNAUTHORIZED,
                "{method} {uri} must reject an invalid token"
            );
        }
        assert!(StaticToken::new(Some(token), PUBLISHED_TOKENS).is_ok());
    }

    #[tokio::test]
    async fn inference_routes_reject_before_body_read_when_at_capacity() {
        let token = test_token();
        let app = build_app(test_state(0));
        assert_eq!(
            call_route(
                &app,
                "POST",
                "/v1/chat/completions",
                Some(&token),
                "not-json"
            )
            .await,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn health_is_public_and_invalid_response_ids_are_rejected() {
        let app = build_app(test_state(2));
        assert_eq!(
            call_route(&app, "GET", "/health", None, "").await,
            StatusCode::OK
        );
        assert_eq!(
            call_route(&app, "GET", "/v1/responses/bad.id", Some(&test_token()), "").await,
            StatusCode::BAD_REQUEST
        );
    }

    fn test_token() -> String {
        format!("test-token-{}", "x".repeat(40))
    }

    #[tokio::test]
    async fn preserves_upstream_status_headers_and_stream_permit_lifetime() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("mock listener should bind");
        let address = listener.local_addr().expect("listener address");
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept gateway request");
            socket
                .write_all(
                    b"HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 7\r\nx-request-id: upstream-123\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                )
                .await
                .expect("write mock response");
        });

        let semaphore = Arc::new(Semaphore::new(1));
        let permit = acquire_inflight(&semaphore).expect("capacity available");
        let result = reqwest::Client::new()
            .get(format!("http://{address}/"))
            .send()
            .await;
        let response = forward_upstream_response(result, permit).await;

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        assert_eq!(response.headers()[header::RETRY_AFTER], "7");
        assert_eq!(response.headers()["x-request-id"], "upstream-123");
        assert_eq!(semaphore.available_permits(), 0);

        let body = to_bytes(response.into_body(), 1024)
            .await
            .expect("read streamed proxy response");
        assert_eq!(body.as_ref(), b"{}");
        assert_eq!(semaphore.available_permits(), 1);
    }

    #[test]
    fn rejects_requests_when_the_inflight_limit_is_exhausted() {
        let semaphore = Arc::new(Semaphore::new(1));
        let held = semaphore
            .clone()
            .try_acquire_owned()
            .expect("first permit should be available");
        assert!(acquire_inflight(&semaphore).is_err());
        drop(held);
        assert!(acquire_inflight(&semaphore).is_ok());
    }

    #[test]
    fn builds_fixed_api_endpoints_from_one_path_free_base_url() {
        let base = "http://127.0.0.1:8000";
        assert_eq!(
            upstream_endpoint(base, "/v1/chat/completions").unwrap(),
            "http://127.0.0.1:8000/v1/chat/completions"
        );
        assert_eq!(
            upstream_endpoint(base, "/v1/chat/completions/batch").unwrap(),
            "http://127.0.0.1:8000/v1/chat/completions/batch"
        );
        assert_eq!(
            upstream_endpoint(base, "/v1/responses").unwrap(),
            "http://127.0.0.1:8000/v1/responses"
        );
    }

    #[test]
    fn rejects_upstream_base_urls_that_already_contain_paths_or_other_components() {
        for base in [
            "http://127.0.0.1:8000/v1",
            "http://127.0.0.1:8000/v1/chat/completions",
            "http://127.0.0.1:8000?query=1",
            "http://user:pass@127.0.0.1:8000",
            "file:///tmp/vllm",
        ] {
            assert!(upstream_endpoint(base, "/v1/chat/completions").is_err());
        }
    }

    #[test]
    fn builds_response_url_with_a_single_safe_path_segment() {
        let url = response_url("http://127.0.0.1:8000/v1/responses", "resp_abc-123")
            .expect("valid response ID");
        assert_eq!(
            url.as_str(),
            "http://127.0.0.1:8000/v1/responses/resp_abc-123"
        );
    }

    #[test]
    fn rejects_response_ids_that_could_change_the_upstream_path() {
        for response_id in [
            "",
            "../other",
            "resp/other",
            "resp%2Fother",
            "has.dot",
            "white space",
        ] {
            assert!(response_url("http://127.0.0.1:8000/v1/responses", response_id).is_err());
        }
    }

    #[test]
    fn builds_cancel_url_with_a_single_safe_action_segment() {
        let url = response_action_url(
            "http://127.0.0.1:8000/v1/responses",
            "resp_abc-123",
            "cancel",
        )
        .expect("valid response ID");
        assert_eq!(
            url.as_str(),
            "http://127.0.0.1:8000/v1/responses/resp_abc-123/cancel"
        );
    }

    #[test]
    fn rejects_invalid_response_ids_for_cancel_url() {
        assert!(
            response_action_url("http://127.0.0.1:8000/v1/responses", "../other", "cancel")
                .is_err()
        );
    }

    #[test]
    fn rejects_non_http_response_upstream_urls() {
        assert!(response_url("file:///tmp/responses", "resp_123").is_err());
    }

    #[test]
    fn rejects_missing_authorization_header() {
        let token = StaticToken::new(Some(test_token()), PUBLISHED_TOKENS)
            .expect("generated test token should be valid");
        assert!(!authorized(&token, &HeaderMap::new()));
    }

    #[test]
    fn accepts_correct_bearer_token() {
        let token_value = test_token();
        let token = StaticToken::new(Some(token_value.clone()), PUBLISHED_TOKENS)
            .expect("generated test token should be valid");
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token_value}")).expect("valid header"),
        );
        assert!(authorized(&token, &headers));
    }

    #[test]
    fn rejects_wrong_token() {
        let token = StaticToken::new(Some(test_token()), PUBLISHED_TOKENS)
            .expect("generated test token should be valid");
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer wrong-token"),
        );
        assert!(!authorized(&token, &headers));
    }

    #[test]
    fn rejects_published_template_placeholder() {
        assert!(
            StaticToken::new(
                Some("SET_A_UNIQUE_PRIVATE_RANDOM_SECRET_32_PLUS_CHARS".to_owned()),
                PUBLISHED_TOKENS,
            )
            .is_err()
        );
    }

    #[test]
    fn accepts_batch_within_prompt_limit() {
        let payload = json!({"messages": [[{"role": "user", "content": "first"}]]});
        assert!(validate_batch_prompt_count(&payload, 1).is_ok());
    }

    #[test]
    fn rejects_missing_or_empty_batch_messages() {
        assert!(validate_batch_prompt_count(&json!({}), 10).is_err());
        assert!(validate_batch_prompt_count(&json!({"messages": []}), 10).is_err());
    }

    #[test]
    fn rejects_batch_over_prompt_limit() {
        let payload = json!({
            "messages": [
                [{"role": "user", "content": "first"}],
                [{"role": "user", "content": "second"}]
            ]
        });
        assert!(validate_batch_prompt_count(&payload, 1).is_err());
    }
}
