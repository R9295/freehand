use crate::config::{claude_slug, Config};
use futures_util::StreamExt;
use reqwest::header::{HeaderMap, HeaderValue, CONTENT_TYPE};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

const ANTHROPIC_VERSION: &str = "2023-06-01";
const MAX_TOKENS_MODERN: u32 = 128_000;
const MAX_TOKENS_LEGACY: u32 = 64_000;
const NO_ADAPTIVE_THINKING: &[&str] = &[
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-opus-4-0",
    "claude-sonnet-4-0",
    "claude-3",
];
pub const DEFAULT_EFFORTS: &[&str] = &["off", "low", "medium", "high", "xhigh", "max"];

pub fn supports_effort(model: &str) -> bool {
    let slug = claude_slug(model);
    !NO_ADAPTIVE_THINKING.iter().any(|p| slug.starts_with(p))
}

pub fn normalize_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => Some("off"),
        "on" => Some("on"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" => Some("max"),
        _ => None,
    }
}

#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub input_tokens: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub output_tokens: u64,
}

impl Usage {
    pub fn total_input(&self) -> u64 {
        self.input_tokens + self.cache_read + self.cache_write
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: Option<String>,
    pub efforts: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct ModelResponse {
    pub content: Vec<Value>,
    pub stop_reason: String,
    pub model: String,
    pub usage: Usage,
    pub latency_s: f64,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub input: Value,
    pub invalid: Option<String>,
}

#[derive(Debug)]
pub enum ApiError {
    Status {
        status: u16,
        body: String,
        code: Option<String>,
        retry_after: Option<f64>,
    },
    StreamInterrupted(String),
    Network(String),
    Cancelled,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Status { status, body, .. } => write!(f, "HTTP {status}: {}", error_detail(body)),
            Self::StreamInterrupted(msg) => write!(f, "stream interrupted: {msg}"),
            Self::Network(msg) => write!(f, "network error: {msg}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for ApiError {}

pub struct AnthropicClient {
    http: reqwest::Client,
    api_base: String,
}

impl AnthropicClient {
    pub fn new(api_base: &str) -> Self {
        let mut builder = reqwest::Client::builder();
        if is_loopback(api_base) {
            builder = builder.no_proxy();
        }
        let http = builder.build().expect("building HTTP client");
        Self {
            http,
            api_base: api_base.trim_end_matches('/').to_string(),
        }
    }

    pub async fn list_models(&self, api_key: &str, api_key_env: &str) -> Result<Vec<ModelInfo>, ApiError> {
        if api_key.is_empty() {
            return Err(ApiError::Status {
                status: 401,
                body: json!({
                    "error": {
                        "type": "authentication_error",
                        "message": format!("set {api_key_env}")
                    }
                })
                .to_string(),
                code: Some("authentication_error".to_string()),
                retry_after: None,
            });
        }

        let mut headers = HeaderMap::new();
        headers.insert("anthropic-version", HeaderValue::from_static(ANTHROPIC_VERSION));
        if let Ok(val) = HeaderValue::from_str(api_key) {
            headers.insert("x-api-key", val);
        }

        let mut models = Vec::new();
        let mut after_id: Option<String> = None;

        // Cap pagination to prevent a misbehaving proxy from looping forever.
        for _ in 0..5 {
            let mut url = format!("{}/v1/models?limit=100", self.api_base);
            if let Some(ref after) = after_id {
                url.push_str("&after_id=");
                url.push_str(after);
            }
            let resp = self
                .http
                .get(&url)
                .headers(headers.clone())
                .timeout(Duration::from_secs(15))
                .send()
                .await
                .map_err(|e| ApiError::Network(e.to_string()))?;

            let status = resp.status().as_u16();
            let retry_after = parse_retry_after(resp.headers());
            let text = resp.text().await.unwrap_or_default();
            if status >= 400 {
                let code = error_code(&text);
                return Err(ApiError::Status {
                    status,
                    body: text,
                    code,
                    retry_after,
                });
            }

            let body: Value =
                serde_json::from_str(&text).map_err(|e| ApiError::Network(format!("invalid JSON: {e}")))?;
            if let Some(arr) = body.get("data").and_then(Value::as_array) {
                for item in arr {
                    let Some(id) = item.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                        continue;
                    };
                    let display_name = item
                        .get("display_name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string);
                    let efforts = parse_model_efforts(item);
                    models.push(ModelInfo {
                        id: id.to_string(),
                        display_name,
                        efforts,
                    });
                }
            }

            let has_more = body.get("has_more").and_then(Value::as_bool).unwrap_or(false);
            after_id = body
                .get("last_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            if !has_more || after_id.is_none() {
                break;
            }
        }
        Ok(models)
    }

    pub fn build_body(
        cfg: &Config,
        system_prompt: &str,
        messages: Vec<Value>,
        tool_spec: Value,
    ) -> Value {
        let old = !supports_effort(&cfg.model);
        let max_tokens = cfg
            .max_output_tokens
            .unwrap_or(if old { MAX_TOKENS_LEGACY } else { MAX_TOKENS_MODERN });

        let mut body = json!({
            "model": cfg.model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": messages,
            "tools": [tool_spec],
            "stream": true,
            "cache_control": { "type": "ephemeral" },
        });

        let effort = cfg.reasoning_effort.to_ascii_lowercase();
        if !old {
            if matches!(effort.as_str(), "none" | "off") {
                body["thinking"] = json!({ "type": "disabled" });
            } else {
                let mut thinking = json!({ "type": "adaptive" });
                if cfg.reasoning_summary {
                    thinking["display"] = json!("summarized");
                }
                body["thinking"] = thinking;
                body["output_config"] = json!({ "effort": effort });
            }
        }
        if !cfg.parallel_tool_calls {
            body["tool_choice"] = json!({ "type": "auto", "disable_parallel_tool_use": true });
        }
        body
    }

    pub async fn send_with_retries(
        &self,
        cfg: &Config,
        api_key: &str,
        body: &Value,
        cancel: &CancellationToken,
        on_text: &mut (dyn FnMut(&str) + Send),
        on_retry: &mut (dyn FnMut(&str, f64, u32) + Send),
    ) -> Result<ModelResponse, ApiError> {
        let max_retries = cfg.request_max_retries.min(20);
        for attempt in 0..=max_retries {
            if cancel.is_cancelled() {
                return Err(ApiError::Cancelled);
            }
            match self.send_once(cfg, api_key, body, cancel, on_text).await {
                Ok(resp) => return Ok(resp),
                Err(ApiError::Cancelled) => return Err(ApiError::Cancelled),
                Err(err) => {
                    let Some((wait, reason)) = retry_plan(&err, attempt, max_retries) else {
                        return Err(err);
                    };
                    on_retry(&reason, wait, attempt + 1);
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_secs_f64(wait)) => {}
                        _ = cancel.cancelled() => return Err(ApiError::Cancelled),
                    }
                }
            }
        }
        unreachable!()
    }

    async fn send_once(
        &self,
        cfg: &Config,
        api_key: &str,
        body: &Value,
        cancel: &CancellationToken,
        on_text: &mut (dyn FnMut(&str) + Send),
    ) -> Result<ModelResponse, ApiError> {
        if api_key.is_empty() {
            return Err(ApiError::Status {
                status: 401,
                body: json!({
                    "error": {
                        "type": "authentication_error",
                        "message": format!("set {}", cfg.api_key_env)
                    }
                })
                .to_string(),
                code: Some("authentication_error".to_string()),
                retry_after: None,
            });
        }

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            "anthropic-version",
            HeaderValue::from_static(ANTHROPIC_VERSION),
        );
        if let Ok(val) = HeaderValue::from_str(api_key) {
            headers.insert("x-api-key", val);
        }

        let url = format!("{}/v1/messages", self.api_base);
        let idle = Duration::from_millis(cfg.stream_idle_timeout_ms.max(100));
        let start = Instant::now();

        let resp = tokio::select! {
            res = self.http.post(&url).headers(headers).json(body).send() => {
                res.map_err(|e| ApiError::Network(e.to_string()))?
            }
            _ = tokio::time::sleep(idle) => {
                return Err(ApiError::Network("timed out waiting for Anthropic API response".to_string()));
            }
            _ = cancel.cancelled() => return Err(ApiError::Cancelled),
        };

        let status = resp.status().as_u16();
        let retry_after = parse_retry_after(resp.headers());
        if status >= 400 {
            let text = resp.text().await.unwrap_or_default();
            let code = error_code(&text);
            return Err(ApiError::Status {
                status,
                body: text,
                code,
                retry_after,
            });
        }

        let mut stream = resp.bytes_stream();
        let mut decoder = SseDecoder::default();
        let mut acc = StreamAssembler::default();

        loop {
            let next = tokio::select! {
                chunk = stream.next() => chunk,
                _ = tokio::time::sleep(idle) => {
                    return Err(ApiError::StreamInterrupted("stream idle timeout".to_string()));
                }
                _ = cancel.cancelled() => return Err(ApiError::Cancelled),
            };
            match next {
                Some(Ok(bytes)) => {
                    for (event, data) in decoder.push(&bytes) {
                        acc.apply(event.as_deref(), &data, on_text)?;
                    }
                }
                Some(Err(err)) => {
                    return Err(ApiError::StreamInterrupted(err.to_string()));
                }
                None => {
                    for (event, data) in decoder.finish() {
                        acc.apply(event.as_deref(), &data, on_text)?;
                    }
                    break;
                }
            }
        }

        let Some(stop_reason) = acc.stop_reason.take() else {
            return Err(ApiError::StreamInterrupted(
                "the stream ended before message_stop (no stop_reason)".to_string(),
            ));
        };
        let model = if acc.model.is_empty() { cfg.model.clone() } else { acc.model.clone() };
        let usage = acc.usage.clone();

        Ok(ModelResponse {
            content: acc.finish_blocks(),
            stop_reason,
            model,
            usage,
            latency_s: start.elapsed().as_secs_f64(),
        })
    }
}

pub fn digest(resp: &ModelResponse, keep_reasoning: bool) -> (Option<Value>, Vec<ToolCall>, String) {
    let mut blocks = Vec::new();
    let mut text = String::new();
    let mut calls = Vec::new();
    let cut = matches!(resp.stop_reason.as_str(), "max_tokens" | "refusal");

    for b in &resp.content {
        let kind = b.get("type").and_then(Value::as_str);
        if !keep_reasoning && matches!(kind, Some("thinking" | "redacted_thinking")) {
            continue;
        }
        if kind == Some("text") {
            if let Some(t) = b.get("text").and_then(Value::as_str) {
                text.push_str(t);
            }
        } else if kind == Some("tool_use") {
            let id = b.get("id").and_then(Value::as_str).unwrap_or("").to_string();
            let name = b.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
            let invalid = if cut {
                Some("the response was cut off before this call was complete; it was not run".to_string())
            } else {
                None
            };
            calls.push(ToolCall { id, name, input, invalid });
        }
        blocks.push(b.clone());
    }

    let assistant_msg = (!blocks.is_empty()).then(|| json!({ "role": "assistant", "content": blocks }));
    (assistant_msg, calls, text)
}

#[derive(Default)]
pub(crate) struct SseDecoder {
    buf: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl SseDecoder {
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Vec<(Option<String>, String)> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            while matches!(line_bytes.last(), Some(b'\n' | b'\r')) {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            self.feed_line(&line, &mut out);
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<(Option<String>, String)> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let line = String::from_utf8_lossy(&self.buf).trim_end_matches('\r').to_string();
            self.buf.clear();
            self.feed_line(&line, &mut out);
        }
        if !self.data.is_empty() {
            out.push((self.event.take(), self.data.join("\n")));
            self.data.clear();
        }
        out
    }

    fn feed_line(&mut self, line: &str, out: &mut Vec<(Option<String>, String)>) {
        if line.is_empty() {
            if !self.data.is_empty() {
                out.push((self.event.take(), self.data.join("\n")));
                self.data.clear();
            } else {
                self.event = None;
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, rest) = match line.split_once(':') {
            Some((k, v)) => (k, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = Some(rest.to_string()),
            "data" => self.data.push(rest.to_string()),
            _ => {}
        }
    }
}

struct PendingBlock {
    value: Value,
    partial_json: String,
}

#[derive(Default)]
struct StreamAssembler {
    model: String,
    stop_reason: Option<String>,
    usage: Usage,
    blocks: Vec<Option<PendingBlock>>,
}

impl StreamAssembler {
    fn apply(
        &mut self,
        event: Option<&str>,
        data: &str,
        on_text: &mut (dyn FnMut(&str) + Send),
    ) -> Result<(), ApiError> {
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            return Ok(());
        };
        let kind = v.get("type").and_then(Value::as_str).or(event).unwrap_or("");
        match kind {
            "message_start" => {
                if let Some(msg) = v.get("message") {
                    if let Some(m) = msg.get("model").and_then(Value::as_str) {
                        self.model = m.to_string();
                    }
                    if let Some(u) = msg.get("usage") {
                        self.usage.input_tokens = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                        self.usage.cache_read = u.get("cache_read_input_tokens").and_then(Value::as_u64).unwrap_or(0);
                        self.usage.cache_write =
                            u.get("cache_creation_input_tokens").and_then(Value::as_u64).unwrap_or(0);
                        self.usage.output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                    }
                }
            }
            "content_block_start" => {
                let idx = v.get("index").and_then(Value::as_u64).unwrap_or(self.blocks.len() as u64) as usize;
                if self.blocks.len() <= idx {
                    self.blocks.resize_with(idx + 1, || None);
                }
                if let Some(block) = v.get("content_block") {
                    self.blocks[idx] = Some(PendingBlock {
                        value: block.clone(),
                        partial_json: String::new(),
                    });
                }
            }
            "content_block_delta" => {
                let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let Some(Some(slot)) = self.blocks.get_mut(idx) else {
                    return Ok(());
                };
                let Some(delta) = v.get("delta") else {
                    return Ok(());
                };
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(t) = delta.get("text").and_then(Value::as_str) {
                            on_text(t);
                            append_str_field(&mut slot.value, "text", t);
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                            append_str_field(&mut slot.value, "thinking", t);
                        }
                    }
                    Some("signature_delta") => {
                        if let Some(s) = delta.get("signature").and_then(Value::as_str) {
                            append_str_field(&mut slot.value, "signature", s);
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(j) = delta.get("partial_json").and_then(Value::as_str) {
                            slot.partial_json.push_str(j);
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some(Some(slot)) = self.blocks.get_mut(idx) {
                    if slot.value.get("type").and_then(Value::as_str) == Some("tool_use")
                        && !slot.partial_json.is_empty()
                    {
                        if let Ok(parsed) = serde_json::from_str::<Value>(&slot.partial_json) {
                            slot.value["input"] = parsed;
                        }
                    }
                }
            }
            "message_delta" => {
                if let Some(sr) = v.get("delta").and_then(|d| d.get("stop_reason")).and_then(Value::as_str) {
                    self.stop_reason = Some(sr.to_string());
                }
                if let Some(out) = v.get("usage").and_then(|u| u.get("output_tokens")).and_then(Value::as_u64) {
                    self.usage.output_tokens = out;
                }
            }
            "error" => {
                let code = error_code(trimmed);
                let status = if code.as_deref() == Some("overloaded_error") { 529 } else { 500 };
                return Err(ApiError::Status {
                    status,
                    body: trimmed.to_string(),
                    code,
                    retry_after: None,
                });
            }
            _ => {}
        }
        Ok(())
    }

    fn finish_blocks(self) -> Vec<Value> {
        self.blocks.into_iter().flatten().map(|b| b.value).collect()
    }
}

fn append_str_field(obj: &mut Value, key: &str, suffix: &str) {
    if let Some(map) = obj.as_object_mut() {
        let entry = map.entry(key.to_string()).or_insert_with(|| Value::String(String::new()));
        if let Value::String(s) = entry {
            s.push_str(suffix);
        } else {
            *entry = Value::String(suffix.to_string());
        }
    }
}

pub(crate) fn retry_plan(err: &ApiError, attempt: u32, max_retries: u32) -> Option<(f64, String)> {
    if attempt >= max_retries {
        return None;
    }
    let backoff = 0.25 * (1u64 << attempt.min(10)) as f64;
    match err {
        ApiError::Status {
            status,
            code,
            retry_after,
            ..
        } => {
            let transient = *status >= 500
                || matches!(*status, 408 | 409 | 429)
                || matches!(
                    code.as_deref(),
                    Some(
                        "overloaded_error"
                            | "rate_limit_error"
                            | "api_error"
                            | "1302"
                            | "1303"
                            | "1305"
                            | "1234"
                    )
                );
            if !transient {
                return None;
            }
            Some((retry_after.unwrap_or(backoff), format!("HTTP {status}")))
        }
        ApiError::StreamInterrupted(msg) => Some((backoff, format!("stream interrupted ({msg})"))),
        ApiError::Network(msg) => Some((backoff, format!("network error ({msg})"))),
        ApiError::Cancelled => None,
    }
}

pub(crate) fn parse_retry_after(headers: &HeaderMap) -> Option<f64> {
    headers
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
}

pub fn error_code(body: &str) -> Option<String> {
    let v: Value = serde_json::from_str(body).ok()?;
    let inner = v.get("error").unwrap_or(&v);
    let field = inner.get("type").or_else(|| inner.get("code"))?;
    match field {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

pub fn error_detail(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        let inner = v.get("error").unwrap_or(&v);
        if let Some(msg) = inner.get("message").and_then(Value::as_str) {
            return msg.chars().take(400).collect();
        }
    }
    body.trim().chars().take(400).collect()
}

fn parse_model_efforts(item: &Value) -> Option<Vec<String>> {
    let effort = item.get("capabilities")?.get("effort")?;
    if !effort.get("supported").and_then(Value::as_bool).unwrap_or(false) {
        return Some(Vec::new());
    }
    let mut levels = vec!["off".to_string()];
    for level in ["low", "medium", "high", "xhigh", "max"] {
        if effort
            .get(level)
            .and_then(|v| v.get("supported"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            levels.push(level.to_string());
        }
    }
    (levels.len() > 1).then_some(levels)
}

pub(crate) fn is_loopback(url: &str) -> bool {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let host = rest.split('/').next().unwrap_or("");
    let host_only = if host.starts_with('[') {
        host.split(']').next().unwrap_or("").trim_start_matches('[')
    } else {
        host.split(':').next().unwrap_or("")
    };
    matches!(host_only, "localhost" | "127.0.0.1" | "::1")
}
