use crate::anthropic::{
    error_code, is_loopback, parse_retry_after, retry_plan, ApiError, ModelInfo, ModelResponse,
    SseDecoder, Usage,
};
use crate::config::{model_slug, Config};
use futures_util::StreamExt;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkingMode {
    /// Mandatory thinking with `reasoning_effort` in {low, high, max} (GLM-5.3, GLM-5.4+).
    StrictEffort,
    /// Optional thinking with `reasoning_effort` in {off, low, medium, high, xhigh, max} (GLM-5.2).
    FullEffort,
    /// Toggleable thinking via `thinking.type` = enabled|disabled only (GLM-4.5..5.1).
    ToggleOnly,
}

fn thinking_mode(model: &str) -> ThinkingMode {
    let slug = model_slug(model);
    if slug == "glm-5.2" || slug.starts_with("glm-5.2-") {
        ThinkingMode::FullEffort
    } else if slug.starts_with("glm-4")
        || slug == "glm-5"
        || slug == "glm-5-turbo"
        || slug == "glm-5.1"
        || slug.starts_with("glm-5.1-")
    {
        ThinkingMode::ToggleOnly
    } else {
        ThinkingMode::StrictEffort
    }
}

pub fn efforts_for_model(model: &str) -> Vec<String> {
    let list: &[&str] = match thinking_mode(model) {
        ThinkingMode::StrictEffort => &["low", "high", "max"],
        ThinkingMode::FullEffort => &["off", "low", "medium", "high", "xhigh", "max"],
        ThinkingMode::ToggleOnly => &["off", "on"],
    };
    list.iter().map(|s| (*s).to_string()).collect()
}

pub struct ZaiClient {
    http: reqwest::Client,
    api_base: String,
}

impl ZaiClient {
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
            return Err(missing_key_error(api_key_env));
        }

        let headers = auth_headers(api_key);
        let primary_url = format!("{}/models", self.api_base);
        match self.fetch_models_url(&primary_url, &headers).await {
            Ok(models) => Ok(models),
            Err(ApiError::Status { status: 404, .. })
                if self.api_base.ends_with("/api/coding/paas/v4") =>
            {
                let fallback_base = self
                    .api_base
                    .trim_end_matches("/api/coding/paas/v4");
                let fallback_url = format!("{fallback_base}/api/paas/v4/models");
                self.fetch_models_url(&fallback_url, &headers).await
            }
            Err(err) => Err(err),
        }
    }

    async fn fetch_models_url(&self, url: &str, headers: &HeaderMap) -> Result<Vec<ModelInfo>, ApiError> {
        let resp = self
            .http
            .get(url)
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
        let mut models = Vec::new();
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
                models.push(ModelInfo {
                    id: id.to_string(),
                    display_name,
                    efforts: Some(efforts_for_model(id)),
                });
            }
        }
        Ok(models)
    }

    pub fn build_body(
        cfg: &Config,
        system_prompt: &str,
        items: &[Value],
        tool_spec: Value,
    ) -> Value {
        let messages = convert_messages(system_prompt, items, cfg.keep_reasoning_items);
        let mut body = json!({
            "model": cfg.model,
            "messages": messages,
            "tools": [convert_tool_spec(tool_spec)],
            "stream": true,
            "tool_stream": true,
        });

        if let Some(max_tokens) = cfg.max_output_tokens {
            body["max_tokens"] = json!(max_tokens);
        }

        let effort = cfg.reasoning_effort.trim().to_ascii_lowercase();
        let clear_thinking = !cfg.keep_reasoning_items;
        match thinking_mode(&cfg.model) {
            ThinkingMode::StrictEffort => {
                body["thinking"] = json!({
                    "type": "enabled",
                    "clear_thinking": clear_thinking,
                });
                let mapped = match effort.as_str() {
                    "off" | "none" | "low" => "low",
                    "max" | "xhigh" => "max",
                    "high" | "medium" | "on" | "" => "high",
                    other => other,
                };
                body["reasoning_effort"] = json!(mapped);
            }
            ThinkingMode::FullEffort => {
                if matches!(effort.as_str(), "off" | "none") {
                    body["thinking"] = json!({ "type": "disabled" });
                } else {
                    body["thinking"] = json!({
                        "type": "enabled",
                        "clear_thinking": clear_thinking,
                    });
                    let mapped = if effort == "on" || effort.is_empty() {
                        "high"
                    } else {
                        effort.as_str()
                    };
                    body["reasoning_effort"] = json!(mapped);
                }
            }
            ThinkingMode::ToggleOnly => {
                if matches!(effort.as_str(), "off" | "none") {
                    body["thinking"] = json!({ "type": "disabled" });
                } else {
                    body["thinking"] = json!({
                        "type": "enabled",
                        "clear_thinking": clear_thinking,
                    });
                }
            }
        }

        if !cfg.parallel_tool_calls {
            body["parallel_tool_calls"] = json!(false);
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
            return Err(missing_key_error(&cfg.api_key_env));
        }

        let headers = auth_headers(api_key);
        let url = format!("{}/chat/completions", self.api_base);
        let idle = Duration::from_millis(cfg.stream_idle_timeout_ms.max(100));
        let start = Instant::now();

        let resp = tokio::select! {
            res = self.http.post(&url).headers(headers).json(body).send() => {
                res.map_err(|e| ApiError::Network(e.to_string()))?
            }
            _ = tokio::time::sleep(idle) => {
                return Err(ApiError::Network("timed out waiting for Z.AI API response".to_string()));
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
        let mut acc = ZaiStreamAssembler::default();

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
                    for (_event, data) in decoder.push(&bytes) {
                        acc.apply(&data, on_text)?;
                    }
                }
                Some(Err(err)) => {
                    return Err(ApiError::StreamInterrupted(err.to_string()));
                }
                None => {
                    for (_event, data) in decoder.finish() {
                        acc.apply(&data, on_text)?;
                    }
                    break;
                }
            }
        }

        let Some(stop_reason) = acc.stop_reason.take() else {
            return Err(ApiError::StreamInterrupted(
                "the stream ended before finish_reason".to_string(),
            ));
        };
        let model = if acc.model.is_empty() {
            cfg.model.clone()
        } else {
            acc.model.clone()
        };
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

fn auth_headers(api_key: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Ok(val) = HeaderValue::from_str(&format!("Bearer {api_key}")) {
        headers.insert(AUTHORIZATION, val);
    }
    headers
}

fn missing_key_error(api_key_env: &str) -> ApiError {
    ApiError::Status {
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
    }
}

/// Translate an Anthropic-shaped tool definition into an OpenAI/Z.AI function tool spec.
pub fn convert_tool_spec(spec: Value) -> Value {
    let name = spec
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let description = spec
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let parameters = spec
        .get("input_schema")
        .cloned()
        .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        }
    })
}

/// Convert canonical transcript items into OpenAI/Z.AI Chat Completions `messages`.
pub fn convert_messages(system_prompt: &str, items: &[Value], keep_reasoning: bool) -> Vec<Value> {
    let mut out = Vec::with_capacity(items.len() + 1);
    if !system_prompt.is_empty() {
        out.push(json!({ "role": "system", "content": system_prompt }));
    }

    for item in items {
        let role = item.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "user" => convert_user_item(item, &mut out),
            "assistant" => convert_assistant_item(item, keep_reasoning, &mut out),
            _ => out.push(item.clone()),
        }
    }
    out
}

fn convert_user_item(item: &Value, out: &mut Vec<Value>) {
    match item.get("content") {
        Some(Value::String(s)) if !s.is_empty() => {
            out.push(json!({ "role": "user", "content": s }));
        }
        Some(Value::Array(blocks)) => {
            let mut text_parts: Vec<String> = Vec::new();
            let mut rich_parts: Vec<Value> = Vec::new();
            let mut has_image = false;

            for b in blocks {
                match b.get("type").and_then(Value::as_str) {
                    Some("tool_result") => {
                        let call_id = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                        let (tool_text, tool_images) = extract_tool_result_content(b.get("content"));
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": tool_text,
                        }));
                        for img in tool_images {
                            has_image = true;
                            rich_parts.push(img);
                        }
                    }
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            text_parts.push(t.to_string());
                            rich_parts.push(json!({ "type": "text", "text": t }));
                        }
                    }
                    Some("image") => {
                        if let Some(part) = convert_image_block(b) {
                            has_image = true;
                            rich_parts.push(part);
                        }
                    }
                    _ => {}
                }
            }

            if has_image {
                out.push(json!({ "role": "user", "content": rich_parts }));
            } else if !text_parts.is_empty() {
                out.push(json!({ "role": "user", "content": text_parts.join("\n") }));
            }
        }
        _ => {}
    }
}

fn extract_tool_result_content(content: Option<&Value>) -> (String, Vec<Value>) {
    match content {
        Some(Value::String(s)) => (s.clone(), Vec::new()),
        Some(Value::Array(blocks)) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
            for b in blocks {
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            texts.push(t.to_string());
                        }
                    }
                    Some("image") => {
                        if let Some(part) = convert_image_block(b) {
                            images.push(part);
                        }
                    }
                    _ => {}
                }
            }
            (texts.join("\n"), images)
        }
        Some(other) if !other.is_null() => (other.to_string(), Vec::new()),
        _ => (String::new(), Vec::new()),
    }
}

fn convert_image_block(block: &Value) -> Option<Value> {
    let source = block.get("source")?.as_object()?;
    let url = match source.get("type").and_then(Value::as_str)? {
        "url" => source.get("url").and_then(Value::as_str)?.to_string(),
        "base64" => {
            let media_type = source.get("media_type").and_then(Value::as_str)?;
            let data = source.get("data").and_then(Value::as_str)?;
            format!("data:{media_type};base64,{data}")
        }
        _ => return None,
    };
    Some(json!({
        "type": "image_url",
        "image_url": { "url": url },
    }))
}

fn convert_assistant_item(item: &Value, keep_reasoning: bool, out: &mut Vec<Value>) {
    match item.get("content") {
        Some(Value::String(s)) if !s.is_empty() => {
            out.push(json!({ "role": "assistant", "content": s }));
        }
        Some(Value::Array(blocks)) => {
            let mut reasoning = String::new();
            let mut text = String::new();
            let mut tool_calls = Vec::new();

            for b in blocks {
                match b.get("type").and_then(Value::as_str) {
                    Some("thinking") if keep_reasoning => {
                        if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                            reasoning.push_str(t);
                        }
                    }
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    Some("tool_use") => {
                        let id = b.get("id").and_then(Value::as_str).unwrap_or("");
                        let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                        let arguments = match b.get("input") {
                            Some(v) if v.is_object() => {
                                serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string())
                            }
                            _ => "{}".to_string(),
                        };
                        tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            }
                        }));
                    }
                    _ => {}
                }
            }

            if text.is_empty() && reasoning.is_empty() && tool_calls.is_empty() {
                return;
            }

            let mut msg = json!({
                "role": "assistant",
                "content": text,
            });
            if keep_reasoning && !reasoning.is_empty() {
                msg["reasoning_content"] = json!(reasoning);
            }
            if !tool_calls.is_empty() {
                msg["tool_calls"] = Value::Array(tool_calls);
            }
            out.push(msg);
        }
        _ => {}
    }
}

#[derive(Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct ZaiStreamAssembler {
    model: String,
    stop_reason: Option<String>,
    usage: Usage,
    reasoning: String,
    text: String,
    tool_calls: Vec<Option<PendingToolCall>>,
}

impl ZaiStreamAssembler {
    fn apply(
        &mut self,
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

        if v.get("error").is_some() {
            let code = error_code(trimmed);
            let status = if matches!(code.as_deref(), Some("1302" | "1303" | "1305")) {
                429
            } else {
                500
            };
            return Err(ApiError::Status {
                status,
                body: trimmed.to_string(),
                code,
                retry_after: None,
            });
        }

        if let Some(m) = v.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            self.model = m.to_string();
        }

        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            let prompt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
            let cached = u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let completion = u.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0);
            self.usage.input_tokens = prompt.saturating_sub(cached);
            self.usage.cache_read = cached;
            self.usage.cache_write = 0;
            self.usage.output_tokens = completion;
        }

        let Some(choice) = v
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        else {
            return Ok(());
        };

        if let Some(delta) = choice.get("delta") {
            if let Some(r) = delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                self.reasoning.push_str(r);
            }
            if let Some(t) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                on_text(t);
                self.text.push_str(t);
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in calls {
                    let idx = tc
                        .get("index")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.tool_calls.len() as u64) as usize;
                    if self.tool_calls.len() <= idx {
                        self.tool_calls.resize_with(idx + 1, || None);
                    }
                    let slot = self.tool_calls[idx].get_or_insert_with(PendingToolCall::default);
                    if let Some(id) = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        slot.id = id.to_string();
                    }
                    if let Some(func) = tc.get("function") {
                        if let Some(name) = func
                            .get("name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            if slot.name.is_empty() {
                                slot.name = name.to_string();
                            }
                        }
                        if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                            slot.arguments.push_str(args);
                        }
                    }
                }
            }
        }

        if let Some(fr) = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            match fr {
                "stop" => self.stop_reason = Some("end_turn".to_string()),
                "tool_calls" => self.stop_reason = Some("tool_use".to_string()),
                "length" | "model_context_window_exceeded" => {
                    self.stop_reason = Some("max_tokens".to_string());
                }
                "sensitive" | "content_filter" => {
                    self.stop_reason = Some("refusal".to_string());
                }
                "network_error" => {
                    return Err(ApiError::StreamInterrupted(
                        "upstream finish_reason=network_error".to_string(),
                    ));
                }
                other => self.stop_reason = Some(other.to_string()),
            }
        }

        Ok(())
    }

    fn finish_blocks(self) -> Vec<Value> {
        let mut blocks = Vec::new();
        if !self.reasoning.is_empty() {
            blocks.push(json!({
                "type": "thinking",
                "thinking": self.reasoning,
            }));
        }
        if !self.text.is_empty() {
            blocks.push(json!({
                "type": "text",
                "text": self.text,
            }));
        }
        for (idx, tc) in self.tool_calls.into_iter().enumerate() {
            let Some(tc) = tc else { continue };
            let id = if tc.id.is_empty() {
                format!("call_{idx}")
            } else {
                tc.id
            };
            let input = if tc.arguments.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str::<Value>(&tc.arguments)
                    .unwrap_or(Value::String(tc.arguments))
            };
            blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": tc.name,
                "input": input,
            }));
        }
        blocks
    }
}
