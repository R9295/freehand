use crate::config::{sha256_hex, write_json_atomic};
use anyhow::Result;
use base64::Engine;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

const CACHE_BREAKPOINTS: usize = 4;
const IMAGE_REMOVED: &str = "[harness] an attached image was removed because the API rejected it as invalid image data";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditOutcome {
    Adopted { before: usize, after: usize, tail: usize },
    Invalid(String),
}

pub struct Transcript {
    pub items: Vec<Value>,
    pub saved_sha: String,
    pub saved_len: usize,
    pub edited_pending: bool,
}

impl Default for Transcript {
    fn default() -> Self {
        Self::new()
    }
}

impl Transcript {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            saved_sha: String::new(),
            saved_len: 0,
            edited_pending: false,
        }
    }

    pub fn load(&mut self, root: &Path) -> Result<bool> {
        let path = root.join("transcript.json");
        if !path.exists() {
            return Ok(false);
        }
        let raw = fs::read(&path)?;
        match parse_items(&raw) {
            Ok(items) => {
                self.items = items;
                self.saved_sha = sha256_hex(&raw);
                self.saved_len = self.items.len();
                Ok(true)
            }
            Err(_) => {
                let good = root.join(".state/transcript.last_good.json");
                let backup = fs::read(&good)?;
                self.items = parse_items(&backup).map_err(anyhow::Error::msg)?;
                self.saved_sha.clear();
                self.saved_len = self.items.len();
                Ok(true)
            }
        }
    }

    pub fn save(&mut self, root: &Path, good: bool) -> Result<()> {
        let path = root.join("transcript.json");
        let raw = write_json_atomic(&path, &json!({ "items": self.items }))?;
        self.saved_sha = sha256_hex(&raw);
        self.saved_len = self.items.len();
        // Promote to last_good only once the API has accepted the current transcript.
        if good && !self.edited_pending {
            let last_good = root.join(".state/transcript.last_good.json");
            if let Some(parent) = last_good.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(&path, &last_good)?;
        }
        Ok(())
    }

    /// Adopt an edited `transcript.json`. Items appended since the last write (the current
    /// turn's assistant output and tool results during mid-turn bash edits) stay at the tail.
    pub fn load_if_edited(&mut self, root: &Path) -> Option<EditOutcome> {
        let path = root.join("transcript.json");
        let raw = fs::read(&path).ok()?;
        let digest = sha256_hex(&raw);
        if digest == self.saved_sha {
            return None;
        }
        let tail = if self.saved_len <= self.items.len() {
            self.items[self.saved_len..].to_vec()
        } else {
            Vec::new()
        };
        match parse_items(&raw) {
            Ok(mut edited) => {
                let before = self.saved_len;
                let after = edited.len();
                let tail_len = tail.len();
                edited.extend(tail);
                self.items = edited;
                self.saved_sha = digest;
                self.edited_pending = true;
                Some(EditOutcome::Adopted {
                    before,
                    after,
                    tail: tail_len,
                })
            }
            Err(err) => {
                self.saved_sha = digest;
                Some(EditOutcome::Invalid(err))
            }
        }
    }

    pub fn revert_last_good(&mut self, root: &Path) -> Result<bool> {
        let path = root.join(".state/transcript.last_good.json");
        if !path.is_file() {
            return Ok(false);
        }
        let raw = fs::read(&path)?;
        self.items = parse_items(&raw).map_err(anyhow::Error::msg)?;
        self.edited_pending = false;
        Ok(true)
    }

    pub fn open_calls(&self) -> Vec<String> {
        let mut answered = HashSet::new();
        for item in &self.items {
            if item.get("role").and_then(Value::as_str) == Some("user") {
                if let Some(blocks) = item.get("content").and_then(Value::as_array) {
                    for b in blocks {
                        if b.get("type").and_then(Value::as_str) == Some("tool_result") {
                            if let Some(id) = b.get("tool_use_id").and_then(Value::as_str) {
                                answered.insert(id.to_string());
                            }
                        }
                    }
                }
            }
        }
        let mut open = Vec::new();
        for item in &self.items {
            if item.get("role").and_then(Value::as_str) == Some("assistant") {
                if let Some(blocks) = item.get("content").and_then(Value::as_array) {
                    for b in blocks {
                        if b.get("type").and_then(Value::as_str) == Some("tool_use") {
                            if let Some(id) = b.get("id").and_then(Value::as_str) {
                                if !answered.contains(id) {
                                    open.push(id.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
        open
    }

    /// Insert error `tool_result` blocks right after each assistant message that has unanswered
    /// `tool_use` IDs (Anthropic requires tool results immediately after the assistant turn).
    pub fn pair_calls(&mut self, fallback: &str) -> usize {
        let missing: HashSet<String> = self.open_calls().into_iter().collect();
        if missing.is_empty() {
            return 0;
        }
        let mut added = 0;
        let mut i = 0;
        while i < self.items.len() {
            let mut blocks = Vec::new();
            if self.items[i].get("role").and_then(Value::as_str) == Some("assistant") {
                if let Some(content) = self.items[i].get("content").and_then(Value::as_array) {
                    for b in content {
                        if b.get("type").and_then(Value::as_str) == Some("tool_use") {
                            if let Some(id) = b.get("id").and_then(Value::as_str) {
                                if missing.contains(id) {
                                    blocks.push(tool_result_block(id, fallback, true));
                                }
                            }
                        }
                    }
                }
            }
            if !blocks.is_empty() {
                added += blocks.len();
                self.items.insert(i + 1, json!({ "role": "user", "content": blocks }));
                i += 1;
            }
            i += 1;
        }
        added
    }

    pub fn strip_images(&mut self) -> usize {
        fn clean(blocks: &mut [Value], removed: &mut usize) {
            for b in blocks.iter_mut() {
                match b.get("type").and_then(Value::as_str) {
                    Some("image") => {
                        *removed += 1;
                        *b = json!({ "type": "text", "text": IMAGE_REMOVED });
                    }
                    Some("tool_result") => {
                        if let Some(inner) = b.get_mut("content").and_then(Value::as_array_mut) {
                            clean(inner, removed);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut removed = 0;
        for item in &mut self.items {
            if let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) {
                clean(content, &mut removed);
            }
        }
        removed
    }

    pub fn strip_thinking(&mut self) -> usize {
        let mut removed = 0;
        for item in &mut self.items {
            if item.get("role").and_then(Value::as_str) == Some("assistant") {
                if let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) {
                    let before = content.len();
                    content.retain(|b| {
                        !matches!(
                            b.get("type").and_then(Value::as_str),
                            Some("thinking" | "redacted_thinking")
                        )
                    });
                    removed += before - content.len();
                }
            }
        }
        removed
    }
}

pub fn user_text(text: &str) -> Value {
    json!({ "role": "user", "content": [{ "type": "text", "text": text }] })
}

pub fn tool_result_block(call_id: &str, output: &str, is_error: bool) -> Value {
    if is_error {
        json!({ "type": "tool_result", "tool_use_id": call_id, "content": output, "is_error": true })
    } else {
        json!({ "type": "tool_result", "tool_use_id": call_id, "content": output })
    }
}

fn parse_items(raw: &[u8]) -> std::result::Result<Vec<Value>, String> {
    let parsed: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    let list = match parsed {
        Value::Object(mut map) => map
            .remove("items")
            .ok_or_else(|| "expected {\"items\": [ {...}, ... ]}".to_string())?,
        Value::Array(arr) => Value::Array(arr),
        _ => return Err("expected {\"items\": [ {...}, ... ]}".to_string()),
    };
    let arr = list
        .as_array()
        .ok_or_else(|| "expected {\"items\": [ {...}, ... ]}".to_string())?;
    if !arr.iter().all(Value::is_object) {
        return Err("expected {\"items\": [ {...}, ... ]}".to_string());
    }
    Ok(arr.clone())
}

/// Filter out blocks Anthropic rejects on the wire (unsigned thinking, empty redacted thinking,
/// empty text, or messages left without content) while keeping `transcript.json` intact on disk.
pub fn sendable(items: &[Value]) -> Vec<Value> {
    fn block_ok(b: &Value) -> bool {
        let Some(kind) = b.get("type").and_then(Value::as_str) else {
            return true;
        };
        match kind {
            "thinking" => b.get("signature").and_then(Value::as_str).is_some_and(|s| !s.is_empty()),
            "redacted_thinking" => b.get("data").and_then(Value::as_str).is_some_and(|s| !s.is_empty()),
            "text" => b.get("text").and_then(Value::as_str).is_some_and(|s| !s.is_empty()),
            _ => true,
        }
    }

    let mut out = Vec::with_capacity(items.len());
    for m in items {
        match m.get("content") {
            Some(Value::Array(blocks)) => {
                let kept: Vec<Value> = blocks.iter().filter(|b| block_ok(b)).cloned().collect();
                if kept.is_empty() {
                    continue;
                }
                let mut msg = m.clone();
                if let Some(obj) = msg.as_object_mut() {
                    obj.insert("content".to_string(), Value::Array(kept));
                }
                out.push(msg);
            }
            Some(Value::String(s)) if !s.is_empty() => out.push(m.clone()),
            _ => {}
        }
    }
    out
}

pub fn image_mime(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if data.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn valid_image_source(source: Option<&Value>) -> bool {
    let Some(obj) = source.and_then(Value::as_object) else {
        return false;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("url") => obj.get("url").and_then(Value::as_str).is_some_and(|s| !s.is_empty()),
        Some("base64") => {
            let media_ok = matches!(
                obj.get("media_type").and_then(Value::as_str),
                Some("image/png" | "image/jpeg" | "image/gif" | "image/webp")
            );
            media_ok && obj.get("data").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
        }
        _ => false,
    }
}

/// Resolve `{"type": "image", "path": "..."}` blocks on the wire only so bad paths cannot poison
/// later turns of `transcript.json`.
pub fn materialize_images(mut items: Vec<Value>, workdir: &Path) -> Vec<Value> {
    fn resolve_image(block: &Value, workdir: &Path) -> Value {
        if valid_image_source(block.get("source")) {
            return block.clone();
        }
        let cache = block.get("cache_control").cloned();
        let unavailable = |reason: String| {
            let mut obj = json!({ "type": "text", "text": format!("[harness] image not sent: {reason}") });
            if let Some(c) = &cache {
                obj["cache_control"] = c.clone();
            }
            obj
        };
        let Some(raw) = block.get("path").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            return unavailable("missing or invalid source and no local image path.".to_string());
        };
        if raw.contains('\0') {
            return unavailable("local image path contains a NUL byte.".to_string());
        }
        let path = {
            let p = Path::new(raw);
            if p.is_absolute() { p.to_path_buf() } else { workdir.join(p) }
        };
        if !path.is_file() {
            return unavailable(format!("{raw:?} does not exist or is not a regular file."));
        }
        let Ok(bytes) = fs::read(&path) else {
            return unavailable(format!("could not read {raw:?}."));
        };
        let Some(mime) = image_mime(&bytes) else {
            return unavailable(format!("{raw:?} is not a supported PNG, JPEG, GIF or WEBP image."));
        };
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let mut out = json!({
            "type": "image",
            "source": { "type": "base64", "media_type": mime, "data": b64 }
        });
        if let Some(c) = cache {
            out["cache_control"] = c;
        }
        out
    }

    fn map_blocks(blocks: &mut [Value], workdir: &Path) {
        for b in blocks.iter_mut() {
            match b.get("type").and_then(Value::as_str) {
                Some("image") => *b = resolve_image(b, workdir),
                Some("tool_result") => {
                    if let Some(inner) = b.get_mut("content").and_then(Value::as_array_mut) {
                        map_blocks(inner, workdir);
                    }
                }
                _ => {}
            }
        }
    }

    for item in &mut items {
        if let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) {
            map_blocks(content, workdir);
        }
    }
    items
}

/// Mark up to 3 previous request-end boundaries with `cache_control: {"type": "ephemeral"}`
/// so tail edits to `transcript.json` still hit the cached prefix from earlier turns.
pub fn mark_cache_points(mut messages: Vec<Value>, request_ends: &[usize]) -> Vec<Value> {
    fn cacheable(m: &Value) -> bool {
        if !matches!(m.get("role").and_then(Value::as_str), Some("user" | "assistant")) {
            return false;
        }
        let Some(last) = m.get("content").and_then(Value::as_array).and_then(|a| a.last()) else {
            return false;
        };
        let kind = last.get("type").and_then(Value::as_str);
        if matches!(kind, Some("thinking" | "redacted_thinking")) {
            return false;
        }
        if kind == Some("text") && last.get("text").and_then(Value::as_str).unwrap_or("").is_empty() {
            return false;
        }
        last.get("cache_control").is_none()
    }

    if messages.len() < 2 || request_ends.is_empty() {
        return messages;
    }
    let used: usize = messages
        .iter()
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|b| b.get("cache_control").is_some())
        .count();
    let budget = CACHE_BREAKPOINTS.saturating_sub(1 + used);
    if budget == 0 {
        return messages;
    }

    let mut ends: Vec<usize> = request_ends.to_vec();
    ends.sort_unstable();
    ends.dedup();
    ends.reverse();

    let mut chosen: Vec<usize> = Vec::new();
    for end in ends {
        if chosen.len() >= budget {
            break;
        }
        if end == 0 {
            continue;
        }
        let mut idx = (end - 1).min(messages.len() - 2);
        loop {
            if cacheable(&messages[idx]) {
                if !chosen.contains(&idx) {
                    chosen.push(idx);
                }
                break;
            }
            if idx == 0 {
                break;
            }
            idx -= 1;
        }
    }

    for idx in chosen {
        if let Some(last) = messages[idx]
            .get_mut("content")
            .and_then(Value::as_array_mut)
            .and_then(|a| a.last_mut())
            .and_then(Value::as_object_mut)
        {
            last.insert("cache_control".to_string(), json!({ "type": "ephemeral" }));
        }
    }
    messages
}
