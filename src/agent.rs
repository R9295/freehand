use crate::anthropic::{self, AnthropicClient, ApiError, ModelInfo, ModelResponse};
use crate::bash::{self, BashError};
use crate::code;
use crate::config::{now_secs, write_json_atomic, Config, Meta, Pricing, Provider, SessionLock, DEFAULT_PROMPT};
use crate::transcript::{self, EditOutcome, Transcript};
use crate::zai::{self, ZaiClient};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

const NO_RESULT: &str = "[harness] this tool call has no result: the agent process stopped before it returned";
const INTERRUPTED_RESULT: &str = "[interrupted by the user before this finished]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnStatus {
    Done,
    Replied,
    StoppedMaxTurns,
    StoppedMaxCost,
    StoppedRefusal,
    ContextFull,
    Cancelled,
    Error,
}

impl TurnStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Replied => "replied",
            Self::StoppedMaxTurns => "stopped_max_turns",
            Self::StoppedMaxCost => "stopped_max_cost",
            Self::StoppedRefusal => "stopped_refusal",
            Self::ContextFull => "context_full",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TurnResult {
    pub status: TurnStatus,
    pub summary: String,
}

enum ProviderClient {
    Anthropic(AnthropicClient),
    Zai(ZaiClient),
}

impl ProviderClient {
    fn new(provider: Provider, api_base: &str) -> Self {
        match provider {
            Provider::Anthropic => Self::Anthropic(AnthropicClient::new(api_base)),
            Provider::Zai | Provider::ZaiCoding => Self::Zai(ZaiClient::new(api_base)),
        }
    }

    async fn list_models(&self, api_key: &str, api_key_env: &str) -> std::result::Result<Vec<ModelInfo>, ApiError> {
        match self {
            Self::Anthropic(c) => c.list_models(api_key, api_key_env).await,
            Self::Zai(c) => c.list_models(api_key, api_key_env).await,
        }
    }

    async fn send_with_retries(
        &self,
        cfg: &Config,
        api_key: &str,
        body: &Value,
        cancel: &CancellationToken,
        on_text: &mut (dyn FnMut(&str) + Send),
        on_retry: &mut (dyn FnMut(&str, f64, u32) + Send),
    ) -> std::result::Result<ModelResponse, ApiError> {
        match self {
            Self::Anthropic(c) => {
                c.send_with_retries(cfg, api_key, body, cancel, on_text, on_retry)
                    .await
            }
            Self::Zai(c) => {
                c.send_with_retries(cfg, api_key, body, cancel, on_text, on_retry)
                    .await
            }
        }
    }
}

pub struct Agent {
    pub root: PathBuf,
    pub cfg: Config,
    pub meta: Meta,
    pub prompt: String,
    pub transcript: Transcript,
    client: ProviderClient,
    notes: Vec<String>,
    request_ends: Vec<usize>,
    model_efforts: Option<Vec<String>>,
    user: String,
    pub stream_to_stdout: bool,
    pub log_to_stderr: bool,
    pub api_key_override: Option<String>,
}

impl Agent {
    pub fn open(root: PathBuf) -> Result<(Self, bool)> {
        fs::create_dir_all(root.join("log/outputs"))?;
        fs::create_dir_all(root.join(".state"))?;

        let cfg = Config::load_or_create(&root)?;
        let meta_path = root.join(".state/meta.json");
        let (meta, resumed) = if meta_path.exists() {
            let raw = fs::read_to_string(&meta_path)
                .with_context(|| format!("reading {}", meta_path.display()))?;
            (serde_json::from_str(&raw).unwrap_or_default(), true)
        } else {
            (Meta::default(), false)
        };

        let mut transcript = Transcript::new();
        transcript.edited_pending = meta.transcript_edit_pending;
        if resumed {
            let _ = transcript.load(&root)?;
        }

        let prompt = load_or_create_prompt(&root, cfg.code_mode)?;
        let client = ProviderClient::new(cfg.provider, &cfg.api_base);
        let user = std::env::var("USER").unwrap_or_else(|_| "the current user".to_string());

        let mut agent = Self {
            root,
            cfg,
            meta,
            prompt,
            transcript,
            client,
            notes: Vec::new(),
            request_ends: Vec::new(),
            model_efforts: None,
            user,
            stream_to_stdout: true,
            log_to_stderr: true,
            api_key_override: None,
        };
        if resumed {
            agent.repair_tool_pairs()?;
        }
        Ok((agent, resumed))
    }

    pub fn refresh_client(&mut self) {
        self.client = ProviderClient::new(self.cfg.provider, &self.cfg.api_base);
    }

    /// Switch the active API provider between turns, updating defaults (`api_base`, `api_key_env`,
    /// `model`), persisting `config.json`, and clearing prior thinking blocks.
    pub fn switch_provider(&mut self, provider: Provider) -> Result<bool> {
        if self.cfg.provider == provider {
            return Ok(false);
        }
        let previous = self.cfg.provider;
        self.cfg.provider = provider;
        self.cfg.api_base = provider.default_api_base().to_string();
        self.cfg.api_key_env = provider.default_api_key_env().to_string();
        self.cfg.model = provider.default_model().to_string();
        self.refresh_client();
        self.model_efforts = None;
        self.request_ends.clear();
        self.save_config()?;
        if !self.transcript.items.is_empty() {
            let stripped = self.transcript.strip_thinking();
            if stripped > 0 {
                self.save_transcript(true)?;
            }
            self.journal(
                "provider_switch",
                json!({
                    "before": previous.as_str(),
                    "after": provider.as_str(),
                    "model": self.cfg.model,
                    "stripped_thinking": stripped,
                }),
            );
            self.save_meta()?;
        }
        Ok(true)
    }

    pub fn save_config(&self) -> Result<()> {
        write_json_atomic(&self.root.join("config.json"), &self.cfg)?;
        Ok(())
    }

    pub fn transcript_path(&self) -> PathBuf {
        self.root.join("transcript.json")
    }

    pub async fn list_models(&self) -> std::result::Result<Vec<ModelInfo>, ApiError> {
        let key = self.api_key();
        self.client.list_models(&key, &self.cfg.api_key_env).await
    }

    /// Switch the active Claude model between turns, persisting `config.json` and clearing
    /// prior thinking blocks whose signatures only verify for the model that produced them.
    pub fn switch_model(&mut self, model: &str) -> Result<bool> {
        self.switch_model_with_efforts(model, None)
    }

    pub fn switch_model_with_efforts(&mut self, model: &str, efforts: Option<Vec<String>>) -> Result<bool> {
        let next = model.trim();
        if next.is_empty() || next == self.cfg.model {
            if efforts.is_some() {
                self.model_efforts = efforts;
            }
            return Ok(false);
        }
        let previous = self.cfg.model.clone();
        self.cfg.model = next.to_string();
        self.model_efforts = efforts;
        self.request_ends.clear();
        self.save_config()?;
        if !self.transcript.items.is_empty() {
            let stripped = self.transcript.strip_thinking();
            if stripped > 0 {
                self.save_transcript(true)?;
            }
            self.journal(
                "model_switch",
                json!({ "before": previous, "after": next, "stripped_thinking": stripped }),
            );
            self.save_meta()?;
        }
        Ok(true)
    }

    pub fn available_efforts(&self) -> Vec<String> {
        if self.cfg.provider.is_zai() {
            return zai::efforts_for_model(&self.cfg.model);
        }
        if !anthropic::supports_effort(&self.cfg.model) {
            return Vec::new();
        }
        if let Some(ref custom) = self.model_efforts {
            return custom.clone();
        }
        anthropic::DEFAULT_EFFORTS.iter().map(|s| (*s).to_string()).collect()
    }

    pub fn set_code_mode(&mut self, enabled: bool) -> Result<bool> {
        if self.cfg.code_mode == enabled {
            return Ok(false);
        }
        self.cfg.code_mode = enabled;
        self.prompt = load_or_create_prompt(&self.root, enabled)?;
        self.request_ends.clear();
        self.save_config()?;
        self.journal("code_mode", json!({ "enabled": enabled }));
        Ok(true)
    }

    pub fn set_effort(&mut self, raw: &str) -> std::result::Result<bool, String> {
        let offered = self.available_efforts();
        if offered.is_empty() {
            return Err(format!("reasoning effort cannot be set for {}", self.cfg.model));
        }
        let normalized = anthropic::normalize_effort(raw)
            .ok_or_else(|| format!("invalid effort {raw:?} (choose: {})", offered.join(", ")))?;
        if !offered.iter().any(|e| e == normalized) {
            return Err(format!(
                "{} takes effort: {}",
                self.cfg.model,
                offered.join(", ")
            ));
        }
        let current = anthropic::normalize_effort(&self.cfg.reasoning_effort).unwrap_or(&self.cfg.reasoning_effort);
        if current == normalized {
            return Ok(false);
        }
        let previous = self.cfg.reasoning_effort.clone();
        self.cfg.reasoning_effort = normalized.to_string();
        self.save_config().map_err(|e| e.to_string())?;
        self.journal("effort_change", json!({ "before": previous, "after": normalized }));
        Ok(true)
    }

    fn log(&self, msg: &str) {
        let line = format!("[{:.0}s] {msg}", (now_secs() - self.meta.t0).max(0.0));
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("log/harness.log"))
        {
            let _ = writeln!(f, "{line}");
        }
        if self.log_to_stderr {
            eprintln!("\x1b[2m{line}\x1b[0m");
        }
    }

    fn journal(&self, kind: &str, mut fields: Value) {
        if let Some(obj) = fields.as_object_mut() {
            obj.insert("ts".to_string(), json!((now_secs() * 1000.0).round() / 1000.0));
            obj.insert("turn".to_string(), json!(self.meta.turn));
            obj.insert("kind".to_string(), json!(kind));
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("log/journal.jsonl"))
        {
            let _ = writeln!(f, "{fields}");
        }
    }

    fn save_transcript(&mut self, good: bool) -> Result<()> {
        self.meta.transcript_edit_pending = self.transcript.edited_pending;
        self.transcript.save(&self.root, good)?;
        self.meta.transcript_sha = self.transcript.saved_sha.clone();
        Ok(())
    }

    fn save_meta(&mut self) -> Result<()> {
        self.meta.elapsed_s = ((now_secs() - self.meta.t0) * 10.0).round() / 10.0;
        write_json_atomic(&self.root.join(".state/meta.json"), &self.meta)?;
        Ok(())
    }

    fn api_key(&self) -> String {
        if let Some(ref k) = self.api_key_override {
            return k.clone();
        }
        if let Ok(k) = std::env::var(&self.cfg.api_key_env) {
            if !k.is_empty() {
                return k;
            }
        }
        if self.cfg.api_key_env == "ZAI_API_KEY" {
            if let Ok(k) = std::env::var("ZHIPU_API_KEY") {
                if !k.is_empty() {
                    return k;
                }
            }
        }
        if self.cfg.api_key_env == "ANTHROPIC_API_KEY"
            && self.cfg.api_base.contains("api.z.ai/api/anthropic")
        {
            if let Ok(k) = std::env::var("ANTHROPIC_AUTH_TOKEN").or_else(|_| std::env::var("ZAI_API_KEY")) {
                if !k.is_empty() {
                    return k;
                }
            }
        }
        String::new()
    }

    fn adopt_edit(&mut self, when: &str) {
        let Some(outcome) = self.transcript.load_if_edited(&self.root) else {
            return;
        };
        match outcome {
            EditOutcome::Adopted { before, after, tail } => {
                self.meta.transcript_edits += 1;
                let kept = if tail > 0 {
                    format!("; the {tail} items of the current turn were appended after them")
                } else {
                    String::new()
                };
                self.notes.push(format!(
                    "[harness] loaded your edited transcript.json ({before} -> {after} items{kept})."
                ));
                self.journal(
                    "transcript_edit",
                    json!({ "when": when, "items_before": before, "items_after": after, "tail": tail }),
                );
                self.log(&format!("transcript edited ({when}): {before} -> {after} items"));
            }
            EditOutcome::Invalid(err) => {
                self.notes.push(format!(
                    "[harness] transcript.json was edited but could not be loaded ({err}); \
                     the previous transcript is used."
                ));
                self.log(&format!("invalid transcript.json edit ({err})"));
            }
        }
    }

    fn flush_notes(&mut self) {
        if !self.notes.is_empty() {
            let text = self.notes.join("\n");
            self.notes.clear();
            self.transcript.items.push(transcript::user_text(&text));
        }
    }

    fn repair_tool_pairs(&mut self) -> Result<usize> {
        let added = self.transcript.pair_calls(NO_RESULT);
        if added > 0 {
            self.notes.push(format!(
                "[harness] {added} tool call(s) had no result because the agent process stopped \
                 before they returned; each got an error result. Re-run them if still needed."
            ));
            self.journal("tool_result_repair", json!({ "added": added }));
            self.save_transcript(true)?;
            self.save_meta()?;
        }
        Ok(added)
    }

    pub fn interrupted(&mut self) -> Result<()> {
        let open = self.transcript.open_calls();
        if !open.is_empty() {
            let blocks: Vec<Value> = open
                .iter()
                .map(|id| transcript::tool_result_block(id, INTERRUPTED_RESULT, true))
                .collect();
            self.transcript.items.push(json!({ "role": "user", "content": blocks }));
        }
        self.notes
            .push("[harness] the user interrupted your previous turn.".to_string());
        self.journal("interrupt", json!({}));
        self.meta.status = "idle".to_string();
        self.save_transcript(true)?;
        self.save_meta()?;
        Ok(())
    }

    pub fn status_line(&self) -> String {
        let m = &self.meta;
        let cost = if m.cost_known {
            format!(" | ${:.2}", m.cost_usd)
        } else {
            String::new()
        };
        let window = self
            .cfg
            .context_window
            .map(|w| format!(" / {}", fmt_commas(w)))
            .unwrap_or_default();
        let mins = (now_secs() - m.t0).max(0.0) / 60.0;
        format!(
            "[harness] turn {} | context {}{} tokens | total in {} (cached {}) out {}{} | {:.1} min elapsed",
            m.turn,
            fmt_commas(m.last_context_tokens),
            window,
            fmt_commas(m.input_tokens),
            fmt_commas(m.cached_tokens),
            fmt_commas(m.output_tokens),
            cost,
            mins
        )
    }

    fn account(&mut self, resp: &ModelResponse) {
        let u = &resp.usage;
        let total_in = u.total_input();
        let pricing = self
            .cfg
            .pricing_per_token
            .clone()
            .or_else(|| Pricing::builtin(&self.cfg.model));
        let cost = match pricing {
            Some(pr) => {
                let write_rate = pr.cache_write.unwrap_or(pr.input);
                u.input_tokens as f64 * pr.input
                    + u.cache_read as f64 * pr.cached_input
                    + u.cache_write as f64 * write_rate
                    + u.output_tokens as f64 * pr.output
            }
            None => {
                self.meta.cost_known = false;
                0.0
            }
        };

        self.meta.model_calls += 1;
        self.meta.input_tokens += total_in;
        self.meta.cached_tokens += u.cache_read;
        self.meta.cache_write_tokens += u.cache_write;
        self.meta.output_tokens += u.output_tokens;
        self.meta.cost_usd = ((self.meta.cost_usd + cost) * 1e6).round() / 1e6;
        self.meta.last_context_tokens = total_in;

        self.journal(
            "model_call",
            json!({
                "model": resp.model,
                "stop_reason": resp.stop_reason,
                "input_tokens": total_in,
                "cached_tokens": u.cache_read,
                "cache_write_tokens": u.cache_write,
                "output_tokens": u.output_tokens,
                "cost_usd": if self.meta.cost_known { json!((cost * 1e6).round() / 1e6) } else { Value::Null },
                "latency_s": (resp.latency_s * 10.0).round() / 10.0,
            }),
        );
    }

    pub async fn run_headless(
        &mut self,
        task: Option<String>,
        resumed: bool,
        cancel: &CancellationToken,
    ) -> Result<TurnResult> {
        let _lock = SessionLock::acquire(&self.root.join(".state"))?;
        if !resumed || self.transcript.items.is_empty() {
            let text = match task {
                Some(t) => t,
                None => {
                    let tf = self.root.join("task.md");
                    if tf.exists() {
                        fs::read_to_string(&tf)?
                    } else {
                        "No task given.".to_string()
                    }
                }
            };
            self.transcript.items = vec![transcript::user_text(&text)];
            self.save_transcript(true)?;
            self.log(&format!(
                "start: provider={} model={} effort={} api={}",
                self.cfg.provider, self.cfg.model, self.cfg.reasoning_effort, self.cfg.api_base
            ));
        } else {
            self.log(&format!(
                "resumed at turn {} ({} items)",
                self.meta.turn,
                self.transcript.items.len()
            ));
        }

        let res = self.run_turn(false, cancel).await?;
        self.finish(&res)?;
        Ok(res)
    }

    pub async fn submit(&mut self, text: &str, cancel: &CancellationToken) -> Result<TurnResult> {
        let _lock = SessionLock::acquire(&self.root.join(".state"))?;
        self.adopt_edit("between turns");
        self.flush_notes();
        self.transcript.items.push(transcript::user_text(text));
        self.journal("user", json!({ "text": text }));
        self.meta.status = "running".to_string();
        self.save_transcript(true)?;

        let res = self.run_turn(true, cancel).await?;
        if res.status == TurnStatus::Cancelled {
            self.interrupted()?;
        } else {
            self.meta.status = if matches!(res.status, TurnStatus::Replied | TurnStatus::Done) {
                "idle".to_string()
            } else {
                res.status.as_str().to_string()
            };
            self.meta.finish_summary = if matches!(res.status, TurnStatus::Replied | TurnStatus::Done) {
                None
            } else {
                Some(res.summary.clone())
            };
            self.save_meta()?;
        }
        Ok(res)
    }

    fn finish(&mut self, res: &TurnResult) -> Result<()> {
        self.meta.status = res.status.as_str().to_string();
        self.meta.finish_summary = Some(res.summary.clone());
        fs::write(
            self.root.join("log/result.md"),
            format!("# {}\n\n{}\n", res.status.as_str(), res.summary),
        )?;
        self.journal("finish", json!({ "status": res.status.as_str(), "summary": res.summary }));
        self.save_transcript(true)?;
        self.save_meta()?;
        self.log(&format!(
            "finished: {} after {} turns",
            res.status.as_str(),
            self.meta.turn
        ));
        Ok(())
    }

    async fn run_turn(&mut self, interactive: bool, cancel: &CancellationToken) -> Result<TurnResult> {
        let start_turn = self.meta.turn;
        let mut empty_replies = 0u32;

        loop {
            if let Some(max_turns) = self.cfg.max_turns {
                if self.meta.turn - start_turn >= max_turns {
                    return Ok(TurnResult {
                        status: TurnStatus::StoppedMaxTurns,
                        summary: format!("max_turns={max_turns} reached"),
                    });
                }
            }
            if let Some(max_cost) = self.cfg.max_cost_usd {
                if self.meta.cost_usd >= max_cost {
                    return Ok(TurnResult {
                        status: TurnStatus::StoppedMaxCost,
                        summary: format!("max_cost_usd={max_cost} reached"),
                    });
                }
            }
            if cancel.is_cancelled() {
                return Ok(TurnResult {
                    status: TurnStatus::Cancelled,
                    summary: "interrupted".to_string(),
                });
            }

            self.adopt_edit("before the call");
            self.flush_notes();
            self.meta.turn += 1;

            let tool = if self.cfg.code_mode {
                code::tool_spec()
            } else {
                bash::tool_spec(&self.user)
            };
            let (sent_len, body) = match self.cfg.provider {
                Provider::Anthropic => {
                    let wire_messages = build_wire_messages(
                        &self.transcript.items,
                        &self.cfg.workdir,
                        &self.request_ends,
                    );
                    let len = wire_messages.len();
                    let body = AnthropicClient::build_body(&self.cfg, &self.prompt, wire_messages, tool);
                    (len, body)
                }
                Provider::Zai | Provider::ZaiCoding => {
                    let materialized =
                        transcript::materialize_images(self.transcript.items.clone(), &self.cfg.workdir);
                    let len = materialized.len();
                    let body = ZaiClient::build_body(&self.cfg, &self.prompt, &materialized, tool);
                    (len, body)
                }
            };
            let api_key = self.api_key();

            let mut printed_any = false;
            let stream_stdout = self.stream_to_stdout;
            let mut on_text = |chunk: &str| {
                if stream_stdout {
                    print!("{chunk}");
                    let _ = io::stdout().flush();
                    printed_any = true;
                }
            };
            let log_stderr = self.log_to_stderr;
            let mut on_retry = |reason: &str, wait: f64, attempt: u32| {
                if log_stderr {
                    eprintln!("\x1b[2m[retry {attempt}] {reason}; waiting {wait:.1}s\x1b[0m");
                }
            };

            let resp = match self
                .client
                .send_with_retries(&self.cfg, &api_key, &body, cancel, &mut on_text, &mut on_retry)
                .await
            {
                Ok(r) => {
                    if printed_any {
                        println!();
                    }
                    r
                }
                Err(ApiError::Cancelled) => {
                    if printed_any {
                        println!();
                    }
                    return Ok(TurnResult {
                        status: TurnStatus::Cancelled,
                        summary: "interrupted".to_string(),
                    });
                }
                Err(err) => {
                    if printed_any {
                        println!();
                    }
                    if let Some(res) = self.recover_or_fail(&err)? {
                        return Ok(res);
                    }
                    continue;
                }
            };

            self.transcript.edited_pending = false;
            self.account(&resp);
            self.request_ends.push(sent_len);
            if self.request_ends.len() > 3 {
                self.request_ends.remove(0);
            }

            if resp.stop_reason == "refusal" {
                self.journal("refusal", json!({ "discarded_blocks": resp.content.len() }));
                self.save_transcript(true)?;
                self.save_meta()?;
                return Ok(TurnResult {
                    status: TurnStatus::StoppedRefusal,
                    summary: "the model's safety classifier declined this turn; nothing was kept or run".to_string(),
                });
            }

            let (assistant_msg, calls, reply) = anthropic::digest(&resp, self.cfg.keep_reasoning_items);
            if calls.is_empty() && reply.trim().is_empty() && resp.stop_reason != "max_tokens" {
                empty_replies += 1;
                if empty_replies >= 3 {
                    return Ok(TurnResult {
                        status: TurnStatus::Error,
                        summary: "the model returned no assistant text or tool calls in 3 consecutive responses"
                            .to_string(),
                    });
                }
                self.log(&format!("empty reply; retrying ({empty_replies}/2)"));
                continue;
            }
            empty_replies = 0;

            if let Some(msg) = assistant_msg {
                self.transcript.items.push(msg);
            }
            if resp.stop_reason == "max_tokens" {
                self.notes
                    .push("[harness] the model response was cut off (max_tokens).".to_string());
            }
            if !reply.is_empty() {
                self.journal("assistant", json!({ "text": reply }));
            }

            let mut tool_results = Vec::new();
            for (idx, call) in calls.iter().enumerate() {
                if cancel.is_cancelled() {
                    if !tool_results.is_empty() {
                        self.transcript
                            .items
                            .push(json!({ "role": "user", "content": tool_results }));
                    }
                    return Ok(TurnResult {
                        status: TurnStatus::Cancelled,
                        summary: "interrupted".to_string(),
                    });
                }
                let k = idx + 1;
                self.meta.tool_calls += 1;
                self.journal(
                    "tool_call",
                    json!({ "tool": call.name, "args": call.input }),
                );

                let (output, is_error) = if let Some(ref reason) = call.invalid {
                    (reason.clone(), true)
                } else if call.name == "code" {
                    match code::validate_args(&call.input, self.cfg.bash_timeout_s) {
                        Err(msg) => (msg, true),
                        Ok((src, timeout_s)) => {
                            if self.log_to_stderr {
                                eprintln!("\x1b[36m[code] {}\x1b[0m", code::preview_line(&src));
                            }
                            let script_file = self
                                .root
                                .join(format!("log/outputs/t{:03}_c{k}.py", self.meta.turn));
                            let outfile = self
                                .root
                                .join(format!("log/outputs/t{:03}_c{k}.txt", self.meta.turn));
                            match code::run_code(
                                &self.cfg.code_python,
                                &src,
                                timeout_s,
                                &self.cfg.workdir,
                                &self.root,
                                &script_file,
                                &outfile,
                                self.cfg.tool_output_max_chars,
                                cancel,
                            )
                            .await
                            {
                                Ok(out) => {
                                    self.meta.code_calls += 1;
                                    self.journal(
                                        "tool_result",
                                        json!({
                                            "tool": "code",
                                            "exit_code": out.exit_code,
                                            "killed": out.killed,
                                            "duration_s": (out.duration_s * 10.0).round() / 10.0,
                                            "chars": out.raw_chars,
                                            "script": script_file,
                                            "output": out.output_file,
                                        }),
                                    );
                                    (out.shown, false)
                                }
                                Err(BashError::Cancelled) => {
                                    if !tool_results.is_empty() {
                                        self.transcript
                                            .items
                                            .push(json!({ "role": "user", "content": tool_results }));
                                    }
                                    return Ok(TurnResult {
                                        status: TurnStatus::Cancelled,
                                        summary: "interrupted".to_string(),
                                    });
                                }
                                Err(BashError::Io(e)) => (format!("code: failed to run ({e})"), true),
                            }
                        }
                    }
                } else if call.name == "bash" {
                    match bash::validate_args(&call.input, self.cfg.bash_timeout_s) {
                        Err(msg) => (msg, true),
                        Ok((cmd, timeout_s)) => {
                            let desc = call
                                .input
                                .get("description")
                                .and_then(Value::as_str)
                                .unwrap_or(&cmd);
                            if self.log_to_stderr {
                                eprintln!("\x1b[36m$ {desc}\x1b[0m");
                            }
                            let outfile = self
                                .root
                                .join(format!("log/outputs/t{:03}_c{k}.txt", self.meta.turn));
                            match bash::run_bash(
                                &cmd,
                                timeout_s,
                                &self.cfg.workdir,
                                &self.root,
                                &outfile,
                                self.cfg.tool_output_max_chars,
                                cancel,
                            )
                            .await
                            {
                                Ok(out) => {
                                    self.meta.bash_calls += 1;
                                    self.journal(
                                        "tool_result",
                                        json!({
                                            "tool": "bash",
                                            "exit_code": out.exit_code,
                                            "killed": out.killed,
                                            "duration_s": (out.duration_s * 10.0).round() / 10.0,
                                            "chars": out.raw_chars,
                                            "output": out.output_file,
                                        }),
                                    );
                                    (out.shown, false)
                                }
                                Err(BashError::Cancelled) => {
                                    if !tool_results.is_empty() {
                                        self.transcript
                                            .items
                                            .push(json!({ "role": "user", "content": tool_results }));
                                    }
                                    return Ok(TurnResult {
                                        status: TurnStatus::Cancelled,
                                        summary: "interrupted".to_string(),
                                    });
                                }
                                Err(BashError::Io(e)) => (format!("bash: failed to run ({e})"), true),
                            }
                        }
                    }
                } else {
                    (format!("unknown tool {}", call.name), true)
                };

                tool_results.push(transcript::tool_result_block(&call.id, &output, is_error));
            }

            if !tool_results.is_empty() {
                self.transcript
                    .items
                    .push(json!({ "role": "user", "content": tool_results }));
            }

            // Adopt edits written to transcript.json via bash during this turn while keeping tail items.
            self.adopt_edit("mid-turn");
            self.flush_notes();
            if self.cfg.status_line {
                let status = self.status_line();
                self.transcript.items.push(transcript::user_text(&status));
            }
            self.save_transcript(true)?;
            self.save_meta()?;
            self.log(&format!(
                "{} | {} tool calls | {} items",
                self.status_line().trim_start_matches("[harness] "),
                calls.len(),
                self.transcript.items.len()
            ));

            if calls.is_empty() && resp.stop_reason != "max_tokens" {
                return Ok(TurnResult {
                    status: if interactive { TurnStatus::Replied } else { TurnStatus::Done },
                    summary: reply,
                });
            }
        }
    }

    /// Attempt automatic recovery for known Anthropic HTTP 400/422 errors (reverted transcript
    /// edit, unpaired tool_use, rejected image, rejected thinking signature). Returns `None` to
    /// retry the turn loop, or `Some(TurnResult)` to terminate.
    fn recover_or_fail(&mut self, err: &ApiError) -> Result<Option<TurnResult>> {
        let ApiError::Status { status, body, .. } = err else {
            return Ok(Some(TurnResult {
                status: TurnStatus::Error,
                summary: err.to_string(),
            }));
        };
        let lower = body.to_ascii_lowercase();

        if *status == 400 && (lower.contains("effort") || lower.contains("reasoning_effort")) {
            return Ok(Some(TurnResult {
                status: TurnStatus::Error,
                summary: err.to_string(),
            }));
        }

        if self.transcript.edited_pending
            && matches!(*status, 400 | 422)
            && self.transcript.revert_last_good(&self.root)?
        {
            let snippet: String = body.chars().take(1500).collect();
            self.transcript.items.push(transcript::user_text(&format!(
                "[harness] the API rejected your edited transcript (HTTP {status}); \
                 the last accepted transcript was restored. Error: {snippet}"
            )));
            self.journal("transcript_revert", json!({ "error": snippet }));
            self.save_transcript(true)?;
            self.save_meta()?;
            return Ok(None);
        }

        if *status == 400
            && ((lower.contains("tool_use") && lower.contains("tool_result"))
                || lower.contains("tool_call"))
            && self.repair_tool_pairs()? > 0
        {
            return Ok(None);
        }

        if matches!(*status, 400 | 422)
            && (lower.contains("image") || lower.contains("vision") || lower.contains("multimodal"))
            && self.transcript.strip_images() > 0
        {
            let snippet: String = body.chars().take(1000).collect();
            self.transcript.items.push(transcript::user_text(&format!(
                "[harness] the API rejected an attached image (HTTP {status}), so every image \
                 attached so far was removed from your transcript. Error: {snippet}"
            )));
            self.journal("image_strip", json!({ "error": snippet }));
            self.save_transcript(true)?;
            self.save_meta()?;
            return Ok(None);
        }

        if *status == 400
            && (lower.contains("thinking")
                || lower.contains("reasoning_content")
                || lower.contains("signature")
                || lower.contains("redacted"))
            && self.transcript.strip_thinking() > 0
        {
            let snippet: String = body.chars().take(1000).collect();
            self.transcript.items.push(transcript::user_text(&format!(
                "[harness] the API rejected earlier thinking blocks (HTTP 400), so they were \
                 removed from your transcript. Error: {snippet}"
            )));
            self.journal("thinking_strip", json!({ "error": snippet }));
            self.save_transcript(true)?;
            self.save_meta()?;
            return Ok(None);
        }

        if lower.contains("prompt is too long")
            || lower.contains("context length")
            || lower.contains("context window")
            || lower.contains("maximum context")
            || lower.contains("too many tokens")
            || lower.contains("exceeds the context")
        {
            return Ok(Some(TurnResult {
                status: TurnStatus::ContextFull,
                summary: format!(
                    "the context no longer fits the model's window (last request: {} tokens)",
                    fmt_commas(self.meta.last_context_tokens)
                ),
            }));
        }

        Ok(Some(TurnResult {
            status: TurnStatus::Error,
            summary: err.to_string(),
        }))
    }
}

fn load_or_create_prompt(root: &Path, code_mode: bool) -> Result<String> {
    let path = root.join("prompt.md");
    let raw = if path.exists() {
        fs::read_to_string(&path)?
    } else {
        fs::write(&path, DEFAULT_PROMPT)?;
        DEFAULT_PROMPT.to_string()
    };
    let mut rendered = raw
        .replace("{transcript_path}", &root.join("transcript.json").display().to_string())
        .replace("{image_part}", "an image block");
    if code_mode {
        rendered = rendered.replace(
            "Tool: bash.",
            "Tool: code (Python 3 script runner with preloaded file, search, shell, and transcript helpers; \
             batch multiple operations into one script and print only the concise result).",
        );
    }
    Ok(rendered)
}

fn build_wire_messages(items: &[Value], workdir: &Path, request_ends: &[usize]) -> Vec<Value> {
    let clean = transcript::sendable(items);
    let with_images = transcript::materialize_images(clean, workdir);
    transcript::mark_cache_points(with_images, request_ends)
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}
