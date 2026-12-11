use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const ANTHROPIC_API_BASE: &str = "https://api.anthropic.com";
pub const ZAI_API_BASE: &str = "https://api.z.ai/api/paas/v4";
pub const ZAI_CODING_API_BASE: &str = "https://api.z.ai/api/coding/paas/v4";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Provider {
    #[default]
    Anthropic,
    Zai,
    ZaiCoding,
}

impl Provider {
    pub const ALL: &'static [Self] = &[Self::Anthropic, Self::Zai, Self::ZaiCoding];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Zai => "zai",
            Self::ZaiCoding => "zai-coding",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "anthropic" | "claude" => Some(Self::Anthropic),
            "zai" | "z.ai" | "z-ai" | "zhipu" | "glm" => Some(Self::Zai),
            "zai-coding" | "z.ai-coding" | "z-ai-coding" | "coding" => Some(Self::ZaiCoding),
            _ => None,
        }
    }

    pub fn default_api_base(self) -> &'static str {
        match self {
            Self::Anthropic => ANTHROPIC_API_BASE,
            Self::Zai => ZAI_API_BASE,
            Self::ZaiCoding => ZAI_CODING_API_BASE,
        }
    }

    pub fn default_api_key_env(self) -> &'static str {
        match self {
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::Zai | Self::ZaiCoding => "ZAI_API_KEY",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::Anthropic => "claude-sonnet-4-6",
            Self::Zai | Self::ZaiCoding => "glm-5.4",
        }
    }

    pub fn is_zai(self) -> bool {
        matches!(self, Self::Zai | Self::ZaiCoding)
    }

    pub fn infer_from_api_base(api_base: &str) -> Option<Self> {
        let low = api_base.to_ascii_lowercase();
        if low.contains("api.z.ai/api/anthropic") || low.contains("api.anthropic.com") {
            return Some(Self::Anthropic);
        }
        if low.contains("api.z.ai/api/coding/paas") || low.contains("bigmodel.cn/api/coding/paas") {
            return Some(Self::ZaiCoding);
        }
        if low.contains("api.z.ai/api/paas") || low.contains("bigmodel.cn/api/paas") {
            return Some(Self::Zai);
        }
        None
    }

    pub fn infer_from_model(model: &str) -> Option<Self> {
        let slug = model_slug(model);
        if slug.starts_with("glm-") {
            Some(Self::Zai)
        } else if slug.starts_with("claude-") {
            Some(Self::Anthropic)
        } else {
            None
        }
    }
}

impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Provider {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            format!("unknown provider {s:?} (expected: anthropic, zai, or zai-coding)")
        })
    }
}

pub const DEFAULT_PROMPT: &str = "\
You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, \
executes the tools you call, and appends their results. Nothing else is decided for you. How you approach the \
task, how you use your context, and so on are all yours to manage. We do not restrict how you complete the task; \
your goal is to complete it as efficiently and accurately as possible, giving it your best effort.

Tool: bash.

Your editable context is stored in {transcript_path}. The framework writes it after every turn. You can edit it \
to remove, shorten or reorganize anything; if the file changes, your version is what gets sent next. Good context \
management should reduce overhead and remove irrelevant information from the context so you can stay more focused \
and do better work. To view an image, add it as {image_part} to {transcript_path}; you will see it on the next \
turn.

After each turn the framework appends one line with the turn number, the current context size, tokens and cost so \
far, and elapsed time. When the task is done, reply without calling a tool: that reply ends the task, so say what \
was produced and where.
";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pricing {
    pub input: f64,
    pub cached_input: f64,
    #[serde(default)]
    pub cache_write: Option<f64>,
    pub output: f64,
}

impl Pricing {
    fn per_million(inp: f64, cached: f64, write: Option<f64>, out: f64) -> Self {
        Self {
            input: inp / 1e6,
            cached_input: cached / 1e6,
            cache_write: write.map(|w| w / 1e6),
            output: out / 1e6,
        }
    }

    pub fn builtin(model: &str) -> Option<Self> {
        let slug = model_slug(model);
        let p = match slug.as_str() {
            // Anthropic Claude
            "claude-opus-5-5" => Self::per_million(4.0, 0.20, Some(5.0), 20.0),
            "claude-opus-5" | "claude-opus-4-8" | "claude-opus-4-7" | "claude-opus-4-6" | "claude-opus-4-5" => {
                Self::per_million(5.0, 0.50, Some(6.25), 25.0)
            }
            "claude-sonnet-5-5" | "claude-sonnet-5" => Self::per_million(2.0, 0.20, Some(2.50), 10.0),
            "claude-sonnet-4-6" | "claude-sonnet-4-5" => Self::per_million(3.0, 0.30, Some(3.75), 15.0),
            "claude-haiku-5-5" => Self::per_million(0.10, 0.01, Some(0.125), 0.50),
            "claude-haiku-4-5" => Self::per_million(1.0, 0.10, Some(1.25), 5.0),
            // Z.AI GLM
            "glm-5.4" | "glm-5.3" | "glm-5.2" | "glm-5.1" => Self::per_million(1.40, 0.26, None, 4.40),
            "glm-5.3-flash" => Self::per_million(0.15, 0.03, None, 0.50),
            "glm-5.3-flashx" => Self::per_million(0.37, 0.075, None, 1.25),
            "glm-5-turbo" => Self::per_million(1.20, 0.24, None, 4.00),
            "glm-5" => Self::per_million(1.00, 0.20, None, 3.20),
            "glm-4.7" | "glm-4.6" | "glm-4.5" => Self::per_million(0.60, 0.11, None, 2.20),
            "glm-4.7-flashx" => Self::per_million(0.07, 0.01, None, 0.40),
            "glm-4.7-flash" | "glm-4.5-flash" | "glm-4.6v-flash" => Self::per_million(0.0, 0.0, None, 0.0),
            "glm-4.5-air" => Self::per_million(0.20, 0.03, None, 1.10),
            "glm-4.5v" => Self::per_million(0.60, 0.11, None, 1.80),
            _ => return None,
        };
        Some(p)
    }
}

/// Strip gateway/provider prefixes (e.g. `gw-claude-sonnet-4-6` -> `claude-sonnet-4-6`,
/// `zai/glm-5.4` -> `glm-5.4`).
pub fn model_slug(model: &str) -> String {
    let base = model.split('@').next().unwrap_or(model);
    let tail = base.rsplit('/').next().unwrap_or(base);
    let low = tail.to_ascii_lowercase();
    if let Some(i) = low.find("claude-") {
        low[i..].to_string()
    } else if let Some(i) = low.find("glm-") {
        low[i..].to_string()
    } else {
        low
    }
}

/// Strip gateway/provider prefixes for Claude models.
pub fn claude_slug(model: &str) -> String {
    model_slug(model)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub provider: Provider,
    pub model: String,
    pub api_base: String,
    pub api_key_env: String,
    pub max_output_tokens: Option<u32>,
    pub reasoning_effort: String,
    pub reasoning_summary: bool,
    pub parallel_tool_calls: bool,
    pub keep_reasoning_items: bool,
    pub workdir: PathBuf,
    pub code_mode: bool,
    pub code_python: String,
    pub bash_timeout_s: u64,
    pub tool_output_max_chars: usize,
    pub status_line: bool,
    pub max_turns: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub pricing_per_token: Option<Pricing>,
    pub context_window: Option<u64>,
    pub request_max_retries: u32,
    pub stream_idle_timeout_ms: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            provider: Provider::Anthropic,
            model: Provider::Anthropic.default_model().to_string(),
            api_base: Provider::Anthropic.default_api_base().to_string(),
            api_key_env: Provider::Anthropic.default_api_key_env().to_string(),
            max_output_tokens: None,
            reasoning_effort: "high".to_string(),
            reasoning_summary: false,
            parallel_tool_calls: true,
            keep_reasoning_items: true,
            workdir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            code_mode: true,
            code_python: "python3".to_string(),
            bash_timeout_s: 120,
            tool_output_max_chars: 40_000,
            status_line: true,
            max_turns: Some(1000),
            max_cost_usd: None,
            pricing_per_token: None,
            context_window: None,
            request_max_retries: 4,
            stream_idle_timeout_ms: 300_000,
        }
    }
}

impl Config {
    pub fn load_or_create(session_dir: &Path) -> Result<Self> {
        let path = session_dir.join("config.json");
        if path.exists() {
            let raw = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            let cfg: Self = serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
            Ok(cfg)
        } else {
            let cfg = Self::default();
            write_json_atomic(&path, &cfg)?;
            Ok(cfg)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Meta {
    pub turn: u64,
    pub t0: f64,
    pub elapsed_s: f64,
    pub status: String,
    pub finish_summary: Option<String>,
    pub model_calls: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    pub last_context_tokens: u64,
    pub tool_calls: u64,
    pub bash_calls: u64,
    pub code_calls: u64,
    pub transcript_edits: u64,
    pub transcript_sha: String,
    pub transcript_edit_pending: bool,
    pub version: String,
}

impl Default for Meta {
    fn default() -> Self {
        Self {
            turn: 0,
            t0: now_secs(),
            elapsed_s: 0.0,
            status: "running".to_string(),
            finish_summary: None,
            model_calls: 0,
            input_tokens: 0,
            cached_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 0,
            cost_usd: 0.0,
            cost_known: true,
            last_context_tokens: 0,
            tool_calls: 0,
            bash_calls: 0,
            code_calls: 0,
            transcript_edits: 0,
            transcript_sha: String::new(),
            transcript_edit_pending: false,
            version: VERSION.to_string(),
        }
    }
}

pub fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn write_json_atomic(path: &Path, value: &impl Serialize) -> Result<Vec<u8>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut raw = serde_json::to_vec_pretty(value)?;
    raw.push(b'\n');
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension().and_then(|s| s.to_str()).unwrap_or("json")
    ));
    fs::write(&tmp, &raw)?;
    fs::rename(&tmp, path)?;
    Ok(raw)
}

/// Advisory per-session lock so two processes cannot corrupt the same session directory.
pub struct SessionLock {
    file: File,
}

impl SessionLock {
    pub fn acquire(state_dir: &Path) -> Result<Self> {
        fs::create_dir_all(state_dir)?;
        let path = state_dir.join("session.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            anyhow::bail!("session is already running in another process ({})", path.display());
        }
        Ok(Self { file })
    }
}

impl Drop for SessionLock {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}
