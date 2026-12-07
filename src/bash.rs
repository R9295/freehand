use anyhow::Result;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

const MAX_READ_BYTES: u64 = 4_000_000;
const HALF_READ_BYTES: u64 = 2_000_000;

#[derive(Debug)]
pub struct BashOutcome {
    pub shown: String,
    pub exit_code: i32,
    pub killed: bool,
    pub duration_s: f64,
    pub raw_chars: usize,
    pub output_file: PathBuf,
}

#[derive(Debug)]
pub enum BashError {
    Cancelled,
    Io(anyhow::Error),
}

impl From<anyhow::Error> for BashError {
    fn from(err: anyhow::Error) -> Self {
        Self::Io(err)
    }
}

impl From<std::io::Error> for BashError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.into())
    }
}

pub fn tool_spec(user: &str) -> Value {
    json!({
        "name": "bash",
        "description": format!(
            "Run a bash command (bash -lc) as {user} in the workdir from config.json. Returns combined stdout+stderr \
             and the exit code; the process group is killed after timeout_s seconds (default from config.json). For a \
             job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG \
             later."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "timeout_s": { "type": "integer", "description": "seconds before the command is killed" },
                "description": {
                    "type": "string",
                    "description": "Required: a clear, concise description of what this command does, in active voice."
                }
            },
            "required": ["command", "description"],
            "additionalProperties": false
        },
        "eager_input_streaming": true
    })
}

pub fn validate_args(input: &Value, default_timeout_s: u64) -> Result<(String, u64), String> {
    let Some(obj) = input.as_object() else {
        return Err("bash: arguments must be a JSON object; nothing was run".to_string());
    };
    let Some(cmd) = obj.get("command").and_then(Value::as_str) else {
        return Err(format!(
            "bash: missing or invalid argument(s) command; nothing was run. Received: {}",
            truncate_chars(&input.to_string(), 500)
        ));
    };
    let timeout = match obj.get("timeout_s") {
        None | Some(Value::Null) => default_timeout_s,
        Some(v) => {
            let parsed = v
                .as_i64()
                .or_else(|| v.as_f64().map(|f| f as i64))
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i64>().ok()));
            match parsed {
                Some(t) if (1..=86_400).contains(&t) => t as u64,
                Some(t) => {
                    return Err(format!(
                        "bash: timeout_s must be between 1 and 86400 seconds, got {t}; the command was not run"
                    ));
                }
                None => {
                    return Err("bash: timeout_s must be a number of seconds; nothing was run".to_string());
                }
            }
        }
    };
    Ok((cmd.to_string(), timeout))
}

pub fn truncate_middle(text: &str, max_chars: usize, full_path: Option<&Path>) -> String {
    let total = text.chars().count();
    if max_chars == 0 || total <= max_chars {
        return text.to_string();
    }
    let head = max_chars / 2;
    let tail = max_chars - head;
    let removed = total - head - tail;
    let head_str: String = text.chars().take(head).collect();
    let tail_str: String = text.chars().skip(total - tail).collect();
    let where_str = full_path
        .map(|p| format!("; full output: {}", p.display()))
        .unwrap_or_default();
    format!("{head_str}\n…[{removed} chars truncated{where_str}]…\n{tail_str}")
}

fn truncate_chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

pub async fn run_bash(
    cmd: &str,
    timeout_s: u64,
    workdir: &Path,
    session_dir: &Path,
    outfile: &Path,
    max_chars: usize,
    cancel: &CancellationToken,
) -> std::result::Result<BashOutcome, BashError> {
    if cancel.is_cancelled() {
        return Err(BashError::Cancelled);
    }
    fs::create_dir_all(workdir)?;
    if let Some(parent) = outfile.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut f = File::create(outfile)?;
    let prefix = format!("$ {cmd}\n");
    f.write_all(prefix.as_bytes())?;
    f.flush()?;
    let stdout_file = f.try_clone()?;
    let stderr_file = f.try_clone()?;
    drop(f);

    let start = Instant::now();
    let mut child = Command::new("bash")
        .arg("-lc")
        .arg(cmd)
        .current_dir(workdir)
        .env("FREEHAND_SESSION", session_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .process_group(0)
        .spawn()?;

    let pid = child.id().map(|id| id as i32);
    let kill_group = || {
        if let Some(pgid) = pid {
            unsafe {
                libc::killpg(pgid, libc::SIGKILL);
            }
        }
    };

    let (exit_code, killed) = tokio::select! {
        status = child.wait() => {
            let st = status?;
            (st.code().unwrap_or(-1), false)
        }
        _ = tokio::time::sleep(Duration::from_secs(timeout_s)) => {
            kill_group();
            let st = child.wait().await?;
            (st.code().unwrap_or(-9), true)
        }
        _ = cancel.cancelled() => {
            kill_group();
            let _ = child.wait().await;
            return Err(BashError::Cancelled);
        }
    };

    let duration_s = start.elapsed().as_secs_f64();
    let raw = read_capped(outfile)?;
    let text_all = String::from_utf8_lossy(&raw);
    let body = text_all.strip_prefix(&prefix).unwrap_or(&text_all);
    let raw_chars = body.chars().count();
    let truncated = truncate_middle(body, max_chars, Some(outfile));
    let tail = if killed {
        format!("[killed after {timeout_s}s timeout]")
    } else {
        format!("[exit {exit_code}, {duration_s:.1}s]")
    };
    let shown = if truncated.trim().is_empty() {
        tail
    } else {
        format!("{}\n{tail}", truncated.trim_end_matches('\n'))
    };

    Ok(BashOutcome {
        shown,
        exit_code,
        killed,
        duration_s,
        raw_chars,
        output_file: outfile.to_path_buf(),
    })
}

pub(crate) fn read_capped(path: &Path) -> Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let size = f.metadata()?.len();
    if size <= MAX_READ_BYTES {
        let mut buf = Vec::with_capacity(size as usize);
        f.read_to_end(&mut buf)?;
        return Ok(buf);
    }
    let mut head = vec![0u8; HALF_READ_BYTES as usize];
    f.read_exact(&mut head)?;
    let omitted = size - MAX_READ_BYTES;
    let notice = format!("\n…[{omitted} bytes omitted here; full output: {}]…\n", path.display());
    f.seek(SeekFrom::Start(size - HALF_READ_BYTES))?;
    let mut tail = vec![0u8; HALF_READ_BYTES as usize];
    f.read_exact(&mut tail)?;
    let mut out = Vec::with_capacity(head.len() + notice.len() + tail.len());
    out.extend_from_slice(&head);
    out.extend_from_slice(notice.as_bytes());
    out.extend_from_slice(&tail);
    Ok(out)
}
