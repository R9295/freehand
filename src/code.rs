use crate::bash::{self, BashError, BashOutcome};
use anyhow::Result;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

/// Preloaded into every `code` tool execution so scripts can chain file, search, shell, and
/// transcript operations without boilerplate imports.
const PRELUDE: &str = r#"import json, os, re, subprocess
from pathlib import Path

_SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv"}

class CmdResult:
    def __init__(self, out: str, code: int):
        self.out = out
        self.code = code
    def __repr__(self) -> str:
        return f"CmdResult(code={self.code}, len={len(self.out)})"

def read(path, start=1, end=None):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    lo = max(0, int(start) - 1)
    hi = None if end is None else int(end)
    return "".join(lines[lo:hi])

def write(path, content):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(content), encoding="utf-8")
    return len(str(content))

def edit(path, old, new, count=1):
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    found = text.count(old)
    if found == 0:
        raise ValueError(f"edit({path!r}): target text not found")
    if count == 1 and found > 1:
        raise ValueError(f"edit({path!r}): target matched {found} times; pass more context or count=0 for all")
    updated = text.replace(old, new) if count == 0 else text.replace(old, new, count)
    p.write_text(updated, encoding="utf-8")
    return found if count == 0 else min(found, count)

def glob(pattern):
    out = []
    for p in Path(".").glob(pattern):
        if any(part in _SKIP_DIRS for part in p.parts):
            continue
        out.append(p.as_posix())
    return sorted(out)

def grep(pattern, path=".", max_matches=100):
    rx = re.compile(pattern)
    root = Path(path)
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.is_file() and not any(part in _SKIP_DIRS for part in p.parts)
    )
    hits = []
    for f in files:
        try:
            data = f.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:4096]:
            continue
        for i, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            if rx.search(line):
                hits.append(f"{f.as_posix()}:{i}:{line}")
                if len(hits) >= max_matches:
                    return hits
    return hits

def sh(cmd, timeout=None, check=False):
    p = subprocess.run(
        ["bash", "-lc", str(cmd)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        timeout=timeout,
    )
    out = p.stdout.decode("utf-8", errors="replace")
    if check and p.returncode != 0:
        raise RuntimeError(f"sh failed (exit {p.returncode}): {out[:1000]}")
    return CmdResult(out, p.returncode)

def transcript():
    p = Path(os.environ["FREEHAND_SESSION"]) / "transcript.json"
    return json.loads(p.read_text(encoding="utf-8"))["items"]

def save_transcript(items):
    p = Path(os.environ["FREEHAND_SESSION"]) / "transcript.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"items": list(items)}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return len(items)
"#;

pub fn tool_spec() -> Value {
    json!({
        "name": "code",
        "description": "Run a Python 3 script in workdir (process group killed after timeout_s). Chain multiple \
            reads, edits, searches, and shell commands in one turn and print only the concise result. Preloaded \
            helpers: read(path, start=1, end=None), write(path, content), edit(path, old, new, count=1), \
            glob(pattern), grep(pattern, path='.', max_matches=100), sh(cmd, timeout=None, check=False) -> \
            CmdResult(.out, .code), transcript(), save_transcript(items); plus os, re, json, Path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": { "type": "string", "description": "Python 3 script to execute" },
                "timeout_s": { "type": "integer", "description": "seconds before the script is killed" }
            },
            "required": ["code"],
            "additionalProperties": false
        },
        "eager_input_streaming": true
    })
}

pub fn validate_args(input: &Value, default_timeout_s: u64) -> Result<(String, u64), String> {
    let Some(obj) = input.as_object() else {
        return Err("code: arguments must be a JSON object; nothing was run".to_string());
    };
    let Some(src) = obj.get("code").and_then(Value::as_str) else {
        return Err("code: missing or invalid argument 'code'; nothing was run".to_string());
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
                        "code: timeout_s must be between 1 and 86400 seconds, got {t}; nothing was run"
                    ));
                }
                None => {
                    return Err("code: timeout_s must be a number of seconds; nothing was run".to_string());
                }
            }
        }
    };
    Ok((src.to_string(), timeout))
}

pub fn preview_line(src: &str) -> String {
    let mut non_empty = src.lines().map(str::trim).filter(|l| !l.is_empty());
    let first = non_empty.next().unwrap_or("");
    let more = non_empty.count();
    let short: String = first.chars().take(72).collect();
    if more > 0 {
        format!("{short} (+{more} lines)")
    } else {
        short
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn run_code(
    python_bin: &str,
    src: &str,
    timeout_s: u64,
    workdir: &Path,
    session_dir: &Path,
    script_file: &Path,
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

    let prelude_path = session_dir.join(".state/code_prelude.py");
    if let Some(parent) = prelude_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&prelude_path, PRELUDE)?;
    fs::write(script_file, src)?;

    let runner = format!(
        "import runpy, sys\n\
         _ns = runpy.run_path({:?})\n\
         _src = open({:?}, encoding='utf-8').read()\n\
         exec(compile(_src, {:?}, 'exec'), _ns)\n",
        prelude_path.display().to_string(),
        script_file.display().to_string(),
        script_file.display().to_string(),
    );

    let mut f = File::create(outfile)?;
    f.flush()?;
    let stdout_file = f.try_clone()?;
    let stderr_file = f.try_clone()?;
    drop(f);

    let start = Instant::now();
    let mut child = Command::new(python_bin)
        .arg("-u")
        .arg("-c")
        .arg(&runner)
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
    let raw = bash::read_capped(outfile)?;
    let text = String::from_utf8_lossy(&raw);
    let raw_chars = text.chars().count();
    let truncated = bash::truncate_middle(&text, max_chars, Some(outfile));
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
