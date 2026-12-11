use freehand_rs::agent::{Agent, TurnStatus};
use freehand_rs::bash::{self, truncate_middle};
use freehand_rs::code;
use freehand_rs::config::{Pricing, Provider, ZAI_API_BASE, ZAI_CODING_API_BASE};
use freehand_rs::transcript::{self, Transcript};
use freehand_rs::zai::ZaiClient;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

struct FakeResponse {
    status: u16,
    content_type: &'static str,
    body: String,
}

impl FakeResponse {
    fn sse(events: &[(&str, Value)]) -> Self {
        let mut body = String::new();
        for (ev, data) in events {
            body.push_str(&format!("event: {ev}\ndata: {data}\n\n"));
        }
        Self {
            status: 200,
            content_type: "text/event-stream",
            body,
        }
    }

    fn sse_data(chunks: &[Value]) -> Self {
        let mut body = String::new();
        for data in chunks {
            body.push_str(&format!("data: {data}\n\n"));
        }
        body.push_str("data: [DONE]\n\n");
        Self {
            status: 200,
            content_type: "text/event-stream",
            body,
        }
    }

    fn json_ok(body: Value) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body: body.to_string(),
        }
    }

    fn json_err(status: u16, body: Value) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: body.to_string(),
        }
    }
}

struct FakeServer {
    base_url: String,
    seen: Arc<Mutex<Vec<Value>>>,
    seen_targets: Arc<Mutex<Vec<String>>>,
    seen_headers: Arc<Mutex<Vec<String>>>,
    _task: tokio::task::JoinHandle<()>,
}

impl FakeServer {
    async fn start(responses: Vec<FakeResponse>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let queue = Arc::new(Mutex::new(VecDeque::from(responses)));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_targets = Arc::new(Mutex::new(Vec::new()));
        let seen_headers = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = Arc::clone(&seen);
        let targets_bg = Arc::clone(&seen_targets);
        let headers_bg = Arc::clone(&seen_headers);

        let task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let queue = Arc::clone(&queue);
                let seen_bg = Arc::clone(&seen_bg);
                let targets_bg = Arc::clone(&targets_bg);
                let headers_bg = Arc::clone(&headers_bg);
                tokio::spawn(async move {
                    let (target, head, body) = read_http_request(&mut sock).await;
                    targets_bg.lock().unwrap().push(target);
                    headers_bg.lock().unwrap().push(head);
                    if let Ok(parsed) = serde_json::from_slice::<Value>(&body) {
                        seen_bg.lock().unwrap().push(parsed);
                    }
                    let resp = queue.lock().unwrap().pop_front().unwrap_or_else(|| {
                        FakeResponse::json_err(500, json!({ "error": { "message": "no scripted response" } }))
                    });
                    let header = format!(
                        "HTTP/1.1 {} OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        resp.status,
                        resp.content_type,
                        resp.body.len()
                    );
                    let _ = sock.write_all(header.as_bytes()).await;
                    let _ = sock.write_all(resp.body.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            seen,
            seen_targets,
            seen_headers,
            _task: task,
        }
    }

    fn requests(&self) -> Vec<Value> {
        self.seen.lock().unwrap().clone()
    }

    fn targets(&self) -> Vec<String> {
        self.seen_targets.lock().unwrap().clone()
    }

    fn headers(&self) -> Vec<String> {
        self.seen_headers.lock().unwrap().clone()
    }
}

async fn read_http_request(sock: &mut tokio::net::TcpStream) -> (String, String, Vec<u8>) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    let mut content_len = 0usize;
    let mut target = String::new();
    let mut raw_head = String::new();

    while let Ok(n) = sock.read(&mut tmp).await {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let head = String::from_utf8_lossy(&buf[..pos]).to_string();
                for (i, line) in head.lines().enumerate() {
                    if i == 0 {
                        target = line.to_string();
                    } else if let Some((k, v)) = line.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                raw_head = head;
            }
        }
        if let Some(end) = header_end {
            if buf.len() >= end + content_len {
                return (target, raw_head, buf[end..end + content_len].to_vec());
            }
        }
    }
    (target, raw_head, Vec::new())
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("freehand-rs-{label}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sse_tool_use(call_id: &str, cmd: &str, desc: &str) -> FakeResponse {
    let input_json = json!({ "command": cmd, "description": desc }).to_string();
    let mid = input_json.len() / 2;
    let (p1, p2) = input_json.split_at(mid);
    FakeResponse::sse(&[
        (
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "model": "claude-sonnet-4-6",
                    "usage": {
                        "input_tokens": 1000,
                        "cache_read_input_tokens": 200,
                        "cache_creation_input_tokens": 100,
                        "output_tokens": 1
                    }
                }
            }),
        ),
        (
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "thinking", "thinking": "", "signature": "" }
            }),
        ),
        (
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "thinking_delta", "thinking": "Checking." }
            }),
        ),
        (
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "signature_delta", "signature": "sig-123" }
            }),
        ),
        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
        (
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": 1,
                "content_block": { "type": "tool_use", "id": call_id, "name": "bash", "input": {} }
            }),
        ),
        (
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "input_json_delta", "partial_json": p1 }
            }),
        ),
        (
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "input_json_delta", "partial_json": p2 }
            }),
        ),
        ("content_block_stop", json!({ "type": "content_block_stop", "index": 1 })),
        (
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "tool_use" },
                "usage": { "output_tokens": 45 }
            }),
        ),
        ("message_stop", json!({ "type": "message_stop" })),
    ])
}

fn sse_text_reply(text: &str) -> FakeResponse {
    FakeResponse::sse(&[
        (
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "model": "claude-sonnet-4-6",
                    "usage": {
                        "input_tokens": 500,
                        "cache_read_input_tokens": 1000,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 1
                    }
                }
            }),
        ),
        (
            "content_block_start",
            json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
        ),
        (
            "content_block_delta",
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } }),
        ),
        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
        (
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "end_turn" },
                "usage": { "output_tokens": 20 }
            }),
        ),
        ("message_stop", json!({ "type": "message_stop" })),
    ])
}

fn test_agent(session: PathBuf, workdir: PathBuf, api_base: &str) -> Agent {
    let (mut agent, _) = Agent::open(session).unwrap();
    agent.cfg.api_base = api_base.to_string();
    agent.cfg.workdir = workdir;
    agent.refresh_client();
    agent.stream_to_stdout = false;
    agent.log_to_stderr = false;
    agent.api_key_override = Some("test-key".to_string());
    agent
}

#[tokio::test]
async fn multi_turn_bash_loop_and_accounting() {
    let server = FakeServer::start(vec![
        sse_tool_use("toolu_1", "echo hello-from-rust", "Print greeting"),
        sse_text_reply("All done: hello-from-rust"),
    ])
    .await;

    let session = temp_dir("loop");
    let workdir = temp_dir("loop-wd");
    let mut agent = test_agent(session.clone(), workdir.clone(), &server.base_url);
    let cancel = CancellationToken::new();

    let res = agent
        .run_headless(Some("Run echo".to_string()), false, &cancel)
        .await
        .unwrap();

    assert_eq!(res.status, TurnStatus::Done);
    assert_eq!(res.summary, "All done: hello-from-rust");
    assert_eq!(agent.meta.turn, 2);
    assert_eq!(agent.meta.bash_calls, 1);
    assert!(agent.meta.cost_usd > 0.0);
    assert!(session.join("log/outputs/t001_c1.txt").is_file());
    assert!(session.join("log/result.md").is_file());

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    // Second request must carry the tool_result with bash stdout and a prompt cache breakpoint.
    let msgs2 = reqs[1]["messages"].as_array().unwrap();
    let body_str = serde_json::to_string(msgs2).unwrap();
    assert!(body_str.contains("hello-from-rust"));
    assert!(body_str.contains("sig-123"));
    assert!(body_str.contains("cache_control"));

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn mid_turn_transcript_edit_preserves_tail() {
    let edit_cmd = concat!(
        r#"python3 -c 'import json, os; "#,
        r#"p = os.environ["FREEHAND_SESSION"] + "/transcript.json"; "#,
        r#"json.dump({"items": [{"role": "user", "content": [{"type": "text", "text": "COMPACTED_HISTORY"}]}]}, "#,
        r#"open(p, "w"))'"#
    );
    let server = FakeServer::start(vec![
        sse_tool_use("toolu_edit", edit_cmd, "Compact transcript"),
        sse_text_reply("Compacted cleanly."),
    ])
    .await;

    let session = temp_dir("edit");
    let workdir = temp_dir("edit-wd");
    let mut agent = test_agent(session.clone(), workdir.clone(), &server.base_url);
    let cancel = CancellationToken::new();

    let res = agent
        .run_headless(Some("Original verbose task".to_string()), false, &cancel)
        .await
        .unwrap();

    assert_eq!(res.status, TurnStatus::Done);
    assert_eq!(agent.meta.transcript_edits, 1);

    let reqs = server.requests();
    let msgs2 = serde_json::to_string(&reqs[1]["messages"]).unwrap();
    assert!(msgs2.contains("COMPACTED_HISTORY"));
    assert!(!msgs2.contains("Original verbose task"));
    assert!(msgs2.contains("toolu_edit"));
    assert!(msgs2.contains("loaded your edited transcript.json"));

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn rejected_transcript_edit_reverts_to_last_good() {
    let bad_edit_cmd = concat!(
        r#"python3 -c 'import json, os; "#,
        r#"p = os.environ["FREEHAND_SESSION"] + "/transcript.json"; "#,
        r#"json.dump({"items": [{"role": "bogus", "content": "broken"}]}, open(p, "w"))'"#
    );
    let server = FakeServer::start(vec![
        sse_tool_use("toolu_bad", bad_edit_cmd, "Write broken transcript"),
        FakeResponse::json_err(
            400,
            json!({ "error": { "type": "invalid_request_error", "message": "messages.0.role: invalid role bogus" } }),
        ),
        sse_text_reply("Recovered after revert."),
    ])
    .await;

    let session = temp_dir("revert");
    let workdir = temp_dir("revert-wd");
    let mut agent = test_agent(session.clone(), workdir.clone(), &server.base_url);
    let cancel = CancellationToken::new();

    let res = agent
        .run_headless(Some("Initial task".to_string()), false, &cancel)
        .await
        .unwrap();

    assert_eq!(res.status, TurnStatus::Done);
    assert_eq!(res.summary, "Recovered after revert.");

    let reqs = server.requests();
    assert_eq!(reqs.len(), 3);
    let msgs3 = serde_json::to_string(&reqs[2]["messages"]).unwrap();
    assert!(msgs3.contains("Initial task"));
    assert!(msgs3.contains("the last accepted transcript was restored"));

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn retries_transient_529_and_interrupted_stream() {
    let truncated = FakeResponse::sse(&[
        (
            "message_start",
            json!({ "type": "message_start", "message": { "model": "claude-sonnet-4-6", "usage": {} } }),
        ),
        (
            "content_block_start",
            json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
        ),
    ]);
    let server = FakeServer::start(vec![
        FakeResponse::json_err(
            529,
            json!({ "error": { "type": "overloaded_error", "message": "overloaded" } }),
        ),
        truncated,
        sse_text_reply("Succeeded on third try"),
    ])
    .await;

    let session = temp_dir("retry");
    let workdir = temp_dir("retry-wd");
    let mut agent = test_agent(session.clone(), workdir.clone(), &server.base_url);
    let cancel = CancellationToken::new();

    let res = agent
        .run_headless(Some("Try again".to_string()), false, &cancel)
        .await
        .unwrap();

    assert_eq!(res.status, TurnStatus::Done);
    assert_eq!(res.summary, "Succeeded on third try");
    assert_eq!(server.requests().len(), 3);

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn bash_timeout_and_cancellation_kill_process_group() {
    let session = temp_dir("bash");
    let workdir = temp_dir("bash-wd");
    let outfile = session.join("out.txt");
    let cancel = CancellationToken::new();

    let out = bash::run_bash("sleep 20", 1, &workdir, &session, &outfile, 40_000, &cancel)
        .await
        .unwrap();
    assert!(out.killed);
    assert!(out.shown.contains("[killed after 1s timeout]"));

    let cancel2 = CancellationToken::new();
    let c2 = cancel2.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        c2.cancel();
    });
    let err = bash::run_bash("sleep 20", 30, &workdir, &session, &outfile, 40_000, &cancel2)
        .await
        .unwrap_err();
    assert!(matches!(err, bash::BashError::Cancelled));

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[test]
fn transcript_wire_hygiene_images_and_pairing() {
    let wd = temp_dir("hygiene");
    // Minimal valid PNG header bytes.
    let png_path = wd.join("ok.png");
    fs::write(&png_path, b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").unwrap();
    let bad_path = wd.join("fake.png");
    fs::write(&bad_path, b"<html>not a png</html>").unwrap();

    let items = vec![
        json!({
            "role": "assistant",
            "content": [
                { "type": "thinking", "thinking": "unsigned" },
                { "type": "thinking", "thinking": "signed", "signature": "abc" },
                { "type": "text", "text": "" },
                { "type": "tool_use", "id": "u1", "name": "bash", "input": { "command": "ls" } }
            ]
        }),
        json!({
            "role": "user",
            "content": [
                { "type": "image", "path": "ok.png" },
                { "type": "image", "path": "fake.png" }
            ]
        }),
    ];

    let mut tr = Transcript::new();
    tr.items = items;
    assert_eq!(tr.open_calls(), vec!["u1".to_string()]);
    assert_eq!(tr.pair_calls("interrupted"), 1);
    assert!(tr.open_calls().is_empty());

    let wire = transcript::materialize_images(transcript::sendable(&tr.items), &wd);
    let a0 = wire[0]["content"].as_array().unwrap();
    assert_eq!(a0.len(), 2); // signed thinking + tool_use only
    assert_eq!(a0[0]["signature"], "abc");

    let u2 = wire[2]["content"].as_array().unwrap();
    assert_eq!(u2[0]["type"], "image");
    assert_eq!(u2[0]["source"]["media_type"], "image/png");
    assert_eq!(u2[1]["type"], "text");
    assert!(u2[1]["text"].as_str().unwrap().contains("image not sent"));

    // Multi-byte UTF-8 truncation must never panic.
    let utf8 = "αβγδεζηθικλμνξοπρστυφχψω";
    let cut = truncate_middle(utf8, 6, None);
    assert!(cut.starts_with("αβγ"));
    assert!(cut.ends_with("χψω"));

    let _ = fs::remove_dir_all(wd);
}

#[tokio::test]
async fn interactive_stdin_repl_smoke_test() {
    let server = FakeServer::start(vec![sse_text_reply("Hello from REPL!")]).await;
    let session = temp_dir("repl");
    let workdir = temp_dir("repl-wd");

    let bin = env!("CARGO_BIN_EXE_freehand-rs");
    let mut child = tokio::process::Command::new(bin)
        .arg("--session")
        .arg(&session)
        .arg("--workdir")
        .arg(&workdir)
        .arg("--api-base")
        .arg(&server.base_url)
        .env("ANTHROPIC_API_KEY", "test-key")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"Say hi\n/status\n/quit\n").await.unwrap();
    drop(stdin);

    let output = child.wait_with_output().await.unwrap();
    assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("Hello from REPL!"), "stdout was: {stdout}");
    assert!(stderr.contains("[harness] turn 1"), "stderr was: {stderr}");

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

// --- Ctrl-C handling at the REPL prompt (needs a real terminal, hence a pty) ---

/// Opens a pty pair and returns the master side plus the slave device path.
fn open_pty() -> (std::fs::File, PathBuf) {
    use std::ffi::CStr;
    use std::os::unix::io::FromRawFd;
    unsafe {
        let master = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
        assert!(master >= 0, "posix_openpt: {}", std::io::Error::last_os_error());
        assert_eq!(libc::grantpt(master), 0, "grantpt: {}", std::io::Error::last_os_error());
        assert_eq!(libc::unlockpt(master), 0, "unlockpt: {}", std::io::Error::last_os_error());
        let name = libc::ptsname(master);
        assert!(!name.is_null(), "ptsname: {}", std::io::Error::last_os_error());
        let name = CStr::from_ptr(name).to_string_lossy().into_owned();
        (std::fs::File::from_raw_fd(master), PathBuf::from(name))
    }
}

/// Spawns a thread that copies everything the child writes to the pty into a shared
/// string, and returns that string plus a handle for writing to the child's terminal.
fn pty_reader(master: std::fs::File) -> (Arc<Mutex<String>>, std::fs::File) {
    let out = Arc::new(Mutex::new(String::new()));
    let sink = Arc::clone(&out);
    let writer = master.try_clone().unwrap();
    std::thread::spawn(move || {
        use std::io::Read;
        let mut master = master;
        let mut buf = [0u8; 4096];
        loop {
            match master.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => sink.lock().unwrap().push_str(&String::from_utf8_lossy(&buf[..n])),
            }
        }
    });
    (out, writer)
}

/// Blocks until the captured pty output satisfies `pred`, returning a snapshot of it.
/// The pty turns every newline into CRLF, so carriage returns are stripped first.
async fn wait_for_pty(out: &Arc<Mutex<String>>, pred: impl Fn(&str) -> bool, what: &str) -> String {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let snap = out.lock().unwrap().replace('\r', "");
        if pred(&snap) {
            return snap;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}; pty output was:\n{snap}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Builds a command that runs on the pty slave. With `controlling`, the child gets its
/// own session with the pty as controlling terminal, so a Ctrl-C written to the master
/// is turned into SIGINT by the line discipline while the terminal is in cooked mode.
fn pty_command(bin: &str, slave: &Path, controlling: bool) -> tokio::process::Command {
    use std::os::unix::process::CommandExt;
    let stdin = std::fs::File::open(slave).unwrap();
    let stdout = std::fs::OpenOptions::new().read(true).write(true).open(slave).unwrap();
    let stderr = stdout.try_clone().unwrap();
    let mut cmd = tokio::process::Command::new(bin);
    cmd.stdin(std::process::Stdio::from(stdin))
        .stdout(std::process::Stdio::from(stdout))
        .stderr(std::process::Stdio::from(stderr));
    if controlling {
        unsafe {
            cmd.as_std_mut().pre_exec(|| {
                libc::setsid();
                libc::ioctl(libc::STDIN_FILENO, libc::TIOCSCTTY as libc::c_ulong, 0);
                Ok(())
            });
        }
    }
    cmd
}

#[tokio::test]
async fn repl_tty_ctrl_c_clears_text_and_double_ctrl_c_exits() {
    use std::io::Write;
    let server = FakeServer::start(vec![]).await;
    let session = temp_dir("repl-ctrlc");
    let workdir = temp_dir("repl-ctrlc-wd");
    let (master, slave) = open_pty();
    let (out, mut writer) = pty_reader(master);

    let bin = env!("CARGO_BIN_EXE_freehand-rs");
    let mut child = {
        let mut cmd = pty_command(bin, &slave, false);
        cmd.arg("--session")
            .arg(&session)
            .arg("--workdir")
            .arg(&workdir)
            .arg("--api-base")
            .arg(&server.base_url)
            .env("ANTHROPIC_API_KEY", "test-key");
        cmd.spawn().unwrap()
    };

    // The prompt is printed only once raw mode is active, so everything echoed after
    // this point is the REPL's own echo rather than the terminal's.
    wait_for_pty(&out, |s| s.ends_with("\n> "), "first prompt").await;

    // Typing is echoed, and Ctrl-C with text on the line clears it instead of quitting.
    writer.write_all(b"hello").unwrap();
    wait_for_pty(&out, |s| s.ends_with("> hello"), "echoed text").await;
    writer.write_all(&[0x03]).unwrap();
    let snap = wait_for_pty(&out, |s| s.contains("^C"), "Ctrl-C reset").await;
    assert!(snap.ends_with("^C\n> "), "expected a fresh prompt after ^C; pty output was:\n{snap}");
    assert!(child.try_wait().unwrap().is_none(), "Ctrl-C with text on the line must not exit");

    // Enter on the cleared line submits nothing.
    writer.write_all(b"\n").unwrap();
    let snap = wait_for_pty(&out, |s| s.matches("\n> ").count() >= 3, "prompt after empty line").await;
    assert!(snap.ends_with("\n\n> "), "pty output was:\n{snap}");

    // The first Ctrl-C on an empty line only hints; the second one exits cleanly.
    writer.write_all(&[0x03]).unwrap();
    let snap = wait_for_pty(&out, |s| s.contains("(press Ctrl-C again to exit)"), "quit hint").await;
    assert!(snap.ends_with("^C\n(press Ctrl-C again to exit)\n> "), "pty output was:\n{snap}");
    assert!(child.try_wait().unwrap().is_none(), "a single Ctrl-C on an empty line must not exit");
    writer.write_all(&[0x03]).unwrap();
    let output = tokio::time::timeout(Duration::from_secs(20), child.wait_with_output())
        .await
        .expect("second Ctrl-C should exit the REPL")
        .unwrap();
    assert!(output.status.success(), "exit status: {:?}", output.status);
    let snap = wait_for_pty(&out, |s| s.ends_with("^C\n"), "final ^C").await;
    assert_eq!(snap.matches("^C").count(), 3, "pty output was:\n{snap}");

    assert!(server.requests().is_empty(), "no turn should have been submitted");

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn repl_tty_ctrl_c_during_turn_still_interrupts() {
    use std::io::Write;
    // A server that reads the request and then never answers keeps the turn running.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let (got_request, request_seen) = tokio::sync::oneshot::channel();
    let holder = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 65536];
        let mut used = 0;
        while used < buf.len() {
            let n = sock.read(&mut buf[used..]).await.unwrap();
            if n == 0 {
                break;
            }
            used += n;
            if buf[..used].windows(4).any(|w| w == b"\r\n\r\n") {
                let _ = got_request.send(());
                break;
            }
        }
        // Hold the connection open without responding until the client goes away.
        while sock.read(&mut buf).await.unwrap_or(0) > 0 {}
    });

    let session = temp_dir("repl-ctrlc-turn");
    let workdir = temp_dir("repl-ctrlc-turn-wd");
    let (master, slave) = open_pty();
    let (out, mut writer) = pty_reader(master);
    let bin = env!("CARGO_BIN_EXE_freehand-rs");
    let mut child = {
        let mut cmd = pty_command(bin, &slave, true);
        cmd.arg("--session")
            .arg(&session)
            .arg("--workdir")
            .arg(&workdir)
            .arg("--api-base")
            .arg(&base_url)
            .env("ANTHROPIC_API_KEY", "test-key");
        cmd.spawn().unwrap()
    };
    wait_for_pty(&out, |s| s.ends_with("\n> "), "first prompt").await;

    // Submit a message and wait until the request is in flight (no response coming).
    writer.write_all(b"take a while\n").unwrap();
    tokio::time::timeout(Duration::from_secs(20), request_seen)
        .await
        .expect("agent never sent the request")
        .unwrap();

    // The terminal is back in cooked mode during a turn, so Ctrl-C arrives as SIGINT
    // and interrupts the turn instead of being treated as prompt input.
    writer.write_all(&[0x03]).unwrap();
    wait_for_pty(&out, |s| s.contains("[interrupting turn...]"), "interrupt notice").await;
    let snap = wait_for_pty(&out, |s| s.contains("[cancelled] interrupted"), "cancelled turn").await;
    assert!(snap.ends_with("[cancelled] interrupted\n\n> "), "pty output was:\n{snap}");
    assert!(child.try_wait().unwrap().is_none(), "Ctrl-C during a turn must not exit the REPL");

    writer.write_all(b"/quit\n").unwrap();
    let output = tokio::time::timeout(Duration::from_secs(20), child.wait_with_output())
        .await
        .expect("REPL should exit on /quit")
        .unwrap();
    assert!(output.status.success(), "exit status: {:?}", output.status);
    holder.abort();

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn list_models_paginates_and_switch_model_strips_thinking() {
    let server = FakeServer::start(vec![
        FakeResponse::json_ok(json!({
            "data": [
                { "id": "claude-opus-4-6", "display_name": "Claude Opus 4.6" }
            ],
            "has_more": true,
            "last_id": "claude-opus-4-6"
        })),
        FakeResponse::json_ok(json!({
            "data": [
                { "id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6" }
            ],
            "has_more": false
        })),
    ])
    .await;

    let session = temp_dir("models");
    let workdir = temp_dir("models-wd");
    let mut agent = test_agent(session.clone(), workdir.clone(), &server.base_url);

    let list = agent.list_models().await.unwrap();
    assert_eq!(list.len(), 2);
    assert_eq!(list[0].id, "claude-opus-4-6");
    assert_eq!(list[1].id, "claude-sonnet-4-6");
    let targets = server.targets();
    assert!(targets[0].starts_with("GET /v1/models?limit=100"));
    assert!(targets[1].contains("after_id=claude-opus-4-6"));

    // Switching models mid-session strips old thinking blocks and updates config.json.
    agent.transcript.items = vec![json!({
        "role": "assistant",
        "content": [
            { "type": "thinking", "thinking": "old thought", "signature": "sig-old" },
            { "type": "text", "text": "keep me" }
        ]
    })];
    assert!(agent.switch_model("claude-opus-4-6").unwrap());
    assert_eq!(agent.cfg.model, "claude-opus-4-6");
    let blocks = agent.transcript.items[0]["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"], "text");

    let cfg_disk: Value = serde_json::from_str(&fs::read_to_string(session.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg_disk["model"], "claude-opus-4-6");

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn repl_dynamic_model_picker_switches_active_model() {
    let server = FakeServer::start(vec![
        FakeResponse::json_ok(json!({
            "data": [
                { "id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6" },
                { "id": "claude-opus-4-6", "display_name": "Claude Opus 4.6" }
            ],
            "has_more": false
        })),
        sse_text_reply("Reply from Opus!"),
    ])
    .await;

    let session = temp_dir("repl-model");
    let workdir = temp_dir("repl-model-wd");

    let bin = env!("CARGO_BIN_EXE_freehand-rs");
    let mut child = tokio::process::Command::new(bin)
        .arg("--session")
        .arg(&session)
        .arg("--workdir")
        .arg(&workdir)
        .arg("--api-base")
        .arg(&server.base_url)
        .env("ANTHROPIC_API_KEY", "test-key")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    // Open /model picker, select #2 (claude-opus-4-6), send a message, then quit.
    stdin.write_all(b"/model\n2\nHello Opus\n/quit\n").await.unwrap();
    drop(stdin);

    let output = child.wait_with_output().await.unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    assert!(stderr.contains("Claude Opus 4.6"), "stderr: {stderr}");
    assert!(stderr.contains("switched model to claude-opus-4-6"), "stderr: {stderr}");
    assert!(stdout.contains("Reply from Opus!"), "stdout: {stdout}");

    let reqs = server.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0]["model"], "claude-opus-4-6");

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn repl_effort_picker_and_direct_switch() {
    let server = FakeServer::start(vec![
        sse_text_reply("Low effort reply"),
        sse_text_reply("Thinking off reply"),
    ])
    .await;

    let session = temp_dir("repl-effort");
    let workdir = temp_dir("repl-effort-wd");

    let bin = env!("CARGO_BIN_EXE_freehand-rs");
    let mut child = tokio::process::Command::new(bin)
        .arg("--session")
        .arg(&session)
        .arg("--workdir")
        .arg(&workdir)
        .arg("--api-base")
        .arg(&server.base_url)
        .env("ANTHROPIC_API_KEY", "test-key")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    // Pick #2 ("low") in /effort picker, send a turn, then switch directly to /effort off.
    stdin
        .write_all(b"/effort\n2\nFirst\n/effort off\nSecond\n/quit\n")
        .await
        .unwrap();
    drop(stdin);

    let output = child.wait_with_output().await.unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    assert!(stderr.contains("reasoning effort: low"), "stderr: {stderr}");
    assert!(stderr.contains("reasoning effort: off"), "stderr: {stderr}");

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["thinking"]["type"], "adaptive");
    assert_eq!(reqs[0]["output_config"]["effort"], "low");
    assert_eq!(reqs[1]["thinking"]["type"], "disabled");
    assert!(reqs[1].get("output_config").is_none());

    let cfg_disk: Value = serde_json::from_str(&fs::read_to_string(session.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg_disk["reasoning_effort"], "off");

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn effort_capabilities_from_models_and_legacy_rejection() {
    let server = FakeServer::start(vec![FakeResponse::json_ok(json!({
        "data": [{
            "id": "claude-sonnet-4-6",
            "display_name": "Claude Sonnet 4.6",
            "capabilities": {
                "effort": {
                    "supported": true,
                    "low": { "supported": true },
                    "medium": { "supported": true },
                    "high": { "supported": true },
                    "max": { "supported": false }
                }
            }
        }],
        "has_more": false
    }))])
    .await;

    let session = temp_dir("effort-caps");
    let workdir = temp_dir("effort-caps-wd");
    let mut agent = test_agent(session.clone(), workdir.clone(), &server.base_url);

    let models = agent.list_models().await.unwrap();
    assert_eq!(
        models[0].efforts,
        Some(vec![
            "off".to_string(),
            "low".to_string(),
            "medium".to_string(),
            "high".to_string()
        ])
    );

    agent
        .switch_model_with_efforts(&models[0].id, models[0].efforts.clone())
        .unwrap();
    assert!(agent.set_effort("max").is_err());
    assert_eq!(agent.set_effort("medium"), Ok(true));

    agent.switch_model("claude-sonnet-4-5").unwrap();
    assert!(agent.available_efforts().is_empty());
    assert!(agent.set_effort("high").is_err());

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

fn sse_code_call(call_id: &str, src: &str) -> FakeResponse {
    let input_json = json!({ "code": src }).to_string();
    FakeResponse::sse(&[
        (
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "model": "claude-sonnet-4-6",
                    "usage": { "input_tokens": 500, "output_tokens": 1 }
                }
            }),
        ),
        (
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "tool_use", "id": call_id, "name": "code", "input": {} }
            }),
        ),
        (
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "input_json_delta", "partial_json": input_json }
            }),
        ),
        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
        (
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "tool_use" },
                "usage": { "output_tokens": 30 }
            }),
        ),
        ("message_stop", json!({ "type": "message_stop" })),
    ])
}

#[tokio::test]
async fn code_mode_chains_helpers_in_one_turn() {
    let script = r#"
write("sub/hello.txt", "alpha\nbeta\ngamma\n")
edit("sub/hello.txt", "beta", "BETA_EDITED")
files = glob("**/*.txt")
hits = grep("BETA_EDITED")
r = sh("echo shell-ok")
items = transcript()
save_transcript([{"role": "user", "content": [{"type": "text", "text": "TRIMMED_BY_CODE"}]}])
print(f"files={files} hits={hits} sh={r.out.strip()} rc={r.code} read={read('sub/hello.txt', 2, 2).strip()}")
"#;
    let server = FakeServer::start(vec![
        sse_code_call("toolu_code_1", script),
        sse_text_reply("All helpers worked in one turn."),
    ])
    .await;

    let session = temp_dir("code-mode");
    let workdir = temp_dir("code-mode-wd");
    let mut agent = test_agent(session.clone(), workdir.clone(), &server.base_url);
    assert!(agent.cfg.code_mode);
    let cancel = CancellationToken::new();

    let res = agent
        .run_headless(Some("Run batched code".to_string()), false, &cancel)
        .await
        .unwrap();

    assert_eq!(res.status, TurnStatus::Done);
    assert_eq!(agent.meta.code_calls, 1);
    assert_eq!(agent.meta.transcript_edits, 1);
    assert!(session.join("log/outputs/t001_c1.py").is_file());
    assert!(session.join("log/outputs/t001_c1.txt").is_file());
    assert_eq!(
        fs::read_to_string(workdir.join("sub/hello.txt")).unwrap(),
        "alpha\nBETA_EDITED\ngamma\n"
    );

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["tools"][0]["name"], "code");
    assert!(reqs[0]["system"].as_str().unwrap().contains("Tool: code"));

    let msgs2 = serde_json::to_string(&reqs[1]["messages"]).unwrap();
    assert!(msgs2.contains("TRIMMED_BY_CODE"));
    assert!(msgs2.contains("sub/hello.txt:2:BETA_EDITED"));
    assert!(msgs2.contains("sh=shell-ok rc=0 read=BETA_EDITED"));

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn code_mode_timeout_kills_process_group() {
    let session = temp_dir("code-timeout");
    let workdir = temp_dir("code-timeout-wd");
    let script_file = session.join("run.py");
    let outfile = session.join("out.txt");
    let cancel = CancellationToken::new();

    let out = code::run_code(
        "python3",
        "sh('sleep 20')",
        1,
        &workdir,
        &session,
        &script_file,
        &outfile,
        40_000,
        &cancel,
    )
    .await
    .unwrap();
    assert!(out.killed);
    assert!(out.shown.contains("[killed after 1s timeout]"));

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn repl_code_mode_toggle_command() {
    let server = FakeServer::start(vec![
        sse_text_reply("Code mode active"),
        sse_text_reply("Bash mode active"),
    ])
    .await;

    let session = temp_dir("repl-code");
    let workdir = temp_dir("repl-code-wd");

    let bin = env!("CARGO_BIN_EXE_freehand-rs");
    let mut child = tokio::process::Command::new(bin)
        .arg("--session")
        .arg(&session)
        .arg("--workdir")
        .arg(&workdir)
        .arg("--api-base")
        .arg(&server.base_url)
        .env("ANTHROPIC_API_KEY", "test-key")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(b"First\n/code\nSecond\n/code on\n/quit\n")
        .await
        .unwrap();
    drop(stdin);

    let output = child.wait_with_output().await.unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    assert!(stderr.contains("mode=code"), "stderr: {stderr}");
    assert!(stderr.contains("code mode: off (tool: bash)"), "stderr: {stderr}");
    assert!(stderr.contains("code mode: on (tool: code)"), "stderr: {stderr}");

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["tools"][0]["name"], "code");
    assert_eq!(reqs[1]["tools"][0]["name"], "bash");

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

fn zai_agent(session: PathBuf, workdir: PathBuf, api_base: &str) -> Agent {
    let (mut agent, _) = Agent::open(session).unwrap();
    agent.cfg.provider = Provider::Zai;
    agent.cfg.model = "glm-5.4".to_string();
    agent.cfg.api_base = api_base.to_string();
    agent.cfg.api_key_env = "ZAI_API_KEY".to_string();
    agent.cfg.workdir = workdir;
    agent.refresh_client();
    agent.stream_to_stdout = false;
    agent.log_to_stderr = false;
    agent.api_key_override = Some("test-zai-key".to_string());
    agent
}

fn zai_sse_code_call(call_id: &str, src: &str, reasoning: &str) -> FakeResponse {
    let args = json!({ "code": src }).to_string();
    let mid = args.len() / 2;
    let (p1, p2) = args.split_at(mid);
    FakeResponse::sse_data(&[
        json!({
            "id": "chatcmpl-1",
            "model": "glm-5.4",
            "choices": [{ "index": 0, "delta": { "role": "assistant", "reasoning_content": reasoning }, "finish_reason": null }]
        }),
        json!({
            "id": "chatcmpl-1",
            "model": "glm-5.4",
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": { "name": "code", "arguments": p1 }
                    }]
                },
                "finish_reason": null
            }]
        }),
        json!({
            "id": "chatcmpl-1",
            "model": "glm-5.4",
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": { "arguments": p2 }
                    }]
                },
                "finish_reason": null
            }]
        }),
        json!({
            "id": "chatcmpl-1",
            "model": "glm-5.4",
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }]
        }),
        json!({
            "id": "chatcmpl-1",
            "model": "glm-5.4",
            "choices": [],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 50,
                "total_tokens": 1250,
                "prompt_tokens_details": { "cached_tokens": 200 }
            }
        }),
    ])
}

fn zai_sse_text_reply(text: &str) -> FakeResponse {
    let mid = text.len() / 2;
    let (p1, p2) = text.split_at(mid);
    FakeResponse::sse_data(&[
        json!({
            "id": "chatcmpl-2",
            "model": "glm-5.4",
            "choices": [{ "index": 0, "delta": { "role": "assistant", "content": p1 }, "finish_reason": null }]
        }),
        json!({
            "id": "chatcmpl-2",
            "model": "glm-5.4",
            "choices": [{ "index": 0, "delta": { "content": p2 }, "finish_reason": null }]
        }),
        json!({
            "id": "chatcmpl-2",
            "model": "glm-5.4",
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }]
        }),
        json!({
            "id": "chatcmpl-2",
            "model": "glm-5.4",
            "choices": [],
            "usage": {
                "prompt_tokens": 1500,
                "completion_tokens": 30,
                "total_tokens": 1530,
                "prompt_tokens_details": { "cached_tokens": 1000 }
            }
        }),
    ])
}

#[tokio::test]
async fn zai_multi_turn_tool_loop_preserved_thinking_and_accounting() {
    let server = FakeServer::start(vec![
        zai_sse_code_call("call_zai_1", "print('hello-from-zai')", "Need to print greeting."),
        zai_sse_text_reply("All done via Z.AI!"),
    ])
    .await;

    let session = temp_dir("zai-loop");
    let workdir = temp_dir("zai-loop-wd");
    let mut agent = zai_agent(session.clone(), workdir.clone(), &server.base_url);
    let cancel = CancellationToken::new();

    let res = agent
        .run_headless(Some("Run code on Z.AI".to_string()), false, &cancel)
        .await
        .unwrap();

    assert_eq!(res.status, TurnStatus::Done);
    assert_eq!(res.summary, "All done via Z.AI!");
    assert_eq!(agent.meta.turn, 2);
    assert_eq!(agent.meta.code_calls, 1);
    // prompt_tokens already includes cached_tokens, so total input must not double-count cached tokens.
    assert_eq!(agent.meta.input_tokens, 2700);
    assert_eq!(agent.meta.cached_tokens, 1200);
    assert_eq!(agent.meta.output_tokens, 80);
    assert!(agent.meta.cost_known);
    assert!(agent.meta.cost_usd > 0.0);

    let targets = server.targets();
    assert_eq!(targets.len(), 2);
    assert!(targets[0].starts_with("POST /chat/completions"));
    let headers = server.headers();
    assert!(
        headers[0]
            .to_ascii_lowercase()
            .contains("authorization: bearer test-zai-key"),
        "headers: {}",
        headers[0]
    );

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["model"], "glm-5.4");
    assert_eq!(reqs[0]["stream"], true);
    assert_eq!(reqs[0]["tool_stream"], true);
    assert_eq!(reqs[0]["thinking"]["type"], "enabled");
    assert_eq!(reqs[0]["thinking"]["clear_thinking"], false);
    assert_eq!(reqs[0]["reasoning_effort"], "high");
    assert_eq!(reqs[0]["tools"][0]["type"], "function");
    assert_eq!(reqs[0]["tools"][0]["function"]["name"], "code");
    assert_eq!(reqs[0]["messages"][0]["role"], "system");

    // Turn 2 must preserve reasoning_content + tool_calls on assistant and pass tool result as role="tool".
    let msgs2 = reqs[1]["messages"].as_array().unwrap();
    let assistant = msgs2.iter().find(|m| m["role"] == "assistant").unwrap();
    assert_eq!(assistant["reasoning_content"], "Need to print greeting.");
    assert_eq!(assistant["tool_calls"][0]["id"], "call_zai_1");
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "code");
    let tool_msg = msgs2.iter().find(|m| m["role"] == "tool").unwrap();
    assert_eq!(tool_msg["tool_call_id"], "call_zai_1");
    assert!(tool_msg["content"].as_str().unwrap().contains("hello-from-zai"));

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn zai_list_models_efforts_and_thinking_modes() {
    let server = FakeServer::start(vec![FakeResponse::json_ok(json!({
        "object": "list",
        "data": [
            { "id": "glm-5.4", "object": "model", "owned_by": "zhipuai" },
            { "id": "glm-5.2", "object": "model", "owned_by": "zhipuai" },
            { "id": "glm-4.7", "object": "model", "owned_by": "zhipuai" }
        ]
    }))])
    .await;

    let session = temp_dir("zai-models");
    let workdir = temp_dir("zai-models-wd");
    let mut agent = zai_agent(session.clone(), workdir.clone(), &server.base_url);

    let models = agent.list_models().await.unwrap();
    assert_eq!(models.len(), 3);
    assert_eq!(models[0].id, "glm-5.4");
    assert_eq!(
        models[0].efforts,
        Some(vec!["low".to_string(), "high".to_string(), "max".to_string()])
    );
    assert!(server.targets()[0].starts_with("GET /models"));

    // GLM-5.4 rejects "off" and "medium", accepts "max".
    assert!(agent.set_effort("off").is_err());
    assert!(agent.set_effort("medium").is_err());
    assert_eq!(agent.set_effort("max"), Ok(true));
    let body_54 = ZaiClient::build_body(&agent.cfg, "sys", &[], code::tool_spec());
    assert_eq!(body_54["thinking"]["type"], "enabled");
    assert_eq!(body_54["reasoning_effort"], "max");

    // GLM-5.2 supports turning thinking off.
    agent.switch_model("glm-5.2").unwrap();
    assert_eq!(agent.set_effort("off"), Ok(true));
    let body_52 = ZaiClient::build_body(&agent.cfg, "sys", &[], code::tool_spec());
    assert_eq!(body_52["thinking"]["type"], "disabled");
    assert!(body_52.get("reasoning_effort").is_none());

    // GLM-4.7 supports off/on toggle without reasoning_effort.
    agent.switch_model("glm-4.7").unwrap();
    assert_eq!(agent.available_efforts(), vec!["off", "on"]);
    assert_eq!(agent.set_effort("on"), Ok(true));
    let body_47 = ZaiClient::build_body(&agent.cfg, "sys", &[], code::tool_spec());
    assert_eq!(body_47["thinking"]["type"], "enabled");
    assert!(body_47.get("reasoning_effort").is_none());

    // Pricing built-in covers GLM models.
    assert!(Pricing::builtin("glm-5.4").is_some());
    assert!(Pricing::builtin("zai/glm-5.3-flash").is_some());
    assert!(Pricing::builtin("glm-4.7").is_some());

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[tokio::test]
async fn zai_retries_1302_and_handles_sensitive_refusal() {
    let network_err_stream = FakeResponse::sse_data(&[json!({
        "id": "chatcmpl-err",
        "model": "glm-5.4",
        "choices": [{ "index": 0, "delta": {}, "finish_reason": "network_error" }]
    })]);
    let sensitive_stream = FakeResponse::sse_data(&[json!({
        "id": "chatcmpl-ref",
        "model": "glm-5.4",
        "choices": [{ "index": 0, "delta": { "content": "" }, "finish_reason": "sensitive" }]
    })]);
    let server = FakeServer::start(vec![
        FakeResponse::json_err(
            429,
            json!({ "error": { "code": "1302", "message": "Rate limit reached for requests" } }),
        ),
        network_err_stream,
        zai_sse_text_reply("Recovered on Z.AI"),
        sensitive_stream,
    ])
    .await;

    let session = temp_dir("zai-retry");
    let workdir = temp_dir("zai-retry-wd");
    let mut agent = zai_agent(session.clone(), workdir.clone(), &server.base_url);
    let cancel = CancellationToken::new();

    let res = agent.submit("First try", &cancel).await.unwrap();
    assert_eq!(res.status, TurnStatus::Replied);
    assert_eq!(res.summary, "Recovered on Z.AI");
    assert_eq!(server.requests().len(), 3);

    let res2 = agent.submit("Sensitive prompt", &cancel).await.unwrap();
    assert_eq!(res2.status, TurnStatus::StoppedRefusal);

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}

#[test]
fn zai_images_and_provider_inference() {
    let wd = temp_dir("zai-img");
    fs::write(wd.join("ok.png"), b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").unwrap();

    let items = vec![json!({
        "role": "user",
        "content": [
            { "type": "text", "text": "Inspect this image" },
            { "type": "image", "path": "ok.png" }
        ]
    })];
    let materialized = transcript::materialize_images(items, &wd);
    let msgs = freehand_rs::zai::convert_messages("sys", &materialized, true);
    let user_parts = msgs[1]["content"].as_array().unwrap();
    assert_eq!(user_parts[0]["type"], "text");
    assert_eq!(user_parts[1]["type"], "image_url");
    let url = user_parts[1]["image_url"]["url"].as_str().unwrap();
    assert!(url.starts_with("data:image/png;base64,"), "url was: {url}");

    assert_eq!(Provider::infer_from_api_base(ZAI_API_BASE), Some(Provider::Zai));
    assert_eq!(
        Provider::infer_from_api_base(ZAI_CODING_API_BASE),
        Some(Provider::ZaiCoding)
    );
    assert_eq!(
        Provider::infer_from_api_base("https://api.z.ai/api/anthropic"),
        Some(Provider::Anthropic)
    );
    assert_eq!(Provider::infer_from_model("glm-5.4"), Some(Provider::Zai));
    assert_eq!(Provider::infer_from_model("claude-opus-4-6"), Some(Provider::Anthropic));

    let _ = fs::remove_dir_all(wd);
}

#[tokio::test]
async fn zai_cli_provider_flag_and_repl_provider_switch() {
    let server = FakeServer::start(vec![zai_sse_text_reply("Hello from GLM-5.4!")]).await;
    let session = temp_dir("zai-repl");
    let workdir = temp_dir("zai-repl-wd");

    let bin = env!("CARGO_BIN_EXE_freehand-rs");
    let mut child = tokio::process::Command::new(bin)
        .arg("--session")
        .arg(&session)
        .arg("--workdir")
        .arg(&workdir)
        .arg("--provider")
        .arg("zai")
        .arg("--api-base")
        .arg(&server.base_url)
        .env("ZAI_API_KEY", "test-zai-key")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(b"Hi GLM\n/provider zai-coding\n/quit\n")
        .await
        .unwrap();
    drop(stdin);

    let output = child.wait_with_output().await.unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    assert!(stderr.contains("provider=zai | model=glm-5.4"), "stderr: {stderr}");
    assert!(stdout.contains("Hello from GLM-5.4!"), "stdout: {stdout}");
    assert!(stderr.contains("switched provider to zai-coding"), "stderr: {stderr}");

    let cfg_disk: Value =
        serde_json::from_str(&fs::read_to_string(session.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg_disk["provider"], "zai-coding");
    assert_eq!(cfg_disk["api_base"], ZAI_CODING_API_BASE);
    assert_eq!(cfg_disk["api_key_env"], "ZAI_API_KEY");
    assert_eq!(cfg_disk["model"], "glm-5.4");

    let _ = fs::remove_dir_all(session);
    let _ = fs::remove_dir_all(workdir);
}
