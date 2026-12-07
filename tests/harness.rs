use freehand_rs::agent::{Agent, TurnStatus};
use freehand_rs::bash::{self, truncate_middle};
use freehand_rs::code;
use freehand_rs::transcript::{self, Transcript};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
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
    _task: tokio::task::JoinHandle<()>,
}

impl FakeServer {
    async fn start(responses: Vec<FakeResponse>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let queue = Arc::new(Mutex::new(VecDeque::from(responses)));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_targets = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = Arc::clone(&seen);
        let targets_bg = Arc::clone(&seen_targets);

        let task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let queue = Arc::clone(&queue);
                let seen_bg = Arc::clone(&seen_bg);
                let targets_bg = Arc::clone(&targets_bg);
                tokio::spawn(async move {
                    let (target, body) = read_http_request(&mut sock).await;
                    targets_bg.lock().unwrap().push(target);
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
            _task: task,
        }
    }

    fn requests(&self) -> Vec<Value> {
        self.seen.lock().unwrap().clone()
    }

    fn targets(&self) -> Vec<String> {
        self.seen_targets.lock().unwrap().clone()
    }
}

async fn read_http_request(sock: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    let mut content_len = 0usize;
    let mut target = String::new();

    while let Ok(n) = sock.read(&mut tmp).await {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let head = String::from_utf8_lossy(&buf[..pos]);
                for (i, line) in head.lines().enumerate() {
                    if i == 0 {
                        target = line.to_string();
                    } else if let Some((k, v)) = line.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(end) = header_end {
            if buf.len() >= end + content_len {
                return (target, buf[end..end + content_len].to_vec());
            }
        }
    }
    (target, Vec::new())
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
