use anyhow::Result;
use clap::Parser;
use freehand_rs::agent::{Agent, TurnStatus};
use freehand_rs::anthropic::{self, ModelInfo};
use freehand_rs::config::{now_secs, Provider};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio_util::sync::CancellationToken;

#[derive(Parser, Debug)]
#[command(name = "freehand-rs", about = "Minimal coding agent harness (Anthropic & Z.AI)")]
struct Cli {
    /// Task to run headlessly (omit to start the interactive stdin REPL).
    task: Option<String>,

    /// Run headlessly from `<session>/task.md` instead of starting the REPL.
    #[arg(long)]
    headless: bool,

    /// Session directory (defaults to ~/.freehand/sessions/<id>).
    #[arg(long, env = "FREEHAND_SESSION")]
    session: Option<PathBuf>,

    /// Working directory for bash commands (defaults to current directory).
    #[arg(long)]
    workdir: Option<PathBuf>,

    /// API provider: anthropic | zai | zai-coding.
    #[arg(long)]
    provider: Option<Provider>,

    /// Model name (e.g. claude-sonnet-4-6, glm-5.4).
    #[arg(long)]
    model: Option<String>,

    /// API base URL (overrides the provider default).
    #[arg(long)]
    api_base: Option<String>,

    /// Environment variable holding the API key (overrides the provider default).
    #[arg(long)]
    api_key_env: Option<String>,

    /// Reasoning effort: off | low | medium | high | xhigh | max | on.
    #[arg(long)]
    effort: Option<String>,

    /// Maximum loop turns per run/message.
    #[arg(long)]
    max_turns: Option<u64>,

    /// Use plain bash tool instead of default Python code mode.
    #[arg(long)]
    bash_mode: bool,

    /// Disable the one-line harness status appended after each turn.
    #[arg(long)]
    no_status_line: bool,
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    let session_dir = cli.session.unwrap_or_else(default_session_dir);
    let (mut agent, resumed) = Agent::open(session_dir)?;

    let inferred_provider = if let Some(p) = cli.provider {
        Some(p)
    } else if let Some(ref base) = cli.api_base {
        Provider::infer_from_api_base(base)
    } else if let Some(ref model) = cli.model {
        if agent.cfg.api_base == agent.cfg.provider.default_api_base() {
            Provider::infer_from_model(model)
                .filter(|p| p.is_zai() != agent.cfg.provider.is_zai())
        } else {
            None
        }
    } else {
        None
    };

    let mut cfg_changed = false;
    let mut client_dirty = false;
    if let Some(provider) = inferred_provider {
        if provider != agent.cfg.provider {
            let prev = agent.cfg.provider;
            agent.cfg.provider = provider;
            if cli.api_base.is_none() && agent.cfg.api_base == prev.default_api_base() {
                agent.cfg.api_base = provider.default_api_base().to_string();
            }
            if cli.api_key_env.is_none() && agent.cfg.api_key_env == prev.default_api_key_env() {
                agent.cfg.api_key_env = provider.default_api_key_env().to_string();
            }
            if cli.model.is_none() && agent.cfg.model == prev.default_model() {
                agent.cfg.model = provider.default_model().to_string();
            }
            client_dirty = true;
            cfg_changed = true;
        }
    }
    if let Some(workdir) = cli.workdir {
        agent.cfg.workdir = workdir;
        cfg_changed = true;
    }
    if let Some(model) = cli.model {
        agent.cfg.model = model;
        cfg_changed = true;
    }
    if let Some(api_base) = cli.api_base {
        agent.cfg.api_base = api_base;
        client_dirty = true;
        cfg_changed = true;
    }
    if let Some(api_key_env) = cli.api_key_env {
        agent.cfg.api_key_env = api_key_env;
        cfg_changed = true;
    }
    if client_dirty {
        agent.refresh_client();
    }
    if let Some(effort) = cli.effort {
        agent.cfg.reasoning_effort = effort;
        cfg_changed = true;
    }
    if let Some(max_turns) = cli.max_turns {
        agent.cfg.max_turns = Some(max_turns);
        cfg_changed = true;
    }
    if cli.bash_mode {
        agent.set_code_mode(false)?;
    }
    if cli.no_status_line {
        agent.cfg.status_line = false;
        cfg_changed = true;
    }
    if cfg_changed {
        agent.save_config()?;
    }

    if cli.headless || cli.task.is_some() {
        let cancel = CancellationToken::new();
        let ctrl_c_token = cancel.clone();
        let sig = tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                ctrl_c_token.cancel();
            }
        });
        let res = agent.run_headless(cli.task, resumed, &cancel).await?;
        sig.abort();
        return Ok(match res.status {
            TurnStatus::Done | TurnStatus::Replied => ExitCode::SUCCESS,
            _ => {
                eprintln!("[{}] {}", res.status.as_str(), res.summary);
                ExitCode::FAILURE
            }
        });
    }

    run_repl(agent).await?;
    Ok(ExitCode::SUCCESS)
}

async fn run_repl(mut agent: Agent) -> Result<()> {
    let mode = if agent.cfg.code_mode { "code" } else { "bash" };
    eprintln!(
        "freehand-rs | mode={mode} | provider={} | model={} | effort={} | workdir={}",
        agent.cfg.provider,
        agent.cfg.model,
        agent.cfg.reasoning_effort,
        agent.cfg.workdir.display()
    );
    eprintln!("transcript: {}", agent.transcript_path().display());
    eprintln!("commands: /code, /provider, /model, /effort, /status, /quit (Ctrl-C interrupts a running turn)");

    let mut stdin = BufReader::new(tokio::io::stdin());
    let mut line = String::new();

    loop {
        print!("\n> ");
        io::stdout().flush()?;
        line.clear();

        let n = tokio::select! {
            res = stdin.read_line(&mut line) => res?,
            _ = tokio::signal::ctrl_c() => {
                println!();
                break;
            }
        };
        if n == 0 {
            println!();
            break;
        }

        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/quit" | "/exit" => break,
            "/status" => {
                let mode = if agent.cfg.code_mode { "code" } else { "bash" };
                eprintln!("{}", agent.status_line());
                eprintln!(
                    "mode: {mode} | provider: {} | model: {} (effort: {})",
                    agent.cfg.provider, agent.cfg.model, agent.cfg.reasoning_effort
                );
                eprintln!("transcript: {}", agent.transcript_path().display());
                continue;
            }
            "/provider" => {
                pick_provider(&mut agent, &mut stdin).await?;
                continue;
            }
            _ if input.starts_with("/provider ") => {
                let target = input.trim_start_matches("/provider").trim();
                if target.is_empty() {
                    pick_provider(&mut agent, &mut stdin).await?;
                } else {
                    apply_provider_switch(&mut agent, target)?;
                }
                continue;
            }
            "/code" => {
                let next = !agent.cfg.code_mode;
                agent.set_code_mode(next)?;
                eprintln!("code mode: {}", if next { "on (tool: code)" } else { "off (tool: bash)" });
                continue;
            }
            _ if input.starts_with("/code ") => {
                let arg = input.trim_start_matches("/code").trim().to_ascii_lowercase();
                match arg.as_str() {
                    "on" | "true" | "1" => {
                        agent.set_code_mode(true)?;
                        eprintln!("code mode: on (tool: code)");
                    }
                    "off" | "false" | "0" => {
                        agent.set_code_mode(false)?;
                        eprintln!("code mode: off (tool: bash)");
                    }
                    _ => eprintln!("usage: /code [on|off]"),
                }
                continue;
            }
            "/model" => {
                pick_model(&mut agent, &mut stdin).await?;
                continue;
            }
            _ if input.starts_with("/model ") => {
                let target = input.trim_start_matches("/model").trim();
                if target.is_empty() {
                    pick_model(&mut agent, &mut stdin).await?;
                } else {
                    apply_model_switch(&mut agent, target, None)?;
                }
                continue;
            }
            "/effort" => {
                pick_effort(&mut agent, &mut stdin).await?;
                continue;
            }
            _ if input.starts_with("/effort ") => {
                let target = input.trim_start_matches("/effort").trim();
                if target.is_empty() {
                    pick_effort(&mut agent, &mut stdin).await?;
                } else {
                    apply_effort_switch(&mut agent, target);
                }
                continue;
            }
            _ => {}
        }

        let cancel = CancellationToken::new();
        let sig_cancel = cancel.clone();
        let sig = tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                eprintln!("\n[interrupting turn...]");
                sig_cancel.cancel();
            }
        });
        let res = agent.submit(input, &cancel).await?;
        sig.abort();

        if !matches!(res.status, TurnStatus::Replied | TurnStatus::Done) {
            eprintln!("\n[{}] {}", res.status.as_str(), res.summary);
        }
    }

    Ok(())
}

async fn pick_model(agent: &mut Agent, stdin: &mut BufReader<tokio::io::Stdin>) -> Result<()> {
    eprintln!("fetching models from {}...", agent.cfg.api_base);
    let models = match agent.list_models().await {
        Ok(list) if !list.is_empty() => list,
        Ok(_) => {
            eprintln!("no models returned; pass a model directly with `/model <id>`");
            return Ok(());
        }
        Err(err) => {
            eprintln!("could not fetch models ({err}); pass a model directly with `/model <id>`");
            return Ok(());
        }
    };

    let width = models.iter().map(|m| m.id.len()).max().unwrap_or(0);
    for (idx, m) in models.iter().enumerate() {
        let marker = if m.id == agent.cfg.model { "*" } else { " " };
        let name = m.display_name.as_deref().unwrap_or("");
        if name.is_empty() {
            eprintln!("{marker} {:>2}. {}", idx + 1, m.id);
        } else {
            eprintln!("{marker} {:>2}. {:<width$}  {name}", idx + 1, m.id);
        }
    }

    print!("model (number, id, or blank to cancel): ");
    io::stdout().flush()?;
    let mut choice = String::new();
    let n = tokio::select! {
        res = stdin.read_line(&mut choice) => res?,
        _ = tokio::signal::ctrl_c() => {
            println!();
            return Ok(());
        }
    };
    if n == 0 {
        println!();
        return Ok(());
    }
    let trimmed = choice.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    match resolve_choice(trimmed, &models) {
        Ok(selected) => {
            let efforts = models
                .iter()
                .find(|m| m.id == selected)
                .and_then(|m| m.efforts.clone());
            apply_model_switch(agent, &selected, efforts)?;
        }
        Err(msg) => eprintln!("{msg}"),
    }
    Ok(())
}

async fn pick_provider(agent: &mut Agent, stdin: &mut BufReader<tokio::io::Stdin>) -> Result<()> {
    for (idx, p) in Provider::ALL.iter().enumerate() {
        let marker = if *p == agent.cfg.provider { "*" } else { " " };
        eprintln!(
            "{marker} {:>2}. {:<10}  {} ({})",
            idx + 1,
            p.as_str(),
            p.default_api_base(),
            p.default_api_key_env()
        );
    }

    print!("provider (number, name, or blank to cancel): ");
    io::stdout().flush()?;
    let mut choice = String::new();
    let n = tokio::select! {
        res = stdin.read_line(&mut choice) => res?,
        _ = tokio::signal::ctrl_c() => {
            println!();
            return Ok(());
        }
    };
    if n == 0 {
        println!();
        return Ok(());
    }
    let trimmed = choice.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if let Ok(num) = trimmed.parse::<usize>() {
        if (1..=Provider::ALL.len()).contains(&num) {
            apply_provider_switch(agent, Provider::ALL[num - 1].as_str())?;
        } else {
            eprintln!("invalid number {num} (choose 1..={})", Provider::ALL.len());
        }
    } else {
        apply_provider_switch(agent, trimmed)?;
    }
    Ok(())
}

fn apply_provider_switch(agent: &mut Agent, target: &str) -> Result<()> {
    let Some(provider) = Provider::parse(target) else {
        eprintln!("unknown provider {target:?} (choose: anthropic, zai, zai-coding)");
        return Ok(());
    };
    if agent.switch_provider(provider)? {
        eprintln!(
            "switched provider to {} (model: {}, api: {})",
            agent.cfg.provider, agent.cfg.model, agent.cfg.api_base
        );
    } else {
        eprintln!("provider unchanged ({})", agent.cfg.provider);
    }
    Ok(())
}

async fn pick_effort(agent: &mut Agent, stdin: &mut BufReader<tokio::io::Stdin>) -> Result<()> {
    let offered = agent.available_efforts();
    if offered.is_empty() {
        eprintln!("reasoning effort cannot be set for {}", agent.cfg.model);
        return Ok(());
    }
    let mut current = anthropic::normalize_effort(&agent.cfg.reasoning_effort)
        .unwrap_or(&agent.cfg.reasoning_effort);
    if offered == ["off", "on"] && current != "off" {
        current = "on";
    }
    for (idx, level) in offered.iter().enumerate() {
        let marker = if level == current { "*" } else { " " };
        eprintln!("{marker} {:>2}. {level}", idx + 1);
    }

    print!("effort (number, level, or blank to cancel): ");
    io::stdout().flush()?;
    let mut choice = String::new();
    let n = tokio::select! {
        res = stdin.read_line(&mut choice) => res?,
        _ = tokio::signal::ctrl_c() => {
            println!();
            return Ok(());
        }
    };
    if n == 0 {
        println!();
        return Ok(());
    }
    let trimmed = choice.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if let Ok(num) = trimmed.parse::<usize>() {
        if (1..=offered.len()).contains(&num) {
            apply_effort_switch(agent, &offered[num - 1]);
        } else {
            eprintln!("invalid number {num} (choose 1..={})", offered.len());
        }
    } else {
        apply_effort_switch(agent, trimmed);
    }
    Ok(())
}

fn apply_effort_switch(agent: &mut Agent, target: &str) {
    match agent.set_effort(target) {
        Ok(true) => eprintln!("reasoning effort: {}", agent.cfg.reasoning_effort),
        Ok(false) => eprintln!("reasoning effort unchanged ({})", agent.cfg.reasoning_effort),
        Err(msg) => eprintln!("{msg}"),
    }
}

fn resolve_choice(input: &str, models: &[ModelInfo]) -> std::result::Result<String, String> {
    if let Ok(num) = input.parse::<usize>() {
        if (1..=models.len()).contains(&num) {
            return Ok(models[num - 1].id.clone());
        }
        return Err(format!("invalid number {num} (choose 1..={})", models.len()));
    }
    if let Some(exact) = models.iter().find(|m| m.id == input) {
        return Ok(exact.id.clone());
    }
    let needle = input.to_ascii_lowercase();
    let matches: Vec<&ModelInfo> = models
        .iter()
        .filter(|m| {
            m.id.to_ascii_lowercase().contains(&needle)
                || m.display_name
                    .as_deref()
                    .is_some_and(|d| d.to_ascii_lowercase().contains(&needle))
        })
        .collect();
    match matches.as_slice() {
        [only] => Ok(only.id.clone()),
        [] => Ok(input.to_string()),
        many => {
            let names: Vec<&str> = many.iter().map(|m| m.id.as_str()).collect();
            Err(format!("ambiguous match for {input:?}: {}", names.join(", ")))
        }
    }
}

fn apply_model_switch(agent: &mut Agent, target: &str, efforts: Option<Vec<String>>) -> Result<()> {
    if agent.switch_model_with_efforts(target, efforts)? {
        eprintln!("switched model to {}", agent.cfg.model);
    } else {
        eprintln!("model unchanged ({})", agent.cfg.model);
    }
    Ok(())
}

fn default_session_dir() -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(".freehand/sessions");
    let ts = now_secs() as u64;
    let pid = std::process::id();
    base.join(format!("rs-{ts}-{pid}"))
}
