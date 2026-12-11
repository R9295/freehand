//! Line input for the interactive REPL.
//!
//! On a terminal the prompt is read in cbreak-style raw mode (no canonical line
//! buffering, no kernel echo, no signal generation) so that Ctrl-C arrives as a
//! keystroke instead of SIGINT. That lets the REPL give Ctrl-C its usual
//! interactive meaning: clear whatever has been typed, and only quit when it is
//! pressed twice on an already empty line. Raw mode is active only while the
//! prompt is being read; tool subprocesses and the rest of the program always
//! see a normal cooked terminal, so Ctrl-C during a running turn still arrives
//! as SIGINT and interrupts the turn. When stdin is not a terminal (a pipe or
//! file, as in the test suite) this falls back to plain `read_line`, and SIGINT
//! quits.

use anyhow::{bail, Result};
use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::str::from_utf8;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

const HINT: &str = "(press Ctrl-C again to exit)";

/// What the user did at the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptAction {
    /// Enter was pressed. The line may be empty.
    Line(String),
    /// Ctrl-C twice on an empty line, or SIGINT while reading from a pipe.
    Quit,
    /// Ctrl-D on an empty line, or end of input.
    Eof,
}

pub fn stdin_is_tty() -> bool {
    unsafe { libc::isatty(libc::STDIN_FILENO) == 1 }
}

/// Print `prompt` and read one line, echoing keystrokes ourselves when on a terminal.
pub async fn read_prompt(
    stdin: &mut BufReader<tokio::io::Stdin>,
    prompt: &str,
    tty: bool,
) -> Result<PromptAction> {
    if !tty {
        return read_prompt_pipe(stdin, prompt).await;
    }

    let _raw = RawMode::enable(stdin.get_ref().as_raw_fd())?;
    let mut out = io::stdout();
    write!(out, "\n{prompt}")?;
    out.flush()?;

    let mut editor = LineEditor::new(prompt);
    loop {
        let byte = tokio::select! {
            byte = stdin.read_u8() => match byte {
                Ok(byte) => byte,
                Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return Ok(PromptAction::Eof),
                Err(err) => return Err(err.into()),
            },
            // Ctrl-C cannot raise SIGINT in raw mode, so this is only an external `kill -INT`.
            _ = tokio::signal::ctrl_c() => return Ok(PromptAction::Quit),
        };
        match editor.feed(byte) {
            Edit::None => {}
            Edit::Echo(text) => {
                out.write_all(text.as_bytes())?;
                out.flush()?;
            }
            Edit::Submit(line) => {
                out.write_all(b"\n")?;
                out.flush()?;
                return Ok(PromptAction::Line(line.trim().to_string()));
            }
            Edit::Quit => {
                out.write_all(b"^C\n")?;
                out.flush()?;
                return Ok(PromptAction::Quit);
            }
            Edit::Eof => return Ok(PromptAction::Eof),
        }
    }
}

async fn read_prompt_pipe(
    stdin: &mut BufReader<tokio::io::Stdin>,
    prompt: &str,
) -> Result<PromptAction> {
    let mut out = io::stdout();
    write!(out, "\n{prompt}")?;
    out.flush()?;

    let mut line = String::new();
    let n = tokio::select! {
        res = stdin.read_line(&mut line) => res?,
        _ = tokio::signal::ctrl_c() => {
            println!();
            return Ok(PromptAction::Quit);
        }
    };
    if n == 0 {
        println!();
        return Ok(PromptAction::Eof);
    }
    Ok(PromptAction::Line(line.trim().to_string()))
}

/// Puts the terminal into raw mode for the lifetime of the guard and restores the
/// original settings when dropped.
struct RawMode {
    fd: i32,
    orig: libc::termios,
}

impl RawMode {
    fn enable(fd: i32) -> Result<Self> {
        let mut term: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut term) } != 0 {
            bail!("tcgetattr: {}", io::Error::last_os_error());
        }
        let orig = term;
        // Deliver keystrokes immediately, without kernel echo, and without turning
        // Ctrl-C / Ctrl-Z / Ctrl-\ into signals. CR still arrives as NL (ICRNL) and
        // output post-processing stays on, so `\n` still prints as a newline.
        term.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG | libc::IEXTEN);
        term.c_iflag &= !(libc::IXON | libc::BRKINT | libc::INLCR | libc::IGNCR);
        term.c_cc[libc::VMIN] = 1;
        term.c_cc[libc::VTIME] = 0;
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &term) } != 0 {
            bail!("tcsetattr: {}", io::Error::last_os_error());
        }
        Ok(Self { fd, orig })
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
        }
    }
}

/// Result of feeding one keystroke to the editor.
#[derive(Debug, PartialEq, Eq)]
enum Edit {
    /// Nothing to show; keep reading.
    None,
    /// Write this text to the terminal; keep reading.
    Echo(String),
    /// Enter was pressed; `text` is the submitted line (not trimmed).
    Submit(String),
    /// Ctrl-C on an empty line while the quit hint was already showing.
    Quit,
    /// Ctrl-D on an empty line.
    Eof,
}

/// Keystroke state machine behind the prompt. Kept free of I/O so it can be unit tested.
#[derive(Debug)]
struct LineEditor {
    prompt: String,
    buffer: String,
    /// Partially received multi-byte UTF-8 character.
    pending: Vec<u8>,
    /// 0 = normal, 1 = saw ESC, 2 = inside an `ESC [` / `ESC O` sequence.
    esc: u8,
    /// Set after Ctrl-C on an empty line; any other key clears it.
    quit_armed: bool,
}

impl LineEditor {
    fn new(prompt: &str) -> Self {
        Self {
            prompt: prompt.to_string(),
            buffer: String::new(),
            pending: Vec::new(),
            esc: 0,
            quit_armed: false,
        }
    }

    fn feed(&mut self, byte: u8) -> Edit {
        // Escape sequences (arrow keys and friends) are consumed whole. A lone ESC
        // followed by a plain key is treated as that key, so a stray ESC never
        // swallows the next keystroke.
        match self.esc {
            1 => {
                self.esc = 0;
                if byte == 0x1b {
                    self.esc = 1;
                    return Edit::None;
                }
                if byte == b'[' || byte == b'O' {
                    self.esc = 2;
                    return Edit::None;
                }
            }
            2 => {
                if (0x40..=0x7e).contains(&byte) {
                    self.esc = 0;
                }
                return Edit::None;
            }
            _ => {}
        }

        let armed = self.quit_armed;
        self.quit_armed = false;
        match byte {
            0x03 => self.interrupt(armed),
            0x04 => {
                if self.buffer.is_empty() {
                    Edit::Eof
                } else {
                    Edit::None
                }
            }
            b'\n' | b'\r' => Edit::Submit(std::mem::take(&mut self.buffer)),
            0x08 | 0x7f => {
                if self.buffer.pop().is_some() {
                    Edit::Echo("\x08 \x08".to_string())
                } else {
                    Edit::None
                }
            }
            // Ctrl-U: kill the whole line.
            0x15 => {
                let width = self.buffer.chars().count();
                self.buffer.clear();
                Edit::Echo("\x08 \x08".repeat(width))
            }
            0x1b => {
                self.esc = 1;
                Edit::None
            }
            b'\t' => {
                self.buffer.push('\t');
                Edit::Echo("\t".to_string())
            }
            // Other control bytes are ignored.
            b if b < 0x20 => Edit::None,
            b if b < 0x80 => {
                self.buffer.push(b as char);
                Edit::Echo((b as char).to_string())
            }
            b => self.push_utf8(b),
        }
    }

    /// Assembles a multi-byte UTF-8 character from continuation bytes as they arrive.
    fn push_utf8(&mut self, byte: u8) -> Edit {
        self.pending.push(byte);
        match from_utf8(&self.pending) {
            Ok(s) => {
                let ch = s.chars().next().unwrap();
                self.buffer.push(ch);
                self.pending.clear();
                Edit::Echo(ch.to_string())
            }
            Err(err) if err.error_len().is_some() => {
                self.pending.clear();
                Edit::None
            }
            Err(_) => Edit::None,
        }
    }

    /// Ctrl-C: clear typed text, or arm/trigger the quit when the line is empty.
    fn interrupt(&mut self, armed: bool) -> Edit {
        if !self.buffer.is_empty() {
            self.buffer.clear();
            self.pending.clear();
            return Edit::Echo(format!("^C\n{}", self.prompt));
        }
        if armed {
            return Edit::Quit;
        }
        self.quit_armed = true;
        Edit::Echo(format!("^C\n{HINT}\n{}", self.prompt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn type_bytes(ed: &mut LineEditor, bytes: &[u8]) -> Vec<Edit> {
        bytes.iter().map(|b| ed.feed(*b)).collect()
    }

    fn hint_echo() -> Edit {
        Edit::Echo(format!("^C\n{HINT}\n> "))
    }

    #[test]
    fn typing_backspace_and_enter() {
        let mut ed = LineEditor::new("> ");
        assert_eq!(ed.feed(b'h'), Edit::Echo("h".into()));
        assert_eq!(ed.feed(b'i'), Edit::Echo("i".into()));
        assert_eq!(ed.feed(0x7f), Edit::Echo("\x08 \x08".into()));
        assert_eq!(ed.feed(0x08), Edit::Echo("\x08 \x08".into()));
        assert_eq!(ed.feed(0x7f), Edit::None);
        assert_eq!(ed.feed(b'o'), Edit::Echo("o".into()));
        assert_eq!(ed.feed(b'\n'), Edit::Submit("o".into()));
        assert!(ed.buffer.is_empty());
    }

    #[test]
    fn ctrl_c_clears_typed_text_instead_of_quitting() {
        let mut ed = LineEditor::new("> ");
        type_bytes(&mut ed, b"delete me");
        assert_eq!(ed.feed(0x03), Edit::Echo("^C\n> ".into()));
        assert!(ed.buffer.is_empty());
        // The reset itself does not count towards a double Ctrl-C.
        assert_eq!(ed.feed(0x03), hint_echo());
        // Enter on the now empty line submits an empty line rather than quitting.
        assert_eq!(ed.feed(b'\n'), Edit::Submit(String::new()));
    }

    #[test]
    fn ctrl_c_twice_on_empty_line_quits() {
        let mut ed = LineEditor::new("> ");
        assert_eq!(ed.feed(0x03), hint_echo());
        assert_eq!(ed.feed(0x03), Edit::Quit);
    }

    #[test]
    fn any_other_key_disarms_quit() {
        let mut ed = LineEditor::new("> ");
        ed.feed(0x03);
        ed.feed(b'a');
        ed.feed(0x7f);
        assert_eq!(ed.feed(0x03), hint_echo());
        ed.feed(0x03);
        ed.feed(b'\n');
        assert_eq!(ed.feed(0x03), hint_echo());
        ed.feed(0x03);
        ed.feed(0x1a); // ignored control byte still disarms
        assert_eq!(ed.feed(0x03), hint_echo());
    }

    #[test]
    fn escape_sequences_are_swallowed_but_lone_esc_is_harmless() {
        let mut ed = LineEditor::new("> ");
        assert_eq!(
            type_bytes(&mut ed, b"\x1b[A"),
            vec![Edit::None, Edit::None, Edit::None]
        );
        assert_eq!(ed.feed(0x1b), Edit::None);
        assert_eq!(ed.feed(b'x'), Edit::Echo("x".into()));
        assert_eq!(ed.feed(b'\n'), Edit::Submit("x".into()));
    }

    #[test]
    fn utf8_input_is_assembled_and_ctrl_d_behaves() {
        let mut ed = LineEditor::new("> ");
        assert_eq!(ed.feed(0xc3), Edit::None);
        assert_eq!(ed.feed(0xa9), Edit::Echo("é".into()));
        assert_eq!(ed.feed(0xf0), Edit::None);
        assert_eq!(ed.feed(0x9f), Edit::None);
        assert_eq!(ed.feed(0x98), Edit::None);
        assert_eq!(ed.feed(0x80), Edit::Echo("\u{1f600}".into()));
        assert_eq!(ed.feed(0x7f), Edit::Echo("\x08 \x08".into()));
        assert_eq!(ed.feed(0x04), Edit::None);
        assert_eq!(ed.feed(b'\n'), Edit::Submit("é".into()));
        assert_eq!(ed.feed(0x04), Edit::Eof);
        // Stray continuation byte is dropped.
        assert_eq!(ed.feed(0xa9), Edit::None);
        assert!(ed.buffer.is_empty());
    }

    #[test]
    fn ctrl_u_kills_line() {
        let mut ed = LineEditor::new("> ");
        type_bytes(&mut ed, b"abc");
        assert_eq!(ed.feed(0x15), Edit::Echo("\x08 \x08".repeat(3)));
        assert_eq!(ed.feed(0x15), Edit::Echo(String::new()));
        assert_eq!(ed.feed(b'\n'), Edit::Submit(String::new()));
    }
}
