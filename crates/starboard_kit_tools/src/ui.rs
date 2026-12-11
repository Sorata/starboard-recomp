//! Starboard NX (`starboard-nx/.github`) terminal theme.
//!
//! Zero-dependency ANSI formatting aligned with the `starboard-nx` brand palette:
//! - Port / Joy-Con Red:      `#FF3B4E` (left horizon segment, `X` in `[NX]`, errors)
//! - Starboard / Joy-Con Cyan:`#00C3E3` (right horizon segment, `N` in `[NX]`, step badges)
//! - Sail White:              `#F8FAFC` (center horizon segment, headings)
//! - Lantern / Star Gold:     `#FACC15` (`✦` star mark, warnings, timings)
//! - Ocean Blue:              `#38BDF8` (title/product accent)
//! - Slate:                   `#64748B` (borders, muted hints)
//!
//! Automatically disables ANSI escapes when stdout/stderr is not a TTY, when
//! `NO_COLOR` is set, or when `TERM=dumb`, while honoring `FORCE_COLOR` /
//! `CLICOLOR_FORCE`.

use std::env;
use std::io::{self, IsTerminal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Plain,
    Ansi256,
    TrueColor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    pub color: ColorMode,
    pub unicode: bool,
}

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";

fn env_is_truthy(key: &str) -> bool {
    match env::var(key) {
        Ok(v) => {
            let t = v.trim();
            !t.is_empty() && t != "0" && !t.eq_ignore_ascii_case("false")
        }
        Err(_) => false,
    }
}

fn detect_color_capability() -> ColorMode {
    if let Ok(ct) = env::var("COLORTERM") {
        let lower = ct.to_ascii_lowercase();
        if lower.contains("truecolor") || lower.contains("24bit") {
            return ColorMode::TrueColor;
        }
    }
    if let Ok(tp) = env::var("TERM_PROGRAM") {
        if matches!(
            tp.as_str(),
            "iTerm.app"
                | "vscode"
                | "WezTerm"
                | "ghostty"
                | "Ghostty"
                | "Hyper"
                | "Alacritty"
                | "WarpTerminal"
        ) {
            return ColorMode::TrueColor;
        }
    }
    if env::var_os("WT_SESSION").is_some() {
        return ColorMode::TrueColor;
    }
    ColorMode::Ansi256
}

fn detect_color_for_tty(is_tty: bool) -> ColorMode {
    if env::var("NO_COLOR")
        .map(|v| !v.is_empty())
        .unwrap_or(false)
    {
        return ColorMode::Plain;
    }
    if env_is_truthy("FORCE_COLOR") || env_is_truthy("CLICOLOR_FORCE") {
        return detect_color_capability();
    }
    if !is_tty {
        return ColorMode::Plain;
    }
    // The classic Windows console shows escape codes as text unless the
    // program turns on its terminal mode; Windows Terminal (WT_SESSION),
    // ConEmu (ConEmuANSI=ON) and Unix-like shells (TERM) render them.
    #[cfg(windows)]
    {
        let con_emu = env::var("ConEmuANSI").map(|v| v == "ON").unwrap_or(false);
        if env::var_os("WT_SESSION").is_none() && env::var_os("TERM").is_none() && !con_emu {
            return ColorMode::Plain;
        }
    }
    if let Ok(term) = env::var("TERM") {
        if term.is_empty() || term == "dumb" {
            return ColorMode::Plain;
        }
    }
    detect_color_capability()
}

fn detect_unicode() -> bool {
    #[cfg(windows)]
    {
        env::var_os("WT_SESSION").is_some()
            || env::var_os("TERM_PROGRAM").is_some()
            || env::var("TERM")
                .map(|t| t.contains("xterm"))
                .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        for key in ["LC_ALL", "LC_CTYPE", "LANG"] {
            if let Ok(val) = env::var(key) {
                let v = val.trim();
                if !v.is_empty() {
                    let lower = v.to_ascii_lowercase();
                    return lower.contains("utf-8") || lower.contains("utf8");
                }
            }
        }
        cfg!(target_os = "macos")
    }
}

impl Theme {
    /// Auto-detect color & Unicode capability for stdout.
    pub fn for_stdout() -> Self {
        let color = detect_color_for_tty(io::stdout().is_terminal());
        let unicode = color != ColorMode::Plain && detect_unicode();
        Self { color, unicode }
    }

    /// Auto-detect color & Unicode capability for stderr.
    pub fn for_stderr() -> Self {
        let color = detect_color_for_tty(io::stderr().is_terminal());
        let unicode = color != ColorMode::Plain && detect_unicode();
        Self { color, unicode }
    }

    /// Plain ASCII theme with zero ANSI escapes (ideal for logs & tests).
    pub const fn plain() -> Self {
        Self {
            color: ColorMode::Plain,
            unicode: false,
        }
    }

    /// Truecolor + Unicode theme (ideal for previews & tests).
    pub const fn truecolor() -> Self {
        Self {
            color: ColorMode::TrueColor,
            unicode: true,
        }
    }

    #[inline]
    fn fg(&self, rgb: &'static str, c256: &'static str) -> &'static str {
        match self.color {
            ColorMode::Plain => "",
            ColorMode::Ansi256 => c256,
            ColorMode::TrueColor => rgb,
        }
    }

    #[inline]
    fn reset(&self) -> &str {
        if self.color == ColorMode::Plain {
            ""
        } else {
            RESET
        }
    }

    #[inline]
    fn bold(&self) -> &str {
        if self.color == ColorMode::Plain {
            ""
        } else {
            BOLD
        }
    }

    // Palette tokens matching starboard-nx/.github SVGs
    fn red(&self) -> &str {
        self.fg("\x1b[38;2;255;59;78m", "\x1b[38;5;203m")
    }
    fn cyan(&self) -> &str {
        self.fg("\x1b[38;2;0;195;227m", "\x1b[38;5;44m")
    }
    fn white(&self) -> &str {
        self.fg("\x1b[38;2;248;250;252m", "\x1b[38;5;255m")
    }
    fn gold(&self) -> &str {
        self.fg("\x1b[38;2;250;204;21m", "\x1b[38;5;220m")
    }
    fn ocean(&self) -> &str {
        self.fg("\x1b[38;2;56;189;248m", "\x1b[38;5;39m")
    }
    fn slate(&self) -> &str {
        self.fg("\x1b[38;2;100;116;139m", "\x1b[38;5;244m")
    }
    fn mint(&self) -> &str {
        self.fg("\x1b[38;2;52;211;153m", "\x1b[38;5;79m")
    }

    /// 3-segment Starboard NX horizon bar: Port Red / Sail White / Starboard Cyan.
    pub fn format_rule(&self) -> String {
        if self.unicode {
            format!(
                "  {r}━━━━━━━━━━━━━━━━━━{w}━━━━━━━━━━━━━━{c}━━━━━━━━━━━━━━━━━━{z}",
                r = self.red(),
                w = self.white(),
                c = self.cyan(),
                z = self.reset(),
            )
        } else {
            format!(
                "  {r}------------------{w}--------------{c}------------------{z}",
                r = self.red(),
                w = self.white(),
                c = self.cyan(),
                z = self.reset(),
            )
        }
    }

    /// Header banner: `✦  STARBOARD [NX]  ·  <product>` + 3-segment horizon bar.
    pub fn format_banner(&self, product: &str, subtitle: &str) -> String {
        let star = if self.unicode { "✦" } else { "*" };
        let sep = if self.unicode { "·" } else { "-" };
        let mut out = format!(
            "\n  {g}{star}{z}  {b}STARBOARD{z} {s}[{z}{b}{c}N{r}X{z}{s}]{z}  {s}{sep}{z}  {o}{product}{z}\n{}\n",
            self.format_rule(),
            g = self.gold(),
            b = self.bold(),
            c = self.cyan(),
            r = self.red(),
            s = self.slate(),
            o = self.ocean(),
            z = self.reset(),
        );
        if !subtitle.is_empty() {
            out.push_str(&format!(
                "  {s}{subtitle}{z}\n",
                s = self.slate(),
                z = self.reset(),
            ));
        }
        out
    }

    /// Numbered step header, e.g. `  [1/4] Verifying and extracting game dump...`.
    pub fn format_step(&self, step: usize, total: usize, text: &str) -> String {
        format!(
            "  {s}[{z}{b}{c}{step}/{total}{z}{s}]{z} {b}{text}{z}",
            s = self.slate(),
            b = self.bold(),
            c = self.cyan(),
            z = self.reset(),
        )
    }

    /// Indented muted detail line under a step.
    pub fn format_detail(&self, text: &str) -> String {
        format!("        {s}{text}{z}", s = self.slate(), z = self.reset())
    }

    /// Completion headline (`✦  Ready in 0.70s`) followed by the 3-segment horizon bar.
    pub fn format_ready(&self, headline: &str) -> String {
        let star = if self.unicode { "✦" } else { "*" };
        format!(
            "\n  {g}{star}{z}  {b}{m}{headline}{z}\n{}",
            self.format_rule(),
            g = self.gold(),
            b = self.bold(),
            m = self.mint(),
            z = self.reset(),
        )
    }

    /// Aligned key-value summary row.
    pub fn format_kv(&self, key: &str, value: &str) -> String {
        format!(
            "     {s}{key:<11}{z} {value}",
            s = self.slate(),
            z = self.reset(),
        )
    }

    /// Aligned key-value summary row with Starboard Cyan accent on the value.
    pub fn format_kv_accent(&self, key: &str, value: &str) -> String {
        format!(
            "     {s}{key:<11}{z} {b}{c}{value}{z}",
            s = self.slate(),
            b = self.bold(),
            c = self.cyan(),
            z = self.reset(),
        )
    }

    /// Warning message (Lantern Gold prefix when colored).
    pub fn format_warn(&self, text: &str) -> String {
        format!(
            "  {b}{g}Note:{z} {text}",
            b = self.bold(),
            g = self.gold(),
            z = self.reset(),
        )
    }

    /// Error message (Port Red prefix when colored).
    pub fn format_err(&self, prefix: &str, text: &str) -> String {
        format!(
            "{b}{r}{prefix}:{z} {text}",
            b = self.bold(),
            r = self.red(),
            z = self.reset(),
        )
    }

    pub fn print_banner(&self, product: &str, subtitle: &str) {
        print!("{}", self.format_banner(product, subtitle));
    }

    pub fn print_step(&self, step: usize, total: usize, text: &str) {
        println!("{}", self.format_step(step, total, text));
    }

    pub fn print_detail(&self, text: &str) {
        println!("{}", self.format_detail(text));
    }

    pub fn print_ready(&self, headline: &str) {
        println!("{}", self.format_ready(headline));
    }

    pub fn print_kv(&self, key: &str, value: &str) {
        println!("{}", self.format_kv(key, value));
    }

    pub fn print_kv_accent(&self, key: &str, value: &str) {
        println!("{}", self.format_kv_accent(key, value));
    }

    pub fn print_warn(&self, text: &str) {
        println!("{}", self.format_warn(text));
    }

    pub fn eprint_err(&self, prefix: &str, text: &str) {
        eprintln!("{}", self.format_err(prefix, text));
    }
}

/// Format an integer with comma thousands separators (`11482` -> `"11,482"`).
pub fn format_count(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_theme_emits_zero_ansi_and_ascii_only() {
        let t = Theme::plain();
        let banner = t.format_banner("Super Mario 3D Land", "Zero-dependency setup");
        assert!(!banner.contains('\x1b'));
        assert!(banner.is_ascii());
        assert!(banner.contains("STARBOARD [NX]"));
        assert!(banner.contains("Super Mario 3D Land"));

        let step = t.format_step(1, 4, "Verifying dump");
        assert!(!step.contains('\x1b'));
        assert!(step.contains("[1/4] Verifying dump"));

        let ready = t.format_ready("Ready in 0.70s");
        assert!(!ready.contains('\x1b'));
        assert!(ready.contains("Ready in 0.70s"));

        let err = t.format_err("sm3dl-switch-setup error", "missing dump");
        assert_eq!(err, "sm3dl-switch-setup error: missing dump");
    }

    #[test]
    fn truecolor_theme_uses_starboard_nx_palette() {
        let t = Theme::truecolor();
        let banner = t.format_banner("Super Mario 3D Land", "Setup");
        // Port Red (#FF3B4E), Starboard Cyan (#00C3E3), Lantern Gold (#FACC15), Ocean Blue (#38BDF8)
        assert!(banner.contains("\x1b[38;2;255;59;78m"));
        assert!(banner.contains("\x1b[38;2;0;195;227m"));
        assert!(banner.contains("\x1b[38;2;250;204;21m"));
        assert!(banner.contains("\x1b[38;2;56;189;248m"));
        assert!(banner.contains('✦'));
        assert!(banner.contains('━'));
    }

    #[test]
    fn format_count_adds_thousands_commas() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1000), "1,000");
        assert_eq!(format_count(11482), "11,482");
        assert_eq!(format_count(1_234_567), "1,234,567");
    }
}
